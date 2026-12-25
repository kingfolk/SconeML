#include "src/tensor/TensorProgramResidentMetal.h"
#include "src/runtime/MetalContext.h"
#include "src/tensor/MetalTiming.h"
#import <Foundation/Foundation.h>
#include <algorithm>
#include <cstring>
#include <functional>
#include <map>
#include <stdexcept>
namespace sconeml::tensor::detail {
namespace {
thread_local MetalCompilationEvents compilationEvents;
MetalCompilationEvents since(const MetalCompilationEvents &before) {
  return {compilationEvents.libraryCompilations - before.libraryCompilations,
          compilationEvents.pipelineCreations - before.pipelineCreations,
          compilationEvents.commandQueueCreations -
              before.commandQueueCreations};
}
std::runtime_error failure(const char *stage, NSError *error) {
  const char *message = [error.localizedDescription UTF8String];
  return std::runtime_error(std::string(stage) + ": " +
                            (message ? message : "unknown Metal error"));
}
struct KernelSource {
  std::string source, entry;
  auto operator<=>(const KernelSource &) const = default;
};
KernelSource kernelSource(const ProgramMetalStage &stage, size_t pass) {
  if (const auto *map = std::get_if<ShapedMetalProgram>(&stage))
    return {map->source, map->entrypoint};
  if (const auto *sum = std::get_if<SumMetalProgram>(&stage))
    return {sum->sourceOf(pass), SumEntrypoint};
  const auto &mat = std::get<MatmulMetalProgram>(stage);
  return {mat.source, mat.entrypoint};
}
id<MTLComputePipelineState> compile(id<MTLDevice> device,
                                    const KernelSource &kernel,
                                    NSMutableArray *libraries,
                                    NSMutableArray *functions) {
  const auto &[source, entry] = kernel;
  MTLCompileOptions *options = [MTLCompileOptions new];
  if (@available(macOS 15.0, *)) {
    options.mathMode = MTLMathModeSafe;
    options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
  } else
    options.fastMathEnabled = NO;
  NSError *error = nil;
  ++compilationEvents.libraryCompilations;
  auto library = [device
      newLibraryWithSource:[NSString stringWithUTF8String:source.c_str()]
                   options:options
                     error:&error];
  if (!library)
    throw failure("resident Metal compilation", error);
  auto function = [library
      newFunctionWithName:[NSString stringWithUTF8String:entry.c_str()]];
  if (!function)
    throw std::runtime_error("resident Metal entrypoint missing");
  ++compilationEvents.pipelineCreations;
  auto pipeline = [device newComputePipelineStateWithFunction:function
                                                        error:&error];
  if (!pipeline)
    throw failure("resident Metal pipeline", error);
  [libraries addObject:library];
  [functions addObject:function];
  return pipeline;
}
struct Geometry {
  MTLSize groups, threads;
};
Geometry geometry(const ProgramMetalStage &stage, size_t pass,
                  id<MTLComputePipelineState> pipeline, id<MTLDevice> device) {
  if (pipeline.staticThreadgroupMemoryLength >
      device.maxThreadgroupMemoryLength)
    throw std::runtime_error(
        "resident pipeline shared memory exceeds device limit");
  size_t limit = std::min<size_t>(pipeline.maxTotalThreadsPerThreadgroup,
                                  device.maxThreadsPerThreadgroup.width);
  if (const auto *sum = std::get_if<SumMetalProgram>(&stage)) {
    const auto &d = sum->dispatches[pass];
    if (limit < d.threads)
      throw std::runtime_error("resident sum threadgroup exceeds device limit");
    return {MTLSizeMake(d.groups, 1, 1), MTLSizeMake(d.threads, 1, 1)};
  }
  if (const auto *mat = std::get_if<MatmulMetalProgram>(&stage)) {
    if (mat->variant.kernel == MatmulKernel::Fast &&
        pipeline.threadExecutionWidth != 32)
      throw std::runtime_error("fast matmul requires 32 lanes");
    if (auto grid = planMatmulGrid(mat->variant, mat->plan, {},
                                   {pipeline.maxTotalThreadsPerThreadgroup,
                                    device.maxThreadsPerThreadgroup.width,
                                    device.maxThreadsPerThreadgroup.height,
                                    device.maxThreadgroupMemoryLength,
                                    device.maxBufferLength}))
      return {MTLSizeMake(grid->launch.groupsX, grid->launch.groupsY,
                          grid->launch.groupsZ),
              MTLSizeMake(grid->threadsX, grid->threadsY, 1)};
  }
  const auto &layout = std::holds_alternative<ShapedMetalProgram>(stage)
                           ? std::get<ShapedMetalProgram>(stage).layout
                           : std::get<MatmulMetalProgram>(stage).layout;
  auto p = planShapedMetalLaunch(
      layout, layout.inputElementCounts, layout.outputElementCount,
      layout.outputElementCount, {}, limit, device.maxBufferLength);
  return {MTLSizeMake(p.output.threadgroupCount, 1, 1),
          MTLSizeMake(p.output.threadsPerThreadgroup, 1, 1)};
}
// Metal aborts if an encoder is released while open, including on unwinding.
template <class T> struct Encoder {
  __strong T encoder = nil;
  Encoder() = default;
  Encoder(const Encoder &) = delete;
  Encoder &operator=(const Encoder &) = delete;
  ~Encoder() { end(); }
  void end() {
    [encoder endEncoding];
    encoder = nil;
  }
};
class CompiledResidentMetal final : public ResidentMetalExecutor {
  std::shared_ptr<const TensorProgramResidentPlan> plan_;
  __strong NSMutableDictionary<NSNumber *, id<MTLComputePipelineState>>
      *pipelines_ = nil;
  __strong NSMutableArray *libraries_ = nil;
  __strong NSMutableArray *functions_ = nil;
  std::vector<Geometry> geometry_;
  TensorProgramMetalCompilationStatistics statistics_;
  size_t maxRetainedBytes_;
  // Physical buffers by allocation, nil until first used. Calls on one owner
  // are serialized, and the queue orders runs that are still in flight.
  mutable std::vector<__strong id<MTLBuffer>> retained_;
  const std::shared_ptr<runtime::LaunchCost> cost_ =
      std::make_shared<runtime::LaunchCost>();

  bool retains() const { return plan_->requestedBytes() <= maxRetainedBytes_; }
  std::vector<__strong id<MTLBuffer>> takeBuffers() const {
    auto taken = std::move(retained_);
    retained_.clear();
    taken.resize(plan_->allocations().size());
    return taken;
  }
  void keepBuffers(std::vector<__strong id<MTLBuffer>> physical,
                   MetalExecutionStats &stats) const {
    if (!retains())
      return;
    for (size_t i = 0; i < physical.size(); ++i)
      if (physical[i])
        stats.retainedBufferBytes += plan_->allocations()[i].bytes;
    retained_ = std::move(physical);
  }
  // The buffer of a plan value, allocated when nil. Returns whether it is new.
  bool allocate(std::vector<__strong id<MTLBuffer>> &physical, size_t value,
                MetalExecutionStats &stats) const {
    const auto slot = plan_->allocationForBuffers()[value];
    if (physical[slot])
      return false;
    const auto &b = plan_->allocations()[slot];
    physical[slot] = [runtime::metalContext().device
        newBufferWithLength:nativeBytes(b.bytes)
                    options:b.hostVisible ? MTLResourceStorageModeShared
                                          : MTLResourceStorageModePrivate];
    if (!physical[slot])
      throw std::runtime_error("resident Metal buffer allocation failed");
    ++stats.bufferAllocations;
    stats.allocatedBytes += b.bytes;
    return true;
  }

public:
  explicit CompiledResidentMetal(
      std::shared_ptr<const TensorProgramResidentPlan> plan,
      size_t maxRetainedBytes)
      : plan_(std::move(plan)), maxRetainedBytes_(maxRetainedBytes) {
    const auto before = compilationEvents;
    const auto phase = MetalClock::now();
    @autoreleasepool {
      bool created;
      auto device = runtime::metalContext(&created).device;
      compilationEvents.commandQueueCreations += created;
      if (!device)
        throw std::runtime_error("no Metal GPU for resident tensor program");
      for (const auto &b : plan_->allocations())
        if (nativeBytes(b.bytes) > device.maxBufferLength)
          throw std::invalid_argument("resident buffer exceeds device limit");
      pipelines_ = [NSMutableDictionary new];
      libraries_ = [NSMutableArray new];
      functions_ = [NSMutableArray new];
      geometry_.resize(plan_->steps().size());
      // Equal layers of a model have equal kernels.
      std::map<KernelSource, __strong id<MTLComputePipelineState>> compiled;
      for (size_t i = 0; i < plan_->steps().size(); ++i) {
        const auto &step = plan_->steps()[i];
        if (step.kind != ResidentTensorStep::Kind::Compute)
          continue;
        const auto kernel =
            kernelSource(plan_->shaders().stages[step.value], step.sumPass);
        auto &pipeline = compiled[kernel];
        if (!pipeline)
          pipeline = compile(device, kernel, libraries_, functions_);
        pipelines_[@(i)] = pipeline;
        geometry_[i] = geometry(plan_->shaders().stages[step.value],
                                step.sumPass, pipeline, device);
      }
    }
    statistics_.events = since(before);
    statistics_.prepareMs = metalElapsed(phase);
  }
  ~CompiledResidentMetal() override {
    // C/C++ callers and OCaml finalizers need not supply an autorelease pool.
    @autoreleasepool {
      retained_.clear();
      pipelines_ = nil;
      functions_ = nil;
      libraries_ = nil;
    }
  }
  const TensorProgramMetalCompilationStatistics &
  compilationStatistics() const override {
    return statistics_;
  }
  // Retained buffers leave their owner for a run and return only on success.
  void execute(std::span<const MetalByteInput> inputs,
               std::span<const std::span<std::byte>> outputs,
               TensorProgramResidentStatistics *stats) const override {
    if (stats)
      *stats = {};
    TensorProgramResidentStatistics measured;
    const auto before = compilationEvents;
    auto phase = MetalClock::now();
    const auto &plan = *plan_;
    validateResidentTensorBytes(plan, inputs, outputs);
    @autoreleasepool {
      measured.metal.prepareMs = metalElapsed(phase);
      phase = MetalClock::now();
      const auto &graph = plan.program();
      auto physical = takeBuffers();
      Buffers buffers(plan.buffers().size());
      std::vector<size_t> fresh; // retained constants and ranges stay valid
      for (size_t i = 0; i < buffers.size(); ++i)
        if (plan.buffers()[i].needed) {
          if (allocate(physical, i, measured.metal) &&
              i < graph.values().size() && isKnown(graph.values()[i].op))
            fresh.push_back(i);
          buffers[i] = physical[plan.allocationForBuffers()[i]];
        }
      measured.metal.allocationMs = metalElapsed(phase);
      phase = MetalClock::now();
      for (auto i : fresh)
        uploadLeaf(buffers[i], graph.values()[i], measured);
      for (size_t i = 0; i < graph.values().size(); ++i)
        if (const auto &n = graph.values()[i];
            n.op == TensorOp::Input && plan.buffers()[i].needed) {
          auto in = inputs[n.input];
          std::memcpy(buffers[i].contents, in.data(), in.size());
          measured.metal.uploadedBytes += in.size();
        }
      measured.metal.uploadMs = metalElapsed(phase);
      phase = MetalClock::now();
      auto command = [runtime::metalContext().queue commandBuffer];
      if (!command)
        throw std::runtime_error("resident Metal command creation failed");
      encode(command, buffers, measured);
      measured.metal.commandBuffers = 1;
      measured.metal.encodeMs = metalElapsed(phase);
      phase = MetalClock::now();
      // Launches before this call use the same intermediate buffers.
      runtime::flushMetal();
      [command commit];
      [command waitUntilCompleted];
      if (command.status != MTLCommandBufferStatusCompleted)
        throw failure("resident Metal execution", command.error);
      measured.metal.waitMs = metalElapsed(phase);
      measured.metal.gpuMs = (command.GPUEndTime - command.GPUStartTime) * 1000;
      phase = MetalClock::now();
      for (size_t i = 0; i < outputs.size(); ++i) {
        const auto id = plan.resultBuffers()[i];
        const auto &result = graph.values()[id];
        const auto output = outputs[i];
        if (output.empty())
          continue;
        if (result.op == TensorOp::Input)
          std::memcpy(output.data(), inputs[result.input].data(),
                      output.size());
        else if (isLeaf(result.op))
          writeLeaf(result, output);
        else {
          if (!buffers[id].contents)
            throw std::runtime_error("resident final shared buffer missing");
          std::memcpy(output.data(), buffers[id].contents, output.size());
          measured.metal.readbackBytes += output.size();
        }
      }
      measured.metal.readbackMs = metalElapsed(phase);
      keepBuffers(std::move(physical), measured.metal);
    }
    measured.compilation = since(before);
    if (stats)
      *stats = measured;
  }
  // Binds the caller's buffers directly and returns after submission.
  void launch(std::span<runtime::DeviceBuffer *const> inputs,
              std::span<runtime::DeviceBuffer *const> outputs,
              TensorProgramResidentStatistics *stats) const override {
    if (stats)
      *stats = {};
    TensorProgramResidentStatistics measured;
    const auto before = compilationEvents;
    auto phase = MetalClock::now();
    const auto &plan = *plan_;
    validateResidentTensorBuffers(plan, inputs, outputs);
    @autoreleasepool {
      measured.metal.prepareMs = metalElapsed(phase);
      phase = MetalClock::now();
      auto physical = takeBuffers();
      std::vector<runtime::BufferUse> uses;
      const auto buffers = bind(inputs, outputs, physical, uses, measured);
      measured.metal.allocationMs = metalElapsed(phase);
      phase = MetalClock::now();
      measured.metal.commandBuffers = runtime::launchMetal(
          cost_, 1, uses, [&](id<MTLCommandBuffer> command) {
            encode(command, buffers, measured);
          });
      storeUncomputedResults(plan, inputs, outputs);
      measured.metal.encodeMs = metalElapsed(phase);
      keepBuffers(std::move(physical), measured.metal);
    }
    measured.compilation = since(before);
    if (stats)
      *stats = measured;
  }
  Times profile(std::span<runtime::DeviceBuffer *const> inputs,
                std::span<runtime::DeviceBuffer *const> outputs, size_t runs,
                bool sample) const override {
    validateResidentTensorBuffers(*plan_, inputs, outputs);
    if (!runs)
      throw std::invalid_argument("a profile requires at least one run");
    @autoreleasepool {
      TensorProgramResidentStatistics unused;
      auto physical = takeBuffers();
      std::vector<runtime::BufferUse> uses;
      const auto buffers = bind(inputs, outputs, physical, uses, unused);
      // The device milliseconds of one command, after waiting for it.
      const Timed timed = [&](const Encode &encode) {
        @autoreleasepool {
          for (const auto &use : uses)
            runtime::prepareMetal(use);
          runtime::DeviceTimer timer;
          // A launch of unknown cost has a command of its own.
          runtime::launchMetal(std::make_shared<runtime::LaunchCost>(), 1, uses,
                               encode);
          return timer.finish().value();
        }
      };
      runtime::waitForDevice();
      const auto device = runtime::metalContext().device;
      const auto samples = sample ? sampleBuffers(device) : nil;
      MTLTimestamp host[2], ticks[2];
      [device sampleTimestamps:&host[0] gpuTimestamp:&ticks[0]];
      std::vector<double> whole;
      std::vector<std::vector<double>> steps(plan_->steps().size());
      // The first round only makes memory resident and raises the clock.
      for (size_t round = 0; round <= runs; ++round) {
        const auto run = timed([&](id<MTLCommandBuffer> command) {
          encode(command, buffers, unused);
        });
        auto times = sampledSteps(samples, buffers, timed);
        if (times.empty()) {
          times = separateSteps(buffers, timed);
        } else {
          [device sampleTimestamps:&host[1] gpuTimestamp:&ticks[1]];
          for (auto &time : times)
            time *= double(host[1] - host[0]) * 1e-6 / (ticks[1] - ticks[0]);
        }
        if (!round)
          continue;
        whole.push_back(run);
        for (size_t i = 0; i < steps.size(); ++i)
          steps[i].push_back(times[i]);
      }
      storeUncomputedResults(*plan_, inputs, outputs);
      keepBuffers(std::move(physical), unused.metal);
      Times result{median(whole), {}};
      for (auto &times : steps)
        result.steps.push_back(median(times));
      return result;
    }
  }

private:
  using Buffers = std::vector<__strong id<MTLBuffer>>;
  static double median(std::vector<double> &values) {
    std::sort(values.begin(), values.end());
    const auto n = values.size();
    return (values[(n - 1) / 2] + values[n / 2]) / 2;
  }
  using Encode = std::function<void(id<MTLCommandBuffer>)>;
  using Timed = std::function<double(const Encode &)>;
  using Samples = NSArray<id<MTLCounterSampleBuffer>> *;
  // Buffers of 32 KiB, the most that Metal allows, hold two times of 8 bytes
  // for each step.
  static constexpr size_t SampledSteps = 2048;
  // For the times at both ends of each step, or nil if the device cannot sample
  // them there.
  Samples sampleBuffers(id<MTLDevice> device) const {
    if (![device
            supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary])
      return nil;
    auto descriptor = [MTLCounterSampleBufferDescriptor new];
    for (id<MTLCounterSet> set in device.counterSets)
      if ([set.name isEqualToString:MTLCommonCounterSetTimestamp])
        descriptor.counterSet = set;
    if (!descriptor.counterSet)
      return nil;
    descriptor.storageMode = MTLStorageModeShared;
    NSMutableArray<id<MTLCounterSampleBuffer>> *samples = [NSMutableArray new];
    for (size_t i = 0; i < plan_->steps().size(); i += SampledSteps) {
      descriptor.sampleCount =
          2 * std::min(SampledSteps, plan_->steps().size() - i);
      NSError *error = nil;
      auto buffer = [device newCounterSampleBufferWithDescriptor:descriptor
                                                           error:&error];
      if (!buffer)
        return nil;
      [samples addObject:buffer];
    }
    return samples;
  }
  // The device ticks of each step, in one command. Every step has an encoder
  // and waits for the one before it, so that none overlaps. The device stays
  // busy, while its clock would drop between commands that the host waits for.
  // Empty if a time is missing.
  std::vector<double> sampledSteps(Samples samples, const Buffers &buffers,
                                   const Timed &timed) const {
    if (!samples)
      return {};
    const auto count = plan_->steps().size();
    timed([&](id<MTLCommandBuffer> command) {
      auto fence = [command.device newFence];
      auto attach = [&](auto attachment, size_t i) {
        attachment.sampleBuffer = samples[i / SampledSteps];
        attachment.startOfEncoderSampleIndex = i % SampledSteps * 2;
        attachment.endOfEncoderSampleIndex = i % SampledSteps * 2 + 1;
      };
      for (size_t i = 0; i < count; ++i) {
        if (plan_->steps()[i].kind == ResidentTensorStep::Kind::Zero) {
          auto pass = [MTLBlitPassDescriptor blitPassDescriptor];
          attach(pass.sampleBufferAttachments[0], i);
          Encoder<id<MTLBlitCommandEncoder>> blit;
          blit.encoder = [command blitCommandEncoderWithDescriptor:pass];
          [blit.encoder waitForFence:fence];
          encodeZero(blit.encoder, i, buffers);
          [blit.encoder updateFence:fence];
        } else {
          auto pass = [MTLComputePassDescriptor computePassDescriptor];
          attach(pass.sampleBufferAttachments[0], i);
          Encoder<id<MTLComputeCommandEncoder>> compute;
          compute.encoder = [command computeCommandEncoderWithDescriptor:pass];
          [compute.encoder waitForFence:fence];
          encodeCompute(compute.encoder, i, buffers);
          [compute.encoder updateFence:fence];
        }
      }
    });
    std::vector<double> ticks;
    for (id<MTLCounterSampleBuffer> buffer in samples) {
      const auto data =
          [buffer resolveCounterRange:NSMakeRange(0, buffer.sampleCount)];
      const auto *times =
          static_cast<const MTLCounterResultTimestamp *>(data.bytes);
      if (data.length < buffer.sampleCount * sizeof(*times))
        return {};
      for (size_t i = 0; i < buffer.sampleCount; i += 2) {
        const auto begin = times[i].timestamp, end = times[i + 1].timestamp;
        if (begin == MTLCounterErrorValue || end == MTLCounterErrorValue ||
            end < begin)
          return {};
        ticks.push_back(double(end - begin));
      }
    }
    return ticks;
  }
  // The milliseconds of each step in a command of its own.
  std::vector<double> separateSteps(const Buffers &buffers,
                                    const Timed &timed) const {
    std::vector<double> times;
    TensorProgramResidentStatistics unused;
    for (size_t i = 0; i < plan_->steps().size(); ++i)
      times.push_back(timed([&](id<MTLCommandBuffer> command) {
        Encoder<id<MTLComputeCommandEncoder>> compute;
        encodeStep(command, compute, i, buffers, unused);
      }));
    return times;
  }
  // The buffers of a run on the caller's inputs and outputs, and their uses.
  Buffers bind(std::span<runtime::DeviceBuffer *const> inputs,
               std::span<runtime::DeviceBuffer *const> outputs,
               std::vector<__strong id<MTLBuffer>> &physical,
               std::vector<runtime::BufferUse> &uses,
               TensorProgramResidentStatistics &measured) const {
    const auto &plan = *plan_;
    const auto &graph = plan.program();
    Buffers buffers(plan.buffers().size());
    for (size_t i = 0; i < buffers.size(); ++i) {
      if (!plan.buffers()[i].needed)
        continue;
      const auto *value =
          i < graph.values().size() ? &graph.values()[i] : nullptr;
      if (value && value->op == TensorOp::Input) {
        uses.push_back({inputs[value->input], runtime::Access::Read});
        buffers[i] = runtime::prepareMetal(uses.back());
      } else if (plan.isComputedResult(i)) {
        const auto &ids = plan.resultBuffers();
        const auto first = std::find(ids.begin(), ids.end(), i) - ids.begin();
        uses.push_back({outputs[first], runtime::Access::Write});
        buffers[i] = runtime::prepareMetal(uses.back());
      } else {
        const bool fresh = allocate(physical, i, measured.metal);
        buffers[i] = physical[plan.allocationForBuffers()[i]];
        if (fresh && value && isKnown(value->op))
          uploadLeaf(buffers[i], *value, measured);
      }
    }
    return buffers;
  }
  // Fills cover whole words on macOS. Buffers of callers have room for that
  // too.
  static size_t nativeBytes(size_t bytes) { return (bytes + 3) / 4 * 4; }
  static bool isKnown(TensorOp op) {
    return isLeaf(op) && op != TensorOp::Input;
  }
  static void uploadLeaf(id<MTLBuffer> buffer, const TensorValue &leaf,
                         TensorProgramResidentStatistics &measured) {
    const auto bytes =
        tensorProgramElements(leaf.shape) * elementBytes(leaf.dtype);
    writeLeaf(leaf, {static_cast<std::byte *>(buffer.contents), bytes});
    measured.metal.uploadedBytes += bytes;
    measured.constantUploadBytes += bytes;
  }
  void encode(id<MTLCommandBuffer> command, const Buffers &buffers,
              TensorProgramResidentStatistics &measured) const {
    // Consecutive compute steps share one encoder. Dispatches overlap between
    // the steps that wait, which observe every write of the preceding ones.
    // Metal orders encoders by the buffers they use.
    Encoder<id<MTLComputeCommandEncoder>> compute;
    for (size_t i = 0; i < plan_->steps().size(); ++i)
      encodeStep(command, compute, i, buffers, measured);
  }
  void encodeStep(id<MTLCommandBuffer> command,
                  Encoder<id<MTLComputeCommandEncoder>> &compute,
                  size_t stepIndex, const Buffers &buffers,
                  TensorProgramResidentStatistics &measured) const {
    if (plan_->steps()[stepIndex].kind == ResidentTensorStep::Kind::Zero) {
      compute.end();
      Encoder<id<MTLBlitCommandEncoder>> blit;
      blit.encoder = [command blitCommandEncoder];
      encodeZero(blit.encoder, stepIndex, buffers);
      ++measured.zeroInitializations;
      return;
    }
    if (!compute.encoder)
      compute.encoder = [command
          computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    else if (plan_->waits()[stepIndex])
      [compute.encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
    encodeCompute(compute.encoder, stepIndex, buffers);
    ++measured.metal.dispatches;
  }
  void encodeZero(id<MTLBlitCommandEncoder> encoder, size_t stepIndex,
                  const Buffers &buffers) const {
    if (!encoder)
      throw std::runtime_error("resident zero encoder creation failed");
    const auto output = plan_->steps()[stepIndex].output;
    if (!buffers[output])
      throw std::runtime_error("resident output buffer missing");
    [encoder
        fillBuffer:buffers[output]
             range:NSMakeRange(0, nativeBytes(plan_->buffers()[output].bytes()))
             value:0];
  }
  void encodeCompute(id<MTLComputeCommandEncoder> encoder, size_t stepIndex,
                     const Buffers &buffers) const {
    if (!encoder)
      throw std::runtime_error("resident compute encoder creation failed");
    const auto &step = plan_->steps()[stepIndex];
    [encoder setComputePipelineState:pipelines_[@(stepIndex)]];
    for (size_t i = 0; i < step.inputs.size(); ++i) {
      auto input = buffers[step.inputs[i]];
      if (!input)
        throw std::runtime_error("resident input buffer missing");
      [encoder setBuffer:input offset:0 atIndex:i];
    }
    auto slot = step.inputs.size();
    for (auto output : step.outputs()) {
      if (!buffers[output])
        throw std::runtime_error("resident output buffer missing");
      [encoder setBuffer:buffers[output] offset:0 atIndex:slot++];
    }
    if (const auto *sum = std::get_if<SumMetalProgram>(
            &plan_->shaders().stages[step.value])) {
      const auto &arguments = sum->dispatches[step.sumPass].arguments;
      [encoder setBytes:arguments.data()
                 length:arguments.size() * 4
                atIndex:slot];
    }
    const auto &launch = geometry_[stepIndex];
    [encoder dispatchThreadgroups:launch.groups
            threadsPerThreadgroup:launch.threads];
  }
};
} // namespace
bool residentMetalAvailable() { return metalIsAvailable(); }
std::unique_ptr<ResidentMetalExecutor> compileResidentTensorMetal(
    std::shared_ptr<const TensorProgramResidentPlan> plan,
    size_t maxRetainedBufferBytes) {
  if (!plan || !plan->needsMetal())
    throw std::invalid_argument(
        "native resident compilation requires a device plan");
  @autoreleasepool {
    return std::make_unique<CompiledResidentMetal>(std::move(plan),
                                                   maxRetainedBufferBytes);
  }
}
void executeResidentTensorMetal(const TensorProgramResidentPlan &plan,
                                std::span<const MetalByteInput> inputs,
                                std::span<const std::span<std::byte>> outputs,
                                TensorProgramResidentStatistics *stats) {
  if (stats)
    *stats = {};
  validateResidentTensorBytes(plan, inputs, outputs);
  auto compiled = compileResidentTensorMetal(
      std::make_shared<const TensorProgramResidentPlan>(plan));
  TensorProgramResidentStatistics measured;
  compiled->execute(inputs, outputs, &measured);
  const auto &creation = compiled->compilationStatistics();
  measured.metal.prepareMs += creation.prepareMs;
  measured.compilation.libraryCompilations +=
      creation.events.libraryCompilations;
  measured.compilation.pipelineCreations += creation.events.pipelineCreations;
  measured.compilation.commandQueueCreations +=
      creation.events.commandQueueCreations;
  if (stats)
    *stats = measured;
}
} // namespace sconeml::tensor::detail
