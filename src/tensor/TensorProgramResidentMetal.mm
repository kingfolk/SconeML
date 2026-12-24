#include "src/tensor/TensorProgramResidentMetal.h"
#include "src/runtime/MetalContext.h"
#include "src/tensor/MetalTiming.h"
#import <Foundation/Foundation.h>
#include <algorithm>
#include <cstring>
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
    return {sum->sourceOf(pass), "sum_tree"};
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
    const auto grid = sumGrid(*sum, sum->dispatches[pass]);
    if (limit < grid.threads)
      throw std::runtime_error("resident sum threadgroup exceeds device limit");
    return {MTLSizeMake(grid.groups, 1, 1), MTLSizeMake(grid.threads, 1, 1)};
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
struct ComputeEncoder {
  __strong id<MTLComputeCommandEncoder> encoder = nil;
  ComputeEncoder() = default;
  ComputeEncoder(const ComputeEncoder &) = delete;
  ComputeEncoder &operator=(const ComputeEncoder &) = delete;
  ~ComputeEncoder() { end(); }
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
      const auto &graph = plan.program();
      auto physical = takeBuffers();
      std::vector<runtime::BufferUse> uses;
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

private:
  using Buffers = std::vector<__strong id<MTLBuffer>>;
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
    const auto &plan = *plan_;
    // Consecutive compute steps share one encoder. Dispatches overlap between
    // the steps that wait, which observe every write of the preceding ones.
    // Metal orders encoders by the buffers they use.
    ComputeEncoder compute;
    for (size_t stepIndex = 0; stepIndex < plan.steps().size(); ++stepIndex) {
      const auto &step = plan.steps()[stepIndex];
      auto dest = buffers[step.output];
      if (!dest)
        throw std::runtime_error("resident output buffer missing");
      if (step.kind == ResidentTensorStep::Kind::Zero) {
        compute.end();
        auto blit = [command blitCommandEncoder];
        if (!blit)
          throw std::runtime_error("resident zero encoder creation failed");
        [blit
            fillBuffer:dest
                 range:NSMakeRange(
                           0, nativeBytes(plan.buffers()[step.output].bytes()))
                 value:0];
        [blit endEncoding];
        ++measured.zeroInitializations;
        continue;
      }
      const auto &stage = plan.shaders().stages[step.value];
      auto pipeline = pipelines_[@(stepIndex)];
      if (!compute.encoder)
        compute.encoder = [command
            computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
      else if (plan.waits()[stepIndex])
        [compute.encoder memoryBarrierWithScope:MTLBarrierScopeBuffers];
      auto encoder = compute.encoder;
      if (!encoder)
        throw std::runtime_error("resident compute encoder creation failed");
      [encoder setComputePipelineState:pipeline];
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
      if (const auto *sum = std::get_if<SumMetalProgram>(&stage)) {
        const auto &d = sum->dispatches[step.sumPass];
        uint32_t params[] = {uint32_t(d.length), uint32_t(d.parts),
                             uint32_t(d.baseStride), uint32_t(d.inputStride),
                             uint32_t(d.groupCount)};
        for (size_t i = 0; i < 5; ++i)
          [encoder setBytes:&params[i] length:4 atIndex:slot + i];
      } else {
        uint32_t count = uint32_t(plan.buffers()[step.output].elements);
        [encoder setBytes:&count length:4 atIndex:slot];
      }
      const auto &launch = geometry_[stepIndex];
      [encoder dispatchThreadgroups:launch.groups
              threadsPerThreadgroup:launch.threads];
      ++measured.metal.dispatches;
    }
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
