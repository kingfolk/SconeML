#include "src/tensor/TensorProgramResidentMetal.h"
#include "src/tensor/MetalTiming.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstring>
#include <stdexcept>
namespace sconeml::tensor::detail {
namespace {
std::runtime_error failure(const char *stage, NSError *error) {
  const char *message = [error.localizedDescription UTF8String];
  return std::runtime_error(std::string(stage) + ": " +
                            (message ? message : "unknown Metal error"));
}
id<MTLComputePipelineState> compile(id<MTLDevice> device,
                                    const ProgramMetalStage &stage) {
  std::string source, entry;
  if (const auto *map = std::get_if<ShapedMetalProgram>(&stage)) {
    source = map->source;
    entry = map->entrypoint;
  } else if (const auto *sum = std::get_if<SumMetalProgram>(&stage)) {
    source = sum->source;
    entry = "sum_tree";
  } else {
    const auto &mat = std::get<MatmulMetalProgram>(stage);
    source = mat.source;
    entry = mat.entrypoint;
  }
  MTLCompileOptions *options = [MTLCompileOptions new];
  if (@available(macOS 15.0, *)) {
    options.mathMode = MTLMathModeSafe;
    options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
  } else
    options.fastMathEnabled = NO;
  NSError *error = nil;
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
  auto pipeline = [device newComputePipelineStateWithFunction:function
                                                        error:&error];
  if (!pipeline)
    throw failure("resident Metal pipeline", error);
  return pipeline;
}
struct Geometry {
  MTLSize groups, threads;
};
Geometry launch(const ProgramMetalStage &stage, size_t pass,
                id<MTLComputePipelineState> pipeline, id<MTLDevice> device) {
  if (pipeline.staticThreadgroupMemoryLength >
      device.maxThreadgroupMemoryLength)
    throw std::runtime_error(
        "resident pipeline shared memory exceeds device limit");
  size_t limit = std::min<size_t>(pipeline.maxTotalThreadsPerThreadgroup,
                                  device.maxThreadsPerThreadgroup.width);
  if (const auto *sum = std::get_if<SumMetalProgram>(&stage)) {
    if (limit < 256)
      throw std::runtime_error("resident sum requires 256-lane threadgroup");
    return {MTLSizeMake(sum->dispatches[pass].groupCount, 1, 1),
            MTLSizeMake(256, 1, 1)};
  }
  if (const auto *mat = std::get_if<MatmulMetalProgram>(&stage);
      mat && mat->kernel == MatmulKernel::Tiled16) {
    auto tile = planMatmulTiled(mat->plan, {},
                                {pipeline.maxTotalThreadsPerThreadgroup,
                                 device.maxThreadsPerThreadgroup.width,
                                 device.maxThreadsPerThreadgroup.height,
                                 device.maxThreadgroupMemoryLength,
                                 device.maxBufferLength});
    return {MTLSizeMake(tile.groupsX, tile.groupsY, 1), MTLSizeMake(16, 16, 1)};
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
} // namespace
bool residentMetalAvailable() { return metalIsAvailable(); }
void executeResidentTensorMetal(const TensorProgramResidentPlan &plan,
                                std::span<const MetalByteInput> inputs,
                                std::span<std::byte> output,
                                TensorProgramResidentStatistics *stats) {
  if (stats)
    *stats = {};
  validateResidentTensorBytes(plan, inputs, output);
  @autoreleasepool {
    TensorProgramResidentStatistics measured;
    auto phase = MetalClock::now();
    auto device = MTLCreateSystemDefaultDevice();
    if (!device)
      throw std::runtime_error("no Metal GPU for resident tensor program");
    for (const auto &b : plan.buffers())
      if (b.needed && b.elements > device.maxBufferLength / 4)
        throw std::invalid_argument("resident buffer exceeds device limit");
    __attribute__((objc_precise_lifetime))
    NSMutableDictionary<NSNumber *, id<MTLComputePipelineState>> *pipelines =
        [NSMutableDictionary new];
    // Compile and check every actual pipeline before any native buffer
    // allocation.
    for (const auto &step : plan.steps())
      if (step.kind == ResidentTensorStep::Kind::Compute) {
        auto key = @(step.value);
        auto pipeline = pipelines[key];
        if (!pipeline) {
          pipeline = compile(device, plan.shaders().stages[step.value]);
          pipelines[key] = pipeline;
        }
        launch(plan.shaders().stages[step.value], step.sumPass, pipeline,
               device);
      }
    measured.metal.prepareMs = metalElapsed(phase);
    phase = MetalClock::now();
    const auto &graph = plan.program();
    __attribute__((objc_precise_lifetime))
    NSMutableDictionary<NSNumber *, id<MTLBuffer>> *buffers =
        [NSMutableDictionary new];
    for (size_t i = 0; i < plan.buffers().size(); ++i) {
      const auto &b = plan.buffers()[i];
      if (!b.needed)
        continue;
      bool leaf = i < graph.values().size() &&
                  (graph.values()[i].op == TensorOp::Input ||
                   graph.values()[i].op == TensorOp::Constant);
      auto mode = leaf || i == graph.result() ? MTLResourceStorageModeShared
                                              : MTLResourceStorageModePrivate;
      auto buffer = [device newBufferWithLength:b.elements * 4 options:mode];
      if (!buffer)
        throw std::runtime_error("resident Metal buffer allocation failed");
      buffers[@(i)] = buffer;
      ++measured.metal.bufferAllocations;
      measured.metal.allocatedBytes += b.elements * 4;
    }
    measured.metal.allocationMs = metalElapsed(phase);
    phase = MetalClock::now();
    for (size_t i = 0; i < graph.values().size(); ++i)
      if (plan.buffers()[i].needed) {
        const auto &n = graph.values()[i];
        auto buffer = buffers[@(i)];
        if (n.op == TensorOp::Input) {
          auto in = inputs[n.input];
          std::memcpy(buffer.contents, in.data(), in.size());
          measured.metal.uploadedBytes += in.size();
        } else if (n.op == TensorOp::Constant) {
          std::memcpy(buffer.contents, &n.literal, 4);
          measured.metal.uploadedBytes += 4;
          measured.constantUploadBytes += 4;
        }
      }
    measured.metal.uploadMs = metalElapsed(phase);
    phase = MetalClock::now();
    auto queue = [device newCommandQueue];
    auto command = [queue commandBuffer];
    if (!queue || !command)
      throw std::runtime_error("resident Metal command creation failed");
    for (const auto &step : plan.steps()) {
      auto dest = buffers[@(step.output)];
      if (!dest)
        throw std::runtime_error("resident output buffer missing");
      if (step.kind == ResidentTensorStep::Kind::Zero) {
        auto encoder = [command blitCommandEncoder];
        if (!encoder)
          throw std::runtime_error("resident zero encoder creation failed");
        [encoder
            fillBuffer:dest
                 range:NSMakeRange(0, plan.buffers()[step.output].elements * 4)
                 value:0];
        [encoder endEncoding];
        ++measured.zeroInitializations;
        continue;
      }
      const auto &stage = plan.shaders().stages[step.value];
      auto pipeline = pipelines[@(step.value)];
      auto encoder = [command computeCommandEncoder];
      if (!encoder)
        throw std::runtime_error("resident compute encoder creation failed");
      [encoder setComputePipelineState:pipeline];
      for (size_t i = 0; i < step.inputs.size(); ++i) {
        auto input = buffers[@(step.inputs[i])];
        if (!input)
          throw std::runtime_error("resident input buffer missing");
        [encoder setBuffer:input offset:0 atIndex:i];
      }
      [encoder setBuffer:dest offset:0 atIndex:step.inputs.size()];
      if (const auto *sum = std::get_if<SumMetalProgram>(&stage)) {
        const auto &d = sum->dispatches[step.sumPass];
        uint32_t params[] = {uint32_t(d.length), uint32_t(d.parts),
                             uint32_t(d.baseStride), uint32_t(d.inputStride)};
        for (size_t i = 0; i < 4; ++i)
          [encoder setBytes:&params[i] length:4 atIndex:i + 2];
      } else {
        uint32_t count = uint32_t(plan.buffers()[step.output].elements);
        [encoder setBytes:&count length:4 atIndex:step.inputs.size() + 1];
      }
      auto geometry = launch(stage, step.sumPass, pipeline, device);
      [encoder dispatchThreadgroups:geometry.groups
              threadsPerThreadgroup:geometry.threads];
      [encoder endEncoding];
      ++measured.metal.dispatches;
    }
    measured.metal.encodeMs = metalElapsed(phase);
    phase = MetalClock::now();
    [command commit];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted)
      throw failure("resident Metal execution", command.error);
    measured.metal.waitMs = metalElapsed(phase);
    measured.metal.gpuMs = (command.GPUEndTime - command.GPUStartTime) * 1000;
    measured.metal.commandBuffers = 1;
    phase = MetalClock::now();
    const auto &result = graph.values()[graph.result()];
    if (!output.empty()) {
      if (result.op == TensorOp::Input)
        std::memcpy(output.data(), inputs[result.input].data(), output.size());
      else if (result.op == TensorOp::Constant)
        std::memcpy(output.data(), &result.literal, 4);
      else {
        auto buffer = buffers[@(graph.result())];
        if (!buffer.contents)
          throw std::runtime_error("resident final shared buffer missing");
        std::memcpy(output.data(), buffer.contents, output.size());
        measured.metal.readbackBytes = output.size();
      }
    }
    measured.metal.readbackMs = metalElapsed(phase);
    if (stats)
      *stats = measured;
    (void)buffers;
    (void)pipelines;
  }
}
} // namespace sconeml::tensor::detail
