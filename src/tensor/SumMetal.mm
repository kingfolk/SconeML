#include "src/tensor/GPURunner.h"
#include "src/tensor/MetalTiming.h"
#include "src/tensor/SumGPU.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstring>
#include <stdexcept>
namespace sconeml::tensor {
namespace {
std::runtime_error failure(const char *stage, NSError *error) {
  return std::runtime_error(
      std::string(stage) + ": " +
      (error ? error.localizedDescription.UTF8String : "unknown Metal error"));
}
id<MTLComputePipelineState> compile(id<MTLDevice> device,
                                    const std::string &source,
                                    const std::string &entrypoint) {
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
    throw failure("sum Metal compilation", error);
  auto function = [library
      newFunctionWithName:[NSString stringWithUTF8String:entrypoint.c_str()]];
  if (!function)
    throw std::runtime_error("sum Metal entrypoint missing: " + entrypoint);
  auto pipeline = [device newComputePipelineStateWithFunction:function
                                                        error:&error];
  if (!pipeline)
    throw failure("sum Metal pipeline", error);
  return pipeline;
}
// A single synchronous call owns every resource. The optional map writes a
// private intermediate that becomes the first sum input without a host copy.
void execute(const SumMetalProgram &p, MetalElementType type,
             std::span<const std::byte> input, std::span<std::byte> output,
             MetalExecutionStats *statistics,
             const ShapedMetalProgram *map = nullptr,
             std::span<const detail::MetalByteInput> inputs = {}) {
  @autoreleasepool {
    auto phase = detail::MetalClock::now();
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device)
      throw std::runtime_error("no Metal GPU is available for sum");
    validateSumMetal(p, type, p.plan.inputCount, output.size() / p.elementBytes,
                     device.maxBufferLength);
    auto pipeline = compile(device, p.source, "sum_tree");
    if (const auto threads = sumGrid(p, p.dispatches.front()).threads;
        pipeline.maxTotalThreadsPerThreadgroup < threads ||
        device.maxThreadsPerThreadgroup.width < threads ||
        pipeline.staticThreadgroupMemoryLength >
            device.maxThreadgroupMemoryLength)
      throw std::runtime_error(
          "sum device does not support the required threadgroup");
    id<MTLComputePipelineState> mapPipeline = nil;
    ShapedMetalLaunch mapLaunch;
    if (map) {
      detail::validateMapSumMetalBytes(*map, p, type, inputs, output,
                                       device.maxBufferLength);
      mapPipeline = compile(device, map->source, map->entrypoint);
      std::vector<size_t> lengths;
      for (auto in : inputs)
        lengths.push_back(in.size() / 4);
      mapLaunch = planShapedMetalLaunch(
          map->layout, lengths, p.plan.inputCount, p.plan.inputCount, {},
          std::min<size_t>(mapPipeline.maxTotalThreadsPerThreadgroup,
                           device.maxThreadsPerThreadgroup.width),
          device.maxBufferLength);
    }
    if (statistics)
      statistics->prepareMs = detail::metalElapsed(phase);
    phase = detail::MetalClock::now();
    __attribute__((
        objc_precise_lifetime)) NSMutableArray<id<MTLBuffer>> *retained =
        [NSMutableArray new];
    id<MTLBuffer> current = nil;
    id<MTLBuffer> mapInputs[3] = {nil, nil, nil};
    if (map) {
      for (size_t i = 0; i < inputs.size(); ++i) {
        mapInputs[i] = [device newBufferWithBytes:inputs[i].data()
                                           length:inputs[i].size()
                                          options:MTLResourceStorageModeShared];
        if (!mapInputs[i])
          throw std::runtime_error("sum map input buffer allocation failed");
        [retained addObject:mapInputs[i]];
        if (statistics)
          statistics->uploadedBytes += inputs[i].size();
      }
      current = [device newBufferWithLength:p.plan.inputCount * 4
                                    options:MTLResourceStorageModePrivate];
    } else {
      current = [device newBufferWithBytes:input.data()
                                    length:input.size()
                                   options:MTLResourceStorageModeShared];
      if (statistics)
        statistics->uploadedBytes = input.size();
    }
    if (!current)
      throw std::runtime_error("sum input buffer allocation failed");
    [retained addObject:current];
    if (statistics)
      statistics->uploadMs = detail::metalElapsed(phase);
    phase = detail::MetalClock::now();
    auto queue = [device newCommandQueue];
    auto command = [queue commandBuffer];
    if (!queue || !command)
      throw std::runtime_error("sum command creation failed");
    if (map) {
      auto encoder = [command computeCommandEncoder];
      if (!encoder)
        throw std::runtime_error("sum map encoder creation failed");
      [encoder setComputePipelineState:mapPipeline];
      for (size_t i = 0; i < inputs.size(); ++i)
        [encoder setBuffer:mapInputs[i] offset:0 atIndex:i];
      [encoder setBuffer:current offset:0 atIndex:inputs.size()];
      uint32_t count = mapLaunch.output.count;
      [encoder setBytes:&count length:sizeof(count) atIndex:inputs.size() + 1];
      [encoder dispatchThreadgroups:MTLSizeMake(
                                        mapLaunch.output.threadgroupCount, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(
                                        mapLaunch.output.threadsPerThreadgroup,
                                        1, 1)];
      [encoder endEncoding];
    }
    // Tracked buffers and separate serial compute encoders establish all
    // producer/consumer dependencies, including map -> sum. No inter-group
    // barrier, host wait or CPU read is used between dispatches.
    for (size_t pass = 0; pass < p.dispatches.size(); ++pass) {
      const auto &d = p.dispatches[pass];
      auto mode = pass + 1 == p.dispatches.size()
                      ? MTLResourceStorageModeShared
                      : MTLResourceStorageModePrivate;
      auto next = [device
          newBufferWithLength:d.groupCount *
                              (d.parts > 1 ? SumPartialBytes : p.elementBytes)
                      options:mode];
      if (!next)
        throw std::runtime_error("sum partial buffer allocation failed");
      [retained addObject:next];
      auto encoder = [command computeCommandEncoder];
      if (!encoder)
        throw std::runtime_error("sum encoder creation failed");
      [encoder setComputePipelineState:pipeline];
      [encoder setBuffer:current offset:0 atIndex:0];
      [encoder setBuffer:next offset:0 atIndex:1];
      uint32_t params[] = {static_cast<uint32_t>(d.length),
                           static_cast<uint32_t>(d.parts),
                           static_cast<uint32_t>(d.baseStride),
                           static_cast<uint32_t>(d.inputStride),
                           static_cast<uint32_t>(d.groupCount)};
      for (unsigned i = 0; i < 5; ++i)
        [encoder setBytes:&params[i] length:sizeof(uint32_t) atIndex:i + 2];
      const auto grid = sumGrid(p, d);
      [encoder dispatchThreadgroups:MTLSizeMake(grid.groups, 1, 1)
              threadsPerThreadgroup:MTLSizeMake(grid.threads, 1, 1)];
      [encoder endEncoding];
      current = next;
    }
    if (statistics)
      statistics->encodeMs = detail::metalElapsed(phase);
    phase = detail::MetalClock::now();
    [command commit];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted)
      throw failure("sum Metal execution", command.error);
    if (statistics) {
      statistics->waitMs = detail::metalElapsed(phase);
      statistics->gpuMs = (command.GPUEndTime - command.GPUStartTime) * 1000;
      statistics->commandBuffers = 1;
      statistics->dispatches = p.dispatches.size() + (map ? 1 : 0);
    }
    phase = detail::MetalClock::now();
    std::memcpy(output.data(), current.contents, output.size());
    if (statistics) {
      statistics->readbackMs = detail::metalElapsed(phase);
      statistics->readbackBytes = output.size();
    }
    (void)retained;
  }
}
bool fillEmpty(const SumMetalProgram &p, std::span<std::byte> output) {
  if (!p.dispatches.empty())
    return false;
  if (!output.empty())
    std::memset(output.data(), 0, output.size());
  return true;
}
} // namespace
void detail::runSumMetalBytes(const SumMetalProgram &p, MetalElementType type,
                              std::span<const std::byte> input,
                              std::span<std::byte> output,
                              MetalExecutionStats *statistics) {
  if (statistics)
    *statistics = {};
  const auto size = elementBytes(type);
  if (input.size() % size || output.size() % size)
    throw std::invalid_argument("sum buffer bytes are not whole elements");
  validateSumMetal(p, type, input.size() / size, output.size() / size);
  if ((!input.empty() && !input.data()) || (!output.empty() && !output.data()))
    throw std::invalid_argument(
        "sum nonempty buffers require nonnull pointers");
  if (fillEmpty(p, output))
    return;
  execute(p, type, input, output, statistics);
}
void detail::runMapSumMetalBytes(const ShapedMetalProgram &map,
                                 const SumMetalProgram &p,
                                 MetalElementType type,
                                 std::span<const MetalByteInput> inputs,
                                 std::span<std::byte> output,
                                 MetalExecutionStats *statistics) {
  if (statistics)
    *statistics = {};
  validateMapSumMetalBytes(map, p, type, inputs, output);
  if (fillEmpty(p, output))
    return;
  execute(p, type, {}, output, statistics, &map, inputs);
}
} // namespace sconeml::tensor
