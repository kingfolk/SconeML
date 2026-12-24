#include "src/tensor/MetalTiming.h"
#include "src/tensor/MetalRuntime.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace sconeml::tensor {

bool metalIsAvailable() {
  @autoreleasepool {
    return MTLCreateSystemDefaultDevice() != nil;
  }
}

bool metalHasMatrixInstructions() {
  @autoreleasepool {
    return [MTLCreateSystemDefaultDevice() supportsFamily:MTLGPUFamilyApple7];
  }
}

std::string metalDeviceName() {
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (device == nil)
      return "unavailable";
    return std::string([device.name UTF8String]);
  }
}

void detail::runShapedMetalBytes(const std::string &source,
                                 const std::string &entrypoint,
                                 const MetalKernelLayout &layout,
                                 std::span<const MetalByteInput> inputs,
                                 std::span<std::byte> output,
                                 std::size_t elementCount,
                                 MetalLaunchOptions options,
                                 MetalExecutionStats *statistics) {
  if (statistics) *statistics = {};
  // Reject host-side errors before touching Metal, including in CPU-only runs.
  validateShapedMetalBytes(layout, inputs, output, elementCount, options);
  if (elementCount == 0)
    return;
  if (!output.data())
    throw std::runtime_error("Metal nonempty buffers require nonnull pointers");
  if (entrypoint.empty())
    throw std::runtime_error("Metal entrypoint must not be empty");

  @autoreleasepool {
    auto phase = detail::MetalClock::now();
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (device == nil)
      throw std::runtime_error("no Metal GPU is available");

    NSError *error = nil;
    NSString *sourceString =
        [NSString stringWithUTF8String:source.c_str()];
    MTLCompileOptions *compileOptions = [MTLCompileOptions new];
    if (@available(macOS 15.0, *)) {
      compileOptions.mathMode = MTLMathModeSafe;
      compileOptions.mathFloatingPointFunctions =
          MTLMathFloatingPointFunctionsPrecise;
    } else {
      compileOptions.fastMathEnabled = NO;
    }
    id<MTLLibrary> library = [device newLibraryWithSource:sourceString
                                                  options:compileOptions
                                                    error:&error];
    if (library == nil)
      throw std::runtime_error(
          "Metal compilation failed: " +
          std::string([error.localizedDescription UTF8String]));

    NSString *functionName = [NSString stringWithUTF8String:entrypoint.c_str()];
    id<MTLFunction> function = [library newFunctionWithName:functionName];
    if (function == nil)
      throw std::runtime_error("Metal kernel entrypoint was not generated: " + entrypoint);

    id<MTLComputePipelineState> pipeline =
        [device newComputePipelineStateWithFunction:function error:&error];
    if (pipeline == nil)
      throw std::runtime_error(
          "Metal pipeline creation failed: " +
          std::string([error.localizedDescription UTF8String]));

    const auto maxThreads = std::min<std::size_t>(
        pipeline.maxTotalThreadsPerThreadgroup,
        device.maxThreadsPerThreadgroup.width);
    std::vector<size_t> lengths;
    for (auto input : inputs)
      lengths.push_back(input.size() / layout.inputBytes(lengths.size()));
    const auto shaped = planShapedMetalLaunch(
        layout, lengths, output.size() / layout.elementByteSize, elementCount,
        options, maxThreads, device.maxBufferLength);
    const auto &launch = shaped.output;
    const std::size_t byteCount = launch.byteCount;
    if (statistics) statistics->prepareMs = detail::metalElapsed(phase);
    phase = detail::MetalClock::now();
    std::vector<__strong id<MTLBuffer>> inputBuffers(inputs.size());
    for (std::size_t i = 0; i < inputs.size(); ++i) {
      inputBuffers[i] = [device newBufferWithBytes:inputs[i].data()
                                          length:shaped.inputByteCounts[i]
                                         options:MTLResourceStorageModeShared];
      if (inputBuffers[i] == nil)
        throw std::runtime_error("Metal buffer allocation failed");
    }
    id<MTLBuffer> outputBuffer =
        [device newBufferWithLength:byteCount
                            options:MTLResourceStorageModeShared];
    if (outputBuffer == nil)
      throw std::runtime_error("Metal buffer allocation failed");

    if (statistics) {
      statistics->uploadMs = detail::metalElapsed(phase);
      for (auto input : inputs) statistics->uploadedBytes += input.size();
    }
    phase = detail::MetalClock::now();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLCommandBuffer> command = [queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    if (queue == nil || command == nil || encoder == nil)
      throw std::runtime_error("Metal command creation failed");
    [encoder setComputePipelineState:pipeline];
    for (std::size_t i = 0; i < inputs.size(); ++i)
      [encoder setBuffer:inputBuffers[i] offset:0 atIndex:i];
    [encoder setBuffer:outputBuffer offset:0 atIndex:inputs.size()];
    // Kernels without constant sizes take the lengths of all buffers and the
    // count.
    const std::vector<uint32_t> sizes(inputs.size() + 2, launch.count);
    [encoder setBytes:sizes.data()
               length:sizes.size() * sizeof(uint32_t)
              atIndex:inputs.size() + 1];

    // All groups have the same width, including the padded final group, whose
    // surplus threads the kernel stops by their global index.
    MTLSize groups = MTLSizeMake(launch.threadgroupCount, 1, 1);
    MTLSize group = MTLSizeMake(launch.threadsPerThreadgroup, 1, 1);
    [encoder dispatchThreadgroups:groups threadsPerThreadgroup:group];
    [encoder endEncoding];
    if (statistics) statistics->encodeMs = detail::metalElapsed(phase);
    phase = detail::MetalClock::now();
    [command commit];
    [command waitUntilCompleted];

    if (command.status != MTLCommandBufferStatusCompleted)
      throw std::runtime_error(
          "Metal execution failed: " +
          std::string([command.error.localizedDescription UTF8String]));

    if (statistics) {
      statistics->waitMs = detail::metalElapsed(phase);
      statistics->gpuMs = (command.GPUEndTime - command.GPUStartTime) * 1000;
      statistics->commandBuffers = 1;
      statistics->dispatches = 1;
    }
    phase = detail::MetalClock::now();
    std::memcpy(output.data(), [outputBuffer contents], byteCount);
    if (statistics) {
      statistics->readbackMs = detail::metalElapsed(phase);
      statistics->readbackBytes = byteCount;
    }
  }
}

} // namespace sconeml::tensor
