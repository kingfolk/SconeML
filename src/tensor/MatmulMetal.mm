#include "src/tensor/MatmulMetal.h"
#include "src/tensor/MetalTiming.h"
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstring>
#include <stdexcept>
namespace sconeml::tensor::detail {
namespace {
std::string describeError(NSError *error) {
  const char *text = [error.localizedDescription UTF8String];
  return text ? text : "unknown Metal error";
}
class Executor final : public MatmulMetalExecutor {
  MetalKernelLayout layout;
  size_t elementCount;
  MatmulPlan plan;
  MatmulVariant variant;
  MatmulBufferPolicy policy;
  mutable id<MTLBuffer> retainedInputs[2] = {nil, nil};
  mutable id<MTLBuffer> retainedOutput = nil;
  void discardBuffers() const {
    retainedInputs[0] = nil;
    retainedInputs[1] = nil;
    retainedOutput = nil;
  }
  id<MTLDevice> device = nil;
  id<MTLComputePipelineState> pipeline = nil;
  id<MTLCommandQueue> queue = nil;
  std::optional<MatmulGrid> grid(MetalLaunchOptions options) const {
    if (pipeline.staticThreadgroupMemoryLength >
        device.maxThreadgroupMemoryLength)
      throw std::runtime_error(
          "compiled matmul exceeds device shared memory limit");
    return planMatmulGrid(variant, plan, options,
                          {pipeline.maxTotalThreadsPerThreadgroup,
                           device.maxThreadsPerThreadgroup.width,
                           device.maxThreadsPerThreadgroup.height,
                           device.maxThreadgroupMemoryLength,
                           device.maxBufferLength});
  }

public:
  explicit Executor(const MatmulMetalProgram &p, MatmulBufferPolicy buffers)
      : layout(p.layout), elementCount(p.plan.outputCount), plan(p.plan),
        variant(p.variant), policy(buffers) {
    @autoreleasepool {
      device = MTLCreateSystemDefaultDevice();
      if (device == nil)
        throw std::runtime_error("no Metal GPU is available");

      NSError *error = nil;
      NSString *sourceString = [NSString stringWithUTF8String:p.source.c_str()];
      MTLCompileOptions *compileOptions = nil;
      if (layout.floatProfile != MetalFloatProfile::None) {
        compileOptions = [MTLCompileOptions new];
        if (@available(macOS 15.0, *)) {
          compileOptions.mathMode = MTLMathModeSafe;
          compileOptions.mathFloatingPointFunctions =
              MTLMathFloatingPointFunctionsPrecise;
        } else {
          compileOptions.fastMathEnabled = NO;
        }
      }
      id<MTLLibrary> library = [device newLibraryWithSource:sourceString
                                                    options:compileOptions
                                                      error:&error];
      if (library == nil)
        throw std::runtime_error("Metal compilation failed: " +
                                 describeError(error));

      NSString *functionName =
          [NSString stringWithUTF8String:p.entrypoint.c_str()];
      id<MTLFunction> function = [library newFunctionWithName:functionName];
      if (function == nil)
        throw std::runtime_error("Metal kernel entrypoint was not generated: " +
                                 p.entrypoint);

      pipeline = [device newComputePipelineStateWithFunction:function
                                                       error:&error];
      if (pipeline == nil)
        throw std::runtime_error("Metal pipeline creation failed: " +
                                 describeError(error));
      if (p.variant.kernel == MatmulKernel::Fast &&
          pipeline.threadExecutionWidth != 32)
        throw std::runtime_error("fast matmul requires 32 lanes");

      queue = [device newCommandQueue];
      if (queue == nil)
        throw std::runtime_error("Metal command queue creation failed");
      // Check hardware buffer/index limits at compilation as well as execution.
      if (!grid({}))
        planShapedMetalLaunch(
            layout, layout.inputElementCounts, elementCount, elementCount, {},
            std::min<size_t>(pipeline.maxTotalThreadsPerThreadgroup,
                             device.maxThreadsPerThreadgroup.width),
            device.maxBufferLength);
    }
  }
  void execute(std::span<const MetalByteInput> inputs,
               std::span<std::byte> output, MetalLaunchOptions options,
               MetalExecutionStats *statistics) const override {
    if (statistics)
      *statistics = {};
    const bool tiled = variant.kernel != MatmulKernel::Baseline;
    // Flat byte/count preflight is distinct from the 2-D geometry.
    validateShapedMetalBytes(layout, inputs, output, elementCount,
                             tiled ? MetalLaunchOptions{1} : options);
    @autoreleasepool {
      auto phase = detail::MetalClock::now();
      const auto maxThreads =
          std::min<std::size_t>(pipeline.maxTotalThreadsPerThreadgroup,
                                device.maxThreadsPerThreadgroup.width);
      std::vector<size_t> lengths;
      for (auto input : inputs)
        lengths.push_back(input.size() / layout.inputBytes(lengths.size()));
      const auto tile = grid(options);
      const auto shaped = planShapedMetalLaunch(
          layout, lengths, output.size() / layout.elementByteSize, elementCount,
          tiled ? MetalLaunchOptions{1} : options, maxThreads,
          device.maxBufferLength);
      const auto &launch = shaped.output;
      const std::size_t byteCount = launch.byteCount;
      if (statistics)
        statistics->prepareMs = detail::metalElapsed(phase);
      // Preflight above touches no cached storage. Allocation/dispatch failure
      // below discards retained buffers so a later call starts with clean
      // storage.
      try {
        phase = detail::MetalClock::now();
        id<MTLBuffer> inputBuffers[2] = {nil, nil};
        id<MTLBuffer> outputBuffer = nil;
        const bool reuse = policy == MatmulBufferPolicy::Reuse;
        if (reuse && retainedOutput != nil) {
          for (size_t i = 0; i < inputs.size(); ++i)
            inputBuffers[i] = retainedInputs[i];
          outputBuffer = retainedOutput;
        } else {
          // Publish a cache only when all three allocations succeeded. ARC
          // releases temporary buffers on every failure without leaving a
          // partial cache.
          for (size_t i = 0; i < inputs.size(); ++i) {
            inputBuffers[i] =
                [device newBufferWithLength:shaped.inputByteCounts[i]
                                    options:MTLResourceStorageModeShared];
            if (inputBuffers[i] == nil)
              throw std::runtime_error("Metal buffer allocation failed");
            if (statistics) {
              ++statistics->bufferAllocations;
              statistics->allocatedBytes += shaped.inputByteCounts[i];
            }
          }
          outputBuffer =
              [device newBufferWithLength:byteCount
                                  options:MTLResourceStorageModeShared];
          if (outputBuffer == nil)
            throw std::runtime_error("Metal buffer allocation failed");
          if (statistics) {
            ++statistics->bufferAllocations;
            statistics->allocatedBytes += byteCount;
          }
          if (reuse) {
            for (size_t i = 0; i < inputs.size(); ++i)
              retainedInputs[i] = inputBuffers[i];
            retainedOutput = outputBuffer;
          }
        }
        if (statistics) {
          statistics->allocationMs = detail::metalElapsed(phase);
          if (reuse) {
            statistics->retainedBufferBytes = byteCount;
            for (auto bytes : shaped.inputByteCounts)
              statistics->retainedBufferBytes += bytes;
          }
        }
        phase = detail::MetalClock::now();
        for (size_t i = 0; i < inputs.size(); ++i)
          std::memcpy([inputBuffers[i] contents], inputs[i].data(),
                      shaped.inputByteCounts[i]);
        if (statistics) {
          statistics->uploadMs = detail::metalElapsed(phase);
          for (auto input : inputs)
            statistics->uploadedBytes += input.size();
        }
        phase = detail::MetalClock::now();
        id<MTLCommandBuffer> command = [queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (queue == nil || command == nil || encoder == nil)
          throw std::runtime_error("Metal command creation failed");
        [encoder setComputePipelineState:pipeline];
        for (std::size_t i = 0; i < inputs.size(); ++i)
          [encoder setBuffer:inputBuffers[i] offset:0 atIndex:i];
        [encoder setBuffer:outputBuffer offset:0 atIndex:inputs.size()];
        uint32_t count = launch.count;
        [encoder setBytes:&count
                   length:sizeof(count)
                  atIndex:inputs.size() + 1];

        // All groups have the same width, including the padded final group.
        // This matches group_id.x * group_size.x + local_id.x in exported MSL.
        MTLSize groups =
            tiled ? MTLSizeMake(tile->launch.groupsX, tile->launch.groupsY,
                                tile->launch.groupsZ)
                  : MTLSizeMake(launch.threadgroupCount, 1, 1);
        MTLSize group = tiled ? MTLSizeMake(tile->threadsX, tile->threadsY, 1)
                              : MTLSizeMake(launch.threadsPerThreadgroup, 1, 1);
        [encoder dispatchThreadgroups:groups threadsPerThreadgroup:group];
        [encoder endEncoding];
        if (statistics)
          statistics->encodeMs = detail::metalElapsed(phase);
        phase = detail::MetalClock::now();
        [command commit];
        [command waitUntilCompleted];

        if (command.status != MTLCommandBufferStatusCompleted)
          throw std::runtime_error("Metal execution failed: " +
                                   describeError(command.error));

        if (statistics) {
          statistics->waitMs = detail::metalElapsed(phase);
          statistics->gpuMs =
              (command.GPUEndTime - command.GPUStartTime) * 1000;
          statistics->commandBuffers = 1;
          statistics->dispatches = 1;
        }
        phase = detail::MetalClock::now();
        std::memcpy(output.data(), [outputBuffer contents], byteCount);
        if (statistics) {
          statistics->readbackMs = detail::metalElapsed(phase);
          statistics->readbackBytes = byteCount;
        }
      } catch (...) {
        discardBuffers();
        if (statistics)
          statistics->retainedBufferBytes = 0;
        throw;
      }
    }
  }
};
} // namespace
std::unique_ptr<MatmulMetalExecutor>
compileMatmulMetal(const MatmulMetalProgram &p, MatmulBufferPolicy policy) {
  validateMatmulMetal(p, p.plan.outputType, p.layout.inputElementCounts,
                      p.plan.outputCount);
  return std::make_unique<Executor>(p, policy);
}
} // namespace sconeml::tensor::detail
