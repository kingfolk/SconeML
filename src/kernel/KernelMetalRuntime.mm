#include "src/kernel/KernelRuntime.h"
#include "src/runtime/MetalContext.h"
#include "src/tensor/MetalTiming.h"
#include <stdexcept>
namespace sconeml::kernel {
namespace {
std::runtime_error failure(const char *stage, NSError *error) {
  const char *message = error.localizedDescription.UTF8String;
  return std::runtime_error(std::string(stage) + ": " +
                            (message ? message : "unknown Metal error"));
}
} // namespace
struct KernelMetal::Impl {
  Kernel kernel;
  __strong id<MTLComputePipelineState> pipeline = nil;
};
KernelMetal::KernelMetal(const Kernel &kernel, bool checked)
    : impl(new Impl{kernel}) {
  @autoreleasepool {
    auto device = runtime::metalContext().device;
    if (!device)
      throw std::runtime_error("no Metal GPU for compute kernel");
    const auto text = exportKernelMetal(kernel, checked);
    auto options = [MTLCompileOptions new];
    if (@available(macOS 15.0, *)) {
      options.mathMode = MTLMathModeSafe;
      options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
    } else
      options.fastMathEnabled = NO;
    NSError *error = nil;
    auto library = [device newLibraryWithSource:@(text.source.c_str())
                                        options:options
                                          error:&error];
    if (!library)
      throw failure("kernel Metal compilation", error);
    auto function = [library newFunctionWithName:@(text.entrypoint.c_str())];
    if (!function)
      throw std::runtime_error("kernel Metal entrypoint is missing");
    auto pipeline = [device newComputePipelineStateWithFunction:function
                                                          error:&error];
    if (!pipeline)
      throw failure("kernel Metal pipeline", error);
    if (pipeline.maxTotalThreadsPerThreadgroup < kernel.groupThreads())
      throw std::runtime_error(
          "kernel group exceeds the pipeline limit of " +
          std::to_string(pipeline.maxTotalThreadsPerThreadgroup) + " threads");
    if (pipeline.staticThreadgroupMemoryLength >
        device.maxThreadgroupMemoryLength)
      throw std::runtime_error("kernel shared memory exceeds the device limit");
    if (kernel.subgroup && pipeline.threadExecutionWidth != kernel.subgroup)
      throw std::runtime_error("kernel requires " +
                               std::to_string(kernel.subgroup) +
                               " lanes, the pipeline has " +
                               std::to_string(pipeline.threadExecutionWidth));
    impl->pipeline = pipeline;
  }
}
KernelMetal::~KernelMetal() {
  @autoreleasepool {
    impl.reset();
  }
}
KernelMetal::KernelMetal(KernelMetal &&) noexcept = default;
KernelMetal &KernelMetal::operator=(KernelMetal &&) noexcept = default;
size_t KernelMetal::laneCount() const {
  return impl->pipeline.threadExecutionWidth;
}
void KernelMetal::run(const KernelLaunch &launch,
                      KernelStatistics *statistics) const {
  if (statistics)
    *statistics = {};
  if (!impl)
    throw std::logic_error("moved-from kernel");
  const auto &kernel = impl->kernel;
  const auto begin = tensor::detail::MetalClock::now();
  validateKernelLaunch(kernel, launch);
  const auto &groups = launch.groups;
  if (!groups[0] || !groups[1] || !groups[2])
    return;
  @autoreleasepool {
    std::vector<uint32_t> arguments;
    for (auto *buffer : launch.buffers)
      arguments.push_back(uint32_t(buffer->size() / 4));
    arguments.insert(arguments.end(), launch.parameters.begin(),
                     launch.parameters.end());
    arguments.push_back(0); // Metal rejects an empty argument
    auto command = [runtime::metalContext().queue commandBuffer];
    auto encoder = [command computeCommandEncoder];
    if (!encoder)
      throw std::runtime_error("kernel encoder creation failed");
    [encoder setComputePipelineState:impl->pipeline];
    for (size_t i = 0; i < launch.buffers.size(); ++i)
      [encoder setBuffer:(__bridge id<MTLBuffer>)launch.buffers[i]->native()
                  offset:0
                 atIndex:i];
    [encoder setBytes:arguments.data()
               length:arguments.size() * 4
              atIndex:launch.buffers.size()];
    [encoder dispatchThreadgroups:MTLSizeMake(groups[0], groups[1], groups[2])
            threadsPerThreadgroup:MTLSizeMake(kernel.group[0], kernel.group[1],
                                              kernel.group[2])];
    [encoder endEncoding];
    if (statistics)
      statistics->prepareMs = tensor::detail::metalElapsed(begin);
    [command commit];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted)
      throw failure("kernel Metal execution", command.error);
    if (statistics)
      statistics->gpuMs = (command.GPUEndTime - command.GPUStartTime) * 1000;
  }
}
} // namespace sconeml::kernel
