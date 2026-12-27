#include "src/kernel/KernelRuntime.h"
#include "src/runtime/MetalContext.h"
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
  std::string source;
  __strong id<MTLComputePipelineState> pipeline = nil;
  std::shared_ptr<runtime::LaunchCost> cost =
      std::make_shared<runtime::LaunchCost>();
};
KernelMetal::KernelMetal(const Kernel &kernel, bool checked)
    : impl(new Impl{kernel}) {
  @autoreleasepool {
    auto device = runtime::metalContext().device;
    if (!device)
      throw std::runtime_error("no Metal GPU for compute kernel");
    auto text = exportKernelMetal(kernel, checked);
    impl->source = std::move(text.source);
    auto options = [MTLCompileOptions new];
    if (@available(macOS 15.0, *)) {
      options.mathMode = MTLMathModeSafe;
      options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
    } else
      options.fastMathEnabled = NO;
    NSError *error = nil;
    auto library = [device newLibraryWithSource:@(impl->source.c_str())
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
const std::string &KernelMetal::source() const { return impl->source; }
void KernelMetal::launch(const KernelLaunch &launch) const {
  if (!impl)
    throw std::logic_error("moved-from kernel");
  const auto &kernel = impl->kernel;
  validateKernelLaunch(kernel, launch);
  const auto &groups = launch.groups;
  if (!groups[0] || !groups[1] || !groups[2])
    return;
  @autoreleasepool {
    std::vector<uint32_t> arguments;
    for (size_t i = 0; i < launch.buffers.size(); ++i)
      arguments.push_back(
          uint32_t(launch.buffers[i]->size() / kernel.arrays[i].type.bytes()));
    arguments.insert(arguments.end(), launch.parameters.begin(),
                     launch.parameters.end());
    arguments.push_back(0); // Metal rejects an empty argument
    std::vector<runtime::BufferUse> uses;
    std::vector<__strong id<MTLBuffer>> buffers;
    for (size_t i = 0; i < launch.buffers.size(); ++i) {
      uses.push_back({launch.buffers[i], kernel.arrays[i].space == Space::Input
                                             ? runtime::Access::Read
                                             : runtime::Access::ReadWrite});
      buffers.push_back(runtime::prepareMetal(uses[i]));
    }
    const runtime::DispatchGrid grid{groups, kernel.group};
    const double units = double(groups[0]) * groups[1] * groups[2];
    runtime::launchMetal(
        impl->cost, units, uses,
        [&](id<MTLCommandBuffer> command) {
          auto encoder = [command computeCommandEncoder];
          if (!encoder)
            throw std::runtime_error("kernel encoder creation failed");
          [encoder setComputePipelineState:impl->pipeline];
          for (size_t i = 0; i < buffers.size(); ++i)
            [encoder setBuffer:buffers[i] offset:0 atIndex:i];
          [encoder setBytes:arguments.data()
                     length:arguments.size() * 4
                    atIndex:buffers.size()];
          const auto size = [](const auto &dims) {
            return MTLSizeMake(dims[0], dims[1], dims[2]);
          };
          [encoder dispatchThreadgroups:size(grid.groups)
                  threadsPerThreadgroup:size(grid.threads)];
          [encoder endEncoding];
        },
        grid);
  }
}
} // namespace sconeml::kernel
