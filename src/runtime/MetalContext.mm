#include "src/runtime/MetalContext.h"
#include <cstdlib>
#include <stdexcept>
namespace sconeml::runtime {
namespace {
class MetalWork final : public Work {
  __strong id<MTLCommandBuffer> command;

public:
  explicit MetalWork(id<MTLCommandBuffer> command) : command(command) {}
  ~MetalWork() override {
    @autoreleasepool {
      command = nil;
    }
  }
  void start() override { [command commit]; }
  bool finished() const override {
    return command.status == MTLCommandBufferStatusCompleted ||
           command.status == MTLCommandBufferStatusError;
  }
  std::pair<double, double> interval() const override {
    return {command.GPUStartTime, command.GPUEndTime};
  }
  std::string wait() override {
    @autoreleasepool {
      [command waitUntilCompleted];
      if (command.status == MTLCommandBufferStatusCompleted)
        return {};
      const char *message = command.error.localizedDescription.UTF8String;
      return std::string("Metal execution: ") +
             (message ? message : "unknown Metal error");
    }
  }
};
} // namespace
const MetalContext &metalContext(bool *created) {
  bool first = false;
  static const MetalContext context = [&] {
    @autoreleasepool {
      first = true;
      auto device = MTLCreateSystemDefaultDevice();
      auto queue = [device newCommandQueue];
      if (device && !queue)
        throw std::runtime_error("Metal command queue creation failed");
      return MetalContext{device, queue};
    }
  }();
  if (created)
    *created = first && context.queue;
  return context;
}
void submitMetal(id<MTLCommandBuffer> command,
                 std::span<const BufferUse> uses) {
  submit(std::make_shared<MetalWork>(command), uses);
}
NativeMemory allocateNative(size_t bytes) {
  @autoreleasepool {
    auto device = metalContext().device;
    if (!device) {
      std::shared_ptr<void> memory(std::malloc(bytes), std::free);
      return {memory, static_cast<std::byte *>(memory.get()), nullptr};
    }
    auto buffer = [device newBufferWithLength:bytes
                                      options:MTLResourceStorageModeShared];
    if (!buffer)
      return {};
    void *native = (__bridge_retained void *)buffer;
    return {std::shared_ptr<void>(native,
                                  [](void *p) {
                                    @autoreleasepool {
                                      (void)(__bridge_transfer id<MTLBuffer>)p;
                                    }
                                  }),
            static_cast<std::byte *>(buffer.contents), native};
  }
}
size_t maxNativeBytes() {
  auto device = metalContext().device;
  return device ? device.maxBufferLength : SIZE_MAX / 2;
}
bool deviceAvailable() { return metalContext().device != nil; }
std::string deviceName() {
  @autoreleasepool {
    const char *name = metalContext().device.name.UTF8String;
    return name ? name : "host";
  }
}
bool copyNative(DeviceBuffer &from, DeviceBuffer &to) {
  @autoreleasepool {
    const auto &context = metalContext();
    if (!context.device)
      return false;
    const BufferUse uses[] = {{&from, Access::Read}, {&to, Access::Write}};
    auto command = [context.queue commandBuffer];
    auto encoder = [command blitCommandEncoder];
    if (!encoder)
      throw std::runtime_error("Metal copy encoder creation failed");
    [encoder copyFromBuffer:prepareMetal(uses[0])
               sourceOffset:0
                   toBuffer:prepareMetal(uses[1])
          destinationOffset:0
                       size:from.size()];
    [encoder endEncoding];
    submitMetal(command, uses);
    return true;
  }
}
} // namespace sconeml::runtime
