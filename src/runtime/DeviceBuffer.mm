#include "src/runtime/DeviceBuffer.h"
#include "src/runtime/MetalContext.h"
#include <cstring>
#include <stdexcept>
#include <vector>
namespace sconeml::runtime {
const MetalContext &metalContext() {
  static const MetalContext context = [] {
    @autoreleasepool {
      auto device = MTLCreateSystemDefaultDevice();
      return MetalContext{device, [device newCommandQueue]};
    }
  }();
  return context;
}
struct DeviceBuffer::Impl {
  __strong id<MTLBuffer> buffer = nil;
  std::vector<std::byte> host;
};
DeviceBuffer::DeviceBuffer(size_t bytes) : bytes(bytes), impl(new Impl) {
  @autoreleasepool {
    auto device = metalContext().device;
    if (!device) {
      impl->host.resize(bytes);
      return;
    }
    if (bytes > device.maxBufferLength)
      throw std::invalid_argument("buffer exceeds the device limit");
    // Metal rejects empty buffers.
    impl->buffer = [device newBufferWithLength:bytes ? bytes : 4
                                       options:MTLResourceStorageModeShared];
    if (!impl->buffer)
      throw std::runtime_error("device buffer allocation failed");
    std::memset(impl->buffer.contents, 0, bytes);
  }
}
DeviceBuffer::~DeviceBuffer() {
  @autoreleasepool {
    impl.reset();
  }
}
std::span<std::byte> DeviceBuffer::contents() const {
  if (!impl->buffer)
    return impl->host;
  return {static_cast<std::byte *>(impl->buffer.contents), bytes};
}
void *DeviceBuffer::native() const { return (__bridge void *)impl->buffer; }
} // namespace sconeml::runtime
