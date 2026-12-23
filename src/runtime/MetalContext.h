#ifndef SCONEML_METAL_CONTEXT_H
#define SCONEML_METAL_CONTEXT_H
// Objective-C++ only.
#include "src/runtime/DeviceBuffer.h"
#import <Metal/Metal.h>
namespace sconeml::runtime {
// The process-wide default device and its only queue. Work that shares buffers
// runs in submission order because all of it uses this queue. The device is nil
// without Metal.
struct MetalContext {
  id<MTLDevice> device;
  id<MTLCommandQueue> queue;
};
// Sets *created if this call created the context.
const MetalContext &metalContext(bool *created = nullptr);
// The buffer for encoding this use; every use is then passed to submitMetal.
inline id<MTLBuffer> prepareMetal(const BufferUse &use) {
  return (__bridge id<MTLBuffer>)use.buffer->prepare(use.access);
}
void submitMetal(id<MTLCommandBuffer>, std::span<const BufferUse>);
} // namespace sconeml::runtime
#endif
