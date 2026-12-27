#ifndef SCONEML_METAL_CONTEXT_H
#define SCONEML_METAL_CONTEXT_H
// Objective-C++ only.
#include "src/runtime/DeviceBuffer.h"
#import <Metal/Metal.h>
#include <functional>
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
// The buffer for encoding this use; every use is then passed to launchMetal.
inline id<MTLBuffer> prepareMetal(const BufferUse &use) {
  return (__bridge id<MTLBuffer>)use.buffer->prepare(use.access);
}
// The device time of one kind of launch, learned from launches that finished.
// Guarded by the lock of launchMetal.
struct LaunchCost {
  double msPerUnit = 0; // unknown
};
// Encodes a launch, which must end its encoders, and submits it. A command
// costs much more than a small launch, so launches share one while the device
// is busy with earlier ones. The device gets every command without further
// calls. Units scale the cost between launches of one kind. Returns whether the
// launch created a command.
bool launchMetal(const std::shared_ptr<LaunchCost> &, double units,
                 std::span<const BufferUse>,
                 const std::function<void(id<MTLCommandBuffer>)> &encode,
                 const DispatchGrid &grid = {});
// Commits the launches so far, before a command that bypasses launchMetal.
void flushMetal();
} // namespace sconeml::runtime
#endif
