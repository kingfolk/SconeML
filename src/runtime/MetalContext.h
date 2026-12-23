#ifndef SCONEML_METAL_CONTEXT_H
#define SCONEML_METAL_CONTEXT_H
// Objective-C++ only.
#import <Metal/Metal.h>
namespace sconeml::runtime {
// The process-wide default device, and one queue shared by all launches. The
// device is nil without Metal.
struct MetalContext {
  id<MTLDevice> device;
  id<MTLCommandQueue> queue;
};
const MetalContext &metalContext();
} // namespace sconeml::runtime
#endif
