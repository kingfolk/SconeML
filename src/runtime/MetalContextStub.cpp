#include "src/runtime/DeviceBuffer.h"
#include <cstdlib>
namespace sconeml::runtime {
NativeMemory allocateNative(size_t bytes) {
  std::shared_ptr<void> memory(std::malloc(bytes), std::free);
  return {memory, static_cast<std::byte *>(memory.get()), nullptr, bytes};
}
size_t maxNativeBytes() { return SIZE_MAX / 2; }
bool deviceAvailable() { return false; }
uint64_t deviceCommands() { return 0; }
std::string deviceName() { return "host"; }
bool copyNative(DeviceBuffer &, DeviceBuffer &) { return false; }
} // namespace sconeml::runtime
