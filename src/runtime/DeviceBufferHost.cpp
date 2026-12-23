#include "src/runtime/DeviceBuffer.h"
#include <vector>
namespace sconeml::runtime {
struct DeviceBuffer::Impl {
  std::vector<std::byte> storage;
};
DeviceBuffer::DeviceBuffer(size_t bytes)
    : bytes(bytes), impl(new Impl{std::vector<std::byte>(bytes)}) {}
DeviceBuffer::~DeviceBuffer() = default;
std::span<std::byte> DeviceBuffer::contents() const { return impl->storage; }
void *DeviceBuffer::native() const { return nullptr; }
} // namespace sconeml::runtime
