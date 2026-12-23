#ifndef SCONEML_DEVICE_BUFFER_H
#define SCONEML_DEVICE_BUFFER_H
#include <cstddef>
#include <memory>
#include <span>
namespace sconeml::runtime {
// Memory shared by the host and the default Metal device, or host memory where
// there is none. Contents are zero at creation. Host access must not overlap
// device work on the same buffer.
class DeviceBuffer {
public:
  explicit DeviceBuffer(size_t bytes);
  ~DeviceBuffer();
  DeviceBuffer(const DeviceBuffer &) = delete;
  DeviceBuffer &operator=(const DeviceBuffer &) = delete;
  size_t size() const { return bytes; }
  std::span<std::byte> contents() const;
  // The id<MTLBuffer>, or null.
  void *native() const;

private:
  struct Impl;
  size_t bytes;
  std::unique_ptr<Impl> impl;
};
} // namespace sconeml::runtime
#endif
