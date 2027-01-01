#ifndef SCONEML_DEVICE_BUFFER_H
#define SCONEML_DEVICE_BUFFER_H
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
namespace sconeml::runtime {
// How device work uses a buffer. Write replaces the whole contents.
enum class Access { Read, Write, ReadWrite };
struct Memory;
class Work;
struct BufferUse;
// Exactly the two triples encoded for a compute dispatch. Non-kernel work
// (for example a blit) carries no grid and cannot certify a verified stage.
struct DispatchGrid {
  std::array<uint32_t, 3> groups{};
  std::array<uint32_t, 3> threads{};
};
class DeviceBuffer;
struct QueueTrace;
// A serialized, private verified run. Attach once to distinct buffers in slot
// order, which are fresh or kept from an earlier run. Finish before
// destruction, then collect the event stream.
// No thread-local state: OCaml may resume the run on a different thread.
std::shared_ptr<QueueTrace> traceQueue(std::span<DeviceBuffer *const>);
// Host reads and writes of a run wait for all of its launches. If overlap is
// allowed, a read waits only until the last launch that stores to the buffer
// has completed, and a write until the last one that uses it has. Launches
// before that one complete first, and later ones can run meanwhile.
void allowOverlap(QueueTrace &, bool);
void finishQueue(QueueTrace &);
// Takes buffers out of a run, so that they stay when it ends. After a finished
// run, the contents of each have a number, which no other contents ever get.
// A buffer that had one still has it if nothing wrote to it. Each later write
// takes the number away, and only a buffer with a number can enter another
// run. An unfinished run gives buffers back without new numbers, and has no
// events.
void keepBuffers(QueueTrace &, std::span<DeviceBuffer *const>);
std::string queueEvents(const QueueTrace &);

// Memory shared by the host and the default Metal device, or host memory where
// there is none. New buffers read as zero; memory comes from a process-wide
// pool at the first use and returns to it at destruction, also while device
// work still uses it.
//
// Device work is asynchronous. Host access waits for the work that it depends
// on, and throws if the work that produced the contents failed. Calls on
// different buffers may run in parallel; serialize calls on one buffer.
class DeviceBuffer {
public:
  explicit DeviceBuffer(size_t bytes);
  ~DeviceBuffer();
  DeviceBuffer(const DeviceBuffer &) = delete;
  DeviceBuffer &operator=(const DeviceBuffer &) = delete;
  size_t size() const { return bytes; }
  // Ranges must lie inside the buffer.
  void read(size_t offset, std::span<std::byte>) const;
  // Replacing the whole contents never waits.
  void write(size_t offset, std::span<const std::byte>);
  void clear();
  // Direct host access until the next device use, after waiting for all uses.
  std::span<std::byte> contents();
  // The same for reading only, after waiting for the work that wrote them.
  std::span<const std::byte> view();
  // The id<MTLBuffer> for device work that is then passed to submit. If that
  // never happens, contents prepared for Write stay unreadable until replaced.
  void *prepare(Access);

private:
  friend void submit(std::shared_ptr<Work>, std::span<const BufferUse>,
                     const DispatchGrid &);
  friend std::shared_ptr<QueueTrace> traceQueue(std::span<DeviceBuffer *const>);
  friend void keepBuffers(QueueTrace &, std::span<DeviceBuffer *const>);
  friend struct QueueTrace;
  std::span<std::byte> hostContents(Access);
  void take(bool forHost);
  void recordMemory(uint64_t busy);
  std::shared_ptr<QueueTrace> trace;
  size_t slot = 0;
  uint64_t number = 0; // of contents that a finished run left, or 0
  size_t bytes;
  std::unique_ptr<Memory> memory; // null: all zero
};

// One command that the device executes in submission order where it shares
// buffers with others. It may hold several launches, which fail together.
class Work {
public:
  virtual ~Work() = default;
  // Called before a thread waits: no further launches may join the command.
  virtual void flush() {}
  virtual bool finished() const = 0;
  // Blocks until finished. Returns an error message, or an empty string.
  virtual std::string wait() = 0;
  // When the device ran it, in seconds. Valid once finished.
  virtual std::pair<double, double> interval() const { return {0, 0}; }
};
struct BufferUse {
  DeviceBuffer *buffer;
  Access access;
};
// Records work that uses the memory given by prepare. If it fails, or if work
// that produced its operands failed, so do later reads of its results.
void submit(std::shared_ptr<Work>, std::span<const BufferUse>,
            const DispatchGrid &grid = {});
// Observes the work that this thread submits until finish or destruction. A
// later timer of the thread replaces it.
class DeviceTimer {
public:
  DeviceTimer();
  // Waits for the work. Returns the milliseconds in which the device ran any of
  // it, or nothing if there was none. Throws if any failed.
  std::optional<double> finish();

  struct Recording;

private:
  std::shared_ptr<Recording> recording;
};
// Identifies the timer that observes this thread, if any.
std::weak_ptr<const void> currentTimer();
// Copies whole buffers of equal size on the device.
void copy(DeviceBuffer &from, DeviceBuffer &to);
// Waits for all submitted work. Throws if any failed since the last call.
void synchronize();
// Waits only; synchronize still reports failures.
void waitForDevice();

struct MemoryStatistics {
  uint64_t allocations = 0; // native allocations since the process started
  size_t liveBytes = 0, pooledBytes = 0;
};
MemoryStatistics memoryStatistics();
// Frees pooled memory. The pool also stays below MaxPooledBytes by itself.
void releasePooledMemory();
inline constexpr size_t MaxPooledBytes = size_t(1) << 30;

// Platform part: MetalContext.mm or MetalContextStub.cpp.
struct NativeMemory {
  std::shared_ptr<void> handle; // null on failure
  std::byte *contents = nullptr;
  void *native = nullptr; // id<MTLBuffer>, or null
  size_t length = 0;      // as the device reports it
};
NativeMemory allocateNative(size_t bytes);
size_t maxNativeBytes();
bool deviceAvailable();
// Commands that asynchronous launches created since the process started.
uint64_t deviceCommands();
std::string deviceName();
bool copyNative(DeviceBuffer &from, DeviceBuffer &to); // false: no device
} // namespace sconeml::runtime
#endif
