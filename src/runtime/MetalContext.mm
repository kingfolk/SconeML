#include "src/runtime/MetalContext.h"
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <vector>
namespace sconeml::runtime {
namespace {
// Launches join a command until it holds this much work. It bounds what fails
// together, and stays far below the time limit that the system sets a command.
constexpr double CommandMs = 1;
// Also bounds the number of launches in a command.
constexpr double MinLaunchMs = 0.01;
// While this many commands are in flight, the device has work and launches can
// wait for others to join them.
constexpr size_t BusyCommands = 2;
// Launches block at this many. A queue allows 64 commands, also of other users.
constexpr size_t MaxCommands = 32;

class MetalCommand;
struct Launches {
  std::mutex mutex; // never held together with the lock of the buffers
  std::condition_variable completed;
  std::shared_ptr<MetalCommand> open; // still accepts launches
  size_t inFlight = 0;
  std::atomic<uint64_t> created = 0;
};
// Leaked: completion handlers may run at any time.
Launches &launches() {
  static Launches *instance = new Launches;
  return *instance;
}
class MetalCommand final : public Work {
public:
  struct Launch {
    std::shared_ptr<LaunchCost> cost;
    double units, ms; // estimated
  };
  __strong id<MTLCommandBuffer> command;
  std::weak_ptr<const void> timer = currentTimer();
  std::vector<Launch> contents;
  double ms = 0;

  explicit MetalCommand(id<MTLCommandBuffer> command) : command(command) {}
  ~MetalCommand() override {
    @autoreleasepool {
      command = nil;
    }
  }
  bool timedByCurrent() const {
    const auto current = currentTimer();
    return !timer.owner_before(current) && !current.owner_before(timer);
  }
  void flush() override;
  bool finished() const override {
    return command.status == MTLCommandBufferStatusCompleted ||
           command.status == MTLCommandBufferStatusError;
  }
  std::pair<double, double> interval() const override {
    return {command.GPUStartTime, command.GPUEndTime};
  }
  std::string wait() override {
    @autoreleasepool {
      if (!finished()) {
        flush();
        [command waitUntilCompleted];
      }
      if (command.status == MTLCommandBufferStatusCompleted)
        return {};
      const char *message = command.error.localizedDescription.UTF8String;
      return std::string("Metal execution: ") +
             (message ? message : "unknown Metal error");
    }
  }
  // Requires the lock.
  void learn() {
    const auto [begin, end] = interval();
    if (command.status != MTLCommandBufferStatusCompleted || end <= begin)
      return;
    const double scale = (end - begin) * 1000 / ms;
    for (const auto &launch : contents)
      launch.cost->msPerUnit = launch.ms * scale / launch.units;
  }
};
// Requires the lock.
void commitOpen(Launches &l) {
  if (!l.open)
    return;
  const auto work = std::move(l.open);
  l.open = nullptr;
  ++l.inFlight;
  [work->command addCompletedHandler:^(id<MTLCommandBuffer>) {
    auto &l = launches();
    std::lock_guard lock(l.mutex);
    --l.inFlight;
    work->learn();
    commitOpen(l);
    l.completed.notify_all();
  }];
  [work->command commit];
}
void MetalCommand::flush() {
  auto &l = launches();
  std::lock_guard lock(l.mutex);
  if (l.open.get() == this)
    commitOpen(l);
}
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
bool launchMetal(const std::shared_ptr<LaunchCost> &cost, double units,
                 std::span<const BufferUse> uses,
                 const std::function<void(id<MTLCommandBuffer>)> &encode,
                 const DispatchGrid &grid) {
  auto &l = launches();
  std::unique_lock lock(l.mutex);
  l.completed.wait(lock, [&] { return l.inFlight < MaxCommands; });
  // The first launch of a kind runs alone, which measures it.
  const bool known = cost->msPerUnit > 0;
  if (l.open && (!known || !l.open->timedByCurrent()))
    commitOpen(l);
  const bool create = !l.open;
  if (create) {
    auto command = [metalContext().queue commandBuffer];
    if (!command)
      throw std::runtime_error("Metal command creation failed");
    l.open = std::make_shared<MetalCommand>(command);
    ++l.created;
  }
  const auto work = l.open;
  try {
    encode(work->command);
  } catch (...) {
    // The device must not use the buffers after this returns.
    commitOpen(l);
    lock.unlock();
    work->wait();
    throw;
  }
  const double ms = std::max(cost->msPerUnit * units, MinLaunchMs);
  work->contents.push_back({cost, units, ms});
  work->ms += ms;
  if (!known || work->ms >= CommandMs || l.inFlight < BusyCommands)
    commitOpen(l);
  lock.unlock();
  submit(work, uses, grid);
  return create;
}
void flushMetal() {
  auto &l = launches();
  std::lock_guard lock(l.mutex);
  commitOpen(l);
}
uint64_t deviceCommands() { return launches().created; }
NativeMemory allocateNative(size_t bytes) {
  @autoreleasepool {
    auto device = metalContext().device;
    if (!device) {
      std::shared_ptr<void> memory(std::malloc(bytes), std::free);
      return {memory, static_cast<std::byte *>(memory.get()), nullptr, bytes};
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
            static_cast<std::byte *>(buffer.contents), native, buffer.length};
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
    if (!metalContext().device)
      return false;
    static const auto cost = std::make_shared<LaunchCost>();
    const BufferUse uses[] = {{&from, Access::Read}, {&to, Access::Write}};
    auto source = prepareMetal(uses[0]), destination = prepareMetal(uses[1]);
    launchMetal(cost, from.size(), uses, [&](id<MTLCommandBuffer> command) {
      auto encoder = [command blitCommandEncoder];
      if (!encoder)
        throw std::runtime_error("Metal copy encoder creation failed");
      [encoder copyFromBuffer:source
                 sourceOffset:0
                     toBuffer:destination
            destinationOffset:0
                         size:from.size()];
      [encoder endEncoding];
    });
    return true;
  }
}
} // namespace sconeml::runtime
