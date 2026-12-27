#include "src/runtime/DeviceBuffer.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <new>
#include <stdexcept>
#include <vector>
namespace sconeml::runtime {
namespace {
struct Submission {
  std::shared_ptr<Work> work; // null once settled
  // Unsettled or failed producers of the operands.
  std::vector<std::shared_ptr<Submission>> producers;
  std::string error;
  std::pair<double, double> interval;
  bool settled = false;
  uint64_t order = 0;
};
using Submissions = std::vector<std::shared_ptr<Submission>>;
} // namespace
struct Memory {
  NativeMemory native;
  size_t capacity;
  std::shared_ptr<Submission> writer = nullptr;
  Submissions readers = {}; // since the last write
  // Prepared for replacement by work that has not been submitted.
  bool undefined = false;
};
namespace {
struct Runtime {
  // Guards everything here, all submissions and all buffer states. Never held
  // while waiting for the device.
  std::mutex mutex;
  std::map<size_t, std::vector<std::unique_ptr<Memory>>> pool;
  std::deque<std::shared_ptr<Submission>> recent; // in order
  uint64_t submissions = 0;
  std::string unreported;
  MemoryStatistics statistics;
};
// Leaked: buffers of static objects may outlive any other choice.
Runtime &runtime() {
  static Runtime *instance = new Runtime;
  return *instance;
}
using Lock = std::unique_lock<std::mutex>;

void settle(Submission &s) {
  s.error = s.work->wait();
  s.interval = s.work->interval();
  for (const auto &producer : s.producers)
    if (s.error.empty())
      s.error = producer->error;
  s.producers.clear();
  s.work = nullptr;
  s.settled = true;
}
// Whether the work has finished, without waiting. Requires the lock.
bool poll(Submission &last) {
  if (last.settled)
    return true;
  // Producers first, without recursion: thousands of launches can depend on
  // each other.
  std::vector<Submission *> stack;
  for (auto *s = &last;;) {
    if (!s->work->finished())
      return false;
    auto pending = std::find_if(s->producers.begin(), s->producers.end(),
                                [](const auto &p) { return !p->settled; });
    if (pending != s->producers.end()) {
      stack.push_back(s);
      s = pending->get();
      continue;
    }
    settle(*s);
    if (stack.empty())
      return true;
    s = stack.back();
    stack.pop_back();
  }
}
void finish(const std::shared_ptr<Submission> &last, Lock &lock) {
  if (poll(*last))
    return;
  // Now, so that the device does not run dry while this waits for producers.
  const auto work = last->work;
  lock.unlock();
  work->flush();
  lock.lock();
  // Producers first, without recursion.
  Submissions stack{last};
  while (!stack.empty()) {
    const auto s = stack.back();
    auto pending = std::find_if(s->producers.begin(), s->producers.end(),
                                [](const auto &p) { return !p->settled; });
    if (s->settled)
      stack.pop_back();
    else if (pending != s->producers.end())
      stack.push_back(*pending);
    else {
      const auto work = s->work;
      lock.unlock();
      work->wait();
      lock.lock();
      if (!s->settled)
        settle(*s);
    }
  }
}
void finishAll(const Submissions &pending, Lock &lock) {
  if (!pending.empty())
    finish(pending.back(), lock);
  for (const auto &s : pending)
    finish(s, lock);
}
// Drops finished uses. A failed writer stays: it describes the contents.
bool idle(Memory &m) {
  std::erase_if(m.readers, [](const auto &s) { return poll(*s); });
  return m.readers.empty() && (!m.writer || poll(*m.writer));
}
size_t capacityFor(size_t bytes) {
  // Eight sizes per power of two, so similar buffers share memory.
  const size_t size = std::max<size_t>(bytes, 256);
  const size_t step = std::bit_floor(size) / 8;
  return (size + step - 1) / step * step;
}
void drain(Runtime &r) {
  r.pool.clear();
  r.statistics.pooledBytes = 0;
}
std::unique_ptr<Memory> acquire(Runtime &r, size_t bytes, bool forHost) {
  const auto capacity = std::min(capacityFor(bytes), maxNativeBytes());
  if (auto found = r.pool.find(capacity); found != r.pool.end()) {
    auto &free = found->second;
    auto chosen = std::find_if(free.rbegin(), free.rend(),
                               [](auto &m) { return idle(*m); });
    // Device work may use busy memory: it runs after the work before it.
    if (chosen == free.rend() && !forHost && !free.empty())
      chosen = free.rbegin();
    if (chosen != free.rend()) {
      auto memory = std::move(*chosen);
      free.erase(std::next(chosen).base());
      r.statistics.pooledBytes -= capacity;
      r.statistics.liveBytes += capacity;
      if (forHost)
        memory->writer = nullptr;
      memory->undefined = false;
      return memory;
    }
  }
  auto native = allocateNative(capacity);
  if (!native.handle && r.statistics.pooledBytes) {
    drain(r);
    native = allocateNative(capacity);
  }
  if (!native.handle)
    throw std::bad_alloc();
  ++r.statistics.allocations;
  r.statistics.liveBytes += capacity;
  return std::make_unique<Memory>(Memory{std::move(native), capacity});
}
void release(Runtime &r, std::unique_ptr<Memory> memory) {
  if (!memory)
    return;
  const auto capacity = memory->capacity;
  r.statistics.liveBytes -= capacity;
  if (capacity > MaxPooledBytes)
    return;
  if (r.statistics.pooledBytes + capacity > MaxPooledBytes)
    drain(r);
  r.statistics.pooledBytes += capacity;
  r.pool[capacity].push_back(std::move(memory));
}
void check(const Memory &m) {
  if (m.undefined)
    throw std::runtime_error("the work that produces the buffer never started");
  if (m.writer && !m.writer->error.empty())
    throw std::runtime_error(m.writer->error);
}
void waitForReaders(Memory &m, Lock &lock) {
  while (!m.readers.empty()) {
    finish(m.readers.back(), lock);
    std::erase_if(m.readers, [](const auto &s) { return s->settled; });
  }
}
} // namespace

// No allocation in the recorder during submission or destruction. Up to
// 64 stages (two events each), input, output, seal and 65 retirements.
struct QueueTrace {
  struct Event {
    char kind;
    std::array<uint64_t, 10> fields;
    size_t count;
  };
  std::array<Event, 196> events;
  size_t count = 0, live = 0;
  bool invalid = false, sealed = false;
  Submissions pending;

  void record(char kind, std::initializer_list<uint64_t> fields) {
    if (count == events.size() ||
        fields.size() > events.front().fields.size() ||
        sealed != (kind == 'd')) {
      invalid = true;
      return;
    }
    auto &e = events[count++];
    e.kind = kind;
    e.count = fields.size();
    std::copy(fields.begin(), fields.end(), e.fields.begin());
  }

  // Only receipts from this run. Preserve the first failing submission even
  // if its destination was subsequently reused.
  void complete(Lock &lock) {
    finishAll(pending, lock);
    for (const auto &s : pending) {
      if (!s->error.empty()) {
        invalid = true;
        throw std::runtime_error(s->error);
      }
      record('c', {s->order + 1});
    }
    pending.clear();
  }
};

std::shared_ptr<QueueTrace> traceQueue(std::span<DeviceBuffer *const> buffers) {
  if (buffers.empty() || buffers.size() > 65)
    throw std::invalid_argument("expected 1 to 65 private queue slots");
  auto trace = std::make_shared<QueueTrace>();
  trace->pending.reserve(64);
  Lock lock(runtime().mutex);
  for (size_t i = 0; i < buffers.size(); ++i) {
    auto *b = buffers[i];
    const auto previous = buffers.first(i);
    if (!b || b->trace || b->memory ||
        std::ranges::find(previous, b) != previous.end())
      throw std::invalid_argument("expected distinct fresh queue slots");
  }
  for (auto *b : buffers) {
    b->slot = trace->live++;
    b->trace = trace;
  }
  return trace;
}

void finishQueue(QueueTrace &trace) {
  Lock lock(runtime().mutex);
  if (trace.sealed)
    throw std::runtime_error("verified queue already finished");
  trace.complete(lock);
  trace.record('s', {});
  trace.sealed = true;
  if (trace.invalid)
    throw std::runtime_error("invalid verified queue lifetime or use");
}

std::string queueEvents(const QueueTrace &trace) {
  Lock lock(runtime().mutex);
  if (trace.invalid || !trace.sealed || trace.live)
    throw std::runtime_error("incomplete verified queue trace");
  std::string out;
  for (size_t i = 0; i < trace.count; ++i) {
    const auto &e = trace.events[i];
    if (i)
      out += ',';
    out += e.kind;
    for (size_t j = 0; j < e.count; ++j)
      out += ":" + std::to_string(e.fields[j]);
  }
  return out;
}

DeviceBuffer::DeviceBuffer(size_t bytes) : bytes(bytes) {
  if (bytes > maxNativeBytes())
    throw std::invalid_argument("buffer exceeds the device limit");
}
DeviceBuffer::~DeviceBuffer() {
  auto &r = runtime();
  Lock lock(r.mutex);
  release(r, std::move(memory));
  if (trace) {
    trace->record('d', {slot});
    --trace->live;
  }
}
void DeviceBuffer::read(size_t offset, std::span<std::byte> out) const {
  Lock lock(runtime().mutex);
  if (trace) {
    if (offset || trace->sealed)
      throw std::runtime_error("unexpected verified queue read");
    trace->complete(lock);
    trace->record('r',
                  {slot, out.size(),
                   memory && memory->writer ? memory->writer->order + 1 : 0});
  }
  if (!memory) {
    lock.unlock();
    if (!out.empty())
      std::memset(out.data(), 0, out.size());
    return;
  }
  if (memory->writer)
    finish(memory->writer, lock);
  check(*memory);
  lock.unlock();
  if (!out.empty())
    std::memcpy(out.data(), memory->native.contents + offset, out.size());
}
void DeviceBuffer::write(size_t offset, std::span<const std::byte> in) {
  if (trace) {
    Lock lock(runtime().mutex);
    if (offset || trace->invalid || !trace->pending.empty() || trace->sealed) {
      trace->invalid = true;
      throw std::runtime_error("unexpected verified queue write");
    }
  }
  if (!in.empty() && in.size() == bytes) {
    auto &r = runtime();
    {
      Lock lock(r.mutex);
      if (memory && !idle(*memory))
        release(r, std::move(memory));
      if (!memory)
        memory = acquire(r, bytes, true);
      memory->writer = nullptr;
      memory->undefined = false;
    }
    std::memcpy(memory->native.contents, in.data(), in.size());
  } else if (!in.empty()) {
    std::memcpy(writableContents().data() + offset, in.data(), in.size());
  }
  if (trace) {
    Lock lock(runtime().mutex);
    // The new live prefix has a host producer, even for partial writes.
    if (!in.empty())
      memory->writer = nullptr;
    trace->record('w', {slot, in.size()});
  }
}
void DeviceBuffer::clear() {
  auto &r = runtime();
  Lock lock(r.mutex);
  if (trace)
    trace->invalid = true;
  release(r, std::move(memory));
}
std::span<std::byte> DeviceBuffer::contents() {
  if (trace)
    throw std::runtime_error("direct access to verified queue slot");
  return writableContents();
}
std::span<std::byte> DeviceBuffer::writableContents() {
  auto &r = runtime();
  Lock lock(r.mutex);
  if (!memory) {
    memory = acquire(r, bytes, true);
    lock.unlock();
    std::memset(memory->native.contents, 0, bytes);
  } else {
    waitForReaders(*memory, lock);
    if (memory->writer)
      finish(memory->writer, lock);
    check(*memory);
  }
  return {memory->native.contents, bytes};
}
void *DeviceBuffer::prepare(Access access) {
  auto &r = runtime();
  const bool replace = access == Access::Write;
  Lock lock(r.mutex);
  if (trace && (replace || trace->sealed))
    throw std::runtime_error("unexpected verified queue device use");
  if (!memory) {
    memory = acquire(r, bytes, !replace);
    if (!replace)
      std::memset(memory->native.contents, 0, bytes);
  } else if (!replace && memory->undefined)
    check(*memory);
  memory->undefined = replace;
  return memory->native.native;
}

struct DeviceTimer::Recording {
  Submissions work;
};
namespace {
thread_local std::weak_ptr<DeviceTimer::Recording> activeRecording;
}
DeviceTimer::DeviceTimer() : recording(std::make_shared<Recording>()) {
  activeRecording = recording;
}
std::weak_ptr<const void> currentTimer() { return activeRecording; }
std::optional<double> DeviceTimer::finish() {
  if (activeRecording.lock() == recording)
    activeRecording.reset();
  const auto work = std::move(recording->work);
  if (work.empty())
    return std::nullopt;
  std::vector<std::pair<double, double>> intervals;
  std::string error;
  {
    Lock lock(runtime().mutex);
    finishAll(work, lock);
    for (const auto &s : work) {
      intervals.push_back(s->interval);
      if (error.empty())
        error = s->error;
    }
  }
  if (!error.empty())
    throw std::runtime_error(error);
  // Independent work may overlap on the device.
  std::sort(intervals.begin(), intervals.end());
  double busy = 0, until = 0;
  for (const auto &[begin, end] : intervals) {
    busy += std::max(0.0, end - std::max(begin, until));
    until = std::max(until, end);
  }
  return busy * 1000;
}
void submit(std::shared_ptr<Work> work, std::span<const BufferUse> uses,
            const DispatchGrid &grid) {
  auto &r = runtime();
  auto submission = std::make_shared<Submission>();
  Lock lock(r.mutex);
  submission->work = std::move(work);
  submission->order = r.submissions++;
  for (const auto &use : uses) {
    auto &m = *use.buffer->memory;
    if (auto &trace = use.buffer->trace) {
      if (uses.size() != 2 || uses[0].access != Access::Read ||
          uses[1].access != Access::ReadWrite ||
          uses[0].buffer == uses[1].buffer ||
          uses[0].buffer->trace != uses[1].buffer->trace) {
        trace->invalid = true;
      } else if (use.access == Access::Read) {
        if (trace->pending.size() == 64) {
          trace->invalid = true;
        } else {
          const auto &[gx, gy, gz] = grid.groups;
          const auto &[tx, ty, tz] = grid.threads;
          trace->record('g', {submission->order + 1, use.buffer->slot,
                              uses[1].buffer->slot,
                              m.writer ? m.writer->order + 1 : 0, gx, gy, gz,
                              tx, ty, tz});
          trace->pending.push_back(submission);
        }
      }
    }
    if (!m.writer || use.access == Access::Write)
      continue;
    // Settled producers are dropped here, so the chain behind a submission is
    // never longer than the work in flight.
    std::erase_if(m.writer->producers,
                  [](const auto &p) { return poll(*p) && p->error.empty(); });
    if (!poll(*m.writer) || !m.writer->error.empty())
      submission->producers.push_back(m.writer);
  }
  for (const auto &use : uses) {
    auto &m = *use.buffer->memory;
    if (use.access == Access::Read) {
      std::erase_if(m.readers, [](const auto &s) { return poll(*s); });
      m.readers.push_back(submission);
    }
  }
  // The device orders a write after all earlier uses, so waiting for it also
  // waits for them.
  for (const auto &use : uses)
    if (use.access != Access::Read) {
      use.buffer->memory->writer = submission;
      use.buffer->memory->readers.clear();
      use.buffer->memory->undefined = false;
    }
  if (auto recording = activeRecording.lock())
    recording->work.push_back(submission);
  r.recent.push_back(std::move(submission));
  while (!r.recent.empty() && poll(*r.recent.front())) {
    if (r.unreported.empty())
      r.unreported = r.recent.front()->error;
    r.recent.pop_front();
  }
}
void copy(DeviceBuffer &from, DeviceBuffer &to) {
  if (from.size() != to.size())
    throw std::invalid_argument("copied buffers must have equal sizes");
  if (&from != &to && from.size() && !copyNative(from, to))
    to.write(0, from.contents());
}
void waitForDevice() {
  auto &r = runtime();
  Lock lock(r.mutex);
  finishAll({r.recent.begin(), r.recent.end()}, lock);
}
void synchronize() {
  auto &r = runtime();
  Lock lock(r.mutex);
  const Submissions pending(r.recent.begin(), r.recent.end());
  const auto end = r.submissions;
  auto error = std::exchange(r.unreported, {});
  finishAll(pending, lock);
  for (const auto &s : pending)
    if (error.empty())
      error = s->error;
  while (!r.recent.empty() && r.recent.front()->order < end)
    r.recent.pop_front();
  if (!error.empty())
    throw std::runtime_error(error);
}
MemoryStatistics memoryStatistics() {
  auto &r = runtime();
  Lock lock(r.mutex);
  return r.statistics;
}
void releasePooledMemory() {
  auto &r = runtime();
  Lock lock(r.mutex);
  drain(r);
}
} // namespace sconeml::runtime
