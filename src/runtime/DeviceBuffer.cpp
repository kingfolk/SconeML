#include "src/runtime/DeviceBuffer.h"
#include <algorithm>
#include <array>
#include <bit>
#include <bitset>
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
  // The last unfinished submission that used it when a buffer took it, or 0.
  uint64_t busy = 0;
};
namespace {
struct Runtime {
  // Guards everything here, all submissions and all buffer states. Never held
  // while waiting for the device.
  std::mutex mutex;
  std::map<size_t, std::vector<std::unique_ptr<Memory>>> pool;
  std::deque<std::shared_ptr<Submission>> recent; // in order
  uint64_t submissions = 0;
  uint64_t numbers = 0; // given to contents that stay after a run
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
uint64_t lastUse(const Memory &m) {
  uint64_t last = m.writer && !m.writer->settled ? m.writer->order + 1 : 0;
  for (const auto &s : m.readers)
    if (!s->settled)
      last = std::max(last, s->order + 1);
  return last;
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
      memory->busy = lastUse(*memory);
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

// No allocation in the recorder during submission or destruction. The log has
// room for 128 stages with up to 8 sources, 64 inputs and 65 buffers, which can
// all be kept before and after the run.
struct QueueTrace {
  static constexpr size_t MaxStages = 128, MaxSources = 8, MaxWords = 8192,
                          MaxSlots = 65;
  struct Launch {
    std::shared_ptr<Submission> submission;
    std::bitset<MaxSlots> uses;
    size_t output;
  };
  std::vector<uint64_t> log; // kind, number of fields, fields
  size_t live = 0;
  bool invalid = false, sealed = false;
  // Whether a host access waits only for the launches that it conflicts with.
  bool overlap = false;
  std::vector<Launch> pending; // in order, without the recorded completions

  QueueTrace() {
    log.reserve(MaxWords);
    pending.reserve(MaxStages);
  }
  void record(char kind, std::span<const uint64_t> fields) {
    const bool last = kind == 'd' || kind == 'k';
    if (log.size() + 2 + fields.size() > MaxWords || sealed != last) {
      invalid = true;
      return;
    }
    log.push_back(uint64_t(kind));
    log.push_back(fields.size());
    log.insert(log.end(), fields.begin(), fields.end());
  }
  void record(char kind, std::initializer_list<uint64_t> fields) {
    record(kind, std::span(fields.begin(), fields.size()));
  }

  static uint64_t ticket(const std::shared_ptr<Submission> &writer) {
    return writer ? writer->order + 1 : 0;
  }
  // The launch, its grid, then slot and producer of each source.
  void launch(const std::shared_ptr<Submission> &submission,
              std::span<const BufferUse> uses, const DispatchGrid &grid) {
    if (pending.size() == MaxStages) {
      invalid = true;
      return;
    }
    std::array<uint64_t, 8 + 2 * MaxSources> fields{
        submission->order + 1, uses.back().buffer->slot, grid.groups[0],
        grid.groups[1],        grid.groups[2],           grid.threads[0],
        grid.threads[1],       grid.threads[2]};
    Launch launch{submission, {}, uses.back().buffer->slot};
    for (const auto &use : uses)
      launch.uses.set(use.buffer->slot);
    size_t count = 8;
    for (const auto &use : uses.first(uses.size() - 1)) {
      fields[count++] = use.buffer->slot;
      fields[count++] = ticket(use.buffer->memory->writer);
    }
    record('g', std::span(fields).first(count));
    pending.push_back(std::move(launch));
  }
  // Sources of one run, then one other slot of the same run.
  static bool expects(std::span<const BufferUse> uses) {
    const auto &output = uses.back();
    const auto sources = uses.first(uses.size() - 1);
    return sources.size() <= MaxSources && output.access == Access::ReadWrite &&
           std::ranges::all_of(sources, [&](const BufferUse &use) {
             return use.access == Access::Read && use.buffer != output.buffer &&
                    use.buffer->trace == output.buffer->trace;
           });
  }

  // Waits for the first launches, and for nothing outside of this run.
  void wait(size_t count, Lock &lock) {
    if (count)
      finish(pending[count - 1].submission, lock);
    for (size_t i = 0; i < count; ++i)
      finish(pending[i].submission, lock);
  }
  // Records that the first launches completed. Preserve the first failing
  // submission even if its destination was subsequently reused.
  void complete(size_t count, Lock &lock) {
    wait(count, lock);
    for (size_t i = 0; i < count; ++i) {
      const auto &s = *pending[i].submission;
      if (!s.error.empty()) {
        invalid = true;
        throw std::runtime_error(s.error);
      }
      record('c', {s.order + 1});
    }
    pending.erase(pending.begin(), pending.begin() + count);
  }
  void complete(Lock &lock) { complete(pending.size(), lock); }
  // Before the host reads the slot, or writes it. Completions are recorded in
  // the order of the launches, so this also waits for those before the last one
  // that it conflicts with. The device gets all launches before the host goes
  // on, since others can still wait in a command that is not committed.
  void access(size_t slot, bool write, Lock &lock) {
    if (!overlap)
      return complete(lock);
    if (pending.empty())
      return;
    if (const auto work = pending.back().submission->work) {
      lock.unlock();
      work->flush();
      lock.lock();
    }
    const auto last = std::find_if(
        pending.rbegin(), pending.rend(), [&](const Launch &launch) {
          return launch.output == slot || (write && launch.uses.test(slot));
        });
    complete(size_t(pending.rend() - last), lock);
  }
};

std::shared_ptr<QueueTrace> traceQueue(std::span<DeviceBuffer *const> buffers) {
  if (buffers.empty() || buffers.size() > QueueTrace::MaxSlots)
    throw std::invalid_argument("expected 1 to 65 private queue slots");
  auto trace = std::make_shared<QueueTrace>();
  Lock lock(runtime().mutex);
  for (size_t i = 0; i < buffers.size(); ++i) {
    auto *b = buffers[i];
    const auto previous = buffers.first(i);
    if (!b || b->trace || (b->memory && !b->number) ||
        std::ranges::find(previous, b) != previous.end())
      throw std::invalid_argument("expected distinct fresh queue slots");
  }
  for (auto *b : buffers) {
    b->slot = trace->live++;
    b->trace = trace;
    if (b->number) {
      b->recordMemory(lastUse(*b->memory));
      trace->record('t', {b->slot, b->number});
    }
  }
  return trace;
}

void allowOverlap(QueueTrace &trace, bool allowed) {
  Lock lock(runtime().mutex);
  if (trace.sealed)
    throw std::runtime_error("verified queue already finished");
  trace.overlap = allowed;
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

void keepBuffers(QueueTrace &trace, std::span<DeviceBuffer *const> buffers) {
  auto &r = runtime();
  Lock lock(r.mutex);
  for (size_t i = 0; i < buffers.size(); ++i) {
    auto *b = buffers[i];
    const auto previous = buffers.first(i);
    if (!b || b->trace.get() != &trace ||
        std::ranges::find(previous, b) != previous.end())
      throw std::invalid_argument("expected distinct slots of the queue");
  }
  // A run that failed may still read them.
  trace.wait(trace.pending.size(), lock);
  const bool finished = trace.sealed && !trace.invalid;
  trace.invalid = !finished;
  for (auto *b : buffers)
    if (finished && !b->memory) {
      b->memory = acquire(r, b->bytes, true);
      std::memset(b->memory->native.contents, 0, b->bytes);
    }
  for (auto *b : buffers) {
    if (finished) {
      // Its work has succeeded, so that the next run has no producer to name.
      b->memory->writer = nullptr;
      if (!b->number)
        b->number = ++r.numbers;
      trace.record('k', {b->slot, b->number});
    }
    --trace.live;
    b->trace = nullptr;
  }
}

std::string queueEvents(const QueueTrace &trace) {
  Lock lock(runtime().mutex);
  if (trace.invalid || !trace.sealed || trace.live)
    throw std::runtime_error("incomplete verified queue trace");
  // Memory positions relative to the lowest buffer of the run.
  uint64_t lowest = UINT64_MAX;
  for (size_t i = 0; i < trace.log.size(); i += 2 + trace.log[i + 1])
    if (trace.log[i] == 'm')
      lowest = std::min(lowest, trace.log[i + 3]);
  std::string out;
  for (size_t i = 0; i < trace.log.size();) {
    if (i)
      out += ',';
    out += char(trace.log[i]);
    const size_t end = i + 2 + trace.log[i + 1];
    const size_t position = trace.log[i] == 'm' ? i + 3 : end;
    for (i += 2; i < end; ++i)
      out += ":" + std::to_string(trace.log[i] - (i == position ? lowest : 0));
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
// Requires the lock.
void DeviceBuffer::take(bool forHost) {
  memory = acquire(runtime(), bytes, forHost);
  if (trace)
    recordMemory(memory->busy);
}
void DeviceBuffer::recordMemory(uint64_t busy) {
  trace->record('m', {slot, uint64_t(uintptr_t(memory->native.contents)),
                      memory->native.length, busy});
}
void DeviceBuffer::read(size_t offset, std::span<std::byte> out) const {
  Lock lock(runtime().mutex);
  if (trace) {
    if (offset || trace->sealed)
      throw std::runtime_error("unexpected verified queue read");
    trace->access(slot, false, lock);
    trace->record('r', {slot, out.size(),
                        memory ? QueueTrace::ticket(memory->writer) : 0});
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
    if (offset || trace->invalid || trace->sealed) {
      trace->invalid = true;
      throw std::runtime_error("unexpected verified queue write");
    }
    // Also for the launches that read the slot. So its memory is idle below,
    // and stays the same for the whole run.
    trace->access(slot, true, lock);
  }
  if (!in.empty() && in.size() == bytes) {
    auto &r = runtime();
    {
      Lock lock(r.mutex);
      if (memory && !idle(*memory))
        release(r, std::move(memory));
      if (!memory)
        take(true);
      number = 0;
      memory->writer = nullptr;
      memory->undefined = false;
    }
    std::memcpy(memory->native.contents, in.data(), in.size());
  } else if (!in.empty()) {
    std::memcpy(hostContents(Access::ReadWrite).data() + offset, in.data(),
                in.size());
  }
  if (trace) {
    Lock lock(runtime().mutex);
    // The new live prefix has a host producer, even if it is a part of the
    // buffer or empty.
    if (memory)
      memory->writer = nullptr;
    trace->record('w', {slot, in.size()});
  }
}
void DeviceBuffer::clear() {
  auto &r = runtime();
  Lock lock(r.mutex);
  if (trace)
    trace->invalid = true;
  number = 0;
  release(r, std::move(memory));
}
std::span<std::byte> DeviceBuffer::contents() {
  if (trace)
    throw std::runtime_error("direct access to verified queue slot");
  return hostContents(Access::ReadWrite);
}
std::span<const std::byte> DeviceBuffer::view() {
  if (trace)
    throw std::runtime_error("direct access to verified queue slot");
  return hostContents(Access::Read);
}
std::span<std::byte> DeviceBuffer::hostContents(Access access) {
  auto &r = runtime();
  Lock lock(r.mutex);
  if (access != Access::Read)
    number = 0;
  if (!memory) {
    take(true);
    lock.unlock();
    std::memset(memory->native.contents, 0, bytes);
  } else {
    if (access != Access::Read)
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
  if (access != Access::Read)
    number = 0;
  if (!memory) {
    take(!replace);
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
  for (const auto &use : uses)
    if (use.buffer->trace && !QueueTrace::expects(uses))
      use.buffer->trace->invalid = true;
  if (!uses.empty() && uses.back().buffer->trace && QueueTrace::expects(uses))
    uses.back().buffer->trace->launch(submission, uses, grid);
  for (const auto &use : uses) {
    auto &m = *use.buffer->memory;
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
    to.write(0, from.view());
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
