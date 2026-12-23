// Device memory and asynchronous work: waiting, failures, pooling, and chains
// of programs and kernels that never copy to the host.
#include "src/kernel/KernelRuntime.h"
#include "src/tensor/TensorProgramSession.h"
#include <algorithm>
#include <atomic>
#include <iostream>
#include <thread>
using namespace sconeml;
using runtime::Access;
using runtime::BufferUse;
using runtime::DeviceBuffer;
namespace {
void require(bool ok, const std::string &message) {
  if (!ok)
    throw std::runtime_error(message);
}
template <class F> std::string message(F f) {
  try {
    f();
  } catch (const std::exception &e) {
    return e.what();
  }
  return "";
}
template <class T> void write(DeviceBuffer &b, const std::vector<T> &values) {
  b.write(0, std::as_bytes(std::span(values)));
}
template <class T> std::vector<T> read(const DeviceBuffer &b) {
  std::vector<T> values(b.size() / sizeof(T));
  b.read(0, std::as_writable_bytes(std::span(values)));
  return values;
}
// Device work under the control of the test.
struct FakeWork final : runtime::Work {
  std::string error;
  std::atomic<bool> done = false;
  int started = 0, waits = 0;
  void start() override { ++started; }
  bool finished() const override { return done; }
  std::string wait() override {
    ++waits;
    done = true;
    return error;
  }
};
std::shared_ptr<FakeWork> launch(std::vector<BufferUse> uses,
                                 std::string error = "") {
  auto work = std::make_shared<FakeWork>();
  work->error = std::move(error);
  for (const auto &use : uses)
    use.buffer->prepare(use.access);
  runtime::submit(work, uses);
  require(work->started == 1, "work starts at submission");
  return work;
}
void contents() {
  DeviceBuffer b(12), empty(0);
  using Values = std::vector<uint32_t>;
  require(read<uint32_t>(b) == Values{0, 0, 0}, "new buffers read as zero");
  const uint32_t seven = 7;
  b.write(4, std::as_bytes(std::span(&seven, 1)));
  require(read<uint32_t>(b) == Values{0, 7, 0}, "partial write");
  write(b, Values{1, 2, 3});
  b.clear();
  require(read<uint32_t>(b) == Values{0, 0, 0}, "cleared buffers read as zero");
  // Memory of an earlier buffer does not leak into a later one.
  write(b, Values{1, 2, 3});
  b.clear();
  DeviceBuffer next(12);
  next.prepare(Access::Read);
  require(read<uint32_t>(next) == Values{0, 0, 0}, "device reads see zero");
  require(read<uint32_t>(empty).empty() && empty.contents().empty(), "empty");
  empty.prepare(Access::ReadWrite);
}
void waiting() {
  DeviceBuffer a(64), b(64), c(64);
  auto first = launch({{&a, Access::Read}, {&b, Access::Write}});
  auto second = launch({{&b, Access::Read}, {&c, Access::Write}});
  // Reading an operand of running work does not wait, replacing it neither.
  read<uint32_t>(a);
  require(!first->waits, "a read waited for another read");
  write(a, std::vector<uint32_t>(16, 5));
  require(!first->waits && read<uint32_t>(a)[15] == 5, "full write waited");
  read<uint32_t>(b);
  require(first->waits && !second->waits, "a read waits for the writer only");
  auto third = launch({{&a, Access::Read}, {&b, Access::Read}});
  const uint32_t one = 1;
  b.write(0, std::as_bytes(std::span(&one, 1)));
  require(second->waits && third->waits, "a partial write waits for all uses");
  auto fourth = launch({{&c, Access::ReadWrite}});
  runtime::synchronize();
  require(fourth->waits, "synchronize waits for all work");
  // Destruction neither waits nor hands busy memory to the host.
  auto temporary = std::make_unique<DeviceBuffer>(64);
  auto fifth = launch({{temporary.get(), Access::Write}});
  temporary = nullptr;
  DeviceBuffer host(64);
  host.contents();
  require(!fifth->waits, "host memory waited for unrelated work");
  runtime::synchronize();
}
void failures() {
  DeviceBuffer a(64), b(64), c(64), d(64);
  auto bad = launch({{&a, Access::Read}, {&b, Access::Write}}, "device lost");
  auto next = launch({{&b, Access::Read}, {&c, Access::Write}});
  auto other = launch({{&a, Access::Read}, {&d, Access::Write}});
  auto fails = [](auto f) { return message(f) == "device lost"; };
  require(fails([&] { read<uint32_t>(c); }), "failures reach later results");
  require(fails([&] { read<uint32_t>(b); }), "a failed result was read");
  require(fails([&] { b.contents(); }), "failed contents were accessed");
  require(message([&] { read<uint32_t>(d); }).empty(), "unrelated failure");
  // An update of failed contents stays failed; a replacement does not.
  launch({{&b, Access::ReadWrite}});
  require(fails([&] { read<uint32_t>(b); }), "an update hid a failure");
  launch({{&a, Access::Read}, {&b, Access::Write}});
  require(message([&] { read<uint32_t>(b); }).empty(), "replaced by work");
  write(c, std::vector<uint32_t>(16, 1));
  require(read<uint32_t>(c)[0] == 1, "replaced by the host");
  require(fails([] { runtime::synchronize(); }), "synchronize reports");
  runtime::synchronize();
  // Work that was prepared but never submitted leaves no readable result.
  DeviceBuffer lost(64);
  auto unstarted = [](auto f) {
    return message(f).find("never started") != std::string::npos;
  };
  lost.prepare(Access::Write);
  require(unstarted([&] { read<uint32_t>(lost); }) &&
              unstarted([&] { lost.contents(); }) &&
              unstarted([&] { lost.prepare(Access::Read); }),
          "undefined contents were read");
  write(lost, std::vector<uint32_t>(16, 3));
  require(read<uint32_t>(lost)[15] == 3, "undefined contents replaced");
  lost.prepare(Access::Write);
  launch({{&lost, Access::Write}});
  read<uint32_t>(lost);
  lost.prepare(Access::Write);
  lost.clear();
  require(read<uint32_t>(lost)[0] == 0, "undefined contents cleared");
  // A long chain keeps only the work in flight alive, here the last 64.
  std::vector<std::weak_ptr<FakeWork>> chain;
  size_t most = 0;
  for (int i = 0; i < 20000; ++i) {
    chain.push_back(launch({{&a, Access::ReadWrite}}));
    if (i >= 64)
      if (auto finished = chain[i - 64].lock())
        finished->done = true;
    if (i % 100 == 0) {
      size_t alive = 0;
      for (const auto &work : chain)
        alive += !work.expired();
      most = std::max(most, alive);
    }
  }
  require(most >= 64 && most <= 70, "finished work was kept");
  read<uint32_t>(a);
  runtime::synchronize();
  for (const auto &work : chain)
    require(work.expired(), "settled work was kept");
}
void pooling() {
  runtime::synchronize();
  runtime::releasePooledMemory();
  const auto before = runtime::memoryStatistics();
  for (int i = 0; i < 100; ++i) {
    DeviceBuffer a(4096), b(4000);
    a.contents()[0] = b.contents()[0] = std::byte(i);
  }
  auto after = runtime::memoryStatistics();
  require(after.allocations - before.allocations == 2 &&
              after.liveBytes == before.liveBytes && after.pooledBytes == 8192,
          "released memory is reused");
  runtime::releasePooledMemory();
  require(!runtime::memoryStatistics().pooledBytes, "trimmed pool");
  {
    DeviceBuffer untouched(size_t(1) << 20);
    read<uint32_t>(untouched);
    require(runtime::memoryStatistics().liveBytes == before.liveBytes,
            "memory is taken at the first use");
  }
  // Device results may reuse memory that earlier work still reads.
  std::vector<std::shared_ptr<FakeWork>> running;
  const auto start = runtime::memoryStatistics().allocations;
  for (int i = 0; i < 100; ++i) {
    DeviceBuffer result(1 << 16);
    running.push_back(launch({{&result, Access::Write}}));
  }
  require(runtime::memoryStatistics().allocations == start + 1,
          "device memory is reused while busy");
  runtime::synchronize();
  std::vector<std::thread> threads;
  for (int t = 0; t < 4; ++t)
    threads.emplace_back([t] {
      for (uint32_t i = 0; i < 500; ++i) {
        DeviceBuffer a(1024 << (i % 3)), b(a.size());
        write(a, std::vector<uint32_t>(a.size() / 4, i * 4 + t));
        launch({{&a, Access::Read}, {&b, Access::Write}});
        if (read<uint32_t>(a).back() != i * 4 + t)
          std::abort();
        if (i % 50 == 0)
          runtime::synchronize();
      }
    });
  for (auto &thread : threads)
    thread.join();
}
// Real programs and kernels on shared device memory.
void device() {
  using namespace tensor;
  const std::vector<ShapedTensorArgumentSpec> signature{{"w", 9, {3, 3}},
                                                        {"x", 3, {3, 1}}};
  auto compile = [&](const std::string &source, bool optimized = true,
                     size_t retained = SIZE_MAX) {
    TensorProgramRunOptions options{optimized
                                        ? TensorProgramBackend::MetalOptimized
                                        : TensorProgramBackend::MetalResident};
    options.maxRetainedBufferBytes = retained;
    return compileTensorProgramMetal(prepareTensorProgram(source, signature),
                                     options);
  };
  const std::vector<float> w{0.5f, -1, 0.25f, 1, 0.5f, -0.5f, 0, 1, 1};
  const std::vector<float> start{1, 2, 3};
  // x <- tanh(matmul w x + 1) + x, then x <- 2x by a kernel in place.
  const std::string step = "tanh(matmul(w, x) + 1) + x";
  const auto twice = kernel::parseKernel(
      "(kernel twice (group 3 1 1) (output x f32) (let i (local_index)) "
      "(store x i (add (load x i) (load x i))))");
  const kernel::KernelMetal kernel(twice);
  constexpr int steps = 200;
  for (bool optimized : {false, true})
    for (size_t retained : {SIZE_MAX, size_t(0)}) {
      const auto session = compile(step, optimized, retained);
      std::vector<float> expected = start;
      for (int i = 0; i < 6; ++i) {
        const ShapedTensorF32Argument arguments[] = {{"w", w, {3, 3}},
                                                     {"x", expected, {3, 1}}};
        expected = session.executeF32(arguments).values;
        for (auto &v : expected)
          v += v;
      }
      DeviceBuffer weights(36), first(12), second(12);
      write(weights, w);
      write(first, start);
      DeviceBuffer *current = &first, *next = &second;
      TensorProgramResidentStatistics stats;
      std::vector<float> early;
      for (int i = 0; i < steps; ++i) {
        DeviceBuffer *inputs[] = {&weights, current};
        session.launch(inputs, *next, &stats);
        DeviceBuffer *bound[] = {next};
        kernel.launch({bound, {}, {1, 1, 1}});
        std::swap(current, next);
        if (i == 5)
          early = read<float>(*current);
      }
      require(early == expected, "device chain equals host calls");
      require(!stats.metal.uploadedBytes == (retained != 0) &&
                  !stats.metal.readbackBytes && stats.metal.dispatches &&
                  stats.metal.commandBuffers == 1 &&
                  !stats.metal.bufferAllocations == (retained != 0) &&
                  stats.compilation == MetalCompilationEvents{},
              "device calls copy and compile nothing");
      read<float>(*current);
      // Host calls between device calls see and disturb nothing.
      const ShapedTensorF32Argument arguments[] = {{"w", w, {3, 3}},
                                                   {"x", start, {3, 1}}};
      const auto host = session.executeF32(arguments).values;
      write(first, start);
      DeviceBuffer *inputs[] = {&weights, &first};
      session.launch(inputs, second);
      require(read<float>(second) == host, "mixed host and device calls");
      require(read<float>(first) == start, "operands are unchanged");
    }
  // Results without computation, also when other work is left in the graph.
  struct Leaf {
    std::string source;
    std::vector<float> expected;
  };
  for (const auto &[source, expected] :
       {Leaf{"x", start}, Leaf{"let unused = x * x in x", start},
        Leaf{"2.5", {2.5f}}, Leaf{"let unused = x * x in 2.5", {2.5f}},
        Leaf{"reshape(x, shape=[3])", start}})
    for (bool optimized : {false, true}) {
      const auto parsed = message([&] { compile(source); });
      if (!parsed.empty())
        throw std::runtime_error(source + ": " + parsed);
      const auto session = compile(source, optimized);
      DeviceBuffer weights(36), x(12), result(expected.size() * 4);
      write(x, start);
      // The operand itself comes from work in flight.
      DeviceBuffer moved(12);
      runtime::copy(x, moved);
      DeviceBuffer *inputs[] = {&weights, &moved};
      session.launch(inputs, result);
      require(read<float>(result) == expected, "leaf result of " + source);
    }
  const auto session = compile(step);
  DeviceBuffer weights(36), x(12), y(12), wrong(16);
  auto rejected = [&](std::vector<DeviceBuffer *> inputs, DeviceBuffer &out) {
    require(!message([&] { session.launch(inputs, out); }).empty(),
            "invalid device call accepted");
  };
  rejected({&weights}, y);
  rejected({&x, &weights}, y);
  rejected({&weights, nullptr}, y);
  rejected({&weights, &x}, wrong);
  rejected({&weights, &x}, x);
  require(!message([&] { runtime::copy(x, wrong); }).empty(), "copy sizes");
  runtime::synchronize();
}
} // namespace
int main(int argc, char **argv) {
  try {
    const bool strict =
        argc == 2 && std::string_view(argv[1]) == "--require-metal";
    require(argc == 1 || strict, "runtime contracts [--require-metal]");
    const bool metal = runtime::deviceAvailable();
    require(metal || !strict, "real Metal required");
    contents();
    waiting();
    failures();
    pooling();
    if (metal)
      device();
    std::cout << "Runtime: contents, waiting, failures, pooling and device "
                 "chains passed; Metal="
              << metal << '\n';
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
