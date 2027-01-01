// Device memory and asynchronous work: waiting, failures, pooling, and chains
// of programs and kernels that never copy to the host.
#include "src/kernel/KernelRuntime.h"
#include "src/runtime/Tuner.h"
#include "src/tensor/TensorProgramSession.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <random>
#include <sstream>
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
  std::pair<double, double> ran;
  std::atomic<bool> done = false;
  int flushes = 0, waits = 0;
  void flush() override { ++flushes; }
  bool finished() const override { return done; }
  std::string wait() override {
    ++waits;
    done = true;
    return error;
  }
  std::pair<double, double> interval() const override { return ran; }
};
std::shared_ptr<FakeWork> launch(std::vector<BufferUse> uses,
                                 std::string error = "",
                                 runtime::DispatchGrid grid = {}) {
  auto work = std::make_shared<FakeWork>();
  work->error = std::move(error);
  for (const auto &use : uses)
    use.buffer->prepare(use.access);
  runtime::submit(work, uses, grid);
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
// The memory events of a trace, and the other events.
std::pair<std::vector<std::array<uint64_t, 4>>, std::string>
split(const std::string &log) {
  std::vector<std::array<uint64_t, 4>> blocks;
  std::string rest;
  std::stringstream events(log);
  for (std::string event; std::getline(events, event, ',');) {
    if (event.starts_with("m:")) {
      std::array<uint64_t, 4> block{}; // slot, start, bytes, busy
      std::stringstream fields(event.substr(2));
      std::string field;
      for (auto &number : block) {
        require(bool(std::getline(fields, field, ':')), "short memory event");
        number = std::stoull(field);
      }
      blocks.push_back(block);
    } else {
      rest += (rest.empty() ? "" : ",") + event;
    }
  }
  return {blocks, rest};
}
// Contents that stay after a run have a number until something writes to them.
void keptBuffers() {
  const auto owner = [] { return std::make_unique<DeviceBuffer>(8); };
  const auto bytes = [](const std::vector<uint32_t> &values) {
    return std::as_bytes(std::span(values));
  };
  auto state = owner(), other = owner();
  // One step: y = f(x). The old and the new state both stay.
  const auto step = [&](DeviceBuffer &x, DeviceBuffer &y, bool first) {
    DeviceBuffer *slots[] = {&x, &y}, *stay[] = {&y, &x};
    const auto trace = runtime::traceQueue(slots);
    if (first)
      write(x, std::vector<uint32_t>{1, 2});
    auto work = launch({{&x, Access::Read}, {&y, Access::ReadWrite}}, "",
                       {{1, 1, 1}, {32, 1, 1}});
    runtime::finishQueue(*trace);
    require(work->waits, "a run ended before its work");
    runtime::keepBuffers(*trace, stay);
    return split(runtime::queueEvents(*trace));
  };
  // The numbers of slots in the events of one kind.
  const auto numbers = [](const std::string &log, char kind) {
    std::vector<std::pair<int, uint64_t>> found;
    std::stringstream events(log);
    for (std::string event; std::getline(events, event, ',');)
      if (event[0] == kind)
        found.push_back({event[2] - '0', std::stoull(event.substr(4))});
    return found;
  };
  const auto [blocks, log] = step(*state, *other, true);
  const auto kept = numbers(log, 'k');
  require(blocks.size() == 2 && log.starts_with("w:0:8,g:") &&
              log.find(",s,k:1:") != std::string::npos && kept.size() == 2 &&
              kept[0].second && kept[1].second == kept[0].second + 1 &&
              log.find(",d:") == std::string::npos,
          "wrong numbers of a state");
  require(read<uint32_t>(*state) == std::vector<uint32_t>{1, 2},
          "a kept buffer lost its contents");
  // The next run gets the same memory, without a producer, before all else.
  auto third = owner();
  const auto second = step(*other, *third, false);
  const auto given = numbers(second.second, 't'),
             left = numbers(second.second, 'k');
  require(second.first.size() == 2 && second.first[0][0] == 0 &&
              !second.first[0][3] && second.first[0][2] == blocks[1][2] &&
              second.second.starts_with("t:0:") && given.size() == 1 &&
              given[0].second == kept[0].second && left.size() == 2 &&
              left[0].second > kept[1].second &&
              left[1] == std::pair(0, kept[0].second) &&
              second.second.find(":0:0,c:") != std::string::npos,
          "a run must name the state that it takes and leave it as it was");

  // Every kind of write takes the number away, and then the buffer cannot enter
  // a run. Reading does not, also if something is copied from the buffer.
  const std::function<void(DeviceBuffer &)> writes[] = {
      [&](auto &b) { b.write(0, bytes({5, 6})); },
      [&](auto &b) { b.write(4, bytes({5})); },
      [&](auto &b) { b.contents(); },
      [&](auto &b) { b.clear(); },
      [&](auto &b) { launch({{&b, Access::ReadWrite}}); },
      [&](auto &b) { launch({{&b, Access::Write}}); },
      [&](auto &b) { runtime::copy(*third, b); }};
  for (size_t i = 0; i != std::size(writes) + 1; ++i) {
    auto x = owner(), y = owner();
    step(*x, *y, true);
    read<uint32_t>(*y);
    launch({{y.get(), Access::Read}});
    auto target = owner();
    runtime::copy(*y, *target);
    require(read<uint32_t>(*target) == read<uint32_t>(*y) &&
                y->view().size() == 8,
            "a copy of a kept buffer differs");
    runtime::synchronize();
    if (i < std::size(writes))
      writes[i](*y);
    DeviceBuffer *slots[] = {y.get()};
    std::shared_ptr<runtime::QueueTrace> trace;
    const auto error = message([&] { trace = runtime::traceQueue(slots); });
    if (i == 3) { // as a fresh one
      require(trace != nullptr, "a cleared buffer is a fresh one");
      y = nullptr;
      continue;
    }
    require(error.empty() == (i == std::size(writes)),
            "write " + std::to_string(i) + " left the number of a state");
    if (trace)
      runtime::keepBuffers(*trace, slots);
  }

  // A run that fails, or that never comes to its end, gives the state back as
  // it was. It has no events, and its other buffers get no number.
  for (const bool fails : {true, false}) {
    auto lost = owner();
    DeviceBuffer *slots[] = {third.get(), lost.get()};
    const auto broken = runtime::traceQueue(slots);
    auto work = launch(
        {{third.get(), Access::Read}, {lost.get(), Access::ReadWrite}},
        fails ? "lost" : "", {{1, 1, 1}, {32, 1, 1}});
    if (fails)
      require(message([&] { runtime::finishQueue(*broken); }) == "lost",
              "a failed step finished");
    runtime::keepBuffers(*broken, slots);
    require(work->waits &&
                !message([&] { runtime::queueEvents(*broken); }).empty(),
            "a broken run has events");
    DeviceBuffer *only[] = {lost.get()};
    require(!message([&] { runtime::traceQueue(only); }).empty(),
            "a broken run left a state");
    if (fails)
      message([] { runtime::synchronize(); });
  }
  const auto last = step(*third, *owner(), false);
  require(numbers(last.second, 't') ==
              std::vector{std::pair(0, left[0].second)},
          "a broken run changed the state before it");

  // Only slots of the run, each once, and only after its end.
  {
    auto x = owner(), y = owner();
    DeviceBuffer *slots[] = {x.get()}, *twice[] = {x.get(), x.get()},
                 *outside[] = {y.get()};
    const auto trace = runtime::traceQueue(slots);
    const auto refused = [&](std::span<DeviceBuffer *const> buffers) {
      return !message([&] { runtime::keepBuffers(*trace, buffers); }).empty();
    };
    require(refused(twice) && refused(outside),
            "kept a buffer twice or one of another run");
    runtime::finishQueue(*trace);
    runtime::keepBuffers(*trace, slots);
    require(refused(slots), "kept a buffer again");
    // It was never written, and its contents are zeros.
    require(split(runtime::queueEvents(*trace)).second.starts_with("s,k:0:") &&
                read<uint32_t>(*x) == std::vector<uint32_t>{0, 0},
            "an untouched buffer has no contents");
  }
}
void queueTraces() {
  DeviceBuffer unrelated(4);
  auto outside = launch({{&unrelated, Access::ReadWrite}});
  auto a = std::make_unique<DeviceBuffer>(8);
  auto b = std::make_unique<DeviceBuffer>(8);
  DeviceBuffer *slots[] = {a.get(), b.get()};
  const auto trace = runtime::traceQueue(slots);
  auto events = [&] { return runtime::queueEvents(*trace); };
  write(*a, std::vector<uint32_t>{1, 2});
  auto first = launch({{a.get(), Access::Read}, {b.get(), Access::ReadWrite}},
                      "", {{2, 3, 4}, {8, 2, 1}});
  auto other = launch({{&unrelated, Access::ReadWrite}});
  auto second = launch({{b.get(), Access::Read}, {a.get(), Access::ReadWrite}},
                       "", {{1, 1, 1}, {32, 1, 1}});
  require(!first->waits && !second->waits, "serialized queue submissions");
  read<uint32_t>(*a);
  require(first->waits && second->waits && !outside->waits && !other->waits,
          "verified read must drain only the plan");
  // A partial host write to a previously device-produced slot.
  write(*b, std::vector<uint32_t>{7});
  read<uint32_t>(*b);
  runtime::finishQueue(*trace);
  require(!message(events).empty(), "published while buffers still live");
  require(!message([&] { read<uint32_t>(*b); }).empty(),
          "read from finished queue");
  a.reset();
  b.reset();
  require(events().starts_with("m:0:") &&
              events().find(",w:0:8,m:1:") != std::string::npos,
          "memory is recorded before its first use");
  const auto [blocks, log] = split(events());
  require(blocks.size() == 2 && blocks[0][2] >= 8 && blocks[1][2] >= 8 &&
              !blocks[0][3] && !blocks[1][3] &&
              std::min(blocks[0][1], blocks[1][1]) == 0 &&
              (blocks[0][1] + blocks[0][2] <= blocks[1][1] ||
               blocks[1][1] + blocks[1][2] <= blocks[0][1]),
          "wrong or overlapping memory");
  require(log.starts_with("w:0:8,g:") &&
              log.ends_with(",w:1:4,r:1:8:0,s,d:0,d:1"),
          "wrong host access or retirement order");
  auto ticket = std::stoull(log.substr(8));
  auto one = std::to_string(ticket), two = std::to_string(ticket + 2);
  require(log.find("g:" + one + ":1:2:3:4:8:2:1:0:0,g:" + two +
                   ":0:1:1:1:32:1:1:1:" + one + ",c:" + one + ",c:" + two +
                   ",r:0:8:" + two + ",") != std::string::npos,
          "missing writer or completion across unrelated work");
  runtime::synchronize();

  // Each source of a launch has its own producer. A launch without sources is
  // valid, one that reads its output or leaves the run is not.
  {
    std::vector<std::unique_ptr<DeviceBuffer>> owners;
    std::vector<DeviceBuffer *> run;
    for (int i = 0; i != 3; ++i)
      run.push_back(owners.emplace_back(new DeviceBuffer(4)).get());
    const auto several = runtime::traceQueue(run);
    write(*run[0], std::vector<uint32_t>{1});
    launch({{run[1], Access::ReadWrite}}, "", {{1, 1, 1}, {32, 1, 1}});
    launch({{run[1], Access::Read},
            {run[0], Access::Read},
            {run[2], Access::ReadWrite}},
           "", {{1, 1, 1}, {32, 1, 1}});
    runtime::finishQueue(*several);
    owners.clear();
    const auto [memory, text] = split(runtime::queueEvents(*several));
    require(memory.size() == 3, "one block for each slot");
    const auto start = std::to_string(std::stoull(text.substr(8)));
    require(text.starts_with("w:0:4,g:" + start + ":1:1:1:1:32:1:1,g:") &&
                text.find(":2:1:1:1:32:1:1:1:" + start + ":0:0,c:") !=
                    std::string::npos,
            "wrong producers of several sources");
  }
  // A write of the host waits for the launches of its run, as a read does.
  {
    auto first = std::make_unique<DeviceBuffer>(4);
    auto second = std::make_unique<DeviceBuffer>(4);
    DeviceBuffer *both[] = {first.get(), second.get()};
    const auto mixed = runtime::traceQueue(both);
    auto stage = launch({{first.get(), Access::ReadWrite}}, "",
                        {{1, 1, 1}, {32, 1, 1}});
    write(*second, std::vector<uint32_t>{5});
    require(stage->waits && read<uint32_t>(*second)[0] == 5,
            "a verified write must wait for the device");
    runtime::finishQueue(*mixed);
    first.reset();
    second.reset();
    const auto text = split(runtime::queueEvents(*mixed)).second;
    const auto start = std::to_string(std::stoull(text.substr(2)));
    require(text == "g:" + start + ":0:1:1:1:32:1:1,c:" + start +
                        ",w:1:4,r:1:4:0,s,d:0,d:1",
            "wrong order of a host write and completions");
  }
  // If overlap is allowed, the host waits only for what it conflicts with, and
  // the device first gets all launches.
  {
    std::vector<std::unique_ptr<DeviceBuffer>> owners;
    std::vector<DeviceBuffer *> run;
    for (int i = 0; i != 6; ++i)
      run.push_back(owners.emplace_back(new DeviceBuffer(4)).get());
    const auto overlapped = runtime::traceQueue(run);
    runtime::allowOverlap(*overlapped, true);
    const runtime::DispatchGrid grid{{1, 1, 1}, {32, 1, 1}};
    for (int i : {0, 1})
      write(*run[i], std::vector<uint32_t>{uint32_t(i) + 5});
    const auto stage = [&](int from, int to) {
      return launch({{run[from], Access::Read}, {run[to], Access::ReadWrite}},
                    "", grid);
    };
    const auto first = stage(0, 2), second = stage(0, 3);
    // The device reads 0 too, and does not use 1 and 4.
    require(read<uint32_t>(*run[0])[0] == 5 && read<uint32_t>(*run[1])[0] == 6,
            "wrong shared input");
    write(*run[4], std::vector<uint32_t>{9});
    require(!first->waits && !second->waits, "independent host work waited");
    require(second->flushes, "host work began before the device had its own");
    // Its result needs the first launch, but not the second.
    read<uint32_t>(*run[2]);
    require(first->waits && !second->waits, "a read waits for its producer");
    const auto third = stage(4, 5);
    // The second launch does not use 4. It completes first all the same.
    write(*run[4], std::vector<uint32_t>{10});
    require(second->waits && third->waits, "a write waits for the readers");
    const auto fourth = stage(1, 2), fifth = stage(1, 3);
    write(*run[2], std::vector<uint32_t>{11});
    require(fourth->waits && !fifth->waits, "a write waits for the writer");
    runtime::allowOverlap(*overlapped, false);
    read<uint32_t>(*run[4]);
    require(fifth->waits, "results were read before the work completed");
    runtime::finishQueue(*overlapped);
    require(!message([&] { runtime::allowOverlap(*overlapped, true); }).empty(),
            "changed a finished queue");
    owners.clear();
    const auto text = split(runtime::queueEvents(*overlapped)).second;
    const auto base = std::stoull(text.substr(text.find("g:") + 2));
    const auto number = [&](int i) { return std::to_string(base + i); };
    const auto event = [&](int i, int to, int from, int writer = -1) {
      return "g:" + number(i) + ":" + std::to_string(to) + ":1:1:1:32:1:1:" +
             std::to_string(from) + ":" + (writer < 0 ? "0" : number(writer));
    };
    const std::string expected =
        "w:0:4,w:1:4," + event(0, 2, 0) + "," + event(1, 3, 0) +
        ",r:0:4:0,r:1:4:0,w:4:4,c:" + number(0) + ",r:2:4:" + number(0) + "," +
        event(2, 5, 4) + ",c:" + number(1) + ",c:" + number(2) + ",w:4:4," +
        event(3, 2, 1) + "," + event(4, 3, 1) + ",c:" + number(3) +
        ",w:2:4,c:" + number(4) + ",r:4:4:0,s,";
    require(text.starts_with(expected), "wrong overlapping work: " + text);
  }
  // Work that the host did not wait for can fail too.
  {
    DeviceBuffer x(4), y(4), z(4);
    DeviceBuffer *all[] = {&x, &y, &z};
    const auto failed = runtime::traceQueue(all);
    runtime::allowOverlap(*failed, true);
    const auto bad =
        launch({{&x, Access::Read}, {&y, Access::ReadWrite}}, "lost");
    write(z, std::vector<uint32_t>{1});
    require(read<uint32_t>(z)[0] == 1 && !bad->waits, "waited for other work");
    runtime::allowOverlap(*failed, false);
    require(message([&] { read<uint32_t>(z); }) == "lost" && bad->waits &&
                !message([&] { runtime::finishQueue(*failed); }).empty() &&
                !message([&] { runtime::queueEvents(*failed); }).empty(),
            "a result of a failed run");
    require(message([] { runtime::synchronize(); }) == "lost",
            "the failure is reported once");
  }
  // The host also produces the empty tensor that it writes over another one.
  {
    auto reused = std::make_unique<DeviceBuffer>(4);
    DeviceBuffer *one[] = {reused.get()};
    const auto empty = runtime::traceQueue(one);
    launch({{reused.get(), Access::ReadWrite}}, "", {{1, 1, 1}, {32, 1, 1}});
    reused->write(0, {});
    reused->read(0, {});
    runtime::finishQueue(*empty);
    reused.reset();
    require(split(runtime::queueEvents(*empty)).second.ends_with(",w:0:0,r:0:0:0,s,d:0"),
            "wrong producer of an empty tensor");
  }
  // Memory that a dropped buffer leaves in use is not given to a run.
  {
    auto dropped = std::make_unique<DeviceBuffer>(4096);
    auto busy = launch({{dropped.get(), Access::ReadWrite}});
    dropped = nullptr;
    auto output = std::make_unique<DeviceBuffer>(4096);
    DeviceBuffer *only[] = {output.get()};
    const auto reuse = runtime::traceQueue(only);
    launch({{output.get(), Access::ReadWrite}}, "", {{1, 1, 1}, {32, 1, 1}});
    runtime::finishQueue(*reuse);
    output = nullptr;
    const auto memory = split(runtime::queueEvents(*reuse)).first;
    require(memory.size() == 1 && memory[0][2] >= 4096 && !memory[0][3] &&
                !busy->waits,
            "a run got memory that is still in use");
    runtime::synchronize();
  }
  for (const int kind : {0, 1, 2}) {
    DeviceBuffer x(4), y(4), z(4);
    DeviceBuffer *inside[] = {&x, &y};
    const auto broken = runtime::traceQueue(inside);
    if (kind == 0)
      launch({{&x, Access::Read}, {&x, Access::ReadWrite}});
    else if (kind == 1)
      launch({{&x, Access::Read}, {&z, Access::Read}, {&y, Access::ReadWrite}});
    else
      launch({{&x, Access::Read}, {&z, Access::ReadWrite}});
    require(!message([&] { runtime::finishQueue(*broken); }).empty(),
            "accepted a launch outside the plan");
  }

  // No final read on an exceptional exit. Finishing still waits for every
  // recorded command and the failed producer prevents publication.
  {
    DeviceBuffer x(4), y(4);
    DeviceBuffer *pair[] = {&x, &y};
    auto failed = runtime::traceQueue(pair);
    auto bad = launch({{&x, Access::Read}, {&y, Access::ReadWrite}}, "lost");
    auto after = launch({{&y, Access::Read}, {&x, Access::ReadWrite}});
    require(message([&] { runtime::finishQueue(*failed); }) == "lost" &&
                bad->waits && after->waits,
            "finish lost asynchronous failure or skipped dependent work");
    require(message([&] { read<uint32_t>(x); }) == "lost" &&
                !message([&] { runtime::queueEvents(*failed); }).empty(),
            "published a failed run");
    require(message([] { runtime::synchronize(); }) == "lost",
            "verified run consumed global failure");
  }
  auto early = std::make_unique<DeviceBuffer>(4);
  DeviceBuffer *only[] = {early.get()};
  auto incomplete = runtime::traceQueue(only);
  early.reset();
  require(!message([&] { runtime::finishQueue(*incomplete); }).empty() &&
              !message([&] { runtime::queueEvents(*incomplete); }).empty(),
          "accepted retirement before finish");

  DeviceBuffer full(4);
  DeviceBuffer *single[] = {&full};
  auto overflow = runtime::traceQueue(single);
  for (unsigned i = 0; i != 2048; ++i)
    read<uint32_t>(full);
  require(!message([&] { runtime::finishQueue(*overflow); }).empty(),
          "accepted a truncated log");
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
  // Launches in one command wait and fail together, but only once each.
  const auto shared = std::make_shared<FakeWork>();
  shared->error = "device lost";
  for (auto *b : {&a, &lost}) {
    const BufferUse use[] = {{b, Access::ReadWrite}};
    b->prepare(Access::ReadWrite);
    runtime::submit(shared, use);
  }
  for (auto *b : {&a, &lost})
    require(message([&] { read<uint32_t>(*b); }) == "device lost" &&
                shared->flushes == 1,
            "launches of one command");
  require(message([] { runtime::synchronize(); }) == "device lost" &&
              message([] { runtime::synchronize(); }).empty(),
          "one report for a shared command");
  a.clear();
  lost.clear();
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
  // Many dependent launches that finish at once need no deep stack.
  const auto command = std::make_shared<FakeWork>();
  for (int i = 0; i < 200000; ++i) {
    const BufferUse use[] = {{&a, Access::ReadWrite}};
    a.prepare(Access::ReadWrite);
    runtime::submit(command, use);
  }
  command->done = true;
  read<uint32_t>(a);
  runtime::synchronize();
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
void timing() {
  DeviceBuffer a(64);
  auto run = [&](double begin, double end, std::string error = "",
                 runtime::DispatchGrid grid = {}) {
    auto work = std::make_shared<FakeWork>();
    work->ran = {begin, end};
    work->error = std::move(error);
    a.prepare(Access::Read);
    const BufferUse use[] = {{&a, Access::Read}};
    runtime::submit(work, use);
    return work;
  };
  run(1, 100);
  runtime::DeviceTimer timer;
  auto inside = run(10, 10.5);
  run(10.25, 11); // overlaps
  run(12, 12.25);
  std::thread([&] { run(50, 60); }).join();
  require(timer.finish() == 1250 && inside->waits, "union of device intervals");
  run(1, 100);
  require(!timer.finish(), "a finished timer observes nothing");
  runtime::DeviceTimer failing;
  run(1, 2, "device lost");
  require(message([&] { failing.finish(); }) == "device lost",
          "timed work failed");
  require(!message([] { runtime::synchronize(); }).empty(),
          "a timer does not hide failures");
}
void tuning() {
  DeviceBuffer a(64);
  // Device milliseconds of a launch, by candidate and launch count.
  auto tune = [&](const std::string &key, std::vector<std::string> names,
                  const std::function<double(size_t, size_t)> &milliseconds,
                  std::vector<size_t> *launches = nullptr) {
    runtime::Tuner tuner(key, names);
    require(!message([&] { tuner.reject(); }).empty(), "nothing to reject");
    std::vector<size_t> counts(names.size());
    double now = 0;
    while (auto candidate = tuner.next()) {
      const double ms = milliseconds(*candidate, counts[*candidate]++);
      if (ms < 0) {
        tuner.reject();
        continue;
      }
      auto work = std::make_shared<FakeWork>();
      work->ran = {now, now + ms / 1000};
      now += 1;
      a.prepare(Access::Read);
      const BufferUse use[] = {{&a, Access::Read}};
      runtime::submit(work, use);
    }
    if (launches)
      *launches = counts;
    return names[tuner.choice()];
  };
  auto fixed = [](std::vector<double> ms) {
    return [ms](size_t candidate, size_t) { return ms[candidate]; };
  };
  std::vector<size_t> launches;
  require(tune("fastest", {"a", "b", "c"}, fixed({3, 2, 50}), &launches) == "b",
          "fastest candidate");
  require(launches == std::vector<size_t>{2, 2, 1}, "slow candidates drop out");
  require(tune("fastest", {"c", "b"}, fixed({1, 2}), &launches) == "b" &&
              launches == std::vector<size_t>{0, 0},
          "the choice is remembered");
  require(tune("fastest", {"d", "e"}, fixed({1, 2})) == "d" &&
              tune("fastest", {"c", "b"}, fixed({3, 2})) == "b",
          "an unknown remembered name is measured again");
  require(tune("similar", {"a", "b"}, fixed({1.02, 1})) == "a" &&
              tune("similar 2", {"a", "b"}, fixed({1.1, 1})) == "b",
          "the first of similar candidates");
  // Only the first launch of the fast one is slow.
  require(tune("cold", {"a", "b"},
               [](size_t candidate, size_t launch) {
                 return candidate ? launch ? 1.0 : 2.5 : 2.0;
               }) == "b",
          "first launches decided");
  // The clock doubles halfway; both candidates see it.
  size_t total = 0;
  require(tune("clock", {"a", "b"},
               [&](size_t candidate, size_t) {
                 return (candidate ? 1.0 : 1.2) * (++total > 4 ? 1 : 2);
               }) == "b",
          "a clock change decided");
  require(tune("tiny", {"a", "b"}, fixed({0.01, 0.02}), &launches) == "a" &&
              launches[0] > 32,
          "short launches are repeated");
  require(tune("reject", {"a", "b", "c"}, fixed({-1, 5, 6})) == "b",
          "a rejected candidate");
  require(!message([&] { tune("none", {"a", "b"}, fixed({-1, -1})); }).empty(),
          "no candidate left");
  require(tune("single", {"a"}, fixed({1})) == "a", "one candidate");
  // Failed work decides nothing, and its turn starts again.
  runtime::Tuner failing("failing", {"a", "b"});
  size_t failures = 0, turns = 0;
  for (std::optional<size_t> candidate = failing.next(); candidate;) {
    auto work = std::make_shared<FakeWork>();
    work->ran = {turns, turns + (*candidate ? 0.002 : 0.001)};
    work->error = turns++ ? "" : "device lost";
    a.prepare(Access::Read);
    const BufferUse use[] = {{&a, Access::Read}};
    runtime::submit(work, use);
    try {
      candidate = failing.next();
    } catch (const std::runtime_error &) {
      ++failures;
      candidate = failing.next();
      require(candidate == size_t(0), "the failed turn starts again");
    }
  }
  require(failures == 1 && failing.choice() == 0, "tuning after a failure");
  require(!message([] { runtime::synchronize(); }).empty(), "reported");
  // Host time counts without device work. A busy machine may sleep far longer
  // than asked, so the choice counts only if the fast one was fast enough.
  for (int slow = 8;; slow *= 4) {
    require(slow < 10000, "the machine is too busy to compare times");
    using Clock = std::chrono::steady_clock;
    runtime::Tuner host("host " + std::to_string(slow), {"slow", "fast"});
    Clock::duration longest{}; // turn of the fast one, with all of the tuner
    auto begin = Clock::now();
    for (auto candidate = host.next(); candidate;) {
      std::this_thread::sleep_for(
          std::chrono::milliseconds(*candidate ? 1 : slow));
      const bool fast = *candidate;
      const auto before = Clock::now();
      candidate = host.next();
      if (fast)
        longest = std::max(longest, Clock::now() - begin);
      begin = before;
    }
    if (longest * 3 < std::chrono::milliseconds(slow)) {
      require(host.choice() == 1, "host time");
      break;
    }
  }
  for (auto [key, names] :
       {std::pair<std::string, std::vector<std::string>>{"", {"a"}},
        {"a\tb", {"a"}},
        {"k", {}},
        {"k", {"a", "a"}},
        {"k", {"a\n"}}})
    require(!message([&] { runtime::Tuner(key, names); }).empty(),
            "invalid tuner accepted");
  runtime::Tuner unfinished("unfinished", {"a", "b"});
  require(!message([&] { unfinished.choice(); }).empty(), "early choice");
  // Files.
  const auto path =
      (std::filesystem::temp_directory_path() /
       ("sconeml-tuning-" + std::to_string(std::random_device{}())))
          .string();
  require(!runtime::loadTuning(path), "a missing file is no error");
  runtime::saveTuning(path);
  std::stringstream saved;
  saved << std::ifstream(path).rdbuf();
  require(saved.str().starts_with("sconeml-tuning 1\n") &&
              saved.str().find(runtime::deviceName() + "\tfastest\tb\n") !=
                  std::string::npos,
          "saved choices");
  auto write = [&](const std::string &text) { std::ofstream(path) << text; };
  write("sconeml-tuning 1\n" + runtime::deviceName() +
        "\tfastest\tc\nother device\tfastest\tb\n");
  require(runtime::loadTuning(path) &&
              tune("fastest", {"a", "b", "c"}, fixed({1, 2, 3})) == "c",
          "loaded choices");
  for (const char *text : {"", "text\n", "sconeml-tuning 1\nonly\ttwo\n",
                           "sconeml-tuning 1\nx\tfastest\t\n"}) {
    write(text);
    require(!message([&] { runtime::loadTuning(path); }).empty(),
            "malformed file accepted");
  }
  std::filesystem::remove(path);
  require(!message([&] { runtime::saveTuning("/nonexistent/x"); }).empty(),
          "unwritable file accepted");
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
                  stats.metal.commandBuffers <= 1 &&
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
// Launches share commands while the device is busy.
void commands() {
  using kernel::KernelMetal;
  using kernel::parseKernel;
  const auto bump = parseKernel("(kernel bump (group 1 1 1) (output x u32) "
                                "(store x (u32 0) (add (load x (u32 0)) "
                                "(u32 1))))");
  const auto spin = parseKernel(
      "(kernel spin (group 1 1 1) (output x u32) (parameter n u32) "
      "(var s (load x (u32 0))) (for i (u32 1) n (set s (add (mul s (u32 "
      "1664525)) (u32 1013904223)))) (store x (u32 0) s))");
  const KernelMetal add(bump), slow(spin), misjudged(spin);
  DeviceBuffer busy(4), counter(4);
  auto run = [](const KernelMetal &k, DeviceBuffer &b,
                std::vector<uint32_t> parameters = {}) {
    DeviceBuffer *bound[] = {&b};
    k.launch({bound, parameters, {1, 1, 1}});
  };
  auto timed = [&](auto launches) {
    runtime::DeviceTimer timer;
    launches();
    return timer.finish().value();
  };
  // Long enough to launch hundreds of kernels meanwhile.
  uint32_t length = 1 << 16;
  while (timed([&] { run(slow, busy, {length}); }) < 50 && length < 1u << 30)
    length *= 2;
  uint32_t expected = 0;
  runtime::synchronize();
  busy.clear();
  run(slow, busy, {1000});
  for (int i = 0; i < 1000; ++i)
    expected = expected * 1664525 + 1013904223;
  require(read<uint32_t>(busy)[0] == expected, "slow kernel");
  timed([&] { run(slow, busy, {length}); });
  timed([&] { run(add, counter); });
  auto occupy = [&] {
    for (int i = 0; i < 2; ++i)
      run(slow, busy, {length});
  };

  // The first launch ran alone, so its time includes the fixed cost of a
  // command, which is high on virtual devices. Shared commands correct that.
  uint32_t count = 1;
  auto addMany = [&](uint32_t n) {
    for (uint32_t i = 0; i < n; ++i)
      run(add, counter);
    count += n;
  };
  for (int i = 0; i < 4; ++i) {
    occupy();
    addMany(50);
    runtime::synchronize();
  }

  auto before = runtime::deviceCommands();
  occupy();
  require(runtime::deviceCommands() == before + 2, "long launches run alone");
  addMany(300);
  const auto created = runtime::deviceCommands() - before - 2;
  // A command holds at most 100 launches. How many it holds at least depends on
  // the device.
  require(created >= 3 && created <= 100,
          "300 small launches took " + std::to_string(created) + " commands");
  require(read<uint32_t>(counter)[0] == count, "launches in one command");

  // The device gets the last launches without further calls.
  runtime::synchronize();
  const volatile auto *value =
      reinterpret_cast<const uint32_t *>(counter.contents().data());
  occupy();
  addMany(10);
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(30);
  while (*value != count && std::chrono::steady_clock::now() < deadline)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  require(*value == count, "launches were never committed");

  // A timer does not count work before it, also when that was expected to be
  // short. The device then knows better.
  timed([&] { run(misjudged, busy, {1}); });
  occupy();
  before = runtime::deviceCommands();
  run(misjudged, busy, {length});
  const auto after = timed([&] { run(add, counter); });
  require(after < 25, "timer counted earlier work");
  require(runtime::deviceCommands() == before + 2, "timed work shares nothing");
  runtime::synchronize();
  occupy();
  before = runtime::deviceCommands();
  for (int i = 0; i < 3; ++i)
    run(misjudged, busy, {1});
  require(runtime::deviceCommands() == before + 3, "costs are learned");
  runtime::synchronize();

  // More long launches than the queue accepts.
  busy.clear();
  expected = 0;
  const uint32_t part = length / 32;
  timed([&] { run(slow, busy, {part}); });
  for (int i = 0; i < 80; ++i)
    run(slow, busy, {part});
  for (uint64_t i = 0; i < uint64_t(part) * 81; ++i)
    expected = expected * 1664525 + 1013904223;
  require(read<uint32_t>(busy)[0] == expected, "many long launches");

  // A host call of a session after its launches that wait in a command.
  using namespace tensor;
  const std::vector<ShapedTensorArgumentSpec> signature{{"x", 4, {2, 2}}};
  const auto session = compileTensorProgramMetal(
      prepareTensorProgram("tanh(matmul(x, x) + 1) * sum(x, axis=1)",
                           signature),
      {TensorProgramBackend::MetalOptimized});
  const std::vector<float> one{1, 2, -1, 0.5f}, two{0.1f, 0.2f, 0.3f, -0.4f};
  auto host = [&](const std::vector<float> &x) {
    const ShapedTensorF32Argument arguments[] = {{"x", x, {2, 2}}};
    return session.executeF32(arguments).values;
  };
  const auto first = host(one), second = host(two);
  DeviceBuffer x(16), y(16);
  write(x, one);
  DeviceBuffer *inputs[] = {&x};
  session.launch(inputs, y);
  read<float>(y);
  for (int i = 0; i < 20; ++i) {
    if (i % 5 == 0)
      occupy();
    session.launch(inputs, y);
    require(host(two) == second, "host call after launches");
    require(read<float>(y) == first, "launches before a host call");
  }

  std::vector<std::thread> threads;
  std::atomic<int> wrong = 0;
  for (uint32_t t = 0; t < 4; ++t)
    threads.emplace_back([&, t] {
      const KernelMetal mine(bump);
      DeviceBuffer count(4), copied(4);
      for (uint32_t i = 1; i <= 1000; ++i) {
        run(mine, count);
        if (i % (37 + t) == 0) {
          runtime::copy(count, copied);
          run(mine, copied);
          wrong += read<uint32_t>(copied)[0] != i + 1;
        }
        if (i % 251 == 0)
          runtime::synchronize();
      }
      wrong += read<uint32_t>(count)[0] != 1000;
    });
  for (auto &thread : threads)
    thread.join();
  require(!wrong, "launches from several threads");
}
// The host and the device use memory at the same time. Both read x. The device
// stores to y, and the host to z. Neither sees anything of the other.
void overlap() {
  constexpr uint32_t n = 1024, groups = 8;
  const kernel::KernelMetal mix(kernel::parseKernel(
      "(kernel mix (group 32 1 1) (input x u32) (output y u32) (parameter n u32)"
      " (var s (global_id 0)) (for i (u32 1) n (set s (add (mul s (u32 1664525))"
      " (load x (rem i (length x)))))) (store y (global_id 0) s))"));
  DeviceBuffer x(n * 4), y(32 * groups * 4), z(n * 4);
  std::vector<uint32_t> values(n), own(n), expected(32 * groups);
  for (uint32_t i = 0; i < n; ++i)
    values[i] = i * 2654435761u + 1;
  write(x, values);
  auto run = [&](uint32_t length) {
    DeviceBuffer *bound[] = {&x, &y};
    const uint32_t parameters[] = {length};
    mix.launch({bound, parameters, {groups, 1, 1}});
  };
  auto timed = [&](uint32_t length) {
    runtime::DeviceTimer timer;
    run(length);
    return timer.finish().value();
  };
  uint32_t length = 1 << 12;
  while (timed(length) < 20 && length < 1u << 28)
    length *= 2;
  for (uint32_t t = 0; t < expected.size(); ++t) {
    expected[t] = t;
    for (uint32_t i = 1; i <= length; ++i)
      expected[t] = expected[t] * 1664525 + values[i % n];
  }
  int together = 0;
  for (uint32_t round = 0; round < 20; ++round) {
    y.clear();
    const volatile auto *last =
        reinterpret_cast<const uint32_t *>(y.contents().data()) + 32 * groups - 1;
    run(length);
    for (uint32_t k = 0; k < 20; ++k) {
      for (uint32_t i = 0; i < n; ++i)
        own[i] = values[i] ^ (round * 64 + k);
      write(z, own);
      require(read<uint32_t>(x) == values, "the host read other numbers");
      require(read<uint32_t>(z) == own, "the host lost its own numbers");
    }
    together += *last == 0;
    require(read<uint32_t>(y) == expected, "the device read other numbers");
    require(read<uint32_t>(z) == own, "the device changed another buffer");
  }
  require(together > 10, "the host and the device took turns");
}
} // namespace
int main(int argc, char **argv) {
  try {
    const bool strict =
        argc == 2 && std::string_view(argv[1]) == "--require-metal";
    require(argc == 1 || strict, "runtime contracts [--require-metal]");
    const bool metal = runtime::deviceAvailable();
    require(metal || !strict, "real Metal required");
#ifdef SCONEML_EXPECT_METAL_STUB
    require(!metal, "the stub has no device");
#endif
    contents();
    waiting();
    queueTraces();
    keptBuffers();
    failures();
    pooling();
    timing();
    tuning();
    if (metal) {
      device();
      commands();
      overlap();
    }
    std::cout << "Runtime: contents, waiting, failures, pooling, tuning, "
                 "device chains, shared commands and overlap passed; Metal="
              << metal << '\n';
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
