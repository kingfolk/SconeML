// Families of launches and small changes of kernels:
// kernel_launches_contracts [COUNT [SEED]]. Random requirements and launches
// have so few sizes that this test tries all of them: whatever is proven must
// hold for each, and whatever is refuted must fail for the sizes that are
// named.
#include "src/kernel/KernelLaunches.h"
#include "src/kernel/KernelMutation.h"
#include "src/kernel/KernelRuntime.h"
#include <algorithm>
#include <atomic>
#include <exception>
#include <iostream>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
namespace {
using namespace sconeml::kernel;
using Kind = SizeExpression::Kind;
using Sizes = std::map<std::string, int64_t>;
void require(bool ok, const std::string &message) {
  if (!ok)
    throw std::runtime_error(message);
}
template <class F> void parallel(size_t n, F f) {
  std::atomic<size_t> next = 0;
  std::exception_ptr error;
  std::mutex guard;
  std::vector<std::thread> threads;
  for (unsigned i = 0;
       i < std::clamp(std::thread::hardware_concurrency() / 2, 1u, 6u); ++i)
    threads.emplace_back([&] {
      try {
        for (size_t i; (i = next++) < n;)
          f(i);
      } catch (...) {
        next = n;
        std::lock_guard lock(guard);
        error = std::current_exception();
      }
    });
  for (auto &thread : threads)
    thread.join();
  if (error)
    std::rethrow_exception(error);
}

class Random {
public:
  explicit Random(uint32_t seed) : random(seed) {}
  uint32_t below(uint32_t n) { return random() % n; }
  // Numbers of a kernel: u32 parameters m and n, an i32 parameter k, lengths.
  std::string number(int depth) {
    static const std::vector<std::string> Leaves{"m",
                                                 "n",
                                                 "(length x)",
                                                 "(length y)",
                                                 "(group_count 0)",
                                                 "(global_count 1)"};
    if (!depth || !below(3))
      return below(4) ? Leaves[below(uint32_t(Leaves.size()))]
                      : "(u32 " + std::to_string(below(9)) + ")";
    static const std::vector<std::string> Operations{"add", "sub", "mul", "div",
                                                     "rem", "min", "max"};
    return "(" + Operations[below(uint32_t(Operations.size()))] + " " +
           number(depth - 1) + " " + number(depth - 1) + ")";
  }
  std::string condition(int depth) {
    if (depth && !below(2)) {
      const auto a = condition(depth - 1);
      if (!below(3))
        return "(not " + a + ")";
      return (below(2) ? "(and " : "(or ") + a + " " + condition(depth - 1) +
             ")";
    }
    if (!below(6))
      return "(" + std::string(below(2) ? "lt" : "le") + " k (neg (i32 " +
             std::to_string(below(4)) + ")))";
    // Many of these hold for all launches.
    if (below(2))
      return "(le " + number(1) + " (add " + number(1) + " (u32 " +
             std::to_string(below(2) ? 40 : 500) + ")))";
    static const std::vector<std::string> Comparisons{"lt", "le", "le", "eq",
                                                      "ne"};
    return "(" + Comparisons[below(5)] + " " + number(1) + " " + number(1) +
           ")";
  }
  SizeExpression expression(int depth) {
    if (!depth || !below(3)) {
      if (!below(3))
        return {Kind::Number, int64_t(1 + below(5))};
      return {Kind::Size, 0, below(2) ? "a" : "b"};
    }
    static const std::vector<Kind> Kinds{
        Kind::Add,      Kind::Add,      Kind::Add,    Kind::Multiply,
        Kind::Multiply, Kind::Subtract, Kind::Divide, Kind::Remainder};
    const auto kind = Kinds[below(uint32_t(Kinds.size()))];
    return {kind, 0, {}, {expression(depth - 1), expression(depth - 1)}};
  }

private:
  std::mt19937 random;
};

// The value of an expression in wider arithmetic, apart from the library.
std::optional<__int128> value(const SizeExpression &e, const Sizes &at) {
  if (e.kind == Kind::Number)
    return e.number;
  if (e.kind == Kind::Size)
    return at.at(e.name);
  const auto a = value(e.operands[0], at), b = value(e.operands[1], at);
  if (!a || !b)
    return {};
  switch (e.kind) {
  case Kind::Add:
    return *a + *b;
  case Kind::Subtract:
    return *a - *b;
  case Kind::Multiply:
    return *a * *b;
  default:
    break;
  }
  if (*b <= 0)
    return {};
  auto quotient = *a / *b;
  while (quotient * *b > *a)
    --quotient;
  return e.kind == Kind::Divide ? quotient : *a - quotient * *b;
}
// Whether the kernel rejects the launch, or nothing if there is none.
std::optional<bool> rejects(const Kernel &kernel, const LaunchFamily &family,
                            const Sizes &at) {
  KernelLaunchSizes s;
  uint64_t threads = 1;
  for (size_t axis = 0; axis < 3; ++axis) {
    const auto n = value(family.extent[axis], at);
    if (!n || *n < 1 || *n > UINT32_MAX)
      return {};
    const auto group = kernel.group[axis];
    s.groups[axis] =
        uint32_t(family.countsThreads ? (*n + group - 1) / group : *n);
    threads *= uint64_t(s.groups[axis]) * group;
    if (threads > UINT32_MAX)
      return {};
  }
  std::vector<uint32_t> lengths, parameters;
  bool whole = true;
  for (size_t i = 0; i < family.buffers.size(); ++i) {
    const auto n = value(family.buffers[i].elements, at);
    if (!n || *n < 0 || *n > UINT32_MAX)
      return {};
    const auto bytes = uint64_t(*n) * family.buffers[i].bytes;
    const auto own = kernel.arrays[i].type.bytes();
    whole &= bytes % own == 0;
    lengths.push_back(uint32_t(bytes / own));
  }
  for (size_t i = 0; i < kernel.parameters.size(); ++i) {
    const auto n = value(family.parameters[i], at);
    const bool isSigned = kernel.parameters[i].type == Type::I32;
    if (!n || *n < (isSigned ? INT32_MIN : 0) ||
        *n > (isSigned ? int64_t(INT32_MAX) : int64_t(UINT32_MAX)))
      return {};
    parameters.push_back(uint32_t(*n));
  }
  if (!whole)
    return true;
  s.lengths = lengths, s.parameters = parameters;
  try {
    validateKernelLaunch(kernel, s);
  } catch (const std::invalid_argument &) {
    return true;
  }
  return false;
}
void families(size_t count, uint32_t seed) {
  std::atomic<size_t> proven = 0, refuted = 0, open = 0, empty = 0, missed = 0;
  parallel(count, [&](size_t i) {
    const auto own = seed + uint32_t(i);
    Random random(own);
    std::string text = "(kernel k (group ";
    for (int axis = 0; axis < 3; ++axis)
      text += std::to_string(1 + random.below(4)) + (axis < 2 ? " " : ")");
    text += std::string("(input x ") + (random.below(3) ? "u32" : "u32x2") +
            ") (output y f16) (parameter m u32) (parameter n u32)"
            " (parameter k i32)";
    for (auto rest = 1 + random.below(2); rest; --rest)
      text += "\n(requires " + random.condition(2) + ")";
    std::optional<Kernel> kernel;
    try {
      kernel = parseKernel(text + ")");
    } catch (const KernelError &) {
      return; // too large for a requirement
    }
    LaunchFamily family;
    family.countsThreads = random.below(2);
    // A few sizes are tried one by one, and the solver decides about many.
    const bool isLarge = random.below(4);
    for (const auto *name : {"a", "b"}) {
      const auto low = random.below(5);
      family.sizes[name] = {low, low + (isLarge ? 141 : random.below(12))};
    }
    for (auto &e : family.extent)
      e = random.expression(random.below(2) ? 0 : 1);
    family.buffers = {{random.expression(2), random.below(2) ? 4u : 2u},
                      {random.expression(2), 2}};
    for (int p = 0; p < 3; ++p)
      family.parameters.push_back(random.expression(2));
    const auto result = verifyKernelLaunches(*kernel, family, 500);
    const auto solved = verifyKernelLaunches(*kernel, family, 500, false);
    const auto fail = [&](const std::string &message, const Sizes &at) {
      std::string sizes;
      for (const auto &[name, n] : at)
        sizes += " " + name + " = " + std::to_string(n);
      throw std::runtime_error("family " + std::to_string(own) + ": " +
                               message + sizes + "\n" + text);
    };
    if (result.verdict == Verdict::Refuted) {
      if (rejects(*kernel, family, result.sizes) != true)
        fail("refuted, but the kernel accepts", result.sizes);
      for (const auto &[name, n] : result.sizes)
        if (n < family.sizes[name].low || n > family.sizes[name].high)
          fail("a size outside its range:", result.sizes);
      if (solved.verdict != Verdict::Unproven)
        fail("refuted, but the solver has a proof", result.sizes);
      ++refuted;
      return;
    }
    bool any = false, wrong = false;
    for (int64_t a = family.sizes["a"].low; a <= family.sizes["a"].high; ++a)
      for (int64_t b = family.sizes["b"].low; b <= family.sizes["b"].high; ++b)
        if (const auto r = rejects(*kernel, family, {{"a", a}, {"b", b}})) {
          any = true;
          if (*r && (result.verdict == Verdict::Proven ||
                     solved.verdict == Verdict::Proven))
            fail("proven, but the kernel rejects", {{"a", a}, {"b", b}});
          wrong |= *r;
        }
    if (!isLarge && result.verdict != Verdict::Proven)
      fail("open", {});
    missed += wrong;
    ++(!any ? empty : result.verdict == Verdict::Proven ? proven : open);
  });
  std::cout << "Families of launches: " << proven << " proven, " << refuted
            << " refuted, " << open << " open, of which " << missed
            << " have errors, and " << empty << " without a launch passed"
            << std::endl;
  require(proven > count / 15 && refuted > count / 4 && open < count / 10,
          "the families say little");
}
void largeFamilies() {
  const auto size = [](const char *name) {
    return SizeExpression{Kind::Size, 0, name};
  };
  const auto times = [](SizeExpression a, SizeExpression b) {
    return SizeExpression{Kind::Multiply, 0, {}, {std::move(a), std::move(b)}};
  };
  const SizeExpression one{Kind::Number, 1};
  const auto check = [&](const std::string &requirement, Verdict expected,
                         const Sizes &sizes = {}) {
    const auto kernel = parseKernel(
        "(kernel k (group 8 8 1) (input x f32) (output y f32) (parameter m "
        "u32) (parameter n u32)\n(requires " +
        requirement + "))");
    LaunchFamily family;
    family.sizes = {{"m", {1, UINT32_MAX}}, {"n", {1, UINT32_MAX}}};
    family.extent = {size("n"), size("m"), one};
    family.countsThreads = true;
    family.buffers = {{times(size("m"), size("n"))},
                      {times(size("n"), size("m"))}};
    family.parameters = {size("m"), size("n")};
    const auto result = verifyKernelLaunches(kernel, family);
    require(result.verdict == expected, requirement + ": " + result.message);
    require(result.sizes == sizes, requirement + " fails for other sizes");
    require((expected == Verdict::Proven) == result.places.empty(),
            requirement + ": the place");
  };
  check("(le (mul m n) (length x))", Verdict::Proven);
  check("(and (le (mul n m) (length y)) (le (u32 1) (min m n)))",
        Verdict::Proven);
  check("(eq (length x) (length y))", Verdict::Proven);
  check("(le (group_count 0) n)", Verdict::Proven);
  check("(le n (global_count 0))", Verdict::Proven);
  check("(lt (sub (global_count 1) m) (u32 8))", Verdict::Proven);
  check("(le n (u32 4294967288))", Verdict::Proven); // no launch is wider
  check("(lt (mul m n) (length x))", Verdict::Refuted, {{"m", 1}, {"n", 1}});
  check("(le n (u32 123456))", Verdict::Refuted, {{"m", 1}, {"n", 123457}});
  check("(ne m (u32 77777))", Verdict::Refuted, {{"m", 77777}, {"n", 1}});
  check("(le (add m n) (length x))", Verdict::Refuted, {{"m", 1}, {"n", 1}});

  // What the solver alone must and must not prove at the ends of a range. The
  // parameter is (a - 6) / 4, rounded down.
  const auto ends = [&](const std::string &requirement, bool isTrue) {
    const auto kernel =
        parseKernel("(kernel k (group 1 1 1) (output y f32) (parameter k i32)"
                    "(requires " +
                    requirement + "))");
    LaunchFamily family;
    family.sizes = {{"a", {1, 100000}}};
    family.extent = {one, one, one};
    family.buffers = {{size("a")}};
    family.parameters = {
        {Kind::Divide,
         0,
         {},
         {{Kind::Subtract, 0, {}, {size("a"), {Kind::Number, 6}}},
          {Kind::Number, 4}}}};
    require((verifyKernelLaunches(kernel, family, 5000, false).verdict ==
             Verdict::Proven) == isTrue,
            requirement + " at the end of a range");
    require((verifyKernelLaunches(kernel, family).verdict ==
             (isTrue ? Verdict::Proven : Verdict::Refuted)),
            requirement + ", also by trying sizes");
  };
  ends("(le (length y) (u32 100000))", true);
  ends("(lt (length y) (u32 100000))", false);
  ends("(le (u32 1) (length y))", true);
  ends("(lt (u32 1) (length y))", false);
  ends("(le (i32 -2) k)", true);
  ends("(lt (i32 -2) k)", false);
  ends("(le k (i32 24998))", true);
  ends("(lt k (i32 24998))", false);
}

void mutations() {
  const std::string text = R"(;@ here
(kernel k (group 4 1 1) ; (add 1 2)
  (input x f32) (output y f32) (parameter n u32)
  (requires (le (add n (u32 1)) (length x)))
  ;@ there
  (let i (global_id 0))
  (if (lt i (length y)) (then
    (var t (f32 0x0))
    (for j (u32 0) (rem i (u32 3))
      (set t (add t (load x (min j n)))))
    (store y i (select (eq n (u32 5)) t (sqrt t))))))
)";
  const auto original = parseKernel(text);
  const auto all = mutateKernel(text);
  std::set<std::string> texts, changes;
  for (const auto &m : all) {
    require(m.text != text && texts.insert(m.text).second,
            "a change is no change or not new: " + m.change);
    changes.insert(m.change);
    const auto kernel = parseKernel(m.text);
    require(kernel.requirements.size() == 1 &&
                m.text.substr(0, text.find(";@ there")) ==
                    text.substr(0, text.find(";@ there")),
            "the header has changed: " + m.change);
    require(m.place.label == "there" && m.place.line > 5 && m.place.column >= 3,
            "the place of a change: " + m.change);
  }
  require(parseKernel(all.at(0).text).body.empty() &&
              all[0].change == "all statements are missing",
          "the first one is empty");
  for (const auto *change : {"axis 0 becomes 1",
                             "axis 0 becomes 2",
                             "lt becomes le",
                             "0x0 becomes 1",
                             "0 becomes 1",
                             "rem becomes div",
                             "3 becomes 4",
                             "3 becomes 2",
                             "the set is missing",
                             "add becomes sub",
                             "min becomes max",
                             "the store is missing",
                             "eq becomes ne",
                             "5 becomes 6",
                             "5 becomes 4",
                             "sqrt is missing",
                             "the values of select are exchanged",
                             "the condition is reversed",
                             "the loop begins one later",
                             "the loop ends one earlier"})
    require(changes.contains(change), std::string("no change: ") + change);
  require(changes.size() == 21, "other changes");
  require(mutateKernel("(kernel k (group 1 1 1) (output y f32))").empty(),
          "a kernel without statements has no changes");
  std::cout << "Changes of kernels passed" << std::endl;
}
} // namespace
int main(int argc, char **argv) try {
  const auto number = [&](int i, size_t otherwise) {
    return argc > i ? size_t(std::stoul(argv[i])) : otherwise;
  };
  mutations();
  largeFamilies();
  families(number(1, 400), uint32_t(number(2, 1)));
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
