// Kernel language: known results, random expressions against Metal, rejected
// programs, and schedule errors found by the reference interpreter.
#include "src/kernel/KernelRuntime.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <iostream>
#include <numeric>
#include <random>
using namespace sconeml::kernel;
using sconeml::runtime::DeviceBuffer;
namespace {
using Words = std::vector<uint32_t>;
void require(bool ok, const std::string &message) {
  if (!ok)
    throw std::runtime_error(message);
}
uint32_t bits(float x) { return std::bit_cast<uint32_t>(x); }
float number(uint32_t x) { return std::bit_cast<float>(x); }
std::string literal(float x) {
  char text[32];
  std::snprintf(text, sizeof(text), "(f32 0x%08x)", bits(x));
  return text;
}
Words words(const std::vector<float> &x) {
  Words result;
  for (float v : x)
    result.push_back(bits(v));
  return result;
}
template <class F> std::string message(F f) {
  try {
    f();
  } catch (const std::exception &e) {
    return e.what();
  }
  return "";
}
// Runs on copies of the buffers and returns their final contents.
std::vector<Words> run(const Kernel &kernel, const std::vector<Words> &inputs,
                       Words parameters, std::array<uint32_t, 3> groups,
                       const KernelMetal *metal) {
  std::vector<std::unique_ptr<DeviceBuffer>> owned;
  std::vector<DeviceBuffer *> buffers;
  for (const auto &input : inputs) {
    owned.push_back(std::make_unique<DeviceBuffer>(input.size() * 4));
    std::ranges::copy(std::as_bytes(std::span(input)),
                      owned.back()->contents().begin());
    buffers.push_back(owned.back().get());
  }
  const KernelLaunch launch{buffers, parameters, groups};
  if (metal)
    metal->launch(launch);
  else
    runKernelCPU(kernel, launch);
  std::vector<Words> result;
  for (const auto &buffer : owned) {
    const auto contents = buffer->contents();
    Words values(contents.size() / 4);
    std::ranges::copy(contents,
                      std::as_writable_bytes(std::span(values)).begin());
    result.push_back(std::move(values));
  }
  return result;
}
struct Case {
  std::string text;
  std::vector<Words> inputs;
  Words parameters;
  std::array<uint32_t, 3> groups;
  std::vector<Words> expected;
};
void check(const Case &c, bool metal, bool unchecked = true) {
  const auto kernel = parseKernel(c.text);
  auto compare = [&](const std::vector<Words> &actual, const char *target) {
    for (size_t b = 0; b < c.expected.size(); ++b)
      for (size_t i = 0; i < c.expected[b].size(); ++i)
        require(actual[b][i] == c.expected[b][i],
                kernel.name + " on " + target + ": buffer " +
                    std::to_string(b) + "[" + std::to_string(i) +
                    "] = " + std::to_string(actual[b][i]) + ", expected " +
                    std::to_string(c.expected[b][i]));
  };
  compare(run(kernel, c.inputs, c.parameters, c.groups, nullptr), "CPU");
  if (metal)
    for (bool checked : {true, false}) {
      if (!checked && !unchecked)
        continue;
      KernelMetal compiled(kernel, checked);
      compare(run(kernel, c.inputs, c.parameters, c.groups, &compiled),
              checked ? "Metal" : "unchecked Metal");
    }
}
void known(bool metal) {
  std::mt19937 random(25);
  auto integers = [&](size_t n, uint32_t limit) {
    Words x(n);
    for (auto &v : x)
      v = random() % limit;
    return x;
  };
  { // Map over a partial last group, with a parameter and a bound check.
    std::vector<float> x, y, expected;
    for (int i = 0; i < 100; ++i) {
      x.push_back(i * 0.5f);
      y.push_back(100.0f - i);
      expected.push_back(1.5f * x[i] + y[i]);
    }
    check({"(kernel saxpy (group 32 1 1) (input x f32) (output y f32)\n"
           " (parameter a f32)\n"
           " (let i (global_id 0))\n"
           " (if (lt i (length y)) (then\n"
           "   (store y i (add (mul a (load x i)) (load y i))))))",
           {words(x), words(y)},
           {bits(1.5f)},
           {4, 1, 1},
           {words(x), words(expected)}},
          metal);
    // Without the condition, stores outside the buffer are ignored.
    check({"(kernel outside (group 32 1 1) (input x f32) (output y f32)\n"
           " (store y (global_id 0) (load x (add (global_id 0) (u32 99)))))",
           {words(x), words(y)},
           {},
           {4, 1, 1},
           {words(x),
            [&] {
              Words w(100);
              w[0] = bits(x[99]);
              return w;
            }()}},
          metal, false);
  }
  { // Tree reduction in shared memory: barrier inside a uniform loop.
    const auto x = integers(1000, 1u << 30);
    Words sums(4);
    for (size_t i = 0; i < x.size(); ++i)
      sums[i / 256] += x[i];
    check({"(kernel tree (group 256 1 1) (input x u32) (output y u32)\n"
           " (shared cells u32 256)\n"
           " (store cells (local_index) (load x (global_id 0)))\n"
           " (var stride (u32 1))\n"
           " (barrier)\n"
           " (while (test (lt stride (u32 256))) \n"
           "  (if (eq (rem (local_index) (mul stride (u32 2))) (u32 0)) (then\n"
           "    (store cells (local_index) (add (load cells (local_index))\n"
           "      (load cells (add (local_index) stride))))))\n"
           "  (barrier)\n"
           "  (set stride (mul stride (u32 2))))\n"
           " (if (eq (local_index) (u32 0)) (then\n"
           "   (store y (group_id 0) (load cells (u32 0))))))",
           {x, Words(4)},
           {},
           {4, 1, 1},
           {x, sums}},
          metal, false);
    // The same sums by subgroups and an atomic counter.
    check({"(kernel subgroups (group 256 1 1) (input x u32) (output y u32)\n"
           " (shared total u32 1)\n"
           " (if (eq (local_index) (u32 0)) (then (store total (u32 0) "
           "(u32 0))))\n"
           " (barrier)\n"
           " (let part (subgroup_sum (load x (global_id 0))))\n"
           " (let first (subgroup_min (local_index)))\n"
           " (if (eq first (local_index)) (then\n"
           "   (let old (atomic_add total (u32 0) part))))\n"
           " (barrier)\n"
           " (if (eq (local_index) (u32 0)) (then\n"
           "   (store y (group_id 0) (load total (u32 0))))))",
           {x, Words(4)},
           {},
           {4, 1, 1},
           {x, sums}},
          metal, false);
  }
  { // Histogram with atomics on a device buffer, from several groups.
    const auto x = integers(512, 10);
    Words histogram(10);
    for (auto v : x)
      ++histogram[v];
    check({"(kernel histogram (group 64 1 1) (input x u32) (output y u32)\n"
           " (let old (atomic_add y (load x (global_id 0)) (u32 1))))",
           {x, Words(10)},
           {},
           {8, 1, 1},
           {x, histogram}},
          metal);
  }
  { // Two-dimensional groups, nested loops, private memory.
    constexpr uint32_t m = 6, n = 10, k = 7;
    std::vector<float> a, b, c(m * n);
    for (uint32_t i = 0; i < m * k; ++i)
      a.push_back(float(int(random() % 9) - 4));
    for (uint32_t i = 0; i < k * n; ++i)
      b.push_back(float(int(random() % 9) - 4));
    for (uint32_t i = 0; i < m; ++i)
      for (uint32_t j = 0; j < n; ++j)
        for (uint32_t p = 0; p < k; ++p)
          c[i * n + j] += a[i * k + p] * b[p * n + j];
    check({"(kernel matmul (group 5 3 1) (input a f32) (input b f32)\n"
           " (output c f32) (parameter k u32) (parameter n u32)\n"
           " (let row (global_id 1)) (let column (global_id 0))\n"
           " (array terms f32 7)\n"
           " (for p (u32 0) (sub k (u32 1))\n"
           "  (store terms p (mul (load a (add (mul row k) p))\n"
           "                      (load b (add (mul p n) column)))))\n"
           " (var sum (f32 0x0))\n"
           " (for p (u32 0) (sub k (u32 1)) (set sum (add sum (load terms "
           "p))))\n"
           " (store c (add (mul row n) column) sum))",
           {words(a), words(b), Words(m * n)},
           {k, n},
           {2, 2, 1},
           {words(a), words(b), words(c)}},
          metal);
  }
  // Loop bounds are inclusive and signed: 0 to -1 runs nothing, and the
  // largest bound terminates.
  check({"(kernel loops (group 1 1 1) (output y u32)\n"
         " (var count (u32 0))\n"
         " (for i (u32 0) (sub (length y) (u32 4)) (set count (u32 99)))\n"
         " (for i (u32 2147483645) (u32 2147483647)\n"
         "  (set count (add count (u32 1))))\n"
         " (store y (u32 0) count)\n"
         " (for i (u32 1) (u32 2) (for j i (u32 2)\n"
         "  (store y i (add (load y i) (u32 1))))))",
         {Words(3)},
         {},
         {1, 1, 1},
         {{3, 2, 1}}},
        metal);
  // Prefix sums and lane exchange within one subgroup of four or more lanes.
  check({"(kernel lanes (group 4 1 1) (output y u32)\n"
         " (let x (add (local_index) (u32 1)))\n"
         " (let before (subgroup_prefix_sum x))\n"
         " (let last (subgroup_broadcast x (u32 3)))\n"
         " (let next (subgroup_shuffle x (xor (lane) (u32 1))))\n"
         " (let some (subgroup_any (eq x (u32 2))))\n"
         " (let every (subgroup_all (eq x (u32 2))))\n"
         " (let i (mul (local_index) (u32 4)))\n"
         " (store y i before) (store y (add i (u32 1)) last)\n"
         " (store y (add i (u32 2)) next)\n"
         " (store y (add i (u32 3)) (add (convert u32 some)\n"
         "                               (convert u32 every))))",
         {Words(16)},
         {},
         {1, 1, 1},
         {{0, 4, 2, 1, 1, 4, 1, 1, 3, 4, 4, 1, 6, 4, 3, 1}}},
        metal);
  // The Metal compiler once assumed that an inner divisor was not zero.
  check({"(kernel nested (group 4 1 1) (output y u32)\n"
         " (let i (local_index))\n"
         " (store y i (rem (u32 977) (rem (not i) (mul i (shr (u32 5) "
         "i))))))",
         {Words(4)},
         {},
         {1, 1, 1},
         {{0, 0, 0, 0}}},
        metal);
  // Total operations: every edge has a defined result.
  const auto i32 = [](int32_t v) { return uint32_t(v); };
  constexpr int32_t low = INT32_MIN;
  const std::vector<std::pair<std::string, uint32_t>> edges{
      {"(div (u32 7) (u32 0))", 0},
      {"(rem (u32 7) (u32 0))", 0},
      {"(div (i32 -7) (i32 2))", i32(-3)},
      {"(rem (i32 -7) (i32 2))", i32(-1)},
      {"(div (i32 -2147483648) (i32 -1))", i32(low)},
      {"(rem (i32 -2147483648) (i32 -1))", 0},
      {"(neg (i32 -2147483648))", i32(low)},
      {"(abs (i32 -2147483648))", i32(low)},
      {"(add (i32 2147483647) (i32 1))", i32(low)},
      {"(mul (i32 65536) (i32 65537))", 65536},
      {"(shl (u32 1) (u32 33))", 2},
      {"(shr (i32 -8) (u32 1))", i32(-4)},
      {"(shr (u32 4294967288) (u32 1))", 2147483644},
      {"(not (u32 0))", 0xffffffff},
      {"(convert i32 " + literal(-1.75f) + ")", i32(-1)},
      {"(convert i32 " + literal(3e9f) + ")", 2147483647},
      {"(convert i32 " + literal(-3e9f) + ")", i32(low)},
      {"(convert u32 " + literal(-1.0f) + ")", 0},
      {"(convert u32 " + literal(5e9f) + ")", 0xffffffff},
      {"(convert u32 " + literal(4e9f) + ")", 4000000000},
      {"(convert u32 " + literal(NAN) + ")", 0},
      {"(convert i32 " + literal(NAN) + ")", 0},
      {"(convert i32 (u32 4294967295))", 0xffffffff},
      {"(bits u32 (convert f32 (i32 16777217)))", bits(16777216.0f)},
      {"(bits u32 (convert f32 (u32 4294967295)))", bits(4294967296.0f)},
      {"(bits u32 (convert f32 (bool true)))", bits(1.0f)},
      {"(bits u32 (fma " + literal(4097) + literal(4097) + literal(-16785408) +
           "))",
       bits(1.0f)},
      {"(bits u32 (add (mul " + literal(4097) + literal(4097) + ")" +
           literal(-16785408) + "))",
       bits(0.0f)},
      {"(bits u32 (floor " + literal(-1.5f) + "))", bits(-2.0f)},
      {"(bits u32 (neg " + literal(0.0f) + "))", 0x80000000},
      {"(bits u32 (min " + literal(2) + literal(NAN) + "))", bits(2.0f)},
      {"(bits u32 (exp " + literal(1) + "))", 0x402df854},
      {"(bits u32 (log " + literal(0x1p-130f) + "))", 0xff800000},
      {"(convert u32 (lt " + literal(NAN) + literal(1) + "))", 0},
      {"(convert u32 (ne " + literal(NAN) + literal(NAN) + "))", 1},
      {"(convert u32 (xor (bool true) (bool true)))", 0},
      {"(select (and (bool true) (not (bool false))) (u32 4) (u32 5))", 4}};
  std::string text = "(kernel edges (group 1 1 1) (output y u32)\n";
  Words expected;
  for (const auto &[expression, value] : edges) {
    text += "(store y (u32 " + std::to_string(expected.size()) +
            ") (bits u32 " + expression + "))\n";
    expected.push_back(value);
  }
  check({text + ")", {Words(edges.size())}, {}, {1, 1, 1}, {expected}}, metal);
}

// Random typed expressions, identical on both backends. f32 leaves are small
// integers and quotients are avoided, so no subnormal value appears.
struct Generator {
  std::mt19937 random;
  std::string leaf(Type type) {
    switch (type) {
    case Type::Bool:
      return random() % 2 ? "(eq (load u i) (load u (u32 3)))" : "(bool true)";
    case Type::U32:
      return std::array<std::string, 5>{
          "i", "(load u i)", "(load u (add i (u32 5)))", "p",
          "(u32 " + std::to_string(random()) + ")"}[random() % 5];
    case Type::I32:
      return std::array<std::string, 4>{
          "(load s i)", "(load s (add i (u32 9)))", "(i32 -1)",
          "(i32 " + std::to_string(int32_t(random())) + ")"}[random() % 4];
    case Type::F32:
      return random() % 2 ? "(load f i)" : "(load f (add i (u32 2)))";
    }
    return "";
  }
  std::string make(Type type, int depth) {
    if (depth == 0 || random() % 6 == 0)
      return leaf(type);
    auto of = [&](Type t) { return " " + make(t, depth - 1); };
    auto any = [&] {
      return std::array{Type::U32, Type::I32, Type::F32}[random() % 3];
    };
    if (random() % 8 == 0)
      return "(select" + of(Type::Bool) + of(type) + of(type) + ")";
    if (type == Type::Bool) {
      const auto operand = any();
      switch (random() % 3) {
      case 0:
        return "(not" + of(Type::Bool) + ")";
      case 1:
        return std::string("(") +
               std::array{"and", "or", "xor", "eq", "ne"}[random() % 5] +
               of(Type::Bool) + of(Type::Bool) + ")";
      default:
        return std::string("(") +
               std::array{"lt", "le", "eq", "ne"}[random() % 4] + of(operand) +
               of(operand) + ")";
      }
    }
    if (type == Type::F32)
      switch (random() % 5) {
      case 0:
        return "(convert f32" + of(any()) + ")";
      case 1:
        return std::string("(") +
               std::array{"abs", "neg", "floor"}[random() % 3] + of(type) + ")";
      case 2:
        return "(fma" + of(type) + of(type) + of(type) + ")";
      default:
        return std::string("(") +
               std::array{"add", "sub", "mul", "min", "max"}[random() % 5] +
               of(type) + of(type) + ")";
      }
    switch (random() % 6) {
    case 0:
      return std::string("(convert ") + (type == Type::U32 ? "u32" : "i32") +
             of(any()) + ")";
    case 1:
      return std::string("(") + std::array{"shl", "shr"}[random() % 2] +
             of(type) + of(Type::U32) + ")";
    case 2:
      return type == Type::I32
                 ? std::string("(") + (random() % 2 ? "neg" : "abs") +
                       of(type) + ")"
                 : "(not" + of(type) + ")";
    default:
      return std::string("(") +
             std::array{"add", "sub", "mul", "div", "rem",
                        "min", "max", "and", "or",  "xor"}[random() % 10] +
             of(type) + of(type) + ")";
    }
  }
};
void fuzz(bool metal, int kernels) {
  Generator g{std::mt19937(2525)};
  constexpr size_t n = 48, results = 12;
  for (int round = 0; round < kernels; ++round) {
    Words u(n), s(n), f(n);
    for (size_t i = 0; i < n; ++i) {
      u[i] = i % 3 ? g.random() : g.random() % 8;
      s[i] = i % 3 ? g.random() : uint32_t(int32_t(g.random() % 8) - 4);
      f[i] = bits(float(int(g.random() % 2001) - 1000));
    }
    std::string text = "(kernel random (group 16 1 1) (input u u32) (input s "
                       "i32) (input f f32) (output y u32) (parameter p u32)\n"
                       "(let i (global_id 0))\n";
    std::vector<Type> types;
    for (size_t r = 0; r < results; ++r) {
      types.push_back(
          std::array{Type::U32, Type::I32, Type::F32, Type::Bool}[r % 4]);
      const auto expression = g.make(types.back(), 5);
      text += "(store y (add (mul i (u32 12)) (u32 " + std::to_string(r) +
              ")) " +
              (types.back() == Type::Bool ? "(convert u32 " : "(bits u32 ") +
              expression + "))\n";
    }
    const auto kernel = parseKernel(text + ")");
    const std::vector<Words> inputs{u, s, f, Words(n * results)};
    const Words parameters{uint32_t(g.random())};
    const auto cpu = run(kernel, inputs, parameters, {3, 1, 1}, nullptr)[3];
    if (!metal)
      continue;
    KernelMetal compiled(kernel);
    const auto gpu = run(kernel, inputs, parameters, {3, 1, 1}, &compiled)[3];
    for (size_t i = 0; i < cpu.size(); ++i)
      if (cpu[i] != gpu[i] &&
          !(types[i % results] == Type::F32 && std::isnan(number(cpu[i])) &&
            std::isnan(number(gpu[i]))))
        throw std::runtime_error("random kernel result " + std::to_string(i) +
                                 ": CPU " + std::to_string(cpu[i]) +
                                 ", Metal " + std::to_string(gpu[i]) + "\n" +
                                 text);
  }
}
// Checks disappear exactly where the index cannot leave the array.
void boundsChecks() {
  const std::vector<std::pair<std::string, bool>> indices{
      {"(local_index)", false},
      {"(add (local_index) (u32 1))", true},
      {"(add (mul (local_id 1) (u32 4)) (local_id 0))", false},
      {"(add (mul (local_id 0) (u32 4)) (local_id 1))", true},
      {"(sub (local_index) (u32 0))", true},
      {"(rem p (u32 8))", false},
      {"(rem p (u32 9))", true},
      {"(rem p p)", true},
      {"(rem (local_index) p)", false},
      {"(and p (u32 7))", false},
      {"(min p (u32 7))", false},
      {"(max p (u32 7))", true},
      {"(shr (local_id 0) p)", false},
      {"(shr p (u32 29))", false},
      {"(shr p (u32 28))", true},
      {"(div p (u32 536870912))", false},
      {"(div p (u32 0))", true},
      {"(select (eq p (u32 1)) (u32 7) (local_index))", false},
      {"(select (eq p (u32 1)) (u32 8) (local_index))", true},
      {"(mul (add (local_index) (u32 1)) (u32 4294967295))", true},
      {"(convert u32 (eq p (u32 1)))", false},
      {"(convert u32 (i32 1))", true},
      {"i", false},
      {"(add i (u32 1))", true},
      {"j", true},
      {"known", false},
      {"unknown", true}};
  for (const auto &[index, guarded] : indices)
    for (const std::string &access :
         {"(store s " + index + " p)", "(let r (load s " + index + "))",
          "(let r (atomic_add s " + index + " p))"}) {
      const auto source =
          exportKernelMetal(
              parseKernel("(kernel k (group 4 2 1) (parameter p u32) (shared s "
                          "u32 8)\n(let known (local_index)) (var unknown "
                          "(u32 0))\n(for i (u32 0) (u32 7) (for j (u32 0) p " +
                          access + ")))"))
              .source;
      const auto body = source.substr(source.find("kernel void"));
      require((body.find("k_load") != std::string::npos ||
               body.find("k_store") != std::string::npos ||
               body.find("if (v") != std::string::npos) == guarded,
              (guarded ? "missing check: " : "needless check: ") + access);
    }
}
void rejected() {
  const std::string head = "(kernel k (group 8 1 1) (input x f32) (output y "
                           "u32) (shared s u32 8) (parameter p u32)\n";
  // Program body, and part of the diagnostic.
  const std::vector<std::pair<std::string, std::string>> bodies{
      {"(store y (u32 0) (load x (u32 0)))", "kernel 2:18: expected u32"},
      {"(store x (u32 0) (f32 0x0))", "read-only"},
      {"(let a (add (u32 1) (i32 1)))", "expected u32, found i32"},
      {"(let a (add (u32 1)))", "add expects 2 operands"},
      {"(let a b)", "unknown name b"},
      {"(let a x)", "an array is not a value"},
      {"(let a (load p (u32 0)))", "expected an array"},
      {"(let p (u32 1))", "duplicate name p"},
      {"(let a (u32 1)) (set a (u32 2))", "mutable variable"},
      {"(let a (u32 -1))", "expected a u32 value"},
      {"(let a (u32 4294967296))", "expected a u32 value"},
      {"(let a (f32 1.0))", "binary32 bits"},
      {"(let a (global_id 3))", "axis must be"},
      {"(let a (rem (f32 0x0) (f32 0x0)))", "rem is not defined for f32"},
      {"(let a (neg (u32 1)))", "neg is not defined for u32"},
      {"(let a (lt (bool true) (bool true)))", "lt is not defined for bool"},
      {"(let a (sqrt (u32 1)))", "sqrt is not defined for u32"},
      {"(let a (add (u32 1) (subgroup_sum p)))", "whole value of a let"},
      {"(store y (u32 0) (atomic_add y (u32 0) p))", "whole value of a let"},
      {"(let a (atomic_add x (u32 0) (f32 0x0)))", "atomics need"},
      {"(let a (subgroup_broadcast p p))", "must be a literal"},
      {"(if (bool true) (then (let a p))) (let b a)", "unknown name a"},
      {"(if p (then))", "expected bool"},
      {"(array t u32 0)", "array size"},
      {"(launch)", "expected a statement"},
      {"(let a (what p))", "unknown operation what"},
      {"(let a p", "missing )"},
      {"\n;@ demo.ml:7:3\n(let a (add p\n q))", "kernel demo.ml:7:3: unknown"},
      {";@ a.ml:1:1\n(let a p)\n;@ b.ml:2:2\n(if (lt (lane) p) (then "
       "(barrier)))",
       "kernel b.ml:2:2: a barrier"},
      {"(let a p)))", "unexpected text"},
      // Barriers need uniform control flow.
      {"(if (eq (local_index) (u32 0)) (then (barrier)))", "every thread"},
      {"(for i (u32 0) (lane) (barrier))", "every thread"},
      {"(if (eq (load y (u32 0)) p) (then (storage_barrier)))", "every thread"},
      {"(var a p) (if (eq (local_index) p) (then (set a (u32 0))))\n"
       "(if (eq a p) (then (barrier)))",
       "every thread"},
      {"(var a p) (var b p) (while (test (lt b (u32 9))) (barrier)\n"
       " (set b a) (set a (local_index)))",
       "every thread"}};
  for (const auto &[body, expected] : bodies) {
    const auto text = message([&] { parseKernel(head + body + ")"); });
    require(text.find(expected) != std::string::npos,
            body + " reported: " + (text.empty() ? "nothing" : text));
  }
  for (const auto &[text, expected] :
       std::vector<std::pair<std::string, std::string>>{
           {"", "unexpected end"},
           {"(kernel k)", "group size"},
           {"(kernel k (group 0 1 1))", "between 1 and 1024"},
           {"(kernel k (group 64 64 1))", "at most 1024"},
           {"(kernel k (group 1 1 1) (subgroup 12))", "power of two"},
           {"(kernel k (group 1 1 1) (shared s u32 1) (input x u32))",
            "must precede"},
           {std::string(1000, '('), "too deeply"}})
    require(message([&] { parseKernel(text); }).find(expected) !=
                std::string::npos,
            "accepted or misreported: " + text.substr(0, 40));
  // Uniform values may control barriers.
  parseKernel(head + "(var a p) (let q (convert u32 (load x (group_id 0))))\n"
                     "(while (test (lt a q)) (barrier) (set a (add a a)))\n"
                     "(for i (u32 0) q (if (eq i a) (then (barrier)))))");
}
void schedules() {
  const std::string head =
      "(kernel k (group 4 1 1) (output y u32) (shared s u32 4)\n"
      "(let i (local_index))\n";
  const std::vector<std::pair<std::string, std::string>> bodies{
      {"(store y (u32 0) i)", "data race on y[0]"},
      {"(store y (group_id 0) i)", "data race on y[0]"},
      {"(store s i i) (store y (add (mul (group_id 0) (u32 4)) i)\n"
       " (load s (xor i (u32 1))))",
       "data race on s["},
      {"(if (eq i (u32 0)) (then (store y (u32 1) i)))", "data race on y[1]"},
      {"(let a (atomic_add y (u32 0) i)) (let b (load y (u32 0)))",
       "data race on y[0]"},
      // A group barrier does not order device memory.
      {"(if (eq (global_id 0) (u32 0)) (then (store y (u32 0) i))) (barrier)\n"
       "(if (eq (global_id 0) (u32 1)) (then (store y (u32 0) i)))",
       "data race on y[0]"},
      {"(store y (global_id 0) (load s i))", "read of undefined s[0]"},
      {"(while (test (bool true)))", "loop limit"},
      {"\n;@ race.ml:9:1\n(store y (u32 0) i)",
       "kernel k race.ml:9:1: thread (1,0,0) of group (0,0,0): data race"},
      {"(if (eq i (u32 1)) (then (let a (subgroup_broadcast i (u32 0)))))",
       "inactive lane"}};
  for (const auto &[body, expected] : bodies) {
    const auto kernel = parseKernel(head + body + ")");
    const auto text =
        message([&] { run(kernel, {Words(8)}, {}, {2, 1, 1}, nullptr); });
    require(text.find(expected) != std::string::npos,
            body + " reported: " + (text.empty() ? "nothing" : text));
  }
  // A branch that is not taken does not read.
  const auto lazy = parseKernel(
      head + "(if (eq i (u32 0)) (then (store s i i)))\n"
             "(store y (global_id 0) (select (eq i (u32 0)) (load s i) i))\n"
             "(let a (and (eq i (u32 0)) (eq (load s i) i))))");
  require(run(lazy, {Words(8)}, {}, {2, 1, 1}, nullptr)[0] ==
              Words{0, 1, 2, 3, 0, 1, 2, 3},
          "lazy selection");
  const auto ordered = parseKernel(
      head + "(if (eq (global_id 0) (u32 0)) (then (store y (u32 0) (u32 7))))"
             "(storage_barrier)"
             "(if (eq (global_id 0) (u32 1)) (then (store y (u32 0)"
             " (add (load y (u32 0)) (u32 1))))))");
  require(run(ordered, {Words(8)}, {}, {2, 1, 1}, nullptr)[0][0] == 8,
          "storage barrier");
}
void launches(bool metal) {
  const auto kernel =
      parseKernel("(kernel k (group 8 1 1) (input x u32) (output y u32) "
                  "(parameter p u32) (store y (global_id 0) p))");
  DeviceBuffer a(32), b(32), odd(6);
  std::vector<uint32_t> p{1};
  using Buffers = std::vector<DeviceBuffer *>;
  auto launch = [&](Buffers buffers, std::vector<uint32_t> parameters,
                    std::array<uint32_t, 3> groups) {
    return message([&] {
      runKernelCPU(kernel, {buffers, parameters, groups});
      if (metal)
        KernelMetal(kernel).launch({buffers, parameters, groups});
    });
  };
  require(launch({&a, &b}, p, {1, 1, 1}).empty(), "valid launch");
  require(launch({&a, &b}, p, {0, 9, 9}).empty(), "empty launch");
  for (const auto &text :
       {launch({&a}, p, {1, 1, 1}), launch({&a, &b}, {}, {1, 1, 1}),
        launch({&a, &a}, p, {1, 1, 1}), launch({&a, nullptr}, p, {1, 1, 1}),
        launch({&a, &odd}, p, {1, 1, 1}),
        launch({&a, &b}, p, {65536, 65536, 1})})
    require(!text.empty(), "accepted invalid launch");
}
} // namespace
int main(int argc, char **argv) {
  try {
    const bool strict =
        argc == 2 && std::string_view(argv[1]) == "--require-metal";
    require(argc == 1 || strict, "kernel contracts [--require-metal]");
    const bool metal = sconeml::runtime::deviceAvailable();
    require(metal || !strict, "real Metal required");
    rejected();
    boundsChecks();
    schedules();
    launches(metal);
    known(metal);
    fuzz(metal, 60);
    std::cout << "Kernels: known results, random expressions, diagnostics, "
                 "race detection and launches passed; Metal="
              << metal << '\n';
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
