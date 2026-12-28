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

// f16 values, vectors, their arrays, and exchange between threads.
void vectors(bool metal) {
  // Halves in pairs: 1, 2 and the smallest subnormal, 0.
  const Words pairs{0x40003c00, 0x00000001};
  check({"(kernel layout (group 2 1 1) (input x f16x2) (input h f16)\n"
         " (input f f32x4) (output y f16x2) (output z u32x4)\n"
         " (let i (local_index))\n"
         " (store y (add i (u32 1)) (load x i))\n"
         " (store z i (vector u32x4 (length x) (length h) (length f)\n"
         "   (bits u32 (component (load f (u32 0)) 3))))\n"
         " (store z (add i (u32 2)) (bits u32x4 (load f i))))",
         {pairs, pairs, words({1, 2, 3, 4}), Words(3), Words(16)},
         {},
         {1, 1, 1},
         {pairs,
          pairs,
          words({1, 2, 3, 4}),
          {0, pairs[0], pairs[1]},
          {2, 4, 1, bits(4), 2, 4, 1, bits(4), bits(1), bits(2), bits(3),
           bits(4), 0, 0, 0, 0}}},
        metal, false);
  // A shared and a private vector array, barriers and a guarded index.
  check({"(kernel arrays (group 4 1 1) (output y f16x4) (shared s f16x4 4)\n"
         " (let i (local_index))\n"
         " (array t i32x2 3)\n"
         " (store t (u32 1) (vector i32x2 (convert i32 i) (i32 -1)))\n"
         " (store s i (convert f16x4 (vector u32x4 i (u32 7) (u32 8)\n"
         "   (convert u32 (component (load t (u32 1)) 0)))))\n"
         " (store s (add i (u32 4)) (vector f16x4 (f16 0x7e00)))\n"
         " (barrier)\n"
         " (store y i (add (load s (xor i (u32 1)))\n"
         "   (add (load s (add i (u32 4)))\n"
         "        (vector f16x4 (convert f16 (component (load t i) 1)))))))",
         {Words(8)},
         {},
         {1, 1, 1},
         {{// (i xor 1, 7, 8, i xor 1), minus 1 for thread 1
           0x47003c00, 0x3c004800, 0x4600bc00, 0xbc004700, 0x47004200,
           0x42004800, 0x47004000, 0x40004800}}},
        metal, false);
  // Over the four threads: i, i + 1 in an integer vector, i in f16.
  check({"(kernel across (group 4 1 1) (output y u32x2)\n"
         " (let i (local_index))\n"
         " (let v (vector u32x2 i (add i (u32 1))))\n"
         " (let h (vector f16x2 (convert f16 i)))\n"
         " (let sum (subgroup_sum v)) (let before (subgroup_prefix_sum v))\n"
         " (let most (subgroup_max h)) (let least (subgroup_min v))\n"
         " (let first (subgroup_broadcast h (u32 1)))\n"
         " (let other (subgroup_shuffle v (xor (lane) (u32 3))))\n"
         " (let n (mul i (u32 6)))\n"
         " (store y n sum) (store y (add n (u32 1)) before)\n"
         " (store y (add n (u32 2)) (convert u32x2 most))\n"
         " (store y (add n (u32 3)) least)\n"
         " (store y (add n (u32 4)) (convert u32x2 first))\n"
         " (store y (add n (u32 5)) other))",
         {Words(48)},
         {},
         {1, 1, 1},
         {{6, 10, 0, 0, 3, 3, 0, 1, 1, 1, 3, 4, //
           6, 10, 0, 1, 3, 3, 0, 1, 1, 1, 2, 3, //
           6, 10, 1, 3, 3, 3, 0, 1, 1, 1, 1, 2, //
           6, 10, 3, 6, 3, 3, 0, 1, 1, 1, 0, 1}}},
        metal);
  // Neighbours from an input, shared and private memory at any index.
  check({"(kernel neighbours (group 4 1 1) (input x f16) (output y u32)\n"
         " (shared s u32 6) (array t i32 5)\n"
         " (let i (local_index))\n"
         " (store s i (add i (u32 10))) (barrier)\n"
         " (for j (u32 0) (u32 4) (store t j (convert i32 (mul i j))))\n"
         " (let a (bits u32x2 (load x (add i (u32 1)) 4)))\n"
         " (let b (load s (rem i (u32 3)) 2)) (let c (load t (u32 1) 4))\n"
         " (let n (mul i (u32 5)))\n"
         " (store y n (component a 0))\n"
         " (store y (add n (u32 1)) (component a 1))\n"
         " (store y (add n (u32 2)) (component b 0))\n"
         " (store y (add n (u32 3)) (component b 1))\n"
         " (store y (add n (u32 4)) (bits u32 (component c 3))))",
         {{0x20001, 0x40003, 0x60005, 0x80007}, Words(20)},
         {},
         {1, 1, 1},
         {{0x20001, 0x40003, 0x60005, 0x80007},
          {0x30002, 0x50004, 10, 11, 0, 0x40003, 0x60005, 11, 12, 4,
           0x50004, 0x70006, 12, 13, 8, 0x60005, 0x80007, 10, 11, 12}}},
        metal);
  // Beyond the end, checked loads give zeros, also where the index wraps.
  check({"(kernel beyond (group 4 1 1) (input x u32) (output y u32x4)\n"
         " (let i (local_index))\n"
         " (store y i (load x (mul (sub i (u32 1)) (u32 2)) 4)))",
         {{1, 2, 3, 4, 5}, Words(16)},
         {},
         {1, 1, 1},
         {{1, 2, 3, 4, 5}, {0, 0, 1, 2, 1, 2, 3, 4, 3, 4, 5, 0, 5, 0, 0, 0}}},
        metal, false);
  // Components are compared and selected one by one.
  check({"(kernel masks (group 4 1 1) (input x f32) (output y u32x4)\n"
         " (let i (local_index))\n"
         " (let a (load x (u32 0) 4)) (let b (load x (u32 4) 4))\n"
         " (let one (vector u32x4 (u32 1))) (let zero (vector u32x4 (u32 "
         "0)))\n"
         " (store y i (select (eq i (u32 0)) (select (lt a b) one zero)\n"
         "  (select (eq i (u32 1)) (select (le a b) one zero)\n"
         "   (select (eq i (u32 2)) (bits u32x4 (select (ne a b) a b))\n"
         "    (vector u32x4 (convert u32 (component (eq a b) 1)))))))"
         " (let h (vector i32x2 (i32 -1) (i32 1)))\n"
         " (let u (bits u32x2 h)) (let zeros (vector u32x2 (u32 0)))\n"
         " (store y (add i (u32 4)) (vector u32x4\n"
         "  (component (select (lt h (bits i32x2 zeros)) u zeros) 0)\n"
         "  (component (select (lt h (bits i32x2 zeros)) u zeros) 1)\n"
         "  (component (select (lt u zeros) zeros u) 0)\n"
         "  (component (select (lt zeros u) zeros u) 1))))",
         {words({1, -0.0f, NAN, 3, 2, 0, NAN, 2}), Words(32)},
         {},
         {1, 1, 1},
         {words({1, -0.0f, NAN, 3, 2, 0, NAN, 2}),
          {1,          0, 0,          0,       1,          1, 0,          0,
           bits(1),    0, bits(NAN),  bits(3), 1,          1, 1,          1,
           UINT32_MAX, 0, UINT32_MAX, 0,       UINT32_MAX, 0, UINT32_MAX, 0,
           UINT32_MAX, 0, UINT32_MAX, 0,       UINT32_MAX, 0, UINT32_MAX, 0}}},
        metal);
  // Loops whose last value is one less than a bound, small and large.
  check({"(kernel turns (group 1 1 1) (output y u32) (parameter p u32)\n"
         " (var a (u32 0)) (var b (u32 0)) (var c (u32 0)) (var d (u32 0))\n"
         " (for i (u32 0) (sub (and p (u32 3)) (u32 1)) (set a (add a (u32 "
         "1))))\n"
         " (for i (u32 0) (sub (rem p (u32 4)) (u32 2)) (set b (add b (u32 "
         "1))))\n"
         " (for i (u32 2) (sub (min p (u32 6)) (u32 1)) (set c (add c i)))\n"
         " (for i (sub p (u32 8)) (sub p (u32 5)) (set d (add d (u32 1))))\n"
         " (store y (u32 0) a) (store y (u32 1) b)\n"
         " (store y (u32 2) c) (store y (u32 3) d))",
         {Words(4)},
         {4},
         {1, 1, 1},
         {{0, 0, 5, 4}}},
        metal);
  const std::vector<std::pair<std::string, uint32_t>> edges{
      // Rounded once, to even: 1 + 2^-11, and with a bit below the f32 range.
      {"(bits u32 (vector f16x2 (convert f16 " + literal(0x1.002p0f) +
           ") (convert f16 " + literal(0x1.002002p0f) + ")))",
       0x3c013c00},
      {"(bits u32 (vector f16x2 (convert f16 (i32 65519)) (convert f16 (u32 "
       "65520))))",
       0x7c007bff},
      {"(bits u32 (vector f16x2 (convert f16 (u32 4294967295)) (convert f16 "
       "(bool true))))",
       0x3c007c00},
      {"(bits u32 (vector f16x2 (convert f16 " + literal(0x1p-25f) +
           ") (convert f16 " + literal(-0x1.8p-25f) + ")))",
       0x80010000},
      {"(convert u32 (f16 0x7e00))", 0},
      {"(convert i32 (f16 0xfc00))", 0x80000000},
      {"(convert u32 (f16 0x7bff))", 65504},
      {"(bits u32 (convert f32 (f16 0x0001)))", bits(0x1p-24f)},
      // 2^-14 / 2 is subnormal and kept; 65504 + 16 overflows.
      {"(bits u32 (mul (vector f16x2 (f16 0x0400)) (bits f16x2 (u32 "
       "939538432))))",
       0x02000200},
      {"(bits u32 (vector f16x2 (add (f16 0x7bff) (f16 0x4c00)) (exp (f16 "
       "0x3c00))))",
       0x41707c00},
      {"(component (bits u32x2 (vector f16x4 (f16 0x1) (f16 0x2) (f16 0x3) "
       "(f16 0x4))) 1)",
       0x00040003},
      {"(component (shl (vector u32x4 (u32 1) (u32 2) (u32 3) (u32 4)) (u32 "
       "33)) 2)",
       6},
      {"(component (div (vector i32x2 (i32 7) (i32 -2147483648)) (vector "
       "i32x2 (i32 0) (i32 -1))) 1)",
       0x80000000},
      {"(component (div (vector i32x2 (i32 7) (i32 1)) (vector i32x2 (i32 0) "
       "(i32 -1))) 0)",
       0},
      {"(component (min (vector f32x2 " + literal(2) + ") (vector f32x2 " +
           literal(NAN) + literal(1) + ")) 0)",
       bits(2)}};
  std::string text = "(kernel edges (group 1 1 1) (output y u32)\n";
  Words expected;
  for (const auto &[expression, value] : edges) {
    text += "(store y (u32 " + std::to_string(expected.size()) +
            ") (bits u32 " + expression + "))\n";
    expected.push_back(value);
  }
  check({text + ")", {Words(edges.size())}, {}, {1, 1, 1}, {expected}}, metal);
}

// Programs for which the Metal compiler gave other results than the operations
// specify, before the exported source avoided it.
void compilerDefects(bool metal) {
  // Rounding of an integer parameter that is also used unrounded.
  check({"(kernel rounded (group 1 1 1) (output y f32) (parameter n u32)\n"
         " (parameter m i32)\n"
         " (let x (convert f32 n))\n"
         " (let v (convert f32x2 (vector i32x2 m (i32 7))))\n"
         " (store y (u32 0) (convert f32 (convert f16 x)))\n"
         " (store y (u32 1) x)\n"
         " (store y (u32 2) (component (convert f32x2 (convert f16x2 v)) 0))\n"
         " (store y (u32 3) (component v 0))\n"
         " (store y (u32 4) (convert f32 (convert f16 n)))\n"
         " (store y (u32 5) (convert f32 (convert f16 m))))",
         {Words(6)},
         {45000 + 1, uint32_t(-226946082)},
         {1, 1, 1},
         {words({44992, 45001, -INFINITY, -226946082.0f, 44992, -INFINITY})}},
        metal);
  // Saturation of an infinite f16 value, and its way back.
  check({"(kernel saturated (group 4 1 1) (input x f16x2) (output y i32x2)\n"
         " (output z f16x2) (output w u32x2)\n"
         " (let i (local_index)) (let v (load x i))\n"
         " (let q (mul v v)) (let n (convert i32x2 (fma v q v)))\n"
         " (store y i n) (store z i (convert f16x2 n))\n"
         " (store w i (convert u32x2 (mul v q))))",
         // (256, -256), (1, -1), (inf, -inf), (NaN, 40)
         {{0xdc005c00, 0xbc003c00, 0xfc007c00, 0x51007e00},
          Words(8),
          Words(4),
          Words(8)},
         {},
         {1, 1, 1},
         {{0xdc005c00, 0xbc003c00, 0xfc007c00, 0x51007e00},
          {0x7fffffff, 0x80000000, 2, uint32_t(-2), 0x7fffffff, 0x80000000, 0,
           64032},
          {0xfc007c00, 0xc0004000, 0xfc007c00, 0x7bd10000},
          {0xffffffff, 0, 1, 0, 0xffffffff, 0, 0, 64000}}},
        metal);
  // Division by a quotient of zero, in vectors.
  const Words a{6, 8, 0xffffffef, 90}, b{0, 7, 0, 60}, c{0, 9, 5, 20};
  check({"(kernel quotients (group 4 1 1) (input a u32) (input b u32)\n"
         " (input c u32) (output y u32x2) (output z i32x2)\n"
         " (let i (local_index))\n"
         " (let v (vector u32x2 (load a i) (load b i)))\n"
         " (let q (div (vector u32x2 (load b i) (load c i))\n"
         "   (vector u32x2 (load c i) (load a i))))\n"
         " (store y i (div v q))\n"
         " (store z i (div (bits i32x2 v) (sub (bits i32x2 q) (vector i32x2 "
         "(i32 1))))))",
         {a, b, c, Words(8), Words(8)},
         {},
         {1, 1, 1},
         {a,
          b,
          c,
          {0, 0, 0, 7, 0, 0, 30, 0},
          {uint32_t(-6), 0, uint32_t(-8), 0, 17, 0, 45, uint32_t(-60)}}},
        metal);
}

// Every f16 value as an operand, subnormal ones included, gives equal bits on
// both backends.
void halves(bool metal) {
  constexpr uint32_t n = 1 << 16;
  Words x(n);
  std::mt19937 random(16);
  for (uint32_t i = 0; i < n; ++i) {
    // Second and third operands, half of them near the first in magnitude.
    const uint32_t near = (i & 0x7c00) | (random() & 0x83ff),
                   other = i % 2 ? near : random() & 0xffff;
    x[i] = other | (random() & 0xffff) << 16;
  }
  const std::vector<std::string> results{
      "(add a b)",     "(sub a b)",
      "(mul a b)",     "(div a b)",
      "(fma a b c)",   "(add (mul a b) c)",
      "(min a b)",     "(max a b)",
      "(abs a)",       "(neg a)",
      "(floor a)",     "(sqrt a)",
      "(exp a)",       "(log a)",
      "(tanh a)",      "(convert f16 (convert f32 a))",
      "(minimum a b)", "(maximum a b)"};
  const auto count = results.size();
  std::string text =
      "(kernel halves (group 64 1 1) (input x f16x2) (output y f32)\n"
      "(let i (global_id 0))\n"
      "(let a (component (bits f16x2 i) 0))\n"
      "(let p (load x i)) (let b (component p 0)) (let c (component p 1))\n";
  for (size_t r = 0; r < results.size(); ++r)
    text += "(store y (add (mul i (u32 " + std::to_string(count) + ")) (u32 " +
            std::to_string(r) + ")) (convert f32 " + results[r] + "))\n";
  const auto kernel = parseKernel(text + ")");
  const std::vector<Words> inputs{x, Words(size_t(n) * count)};
  const auto cpu = run(kernel, inputs, {}, {n / 64, 1, 1}, nullptr)[1];
  // The host rounds the same operations by itself.
  auto half = [](uint32_t v) {
    return double(std::bit_cast<_Float16>(uint16_t(v)));
  };
  for (uint32_t i = 0; i < n; ++i) {
    const double product = half(i) * half(x[i]);
    const float expected = float(_Float16(product)),
                actual = number(cpu[count * i + 2]);
    require((std::isnan(expected) && std::isnan(actual)) || expected == actual,
            "f16 product " + std::to_string(i));
  }
  if (!metal)
    return;
  KernelMetal compiled(kernel);
  const auto gpu = run(kernel, inputs, {}, {n / 64, 1, 1}, &compiled)[1];
  for (size_t i = 0; i < cpu.size(); ++i)
    require(cpu[i] == gpu[i] ||
                (std::isnan(number(cpu[i])) && std::isnan(number(gpu[i]))),
            results[i % count] + " of f16 " + std::to_string(i / count) +
                ": CPU " + std::to_string(cpu[i]) + ", Metal " +
                std::to_string(gpu[i]));
}

// The extrema of tensor programs, of numbers and of vectors: -0 is less than
// +0, a NaN gives a NaN, and subnormal numbers count as zeros.
void orderedExtrema(bool metal) {
  const Words special{
      0,          0x80000000, 1,          0x80000001, 0x007fffff, 0x807fffff,
      0x00800000, 0x80800000, 0x3f800000, 0xbf800000, 0x3f800001, 0xbf800001,
      0x7f7fffff, 0xff7fffff, 0x7f800000, 0xff800000, 0x7fc00000, 0xffc00000,
      0x7f800001, 0xff800001, 0x7fffffff, 0xffffffff};
  Words a, b;
  for (auto x : special)
    for (auto y : special)
      a.push_back(x), b.push_back(y);
  std::mt19937 random(8);
  while (a.size() < 4096) {
    const uint32_t x = random();
    a.push_back(x);
    b.push_back(random() % 2 ? uint32_t(random()) : x ^ (1u << random() % 32));
  }
  const auto n = uint32_t(a.size());
  const auto kernel = parseKernel(
      "(kernel extrema (group 64 1 1) (input a u32) (input b u32)\n"
      " (output f u32) (output v u32) (output s u32) (output w u32)\n"
      " (let i (global_id 0)) (let j (mul i (u32 2)))\n"
      " (let k (add j (u32 1))) (let x (load a i)) (let y (load b i))\n"
      " (store f j (bits u32 (minimum (bits f32 x) (bits f32 y))))\n"
      " (store f k (bits u32 (maximum (bits f32 x) (bits f32 y))))\n"
      " (let q (div i (u32 4))) (let c (rem i (u32 4)))\n"
      " (let p (load a (mul q (u32 4)) 4)) (let r (load b (mul q (u32 4)) 4))\n"
      " (let lo (bits u32x4 (minimum (bits f32x4 p) (bits f32x4 r))))\n"
      " (let hi (bits u32x4 (maximum (bits f32x4 p) (bits f32x4 r))))\n"
      " (if (eq c (u32 0)) (then\n"
      "  (let o (mul i (u32 2)))\n"
      "  (store v o (component lo 0)) (store v (add o (u32 1)) (component hi "
      "0))\n"
      "  (store v (add o (u32 2)) (component lo 1))\n"
      "  (store v (add o (u32 3)) (component hi 1))\n"
      "  (store v (add o (u32 4)) (component lo 2))\n"
      "  (store v (add o (u32 5)) (component hi 2))\n"
      "  (store v (add o (u32 6)) (component lo 3))\n"
      "  (store v (add o (u32 7)) (component hi 3))))\n"
      " (store s j (bits u32 (minimum (bits i32 x) (bits i32 y))))\n"
      " (store s k (bits u32 (maximum (bits i32 x) (bits i32 y))))\n"
      " (store w j (minimum x y)) (store w k (maximum x y)))");
  const auto isNaN = [](uint32_t x) { return (x & 0x7fffffff) > 0x7f800000; };
  const auto compare = [&](const std::vector<Words> &got, const char *target) {
    for (uint32_t i = 0; i < n; ++i)
      for (const bool greatest : {false, true}) {
        const auto at = 2 * i + greatest;
        const auto what = std::string(greatest ? "maximum" : "minimum") +
                          " of pair " + std::to_string(i) + " on " + target;
        const auto flushed = [](uint32_t x) {
          return x & 0x7f800000 ? x : x & 0x80000000;
        };
        const auto x = flushed(a[i]), y = flushed(b[i]);
        for (const size_t array : {2, 3}) {
          const auto bits = got[array][at];
          if (isNaN(x) || isNaN(y)) {
            require(isNaN(bits), what + " is no NaN");
            continue;
          }
          const float p = number(x), q = number(y);
          const bool first =
              p == q ? (x >> 31) >= (y >> 31) : p < q; // x is not greater
          require(bits == (first == greatest ? y : x), what);
        }
        const auto s = int32_t(a[i]), t = int32_t(b[i]);
        require(int32_t(got[4][at]) ==
                    (greatest ? std::max(s, t) : std::min(s, t)),
                what + " of i32");
        require(got[5][at] ==
                    (greatest ? std::max(a[i], b[i]) : std::min(a[i], b[i])),
                what + " of u32");
      }
  };
  const std::vector<Words> inputs{
      a, b, Words(2 * n), Words(2 * n), Words(2 * n), Words(2 * n)};
  compare(run(kernel, inputs, {}, {n / 64, 1, 1}, nullptr), "the CPU");
  if (metal) {
    KernelMetal compiled(kernel);
    compare(run(kernel, inputs, {}, {n / 64, 1, 1}, &compiled), "Metal");
  }
}

// Random typed expressions, identical on both backends. Floating-point leaves
// are small integers and quotients are avoided, so no subnormal f32 appears.
struct Generator {
  std::mt19937 random;
  static std::string name(Type type) {
    const char *elements[] = {"bool", "i32", "u32", "f32", "f16"};
    return elements[size_t(type.element)] +
           (type.width > 1 ? "x" + std::to_string(type.width) : "");
  }
  std::string leaf(Type type) {
    if (type.width > 1) {
      if (type == Type{Element::F32, 4} && random() % 2)
        return "(load fv (and i (u32 7)))";
      if (type == Type{Element::F16, 2} && random() % 2)
        return "(load hv i)";
      if (random() % 3 == 0) {
        const char *arrays[] = {"", "s", "u", "f", "h"};
        return std::string("(load ") + arrays[size_t(type.element)] + " " +
               (random() % 2 ? "i" : "(and i (u32 15))") + " " +
               std::to_string(type.width) + ")";
      }
      std::string text = "(vector " + name(type);
      for (size_t c = 0, n = random() % 4 ? type.width : 1; c < n; ++c)
        text += " " + leaf({type.element});
      return text + ")";
    }
    switch (type.element) {
    case Element::Bool:
      return random() % 2 ? "(eq (load u i) (load u (u32 3)))" : "(bool true)";
    case Element::U32:
      return std::array<std::string, 5>{
          "i", "(load u i)", "(load u (add i (u32 5)))", "p",
          "(u32 " + std::to_string(random()) + ")"}[random() % 5];
    case Element::I32:
      return std::array<std::string, 4>{
          "(load s i)", "(load s (add i (u32 9)))", "(i32 -1)",
          "(i32 " + std::to_string(int32_t(random())) + ")"}[random() % 4];
    case Element::F32:
      return random() % 2 ? "(load f i)" : "(load f (add i (u32 2)))";
    case Element::F16:
      return random() % 2 ? "(load h i)" : "(load h (add i (u32 2)))";
    }
    return "";
  }
  std::string make(Type type, int depth) {
    if (depth == 0 || random() % 6 == 0)
      return leaf(type);
    auto of = [&](Type t) { return " " + make(t, depth - 1); };
    auto any = [&](uint8_t width) {
      return Type{std::array{Element::U32, Element::I32, Element::F32,
                             Element::F16}[random() % 4],
                  width};
    };
    if (random() % 8 == 0)
      return "(select" + of(Type::Bool) + of(type) + of(type) + ")";
    if (type.width > 1 && random() % 6 == 0) {
      const auto operand = any(type.width);
      return std::string("(select (") +
             std::array{"lt", "le", "eq", "ne"}[random() % 4] + of(operand) +
             of(operand) + ")" + of(type) + of(type) + ")";
    }
    if (type == Type::Bool) {
      const auto operand = any(1);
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
    if (type.width == 1 && random() % 6 == 0) {
      const uint8_t width = random() % 2 ? 2 : 4;
      return "(component" + of({type.element, width}) + " " +
             std::to_string(random() % width) + ")";
    }
    if (type.width > 1 && random() % 6 == 0) {
      std::string text = "(vector " + name(type);
      for (size_t c = 0, n = random() % 2 ? type.width : 1; c < n; ++c)
        text += " " + make({type.element}, std::min(depth - 1, 2));
      return text + ")";
    }
    if (type.isFloat())
      switch (random() % 5) {
      case 0:
        return "(convert " + name(type) + of(any(type.width)) + ")";
      case 1:
        return std::string("(") +
               std::array{"abs", "neg", "floor"}[random() % 3] + of(type) + ")";
      case 2:
        return "(fma" + of(type) + of(type) + of(type) + ")";
      default:
        return std::string("(") +
               std::array{"add", "sub",     "mul",    "min",
                          "max", "minimum", "maximum"}[random() % 7] +
               of(type) + of(type) + ")";
      }
    switch (random() % 6) {
    case 0:
      return "(convert " + name(type) + of(any(type.width)) + ")";
    case 1:
      return std::string("(") + std::array{"shl", "shr"}[random() % 2] +
             of(type) + of(Type::U32) + ")";
    case 2:
      return type.element == Element::I32
                 ? std::string("(") + (random() % 2 ? "neg" : "abs") +
                       of(type) + ")"
                 : "(not" + of(type) + ")";
    default:
      return std::string("(") +
             std::array{
                 "add", "sub", "mul", "div", "rem",     "min",
                 "max", "and", "or",  "xor", "minimum", "maximum"}[random() %
                                                                   12] +
             of(type) + of(type) + ")";
    }
  }
};
void fuzz(bool metal, int kernels) {
  Generator g{std::mt19937(2525)};
  constexpr size_t n = 48, results = 12;
  for (int round = 0; round < kernels; ++round) {
    Words u(n), s(n), f(n), h(n / 2);
    for (size_t i = 0; i < n; ++i) {
      u[i] = i % 3 ? g.random() : g.random() % 8;
      s[i] = i % 3 ? g.random() : uint32_t(int32_t(g.random() % 8) - 4);
      f[i] = bits(float(int(g.random() % 2001) - 1000));
      h[i / 2] |= uint32_t(std::bit_cast<uint16_t>(
                      _Float16(int(g.random() % 201) - 100)))
                  << (i % 2 * 16);
    }
    std::string text =
        "(kernel random (group 16 1 1) (input u u32) (input s i32)\n"
        "(input f f32) (input fv f32x4) (input h f16) (input hv f16x2)\n"
        "(output y u32) (parameter p u32)\n(let i (global_id 0))\n";
    std::vector<bool> floats;
    for (size_t r = 0; r < results; ++r) {
      auto element = std::array{Element::U32, Element::I32, Element::F32,
                                Element::F16, Element::Bool}[g.random() % 5];
      const uint8_t width = element == Element::Bool || r % 2 ? 1
                            : g.random() % 2                  ? 2
                                                              : 4;
      auto value = g.make({element, width}, 5);
      if (width > 1)
        value = "(component " + value + " " +
                std::to_string(g.random() % width) + ")";
      floats.push_back(element == Element::F32 || element == Element::F16);
      if (element == Element::F16)
        value = "(convert f32 " + value + ")";
      text += "(store y (add (mul i (u32 12)) (u32 " + std::to_string(r) +
              ")) " +
              (element == Element::Bool ? "(convert u32 " : "(bits u32 ") +
              value + "))\n";
    }
    const auto kernel = parseKernel(text + ")");
    const std::vector<Words> inputs{u, s, f, f, h, h, Words(n * results)};
    const Words parameters{uint32_t(g.random())};
    const auto cpu = run(kernel, inputs, parameters, {3, 1, 1}, nullptr)[6];
    if (!metal)
      continue;
    KernelMetal compiled(kernel);
    const auto gpu = run(kernel, inputs, parameters, {3, 1, 1}, &compiled)[6];
    for (size_t i = 0; i < cpu.size(); ++i)
      if (cpu[i] != gpu[i] &&
          !(floats[i % results] && std::isnan(number(cpu[i])) &&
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
  for (const auto &[load, guarded] : std::vector<std::pair<std::string, bool>>{
           {"(load s (rem p (u32 5)) 4)", false},
           {"(load s (rem p (u32 6)) 4)", true},
           {"(load s (rem p (u32 7)) 2)", false},
           {"(load s (rem p (u32 8)) 2)", true}}) {
    const auto k = parseKernel("(kernel k (group 1 1 1) (parameter p u32) "
                               "(shared s u32 8)\n(let r " +
                               load + "))");
    const auto source = exportKernelMetal(k).source;
    require((source.find("k_load", source.find("kernel void")) !=
             std::string::npos) == guarded,
            (guarded ? "missing check: " : "needless check: ") + load);
  }
  // Given sizes and parameters are constants of the source.
  const auto k = parseKernel("(kernel k (group 1 1 1) (parameter p u32) "
                             "(parameter q f32) (output y f32)\n"
                             "(store y (rem p (length y)) q))");
  const Words constants{7, 12345, bits(2)};
  const auto source = exportKernelMetal(k, true, {}, constants).source;
  require(source.find("arguments") == std::string::npos &&
              source.find("12345u") != std::string::npos &&
              source.find("7u") != std::string::npos,
          "constants remain arguments");
  require(message([&] {
            exportKernelMetal(k, true, {}, std::span(constants).first(2));
          }).find("every parameter") != std::string::npos,
          "missing constants are accepted");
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
      {"(let a (u32 0x10))", "expected a decimal u32 number"},
      {"(let a (u32 -1))", "expected a decimal u32 number"},
      {"(let a (u32 4294967296))", "expected a decimal u32 number"},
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
      {"(array t f64 2)", "or a vector such as f32x4"},
      {"(array t f32x3 2)", "or a vector such as f32x4"},
      {"(let a (f16 0x10000))", "binary16 bits"},
      {"(let a (add (f16 0x0) (f32 0x0)))", "expected f16, found f32"},
      {"(let a (vector f32x4 (f32 0x0) (f32 0x0)))", "one component or all"},
      {"(let a (vector f32x4 (f16 0x0)))", "expected f32, found f16"},
      {"(let a (vector f32 (f32 0x0)))", "expected a vector type"},
      {"(let a (component (vector u32x2 p) 2))", "u32x2 has no component 2"},
      {"(let a (component p 0))", "u32 has no component 0"},
      {"(let v (vector u32x2 p)) (let a (add v p))",
       "expected u32x2, found u32"},
      {"(let v (vector u32x2 p)) (if (lt v v) (then))",
       "expected bool, found boolx2"},
      {"(let v (vector u32x2 p)) (let a (and (lt v v) (lt v v)))",
       "and is not defined for boolx2"},
      {"(let v (vector u32x2 p)) (let a (eq (lt v v) (lt v v)))",
       "eq is not defined for boolx2"},
      {"(let v (vector u32x2 p)) (let a (convert u32x2 (lt v v)))",
       "expected numbers, found boolx2"},
      {"(let v (vector u32x2 p)) (let a (select (lt v v) p p))",
       "expected a vector of 2, found u32"},
      {"(let a (select p p p))", "expected bool, found u32"},
      {"(array t f32 8) (let a (load t p 3))",
       "a load takes 2 or 4 neighbours"},
      {"(array t f32x2 8) (let a (load t p 2))", "only numbers load"},
      {"(let v (vector u32x2 p)) (let a (exp v))", "exp is not defined for "
                                                   "u32x2"},
      {"(let v (vector u32x2 p)) (let a (shl v v))",
       "expected u32, found u32x2"},
      {"(let a (convert f32x2 p))", "u32 and f32x2 differ in width"},
      {"(let a (bits f16 p))", "u32 and f16 differ in size"},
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
           {"(kernel k (group 1 1 1) (shared s u32x2 4)\n"
            "(let a (atomic_add s (u32 0) (vector u32x2 (u32 1)))))",
            "atomics need"},
           {"(kernel k (group 1 1 1) (parameter p f32x4))", "single number"},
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
  // Six bytes are three f16 values, but no whole u32.
  const auto halves =
      parseKernel("(kernel k (group 4 1 1) (output y f16)\n"
                  " (store y (local_index) (convert f16 (length y))))");
  const std::vector<DeviceBuffer *> bound{&odd};
  runKernelCPU(halves, {bound, {}, {1, 1, 1}});
  if (metal)
    KernelMetal(halves).launch({bound, {}, {1, 1, 1}});
  std::array<uint16_t, 3> values;
  odd.read(0, std::as_writable_bytes(std::span(values)));
  require(values == std::array<uint16_t, 3>{0x4200, 0x4200, 0x4200},
          "f16 buffer with an odd length");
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
    vectors(metal);
    compilerDefects(metal);
    halves(metal);
    orderedExtrema(metal);
    fuzz(metal, 60);
    std::cout << "Kernels: known results, random expressions, diagnostics, "
                 "race detection and launches passed; Metal="
              << metal << '\n';
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
