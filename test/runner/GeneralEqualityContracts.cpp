// Results for all sizes: general_equality_contracts known, or mutations [COUNT
// [SEED]]. Known kernels are proven, and those with an error or a wrong
// invariant are not. Then random changes of kernels and of their invariants:
// whatever is still proven must be right for all sizes that this test tries.
#include "src/equality/GeneralEquality.h"
#include "src/kernel/KernelLaunches.h"
#include "src/kernel/KernelMutation.h"
#include "src/kernel/KernelVerifier.h"
#include "src/tools/KernelSpecification.h"
#include <algorithm>
#include <atomic>
#include <exception>
#include <iostream>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
namespace {
using namespace sconeml;
using kernel::Verdict;
using tools::KernelSpecification;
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
std::string replaced(std::string text, const std::string &from,
                     const std::string &to) {
  const auto at = text.find(from);
  require(at != text.npos && text.find(from, at + 1) == text.npos,
          "not once in the kernel: " + from);
  return text.replace(at, from.size(), to);
}

struct Known {
  std::string name, text, specification;
};
const std::string Alone =
    "(requires (and (eq (group_count 0) (u32 1)) (and (eq (group_count 1) "
    "(u32 1)) (eq (group_count 2) (u32 1)))))\n";
const std::string Line =
    "(requires (and (eq (group_count 1) (u32 1)) (eq (group_count 2) (u32 "
    "1))))\n";
// Maps, with one thread for each element.
const Known Scale{
    "scale",
    "(kernel scale (group 64 1 1) (input x f32) (output y f32)\n" + Line +
        R"((let i (global_id 0))
(if (and (lt i (length x)) (lt i (length y))) (then
  (store y i (add (mul (load x i) (f32 0x40000000)) (f32 0x3f800000)))))))",
    R"json({"program": "x * 2.0 + 1.0", "tiny": "ignored",
  "inputs": {"x": {"shape": ["n"]}}, "outputs": [{"name": "y", "shape": ["n"]}],
  "threads": ["n", 1, 1], "sizes": [{"n": [1, 3, 64, 70]}],
  "supports": {"n": [1, 1000000]}, "general": true})json"};
const Known Clamp{
    "clamp",
    "(kernel clamp (group 64 1 1) (input x f32) (output y f32)\n" + Line +
        R"((let i (global_id 0))
(if (and (lt i (length x)) (lt i (length y))) (then
  (store y i (minimum (maximum (load x i) (f32 0x0)) (f32 0x40c00000)))))))",
    R"json({"program": "min(max(x, 0.0), 6.0)", "tiny": "ignored",
  "inputs": {"x": {"shape": ["n"]}}, "outputs": [{"name": "y", "shape": ["n"]}],
  "threads": ["n", 1, 1], "sizes": [{"n": [1, 3, 64, 70]}],
  "supports": {"n": [1, 1000000]}, "general": true})json"};
const Known Half{"half",
                 "(kernel half (group 8 1 1) (input x f16) (input b f16) "
                 "(output y f16) (parameter n u32)\n" +
                     Line + R"((requires (le (mul n (u32 2)) (length x)))
(requires (and (le n (length b)) (le (mul n (u32 2)) (length y))))
(let i (global_id 0))
(if (lt i n) (then
  (let r (div (f16 0x3c00) (load b i)))
  (store y i (sqrt (mul (load x i) r)))
  (let j (add i n))
  (store y j (sqrt (mul (load x j) r)))))))",
                 R"json({"program": "sqrt(x * (1.0 / b))", "dtype": "f16",
  "inputs": {"x": {"shape": [2, "n"]}, "b": {"shape": ["n"]}},
  "outputs": [{"name": "y", "shape": [2, "n"]}], "parameters": {"n": "n"},
  "threads": ["n", 1, 1], "sizes": [{"n": [1, 3, 9]}],
  "supports": {"n": [1, 60000]}, "general": true})json"};
// One thread for all elements.
const Known Transpose{
    "transpose",
    "(kernel transpose (group 1 1 1) (input x i32) (output y i32) (parameter "
    "m u32) (parameter n u32)\n" +
        Alone + R"((requires (and (lt (u32 0) m) (lt (u32 0) n)))
(requires (and (le (mul m n) (length x)) (le (mul m n) (length y))))
(for i (u32 0) (sub n (u32 1))
  (for j (u32 0) (sub m (u32 1))
    (store y (add (mul i m) j) (sub (i32 7) (load x (add (mul j n) i))))))))",
    R"json({"program": "7 - transpose(x, axes=[1, 0])", "dtype": "i32",
  "inputs": {"x": {"shape": ["m", "n"]}},
  "outputs": [{"name": "y", "shape": ["n", "m"]}], "parameters": {"m": "m", "n": "n"},
  "threads": [1, 1, 1], "sizes": [{"m": [1, 3], "n": [1, 4]}],
  "supports": {"m": [1, 2000], "n": [1, 2000]}, "general": true})json"};
// Loops that accumulate.
const Known Total{
    "total",
    "(kernel total (group 1 1 1) (input x i32) (output y i32) (parameter n "
    "u32)\n" +
        Alone + R"((requires (and (le n (length x)) (le (u32 1) (length y))))
(requires (le n (u32 1000000))) ; loops compare signed numbers
(var sum (i32 0))
(let blocks (div n (u32 4)))
(for b (u32 0) (sub blocks (u32 1))
  (invariant (eq sum (partial i32 y () (mul b (u32 4)))))
  (let i (mul b (u32 4)))
  (let left (add (load x i) (load x (add i (u32 1)))))
  (let right (add (load x (add i (u32 2))) (load x (add i (u32 3)))))
  (set sum (add sum (add left right))))
(for i (mul blocks (u32 4)) (sub n (u32 1))
  (invariant (eq sum (partial i32 y () i)))
  (set sum (add sum (load x i))))
(store y (u32 0) sum)))",
    R"json({"program": "sum(x, axis=0)", "dtype": "i32", "inputs": {"x": {"shape": ["n"]}},
  "outputs": [{"name": "y", "shape": []}], "parameters": {"n": "n"}, "threads": [1, 1, 1],
  "sizes": [{"n": [1, 2, 4, 5, 8, 11]}], "supports": {"n": [1, 1000000]}, "general": true})json"};
const Known Greatest{
    "greatest",
    "(kernel greatest (group 2 1 1) (input x i32) (output y i32) (parameter m "
    "u32) (parameter n u32)\n" +
        Line + R"((requires (and (lt (u32 0) n) (le (mul m n) (length x))))
(requires (le m (length y)))
(let row (global_id 0))
(if (lt row m) (then
  (var best (load x (mul row n)))
  (var j (u32 1))
  (while (test (lt j n))
    (invariant (and (le (u32 1) j) (le j n)))
    (invariant (eq best (partial i32 y (row) j)))
    (set best (max best (load x (add (mul row n) j))))
    (set j (add j (u32 1))))
  (store y row best)))))",
    R"json({"program": "max(x, axis=1)", "dtype": "i32",
  "inputs": {"x": {"shape": ["m", "n"]}}, "outputs": [{"name": "y", "shape": ["m"]}],
  "parameters": {"m": "m", "n": "n"}, "threads": ["m", 1, 1],
  "sizes": [{"m": [1, 3], "n": [1, 2, 5]}],
  "supports": {"m": [1, 3000], "n": [1, 3000]}, "general": true})json"};
const Known Matmul{
    "matmul",
    R"((kernel matmul (group 4 2 1) (input a f32) (input b f32) (output c f32)
(parameter m u32) (parameter k u32) (parameter n u32)
(requires (and (lt (u32 0) m) (and (lt (u32 0) k) (lt (u32 0) n))))
(requires (and (le (mul m k) (length a)) (le (mul k n) (length b))))
(requires (and (le (mul m n) (length c)) (eq (group_count 2) (u32 1))))
(let row (global_id 1))
(let column (global_id 0))
(if (and (lt row m) (lt column n)) (then
  (var total (f32 0x0))
  (for t (u32 0) (sub k (u32 1))
    (invariant (eq (bits u32 total) (bits u32 (partial f32 c (row column) t))))
    (let left (load a (add (mul row k) t)))
    (let right (load b (add (mul t n) column)))
    (set total (add total (mul left right))))
  (store c (add (mul row n) column) total)))))",
    R"json({"program": "matmul(a, b)", "tiny": "ignored",
  "inputs": {"a": {"shape": ["m", "k"]}, "b": {"shape": ["k", "n"]}},
  "outputs": [{"name": "c", "shape": ["m", "n"]}],
  "parameters": {"m": "m", "k": "k", "n": "n"}, "threads": ["n", "m", 1],
  "sizes": [{"m": [1, 3], "k": [1, 2, 5], "n": [1, 6]}],
  "supports": {"m": [1, 1000], "k": [1, 1000], "n": [1, 1000]}, "general": true})json"};
// The result does not depend on the column.
const Known Rows{
    "rows",
    "(kernel rows (group 1 1 1) (input b i32) (input x i32) (output y i32) "
    "(parameter m u32) (parameter n u32)\n" +
        Alone + R"((requires (and (lt (u32 0) m) (lt (u32 0) n)))
(requires (and (le m (length x)) (le (mul m n) (length y))))
(for i (u32 0) (sub m (u32 1))
  (let row (sub (sub m (u32 1)) i))
  (for j (u32 0) (sub n (u32 1))
    (if (lt (add (mul row n) j) (mul m n)) (then
      (store y (add (mul row n) j) (load x row))))))))",
    R"json({"program": "x + b * 0", "dtype": "i32",
  "inputs": {"x": {"shape": ["m", 1]}, "b": {"shape": ["n"]}},
  "outputs": [{"name": "y", "shape": ["m", "n"]}], "parameters": {"m": "m", "n": "n"},
  "threads": [1, 1, 1], "sizes": [{"m": [1, 3], "n": [1, 4]}],
  "supports": {"m": [1, 2000], "n": [1, 2000]}, "general": true})json"};
// One group for at most eight elements.
const Known Group{"group",
                  "(kernel few (group 8 1 1) (input x i32) (output y i32)\n" +
                      Alone + R"((let i (local_index))
(if (and (lt i (length x)) (lt i (length y))) (then (store y i (load x i))))))",
                  R"json({"program": "x", "dtype": "i32",
  "inputs": {"x": {"shape": ["n"]}}, "outputs": [{"name": "y", "shape": ["n"]}],
  "groups": [1, 1, 1], "sizes": [{"n": [1, 3, 4]}],
  "supports": {"n": [1, 8]}, "general": true})json"};
// f16 matrices, whose products are added as f32 numbers.
const Known HalfMatmul{
    "half matmul",
    R"((kernel matmul (group 1 1 1) (input a f16) (input b f16) (output c f16)
(parameter k u32)
(requires (and (lt (u32 0) k) (eq (group_count 2) (u32 1))))
(requires (le (mul (group_count 1) k) (length a)))
(requires (le (mul k (group_count 0)) (length b)))
(requires (le (mul (group_count 1) (group_count 0)) (length c)))
(let row (group_id 1))
(let column (group_id 0))
(var total (f32 0x0))
(for t (u32 0) (sub k (u32 1))
  (invariant (eq (bits u32 total) (bits u32 (partial f32 c (row column) t))))
  (let left (convert f32 (load a (add (mul row k) t))))
  (let right (convert f32 (load b (add (mul t (group_count 0)) column))))
  (set total (fma left right total)))
(store c (add (mul row (group_count 0)) column) (convert f16 total))))",
    R"json({"program": "matmul(a, b)", "dtype": "f16",
  "inputs": {"a": {"shape": ["m", "k"]}, "b": {"shape": ["k", "n"]}},
  "outputs": [{"name": "c", "shape": ["m", "n"]}], "parameters": {"k": "k"},
  "groups": ["n", "m", 1], "sizes": [{"m": [1, 3], "k": [1, 2, 5], "n": [1, 6]}],
  "supports": {"m": [1, 1000], "k": [1, 1000], "n": [1, 1000]}, "general": true})json"};
const std::vector<Known> All{Scale,  Half, Transpose, Total,      Greatest,
                             Matmul, Rows, Group,     HalfMatmul, Clamp};

equality::GeneralResult general(const kernel::Kernel &kernel,
                                const KernelSpecification &s,
                                uint32_t timeoutMs = 5000) {
  const auto problem = s.mismatch(kernel);
  require(problem.empty(), problem);
  return equality::verifyGeneralResult(kernel, s.generalCase(kernel),
                                       timeoutMs);
}
// All that a proof assumes.
bool meetsAssumptions(const kernel::Kernel &kernel,
                      const KernelSpecification &s, uint32_t timeoutMs) {
  return verifyKernelLaunches(kernel, s.family(kernel), timeoutMs).verdict ==
             Verdict::Proven &&
         verifyKernel(kernel, timeoutMs).proven();
}

// The same with too few threads, and an invariant that holds just for them.
const Known Few{"few",
                "(kernel few (group 4 1 1) (input x i32) (output y i32)\n" +
                    Alone + R"((let i (local_index))
(var s (u32 0))
(for j (u32 0) (u32 2)
  (invariant (le (add i j) (add j (u32 3))))
  (set s (add s (u32 1))))
(if (and (lt i (length x)) (lt i (length y))) (then (store y i (load x i))))))",
                Group.specification};
struct Wrong {
  const Known *known;
  std::string from, to;
  std::string message; // a part of it
};
void known() {
  parallel(All.size(), [&](size_t i) {
    const auto &k = All[i];
    const auto kernel = kernel::parseKernel(k.text);
    const KernelSpecification s(k.specification);
    const auto result = general(kernel, s);
    require(result.proven, k.name + " is not proven: " + result.message);
    require(meetsAssumptions(kernel, s, 5000), k.name + " is no safe kernel");
  });
  const std::string Invariant =
      "(invariant (eq (bits u32 total) (bits u32 (partial f32 c (row column) "
      "t))))";
  const std::string Best = "(invariant (eq best (partial i32 y (row) j)))";
  const std::string Coverage = "every element of", Value = "the right number",
                    Begins = "when the loop begins",
                    After = "after an iteration";
  const std::vector<Wrong> wrong{
      // Kernels that are wrong for some sizes only.
      {&Scale, "(lt i (length y))) (then",
       "(and (lt i (length y)) (ne i (u32 976)))) (then", Coverage},
      {&Scale, "(lt i (length y))) (then",
       "(and (lt i (length y)) (lt i (u32 300000)))) (then", Coverage},
      {&Scale, "(f32 0x40000000)",
       "(select (lt i (u32 300000)) (f32 0x40000000) (f32 0x40000001))", Value},
      {&Scale, "(store y i (add", "(store y (sub (u32 63) i) (add", ""},
      {&Scale,
       "(store y i (add (mul (load x i) (f32 0x40000000)) (f32 "
       "0x3f800000)))",
       "", "nothing is written"},
      // Another zero for -0, and a number for a NaN.
      {&Clamp, "(maximum", "(max", Value},
      {&Clamp, "(minimum", "(min", Value},
      {&Half, "(let j (add i n))", "(let j (add i (u32 1)))", ""},
      {&Half, "(store y j (sqrt (mul (load x j) r)))",
       "(if (ne n (u32 977)) (then (store y j (sqrt (mul (load x j) r)))))",
       Coverage},
      // Rounds once where the program rounds twice.
      {&Half, "(store y i (sqrt (mul (load x i) r)))",
       "(store y i (sqrt (fma (load x i) r (f16 0x1))))", Value},
      {&Transpose, "(sub m (u32 1))", "(sub m (u32 2))", Coverage},
      {&Transpose, "(add (mul i m) j)", "(add (mul j n) i)", ""},
      {&Transpose, "(load x (add (mul j n) i))", "(load x (add (mul i m) j))",
       Value},
      {&Total, "(store y (u32 0) sum)",
       "(if (ne n (u32 977)) (then (store y (u32 0) sum)))", Coverage},
      {&Total, "(mul blocks (u32 4)) (sub n", "(mul blocks (u32 5)) (sub n",
       Begins},
      {&Total, "(var sum (i32 0))", "(var sum (i32 1))", Begins},
      {&Total, "(add i (u32 3))", "(add i (u32 2))", After},
      {&Matmul, "(sub k (u32 1))", "(sub k (u32 2))", Value},
      {&Matmul, "(add total (mul left right))", "(add (mul left right) left)",
       After},
      // Invariants that do not hold, or say too little.
      {&Matmul, Invariant, "", "has no invariant"},
      {&Matmul, Invariant, "(invariant (bool true))", Value},
      {&Matmul, Invariant, "(invariant (bool false))", Begins},
      {&Matmul, Invariant, "(invariant (eq t (u32 0)))", After},
      {&Matmul, Invariant, "(invariant (eq (bits u32 total) (u32 0)))", After},
      {&Matmul, Invariant, Invariant + " (invariant (lt (load a t) (f32 0x0)))",
       Begins},
      {&Matmul, "(partial f32 c (row column) t)",
       "(partial f32 c (column row) t)", ""},
      {&Matmul, "(partial f32 c (row column) t)",
       "(partial f32 c (row column) (add t (u32 1)))", Begins},
      {&Matmul, "(partial f32 c (row column) t)", "(partial f32 c (row) t)",
       "needs 2 coordinates"},
      {&Matmul, "(bits u32 (partial f32 c (row column) t))",
       "(bits u32 (partial i32 c (row column) t))", "are f32 numbers"},
      {&Greatest, "(invariant (and (le (u32 1) j) (le j n)))", "", ""},
      {&Greatest, Best, "(invariant (le best (partial i32 y (row) j)))", Value},
      {&Greatest, Best, "", Value},
      // An index in an invariant says nothing about the length of a buffer. If
      // it did, this would exclude all launches.
      {&Matmul, Invariant,
       "(invariant (le (load b (u32 4294967295)) (load b (u32 4294967295)))) "
       "(invariant (or (bool true) (eq (load b (u32 4294967295)) (f32 0x0))))",
       ""},
      {&Total, "(invariant (eq sum (partial i32 y () i)))",
       "(invariant (eq (load x (u32 4294967295)) (load x (u32 4294967295))))",
       Value},
      // Coordinates beyond an extent are those of another element.
      {&Rows, "(sub n (u32 1))", "n", "below its extents"},
      // Threads that do not exist, for which nothing is known either.
      {&Group, "(group 8 1 1)", "(group 4 1 1)", Coverage},
      {&Group, "(let i (local_index))",
       "(let i (rem (local_index) (u32 4))) (var s (u32 0)) (for j (u32 0) "
       "(u32 2) (invariant (le (add (local_index) j) (add j (u32 7)))) (set s "
       "(add s (u32 1))))",
       Coverage},
      {&Few, "(kernel few", "(kernel few", Coverage},
      // The branch that is not taken, and what follows it.
      {&Group, "(then (store y i (load x i)))",
       "(then (if (lt i (u32 2)) (then) (else (store y i (load x i)))))",
       Coverage},
      {&Group, "(then (store y i (load x i)))",
       "(then (store y i (load x i)) (var v (i32 1)) (if (lt i (u32 2)) (then "
       "(set v (i32 0)))) (store y i (add (load x i) v)))",
       Value},
      // Variables that a loop changes without a statement about them.
      {&Group, "(then (store y i (load x i)))",
       "(then (var late (i32 0)) (for k (u32 0) (u32 1) (store y i (add (load "
       "x i) late)) (set late (i32 1))))",
       Value},
      // Operations that do not commute.
      {&Half, "(div (f16 0x3c00) (load b i))", "(div (load b i) (f16 0x3c00))",
       Value},
      {&Transpose, "(sub (i32 7) (load x (add (mul j n) i)))",
       "(sub (load x (add (mul j n) i)) (i32 7))", Value},
      // Writes that the proof does not see as such.
      {&Total, "(store y (u32 0) sum)",
       "(store y (u32 0) sum) (let old (atomic_add y (u32 0) (i32 1)))",
       "atomic operations on y"},
      // Whether a loop with a condition gets to an element is not known.
      {&Greatest, "(store y row best)",
       "(var again (bool true)) (while (test again) (store y row best) (set "
       "again (bool false)))",
       Coverage},
  };
  parallel(wrong.size(), [&](size_t i) {
    const auto &w = wrong[i];
    const auto kernel =
        kernel::parseKernel(replaced(w.known->text, w.from, w.to));
    // The solver needs less than a second for what holds. On a busy machine
    // this may be long, and then the message is about another part.
    const auto result =
        general(kernel, KernelSpecification(w.known->specification), 20'000);
    const auto what = w.known->name + " with " + w.to;
    require(!result.proven, "proven: " + what);
    require(result.message.find(w.message) != std::string::npos,
            what + ": " + result.message);
  });

  // Specifications that such a proof does not cover.
  const auto error = [](const Known &k, const std::string &from,
                        const std::string &to, const std::string &message) {
    try {
      const KernelSpecification s(replaced(k.specification, from, to));
      const auto result = general(kernel::parseKernel(k.text), s);
      require(!result.proven, "proven for " + to);
      require(result.message.find(message) != std::string::npos,
              to + ": " + result.message);
    } catch (const std::invalid_argument &e) {
      require(std::string(e.what()).find(message) != std::string::npos,
              to + ": " + e.what());
    }
  };
  // It is the same at all cases, but not at all sizes.
  error(Scale, "x * 2.0", "x * {2 + n / 1000}.0", "names no size");
  error(Scale, R"("tiny": "ignored",)", "", "right number");
  error(Scale, R"("supports": {"n": [1, 1000000]}, )", "", "needs supports");
  error(Matmul, "matmul(a, b)", "matmul(a, b) + sum(a)", "adds in a tree");
  error(Matmul, R"("a": {"shape": ["m", "k"]})",
        R"("a": {"shape": ["m", "(k * k) / k"]})", "some sizes only");
  error(Rows, R"("b": {"shape": ["n"]})", R"("b": {"shape": ["(n * n) / n"]})",
        "the shape of y is right for some sizes only");
  error(Rows, R"("x": {"shape": ["m", 1]})",
        R"("x": {"shape": ["m", "(n * n) / n"]})",
        "two extents of the program");
  std::cout << All.size() << " kernels proven for all sizes, " << wrong.size()
            << " wrong ones not" << std::endl;
}

// A random invariant in place of each, which may be false or of no use.
std::string withOtherInvariants(std::string text, const std::string &name,
                                std::mt19937 &random) {
  std::vector<std::string> pool{"(bool false)", "(bool true)"};
  const auto add = [&](std::initializer_list<const char *> more) {
    pool.insert(pool.end(), more.begin(), more.end());
  };
  if (name == "matmul")
    add({"(eq t (u32 0))", "(eq (bits u32 total) (u32 0))",
         "(eq (bits u32 total) (bits u32 (partial f32 c (row column) k)))",
         "(eq (bits u32 total) (bits u32 (partial f32 c (column row) t)))",
         "(eq (bits u32 total) (bits u32 (partial f32 c (row column) (add t "
         "(u32 1)))))",
         "(lt t k)", "(le t k)", "(eq (u32 1) k)",
         "(eq (load a (u32 4294967295)) (load a t))"});
  if (name == "total")
    add({"(eq sum (partial i32 y () n))", "(eq sum (i32 0))", "(lt n (u32 4))",
         "(eq sum (partial i32 y () (u32 0)))",
         "(eq (load x (u32 4294967295)) (load x n))"});
  if (name == "greatest")
    add({"(eq best (partial i32 y (row) n))", "(eq j n)", "(lt j n)",
         "(le j (u32 1))", "(eq best (partial i32 y (j) row))",
         "(le best (partial i32 y (row) j))",
         "(le (partial i32 y (row) j) best)"});
  const std::string Head = "(invariant ";
  for (size_t at = 0; (at = text.find(Head, at)) != text.npos;) {
    at += Head.size();
    if (random() % 2)
      continue;
    auto end = at;
    int depth = 0;
    do {
      depth += (text[end] == '(') - (text[end] == ')');
      ++end;
    } while (depth);
    const auto &other = pool[random() % pool.size()];
    text.replace(at, end - at,
                 random() % 2
                     ? other
                     : (random() % 2 ? "(or " : "(and ") +
                           text.substr(at, end - at) + " " + other + ")");
  }
  return text;
}
void mutations(size_t count, uint32_t seed) {
  std::vector<std::vector<kernel::KernelMutation>> changes;
  std::vector<KernelSpecification> specifications;
  for (const auto &k : All) {
    changes.push_back(kernel::mutateKernel(k.text));
    specifications.emplace_back(k.specification);
  }
  std::atomic<size_t> open = 0, unsafe = 0, proven = 0;
  parallel(count, [&](size_t i) {
    std::mt19937 random(uint32_t(seed + i));
    const auto which = i % All.size();
    const auto &k = All[which];
    const auto &s = specifications[which];
    const auto &all = changes[which];
    // One of eight has only other invariants.
    const auto &change = all[random() % all.size()];
    const bool changesCode = random() % 8;
    auto text = changesCode ? change.text : k.text;
    if (!changesCode || random() % 2)
      text = withOtherInvariants(text, k.name, random);
    const auto kernel = kernel::parseKernel(text);
    if (!general(kernel, s, 1000).proven) {
      ++open;
      return;
    }
    if (!meetsAssumptions(kernel, s, 2000)) {
      ++unsafe;
      return;
    }
    ++proven;
    auto cases = s.cases;
    for (auto &c : s.sample(uint32_t(seed + i), 6))
      if (c.work < 50000)
        cases.push_back(std::move(c));
    for (const auto &c : cases) {
      const auto result = equality::verifyKernelResult(
          kernel, s.launch(kernel, c),
          {.timeoutMs = 0, .ignoreTiny = s.ignoreTiny});
      require(result.verdict != Verdict::Refuted,
              "a wrong kernel is proven (seed " + std::to_string(seed + i) +
                  "): " + result.message + "\n" + text);
    }
  });
  require(count < 100 || (proven && open), "all changes have the same answer");
  std::cout << count << " changes: " << proven << " proven and right, " << open
            << " not proven, " << unsafe << " without the other properties"
            << std::endl;
}
} // namespace
int main(int argc, char **argv) try {
  const std::string mode = argc > 1 ? argv[1] : "";
  const auto number = [&](int i, size_t otherwise) {
    return argc > i ? size_t(std::stoul(argv[i])) : otherwise;
  };
  if (mode == "known")
    known();
  else if (mode == "mutations")
    mutations(number(2, 240), uint32_t(number(3, 1)));
  else
    throw std::invalid_argument("known, or mutations [COUNT [SEED]]");
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
