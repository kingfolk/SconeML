// Static verification of kernels: known verdicts, requirements of launches, and
// random kernels whose proofs the interpreter must not contradict.
#include "src/kernel/KernelRuntime.h"
#include "src/kernel/KernelVerifier.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <iostream>
#include <mutex>
#include <random>
#include <thread>
using namespace sconeml::kernel;
using sconeml::runtime::DeviceBuffer;
namespace {
using enum Verdict;
// Slow machines must not change an expected answer.
constexpr uint32_t Patience = 20000;
void require(bool ok, const std::string &message) {
  if (!ok)
    throw std::runtime_error(message);
}
const char *name(Verdict v) {
  return v == Proven ? "proven" : v == Refuted ? "refuted" : "unproven";
}
// f(0) to f(n - 1) on a few threads; the solver runs in processes of its own.
template <class F> void parallel(size_t n, F f) {
  std::atomic<size_t> next = 0;
  std::mutex guard;
  std::string error;
  auto work = [&] {
    for (size_t i; (i = next++) < n;)
      try {
        f(i);
      } catch (const std::exception &e) {
        std::lock_guard lock(guard);
        error += (error.empty() ? "" : "\n") + std::string(e.what());
        if (std::count(error.begin(), error.end(), '\n') > 60)
          next = n;
      }
  };
  std::vector<std::thread> threads;
  for (int i = 0; i < 3; ++i)
    threads.emplace_back(work);
  for (auto &t : threads)
    t.join();
  require(error.empty(), error);
}
template <class F> std::string message(F f) {
  try {
    f();
  } catch (const std::exception &e) {
    return e.what();
  }
  return "";
}

struct Case {
  const char *what;
  std::string text;
  Verdict races, bounds;
  const char *detail = ""; // part of one of the answers
  Verdict reads = Proven, loops = Proven;
};
std::string kernel(const std::string &group, const std::string &body) {
  return "(kernel k (group " + group + ") (input x u32) (output y u32)\n" +
         body + ")";
}
const std::string line = "(requires (and (eq (group_count 1) (u32 1)) (eq "
                         "(group_count 2) (u32 1))))\n";
std::string tree(const std::string &guard, const std::string &end) {
  return kernel(
      "64 1 1",
      line +
          "(requires (and (le (group_count 0) (length y)) (le (global_count 0) "
          "(length x))))\n"
          "(shared s u32 64) (store s (local_index) (load x (global_id 0)))\n"
          "(var stride (u32 1)) (barrier)\n"
          "(while (test (lt stride (u32 64)))\n"
          " (if (eq (rem (local_index) " +
          guard +
          ") (u32 0)) (then (store s (local_index) (add (load s (local_index)) "
          "(load s (add (local_index) stride))))))\n" +
          end +
          ")\n(if (eq (local_index) (u32 0)) (then (store y (group_id 0) "
          "(load s (u32 0)))))");
}
// The tiled product of the OCaml tests, with its loop over the tile unrolled.
std::string matmul(const std::string &requirements) {
  std::string body =
      "(kernel matmul (group 4 4 1) (input a f32) (input b f32) (output c "
      "f32)\n"
      "(parameter inner u32) (parameter columns u32)\n" +
      requirements +
      "(shared left f32 16) (shared right f32 16)\n"
      "(let row (global_id 1)) (let column (global_id 0))\n"
      "(let cell (add (mul (local_id 1) (u32 4)) (local_id 0)))\n"
      "(var total (f32 0x0))\n"
      "(for block (u32 0) (div (sub inner (u32 1)) (u32 4))\n"
      "(let base (mul block (u32 4))) (let k (add base (local_id 0)))\n"
      "(store left cell (select (lt k inner) (load a (add (mul row inner) k)) "
      "(f32 0x0)))\n(let l (add base (local_id 1)))\n"
      "(store right cell (select (lt l inner) (load b (add (mul l columns) "
      "column)) (f32 0x0)))\n(barrier)\n";
  for (int p = 0; p < 4; ++p) {
    const auto n = std::to_string(p);
    body += "(set total (add total (mul (load left (add (mul (local_id 1) (u32 "
            "4)) (u32 " +
            n + "))) (load right (add (mul (u32 " + n +
            ") (u32 4)) (local_id 0))))))\n";
  }
  return body + "(barrier))\n(store c (add (mul row columns) column) total))";
}
const std::string flat = "(requires (eq (group_count 2) (u32 1)))\n",
                  wide = "(requires (le (global_count 0) columns))\n",
                  fits = "(requires (le (mul (global_count 1) columns) (length "
                         "c)))\n(requires (le (mul (global_count 1) inner) "
                         "(length a)))\n(requires (le (mul inner columns) "
                         "(length b)))\n";
void known(bool verbose) {
  const std::vector<Case> cases{
      {"one element per thread",
       kernel("8 1 1", line + "(store y (global_id 0) (u32 1))"), Proven,
       Refuted, "is outside y of"},
      {"one element per thread, in bounds",
       kernel("8 1 1", line + "(requires (le (global_count 0) (length y)))"
                              "(store y (global_id 0) (u32 1))"),
       Proven, Proven},
      {"a guarded index",
       kernel("8 1 1", line +
                           "(let i (global_id 0)) (if (lt i (length y)) (then "
                           "(store y i (u32 1))))"),
       Proven, Proven},
      {"several rows of groups write the same elements",
       kernel("8 1 1", "(store y (global_id 0) (u32 1))"), Refuted, Refuted,
       "data race on y["},
      {"neighbors",
       kernel("8 1 1", line + "(let i (global_id 0)) (store y i (load y (add i "
                              "(u32 1))))"),
       Refuted, Refuted, "data race on y["},
      {"a row-major index",
       kernel("4 4 1",
              "(requires (eq (group_count 2) (u32 1)))\n(requires (le (mul "
              "(global_count 0) (global_count 1)) (length y)))\n(store y (add "
              "(mul (global_id 1) (global_count 0)) (global_id 0)) (u32 1))"),
       Proven, Proven},
      {"a transposed index",
       kernel("4 4 1",
              "(requires (eq (group_count 2) (u32 1)))\n(requires (le (mul "
              "(global_count 0) (global_count 1)) (length y)))\n(store y (add "
              "(mul (global_id 0) (global_count 1)) (global_id 1)) (u32 1))"),
       Proven, Proven},
      {"a wrong row length",
       kernel("4 4 1",
              "(requires (eq (group_count 2) (u32 1)))\n(store y (add (mul "
              "(global_id 0) (global_count 0)) (global_id 1)) (u32 1))"),
       Refuted, Refuted},
      {"rows of columns, found by a division",
       kernel("8 1 1",
              line +
                  "(parameter outer u32) (parameter inner u32) (parameter "
                  "stride u32)\n(requires (eq (mul (u32 7) inner) stride))\n"
                  "(requires (le (mul outer stride) (length x)))\n"
                  "(let i (global_id 0)) (if (lt i (mul outer inner)) (then "
                  "(let first (add (mul (div i inner) stride) (rem i inner)))"
                  "\n(for k (u32 0) (u32 6) (let r (load x (add first (mul k "
                  "inner)))))))"),
       Proven, Proven},
      {"one column more than that",
       kernel("8 1 1",
              line +
                  "(parameter outer u32) (parameter inner u32) (parameter "
                  "stride u32)\n(requires (eq (mul (u32 7) inner) stride))\n"
                  "(requires (le (mul outer stride) (length x)))\n"
                  "(let i (global_id 0)) (if (lt i (mul outer inner)) (then "
                  "(let first (add (mul (div i inner) stride) (rem i inner)))"
                  "\n(for k (u32 0) (u32 7) (let r (load x (add first (mul k "
                  "inner)))))))"),
       Proven, Refuted, "is outside x of"},
      {"a loop between constants without iterations",
       kernel("8 1 1", "(for i (u32 5) (u32 3) (let r (load x i))) (store y "
                       "(u32 0) (u32 1))"),
       Refuted, Refuted, "data race on y["},
      {"halves",
       kernel("8 1 1", line + "(store y (div (global_id 0) (u32 2)) (u32 1))"),
       Refuted, Refuted},
      {"two disjoint halves of the output",
       kernel("8 1 1",
              line +
                  "(requires (le (mul (global_count 0) (u32 2)) (length y)))\n"
                  "(let i (mul (global_id 0) (u32 2))) (store y i (u32 1)) "
                  "(store y (add i (u32 1)) (u32 2))"),
       Proven, Proven},
      {"scattered by an input",
       kernel("8 1 1", line + "(store y (load x (global_id 0)) (u32 1))"),
       Refuted, Refuted, "data race on y["},
      {"atomic counts",
       kernel("8 1 1",
              "(let old (atomic_add y (load x (global_id 0)) (u32 1)))"),
       Proven, Refuted},
      {"an atomic and a plain access",
       kernel("8 1 1",
              "(let old (atomic_add y (u32 0) (u32 1))) (let r (load y "
              "(u32 0)))"),
       Refuted, Refuted},
      {"only reads", kernel("8 1 1", "(let r (load y (load x (u32 0))))"),
       Proven, Refuted},
      {"tree reduction",
       tree("(mul (u32 2) stride)",
            "(barrier) (set stride (mul stride (u32 2)))"),
       Proven, Proven},
      {"tree reduction without a barrier",
       tree("(mul (u32 2) stride)", "(set stride (mul stride (u32 2)))"),
       Refuted, Proven, "data race on s["},
      {"tree reduction with a wrong condition",
       tree("stride", "(barrier) (set stride (mul stride (u32 2)))"), Refuted,
       Refuted, "data race on s["},
      {"tiled matmul", matmul(flat + wide + fits), Proven, Proven},
      {"tiled matmul without requirements", matmul(""), Refuted, Refuted},
      {"tiled matmul with wide groups", matmul(flat), Refuted, Refuted,
       "columns ="},
      {"tiled matmul whose index may wrap", matmul(flat + wide), Refuted,
       Refuted},
      {"a loop that writes before its barrier",
       kernel("4 1 1", "(shared s u32 8) (for i (u32 0) (u32 3) (store s "
                       "(local_index) i) (barrier) (let r (load s (sub (u32 3) "
                       "(local_index)))) (barrier))"),
       Proven, Proven},
      {"a loop whose end meets its beginning",
       kernel("4 1 1", "(shared s u32 8) (for i (u32 0) (u32 3) (store s "
                       "(local_index) i) (barrier) (let r (load s (sub (u32 3) "
                       "(local_index)))))"),
       Refuted, Proven, "data race on s["},
      {"iterations that a condition leaves without a barrier",
       kernel(
           "4 1 1",
           "(parameter n u32) (shared s u32 8) (for i (u32 0) (u32 3) (store "
           "s (rem (add (local_index) i) (u32 4)) i) (if (lt i n) (then "
           "(barrier))))"),
       Refuted, Proven, "data race on s["},
      {"accesses two iterations apart without a barrier",
       kernel(
           "4 1 1",
           "(parameter n u32) (shared s u32 8) (for i (u32 0) (u32 3) (if (eq "
           "i (u32 0)) (then (store s (local_index) i))) (if (eq i (u32 2)) "
           "(then (store s (rem (add (local_index) (u32 1)) (u32 4)) i))) "
           "(if (lt i n) (then (barrier))))"),
       Refuted, Proven, "data race on s["},
      {"an access before a loop and one after it",
       kernel(
           "4 1 1",
           "(shared s u32 4) (store s (local_index) (u32 1)) (for i (u32 0) "
           "(u32 3) (let q i)) (let r (load s (sub (u32 3) (local_index))))"),
       Refuted, Proven, "data race on s[", Unproven},
      {"an access in a loop and one after it",
       kernel("4 1 1",
              "(shared s u32 4) (for i (u32 0) (u32 3) (store s (local_index) "
              "i)) (let r (load s (sub (u32 3) (local_index))))"),
       Refuted, Proven, "data race on s[", Unproven},
      {"an access before a loop and one in it",
       kernel(
           "4 1 1",
           "(shared s u32 4) (store s (local_index) (u32 1)) (for i (u32 0) "
           "(u32 3) (let r (load s (sub (u32 3) (local_index)))) (barrier))"),
       Refuted, Proven, "data race on s[", Unproven},
      {"a product that wraps",
       kernel("4 1 1", "(shared s u32 4) (store s (mul (local_index) (u32 "
                       "2147483648)) (u32 1))"),
       Refuted, Refuted, "data race on s[0]"},
      {"a sum that wraps",
       kernel("8 1 1",
              line +
                  "(parameter n u32) (let i (global_id 0)) (if (lt (add i n) "
                  "(length y)) (then (store y i (u32 1))))"),
       Proven, Refuted, "is outside y of"},
      {"a difference that wraps",
       kernel("8 1 1",
              line +
                  "(let i (global_id 0)) (if (le i (sub (length y) (u32 1))) "
                  "(then (store y i (u32 1))))"),
       Proven, Refuted, "is outside y of 0"},
      {"a barrier in every branch",
       kernel(
           "4 1 1",
           "(parameter n u32) (shared s u32 8) (for i (u32 0) (u32 3) (store "
           "s (rem (add (local_index) i) (u32 4)) i) (if (lt i n) (then "
           "(barrier)) (else (storage_barrier))))"),
       Proven, Proven},
      {"a group barrier does not order buffers",
       kernel("4 1 1",
              line + "(requires (and (eq (group_count 0) (u32 1)) (le (u32 4) "
                     "(length y))))\n(store y (local_index) (u32 1)) (barrier) "
                     "(let r (load y (sub (u32 3) (local_index))))"),
       Refuted, Proven, "data race on y["},
      {"a storage barrier orders the buffers of one group",
       kernel("4 1 1",
              line + "(requires (and (eq (group_count 0) (u32 1)) (le (u32 4) "
                     "(length y))))\n(store y (local_index) (u32 1)) "
                     "(storage_barrier) (let r (load y (sub (u32 3) "
                     "(local_index))))"),
       Proven, Proven},
      {"a storage barrier does not order groups",
       kernel("4 1 1", line + "(requires (le (u32 4) (length y)))\n(store y "
                              "(local_index) (u32 1)) (storage_barrier) (let r "
                              "(load y (sub (u32 3) (local_index))))"),
       Refuted, Proven, "data race on y["},
      {"rounds of a loop that only shared memory separates",
       kernel("4 1 1",
              line + "(requires (and (eq (group_count 0) (u32 1)) (le (u32 8) "
                     "(length y))))\n(for i (u32 0) (u32 3) (store y (add "
                     "(local_index) i) i) (barrier))"),
       Refuted, Proven, "data race on y["},
      {"rounds that storage barriers separate",
       kernel("4 1 1",
              line + "(requires (and (eq (group_count 0) (u32 1)) (le (u32 8) "
                     "(length y))))\n(for i (u32 0) (u32 3) (store y (add "
                     "(local_index) i) i) (storage_barrier))"),
       Proven, Proven},
      {"loops of the threads at their own pace",
       kernel("4 1 1", "(shared s u32 16) (for i (u32 0) (u32 3) (store s (add "
                       "(mul (local_index) (u32 4)) i) i))"),
       Proven, Proven},
      {"loops of the threads that overlap",
       kernel("4 1 1", "(shared s u32 16) (for i (u32 0) (u32 4) (store s (add "
                       "(mul (local_index) (u32 4)) i) i))"),
       Refuted, Refuted, "data race on s["},
      {"subgroups",
       kernel("256 1 1",
              line +
                  "(requires (le (group_count 0) (length y)))\n(shared s u32 "
                  "256) (let part (subgroup_sum (local_index))) (if (eq "
                  "(lane) (u32 0)) (then (store s (subgroup_id) part))) "
                  "(barrier) (if (eq (local_index) (u32 0)) (then (store y "
                  "(group_id 0) (load s (u32 0)))))"),
       Proven, Proven},
      {"subgroups that share an element",
       kernel("256 1 1", "(shared s u32 256) (if (eq (lane) (u32 0)) (then "
                         "(store s (div (subgroup_id) (u32 2)) (u32 1))))"),
       Refuted, Proven, "data race on s["},
      {"private arrays never race",
       kernel("4 1 1",
              "(array t u32 4) (store t (u32 0) (u32 1)) (store t (load "
              "t (u32 0)) (u32 1))"),
       Proven, Unproven, "cannot exclude: write of t"},
      {"a race after an undefined read",
       kernel("4 1 1", "(shared s u32 4) (let r (load s (local_index))) "
                       "(barrier) (store s (u32 0) r)"),
       Refuted, Proven, "data race on s[0]", Refuted},
      {"an index from shared memory",
       kernel("4 1 1", "(shared s u32 4) (store s (local_index) (local_index)) "
                       "(barrier) (let i (load s (local_index))) (barrier) "
                       "(store s i (u32 0))"),
       Unproven, Unproven, "cannot exclude: write of s"},
      {"vectors, conversions and bits",
       "(kernel k (group 4 1 1) (input x f16x4) (output y u32x2)\n" + line +
           "(parameter f f32) (parameter n i32)\n(let v (load x (global_id "
           "0))) "
           "(let w (bits u32x2 v)) (let i (convert u32 (convert i32 (component "
           "v 1)))) (if (and (eq i (global_id 0)) (lt n (i32 -5))) (then "
           "(store "
           "y (and i (u32 4294967295)) w))))",
       Proven, Refuted},
      {"neighbours inside an array",
       kernel("4 1 1", "(shared s u32 8) (store s (local_index) (u32 1)) "
                       "(barrier) (let v (load s (local_index) 4))"),
       Proven, Proven, "", Refuted},
      {"neighbours behind an array",
       kernel("4 1 1", "(shared s u32 8) (store s (local_index) (u32 1)) "
                       "(barrier) (let v (load s (add (local_index) (u32 2)) "
                       "4))"),
       Proven, Refuted, "index 8 is outside s of 8 elements", Refuted},
      {"a write to a neighbour",
       kernel("4 1 1",
              "(shared s u32 8) (let i (mul (local_index) (u32 2))) (store s "
              "i (u32 1)) (let v (load s (rem (add i (u32 1)) (u32 6)) 2))"),
       Refuted, Proven, "data race on s[", Refuted},
      {"neighbours of no other thread",
       kernel("4 1 1",
              "(shared s u32 8) (let i (mul (local_index) (u32 2))) (store s "
              "i (u32 1)) (let v (load s i 2))"),
       Proven, Proven, "", Refuted},
      {"a selected vector as an index",
       kernel("4 1 1",
              "(shared s u32 4) (let i (vector u32x2 (local_index) (mul "
              "(local_index) (u32 3)))) (let four (vector u32x2 (u32 4))) "
              "(let j (select (lt i four) i (vector u32x2 (u32 3)))) (store s "
              "(component j 0) (component j 1)) (barrier) (let v (load s "
              "(component j 1)))"),
       Proven, Proven},
      // Reads of shared memory.
      {"a read without any write",
       kernel("4 1 1", "(shared s u32 4) (let r (load s (local_index)))"),
       Proven, Proven, "read of undefined s[0]", Refuted},
      {"a read of what the thread itself wrote",
       kernel("4 1 1", "(shared s u32 4) (store s (local_index) (u32 1)) (let "
                       "r (load s (local_index)))"),
       Proven, Proven},
      {"elements that half of the threads wrote",
       kernel("4 1 1", "(shared s u32 4) (if (lt (local_index) (u32 2)) (then "
                       "(store s (local_index) (u32 1)))) (barrier) (let r "
                       "(load s (local_index)))"),
       Proven, Proven, "read of undefined s[2]", Refuted},
      {"elements that two branches wrote",
       kernel("4 1 1",
              "(shared s u32 4) (if (lt (local_index) (u32 2)) (then (store s "
              "(local_index) (u32 1))) (else (store s (sub (u32 5) "
              "(local_index)) (u32 1)))) (barrier) (let r (load s (sub (u32 3) "
              "(local_index))))"),
       Proven, Proven},
      {"elements written in reverse",
       kernel("4 1 1", "(shared s u32 4) (store s (sub (u32 3) (local_index)) "
                       "(u32 1)) (barrier) (let r (load s (local_index)))"),
       Proven, Proven},
      {"elements written by a rotation",
       kernel("4 1 1", "(shared s u32 4) (store s (rem (add (local_index) (u32 "
                       "1)) (u32 4)) (u32 1)) (barrier) (let r (load s "
                       "(local_index)))"),
       Proven, Proven},
      {"elements written by an exchange",
       kernel("4 1 1", "(shared s u32 4) (store s (xor (local_index) (u32 1)) "
                       "(u32 1)) (barrier) (let r (load s (local_index)))"),
       Proven, Proven},
      {"a transposed tile",
       kernel(
           "4 3 1",
           "(shared s u32 12) (store s (add (mul (local_id 0) (u32 3)) "
           "(local_id 1)) (u32 1)) (barrier) (let r (load s (local_index)))"),
       Proven, Proven},
      {"a tile that leaves gaps",
       kernel(
           "4 3 1",
           "(shared s u32 16) (store s (add (mul (local_id 1) (u32 5)) "
           "(local_id 0)) (u32 1)) (barrier) (let r (load s (local_index)))"),
       Proven, Proven, "read of undefined s[4]", Refuted},
      {"elements that each thread wrote in a loop",
       kernel("4 1 1",
              "(shared s u32 16) (for i (u32 0) (u32 3) (store s (add (mul "
              "(local_index) (u32 4)) i) i)) (barrier) (for i (u32 0) (u32 15) "
              "(let r (load s i)))"),
       Proven, Proven},
      {"a loop that writes one element less",
       kernel("4 1 1",
              "(shared s u32 16) (for i (u32 0) (u32 2) (store s (add (mul "
              "(local_index) (u32 4)) i) i)) (barrier) (for i (u32 0) (u32 15) "
              "(let r (load s i)))"),
       Proven, Proven, "read of undefined s[3]", Refuted},
      {"a loop with a number of iterations that may be too small",
       kernel("4 1 1",
              "(parameter n u32) (requires (le n (u32 4)))\n(shared s u32 16) "
              "(for i (u32 0) (sub n (u32 1)) (store s (add (mul (local_index) "
              "(u32 4)) i) i)) (barrier) (let r (load s (local_index)))"),
       Proven, Proven, "read of undefined s[", Refuted},
      {"one thread that writes for all",
       kernel("4 1 1",
              "(shared s u32 4) (if (eq (local_index) (u32 2)) (then (for i "
              "(u32 0) (u32 3) (store s i i)))) (barrier) (let r (load s "
              "(local_index)))"),
       Proven, Proven, "", Unproven},
      {"a first thread that writes for all",
       kernel("4 1 1",
              "(shared s u32 4) (if (eq (local_index) (u32 0)) (then (for i "
              "(u32 0) (u32 3) (store s i i)))) (barrier) (let r (load s "
              "(local_index)))"),
       Proven, Proven},
      {"a barrier that only some launches pass",
       kernel("4 1 1",
              "(parameter n u32) (shared s u32 4) (store s (local_index) n) "
              "(if (lt n (u32 3)) (then (barrier))) (let r (load s (sub (u32 "
              "3) (local_index))))"),
       Refuted, Proven, "data race on s[3]", Unproven},
      {"a write and a read under one condition",
       kernel("4 1 1",
              "(parameter n u32) (shared s u32 4) (if (lt n (u32 3)) (then "
              "(store s (local_index) n) (barrier))) (if (lt n (u32 2)) (then "
              "(let r (load s (sub (u32 3) (local_index))))))"),
       Proven, Proven},
      {"a read without the condition of the write",
       kernel("4 1 1",
              "(parameter n u32) (shared s u32 4) (if (lt n (u32 3)) (then "
              "(store s (local_index) n) (barrier))) (let r (load s (sub (u32 "
              "3) (local_index))))"),
       Proven, Proven, "read of undefined s[", Refuted},
      {"a write after a loop of the thread's own length",
       kernel("4 1 1",
              "(shared s u32 4) (var n (local_index)) (while (test (lt (u32 0) "
              "n)) (set n (sub n (u32 1)))) (store s (add (local_index) n) n) "
              "(barrier) (let r (load s (local_index)))"),
       Proven, Proven},
      {"a write after a loop that does not matter",
       kernel("4 1 1",
              "(shared s u32 4) (var n (local_index)) (while (test (lt (u32 0) "
              "n)) (set n (sub n (u32 1)))) (store s (local_index) n) "
              "(barrier) (let r (load s (sub (u32 3) (local_index))))"),
       Proven, Proven},
      {"a read before the write of the same iteration",
       kernel("4 1 1",
              "(shared s u32 4) (for i (u32 0) (u32 3) (let r (load s "
              "(local_index))) (barrier) (store s (local_index) i) (barrier))"),
       Proven, Proven, "read of undefined s[0]", Refuted},
      {"a group of one thread",
       kernel("1 1 1", "(shared s u32 2) (store s (u32 0) (u32 1)) (let r "
                       "(load s (u32 0))) (let q (load s (u32 1)))"),
       Proven, Proven, "read of undefined s[1]", Refuted},
      {"an atomic operation on undefined memory",
       kernel("4 1 1", "(shared s u32 1) (let r (atomic_add s (u32 0) (u32 "
                       "1)))"),
       Proven, Proven, "read of undefined s[0]", Refuted},
      {"an atomic operation after a first value",
       kernel("4 1 1",
              "(shared s u32 1) (if (eq (local_index) (u32 0)) (then (store s "
              "(u32 0) (u32 0)))) (barrier) (let r (atomic_add s (u32 0) (u32 "
              "1))) (barrier) (let q (load s (u32 0)))"),
       Proven, Proven},
      {"one element of each full subgroup",
       "(kernel k (group 128 1 1) (subgroup 32) (shared s u32 4)\n(if (eq "
       "(lane) (u32 0)) (then (store s (subgroup_id) (u32 1)))) (barrier) (let "
       "r (load s (rem (local_index) (u32 4)))))",
       Proven, Proven},
      {"an element of a subgroup that may not exist",
       "(kernel k (group 128 1 1) (shared s u32 128)\n(if (eq (lane) (u32 0)) "
       "(then (store s (subgroup_id) (u32 1)))) (barrier) (let r (load s (u32 "
       "1))))",
       Proven, Proven, "", Unproven},
      // The two threads of a proof may be one here.
      {"an element that only its reader could have written",
       "(kernel k (group 32 1 1) (subgroup 32) (shared s u32 32)\n(if (ne "
       "(lane) (u32 0)) (then (store s (local_index) (u32 1)))) (barrier) (if "
       "(eq (lane) (u32 0)) (then (let r (load s (local_index))))))",
       Proven, Proven, "read of undefined s[0]", Refuted},
      // Loops.
      {"a loop without an end", kernel("4 1 1", "(while (test (bool true)))"),
       Proven, Proven, "the loop never ends", Proven, Refuted},
      {"a loop that forgets to count",
       kernel("4 1 1", "(parameter n u32) (var i (u32 0)) (while (test (lt i "
                       "n)) (let j (add i (u32 1))))"),
       Proven, Proven, "the loop never ends", Proven, Refuted},
      {"a loop that counts only sometimes",
       kernel("1 1 1",
              "(var i (u32 0)) (while (test (lt i (length x))) (if (lt (u32 0) "
              "(load x i)) (then (set i (add i (u32 1))))))"),
       Proven, Proven, "the loop never ends", Proven, Refuted},
      {"a loop that counts",
       kernel("4 1 1", "(parameter n u32) (var i (local_index)) (while (test "
                       "(lt i n)) (set i (add i (u32 1))))"),
       Proven, Proven},
      {"a loop that counts by four and may wrap",
       kernel("4 1 1", "(parameter n u32) (var i (u32 0)) (while (test (lt i "
                       "n)) (set i (add i (u32 4))))"),
       Proven, Proven, "an endless loop at 2:", Proven, Unproven},
      {"a loop that counts by four",
       kernel("4 1 1",
              "(parameter n u32) (requires (le n (u32 4294967292)))\n(var i "
              "(u32 0)) (while (test (lt i n)) (set i (add i (u32 4))))"),
       Proven, Proven},
      {"a loop that ends at one value",
       kernel("4 1 1", "(parameter n u32) (var i (u32 0)) (while (test (ne i "
                       "n)) (set i (add i (u32 1))))"),
       Proven, Proven},
      {"a loop that may step over its last value",
       kernel("4 1 1", "(parameter n u32) (var i (u32 0)) (while (test (ne i "
                       "n)) (set i (add i (u32 2))))"),
       Proven, Proven, "an endless loop", Proven, Unproven},
      {"a loop that divides",
       kernel("4 1 1",
              "(parameter n u32) (var rest n) (while (test (lt (u32 1) rest)) "
              "(set rest (div (add rest (u32 255)) (u32 256))))"),
       Proven, Proven},
      {"a loop that divides and never gets below two",
       kernel("4 1 1",
              "(parameter n u32) (var rest n) (while (test (lt (u32 1) rest)) "
              "(set rest (div (add rest (u32 3)) (u32 2))))"),
       Proven, Proven, "the loop never ends", Proven, Refuted},
      {"a signed loop down to zero",
       kernel("4 1 1", "(parameter n i32) (var i n) (while (test (le (i32 0) "
                       "i)) (set i (sub i (i32 1))))"),
       Proven, Proven},
      {"an unsigned loop down to zero",
       kernel("4 1 1", "(parameter n u32) (var i n) (while (test (le (u32 0) "
                       "i)) (set i (sub i (u32 1))))"),
       Proven, Proven, "an endless loop", Proven, Unproven},
      {"a merge of two rows",
       kernel(
           "1 1 1",
           "(parameter n u32) (parameter m u32) (requires (and (lt n (u32 "
           "1000)) (lt m (u32 1000))))\n(var i (u32 0)) (var j (u32 0)) "
           "(while (test (and (lt i n) (lt j m))) (if (lt (load x i) (load x "
           "j)) (then (set i (add i (u32 1)))) (else (set j (add j (u32 "
           "1))))))"),
       Proven, Refuted, "is outside x"},
      {"a search that data ends",
       kernel("1 1 1", "(var i (u32 0)) (while (test (lt (u32 0) (load x i))) "
                       "(set i (add i (u32 1))))"),
       Proven, Refuted},
      {"a condition that the loop computes first",
       kernel(
           "4 1 1",
           "(parameter n u32) (var i (u32 0)) (while (test (let more (lt i "
           "n)) (and more (lt (load x (u32 0)) (u32 5)))) (set i (add i (u32 "
           "1))))"),
       Proven, Refuted},
      {"a loop that waits for other groups",
       kernel("4 1 1", "(var r (u32 0)) (while (test (lt r (u32 9))) (let q "
                       "(atomic_add y (u32 0) (u32 1))) (set r q))"),
       Proven, Refuted, "an endless loop", Proven, Unproven},
      // The values that a loop leaves in a variable.
      {"a loop whose inner loop goes on changing its variable",
       kernel("4 1 1",
              "(shared s u32 8) (var v (u32 1)) (while (test (lt v (u32 4))) "
              "(for i (u32 0) (u32 3) (set v (mul v (u32 2))))) (if (eq "
              "(local_index) (u32 0)) (then (store s v v)))"),
       Proven, Refuted, "index 16 is outside s", Proven, Unproven},
      {"a loop that changes its variable before the condition",
       kernel("4 1 1",
              "(shared s u32 8) (var v (u32 4)) (while (test (set v (rem (add "
              "v (u32 4)) (u32 8))) (lt v (u32 4)))) (if (eq (local_index) "
              "(u32 0)) (then (store s (add v (u32 4)) v)))"),
       Proven, Refuted, "index 8 is outside s"},
      {"a loop in a loop",
       kernel("4 1 1",
              "(parameter n u32) (var i (u32 0)) (while (test (lt i n)) (var j "
              "i) (while (test (lt (u32 0) j)) (set j (div j (u32 2)))) (set i "
              "(add i (u32 1))))"),
       Proven, Proven},
      {"an inner loop that undoes the count",
       kernel(
           "4 1 1",
           "(parameter n u32) (var i (u32 0)) (while (test (lt i n)) (set i "
           "(add i (u32 1))) (while (test (lt (u32 0) i)) (set i (sub i (u32 "
           "1)))))"),
       Proven, Proven, "the loop never ends", Proven, Refuted},
      {"signed arithmetic",
       kernel("8 1 1",
              line +
                  "(let i (convert i32 (global_id 0))) (let j (div (neg (mul "
                  "i (i32 3))) (i32 -3))) (if (lt (global_id 0) (u32 1000)) "
                  "(then (store y (convert u32 j) (u32 1))))"),
       Proven, Refuted}};
  parallel(cases.size(), [&](size_t i) {
    const auto &c = cases[i];
    const auto start = std::chrono::steady_clock::now();
    const auto result = verifyKernel(parseKernel(c.text), Patience);
    if (verbose) {
      const std::chrono::duration<double> t =
          std::chrono::steady_clock::now() - start;
      static std::mutex guard;
      std::lock_guard lock(guard);
      std::cout << t.count() << " s  " << c.what << "\n";
    }
    const auto all = "\n  races: " + result.raceDetail +
                     "\n  bounds: " + result.boundsDetail +
                     "\n  reads: " + result.readDetail +
                     "\n  loops: " + result.loopDetail;
    require(result.races == c.races && result.bounds == c.bounds &&
                result.reads == c.reads && result.loops == c.loops,
            std::string(c.what) + ": races " + name(result.races) +
                ", bounds " + name(result.bounds) + ", reads " +
                name(result.reads) + ", loops " + name(result.loops) + all);
    require((result.races == Proven) == result.raceDetail.empty() &&
                (result.bounds == Proven) == result.boundsDetail.empty() &&
                (result.reads == Proven) == result.readDetail.empty() &&
                (result.loops == Proven) == result.loopDetail.empty(),
            std::string(c.what) + ": details" + all);
    require(all.find(c.detail) != std::string::npos,
            std::string(c.what) + ": expected " + c.detail + all);
  });
}

// Returns what the buffers hold afterwards.
std::vector<std::vector<uint32_t>>
run(const Kernel &kernel, std::vector<std::vector<uint32_t>> contents,
    std::vector<uint32_t> parameters, std::array<uint32_t, 3> groups,
    InterpreterOptions options = {}) {
  std::vector<std::unique_ptr<DeviceBuffer>> owned;
  std::vector<DeviceBuffer *> buffers;
  for (const auto &c : contents) {
    owned.push_back(std::make_unique<DeviceBuffer>(c.size() * 4));
    owned.back()->write(0, std::as_bytes(std::span(c)));
    buffers.push_back(owned.back().get());
  }
  runKernelCPU(kernel, {buffers, parameters, groups}, options);
  for (size_t i = 0; i < contents.size(); ++i)
    if (!contents[i].empty())
      std::memcpy(contents[i].data(), buffers[i]->contents().data(),
                  contents[i].size() * 4);
  return contents;
}
void requirements() {
  const auto launch = [](const std::string &condition, uint32_t n, uint32_t m,
                         std::array<uint32_t, 3> groups = {2, 1, 1}) {
    const auto k = parseKernel(
        "(kernel k (group 4 1 1) (output y u32) (parameter n u32) (parameter m "
        "i32)\n;@ a.ml:3:5\n(requires " +
        condition + "))");
    return message([&] { run(k, {{0, 0, 0}}, {n, m}, groups); });
  };
  const std::vector<std::tuple<std::string, uint32_t, uint32_t, bool>> cases{
      {"(le (global_count 0) n)", 8, 0, true},
      {"(le (global_count 0) n)", 7, 0, false},
      {"(eq (length y) (add (group_count 0) (group_count 1)))", 0, 0, true},
      // Exact arithmetic: no product wraps, and differences may be negative.
      {"(lt (mul n n) (u32 1))", 65536, 0, false},
      {"(lt (mul (mul n n) n) (u32 1))", 0xffffffff, 0, false},
      {"(lt (sub n (u32 5)) (u32 1))", 4, 0, true},
      {"(eq (div n (u32 0)) (rem n (u32 0)))", 4, 0, true},
      {"(eq (div m (i32 2)) (i32 -3))", 0, uint32_t(-7), true},
      {"(eq (rem m (i32 2)) (i32 -1))", 0, uint32_t(-7), true},
      {"(and (eq (abs m) (i32 7)) (eq (neg m) (max m (i32 7))))", 0,
       uint32_t(-7), true},
      {"(or (ne n (u32 1)) (not (le (min n (u32 3)) (u32 1))))", 1, 0, false},
      {"(bool false)", 0, 0, false}};
  for (const auto &[condition, n, m, ok] : cases)
    require(launch(condition, n, m).empty() == ok, "requirement " + condition);
  require(launch("(le (mul (global_count 0) n) (add (length y) (u32 1)))", 7, 0)
                  .find("kernel k a.ml:3:5: the launch does not meet the "
                        "requirement (global_count.x * n) <= (Array.length y + "
                        "1): global_count.x = 8, n = 7, Array.length y = 3") !=
              std::string::npos,
          "requirement diagnostic");
  require(launch("(bool false)", 0, 0, {0, 1, 1}).empty(),
          "no groups need no requirement");
  const auto rejected = [](const std::string &condition) {
    return message([&] {
      parseKernel("(kernel k (group 4 1 1) (input x u32) (parameter n u32) "
                  "(parameter f f32) (requires " +
                  condition + "))");
    });
  };
  for (const auto &[condition, part] : std::vector<std::array<std::string, 2>>{
           {"n", "expected bool"},
           {"(eq (load x (u32 0)) n)", "a requirement consists of"},
           {"(eq (global_id 0) n)", "a requirement consists of"},
           {"(lt f (f32 0x0))", "a requirement consists of"},
           {"(eq (shl n (u32 1)) n)", "a requirement consists of"},
           {"(eq (convert i32 n) (i32 1))", "a requirement consists of"},
           {"(eq (mul (mul n n) (mul n n)) n)", "at most three numbers"},
           {"(eq i n)", "unknown name i"}})
    require(rejected(condition).find(part) != std::string::npos,
            "accepted requirement " + condition + ": " + rejected(condition));
  // The verifier uses the same exact arithmetic.
  const auto races = [](const std::string &condition) {
    return verifyKernel(
               parseKernel("(kernel k (group 4 1 1) (output y u32) "
                           "(parameter n u32) (parameter m i32)\n" +
                           line + "(requires " + condition +
                           ") (store y (mul (global_id 0) n) (u32 1)))"),
               Patience)
        .races;
  };
  require(
      races("(and (lt (u32 0) n) (le (mul (global_count 0) n) (length y)))") ==
          Proven,
      "a stride whose products do not wrap");
  require(races("(lt (u32 0) n)") == Refuted, "a stride whose products wrap");
  require(races("(and (eq n (u32 1)) (lt (sub m (i32 1)) (div m (i32 -2))))") ==
              Proven,
          "signed requirements");
  require(message([&] {
            races("(lt (add n (u32 1)) n)");
          }).find("no launch meets the requirements") != std::string::npos,
          "impossible requirements");
}
void withoutSolver() {
  setenv("SCONEML_Z3", "/nonexistent/z3", 1);
  const auto text = message([] {
    verifyKernel(
        parseKernel(kernel("8 1 1", "(store y (global_id 0) (u32 1))")));
  });
  unsetenv("SCONEML_Z3");
  require(text.find("install z3 or name it in SCONEML_Z3") != std::string::npos,
          "missing solver: " + text);
}

// Random kernels over all features that decide which accesses can meet.
class Generator {
public:
  explicit Generator(uint32_t seed) : random(seed) {}
  // Half of the kernels are correct but for at most one place.
  std::string kernel() {
    if (random() % 2)
      return pattern();
    static const std::vector<std::string> groups{"4 1 1", "2 2 1", "3 1 2",
                                                 "8 1 1", "1 1 1"};
    std::string head = "(kernel random (group " + pick(groups) +
                       ")\n(input x u32) (output y u32) (output z u32)\n"
                       "(parameter p u32) (parameter q i32)\n";
    if (chance(3))
      head += "(requires (and (eq (group_count 1) (u32 1)) (eq (group_count 2) "
              "(u32 1))))\n";
    if (chance(3))
      head += "(requires (le (global_count 0) " +
              pick({"(length y)", "p", "(mul p (u32 2))", "(u32 8)"}) + "))\n";
    if (chance(4))
      head += "(requires (le (mul (global_count 1) p) (length y)))\n";
    head += "(shared s u32 8)\n(var r (u32 " + number(4) + "))\n";
    names = {"r"}, mutables = {"r"};
    return head + statements(3, 2 + random() % 4) + ")";
  }
  std::mt19937 random;

private:
  // Threads write their own elements and read others after barriers. In most
  // kernels one barrier is missing or of the wrong kind, or one index is wrong.
  std::string pattern() {
    const auto size = pick({"2", "4", "8"});
    threads = size;
    steps.clear();
    const auto body = moves(3, 1 + random() % 3);
    std::string text = "(kernel pattern (group " + size +
                       " 1 1)\n(input x u32) (output y u32) (output z u32)\n"
                       "(parameter p u32) (parameter q i32)\n" +
                       line +
                       "(requires (le (global_count 0) (length y)))\n"
                       "(shared s u32 8)\n(var r (u32 0))\n" +
                       body + ")";
    const std::string marks = "BSI"; // group and storage barriers, indices
    std::vector<size_t> found;
    for (size_t i = text.find("(var r"); i < text.size(); ++i)
      if (marks.find(text[i]) != std::string::npos)
        found.push_back(i);
    const size_t wrong = found.empty() || chance(5)
                             ? text.size()
                             : found[random() % found.size()];
    const auto other = pick(
        {"(rem (add (local_index) (u32 1)) (u32 2))",
         "(div (local_index) (u32 2))", "(mul (local_index) (u32 2147483648))",
         "(sub (local_index) (u32 1))", "(add (local_index) p)", "(u32 0)"});
    std::string result;
    for (size_t i = 0; i < text.size(); ++i) {
      const bool is = std::binary_search(found.begin(), found.end(), i);
      if (!is)
        result += text[i];
      else if (text[i] == 'I')
        result += i == wrong ? other : "(local_index)";
      else if (i != wrong)
        result += text[i] == 'B' ? "(barrier)" : "(storage_barrier)";
      else if (chance(3))
        result += text[i] == 'B' ? "(storage_barrier)" : "(barrier)";
    }
    return result;
  }
  std::string threads;
  std::vector<std::string> steps; // loop counters
  std::string neighbor() {
    const auto by = !steps.empty() && chance(2) ? pick(steps) : "(u32 1)";
    return pick({"(rem (add (local_index) " + by + ") (u32 " + threads + "))",
                 "(sub (u32 " + std::to_string(std::stoi(threads) - 1) +
                     ") (local_index))",
                 "(xor (local_index) (u32 1))"});
  }
  std::string moves(int depth, int count) {
    std::string result;
    for (int i = 0; i < count; ++i)
      result += move(depth) + "\n";
    return result;
  }
  std::string move(int depth) {
    const auto v = "v" + std::to_string(next++);
    const auto counter = steps.empty() ? "p" : pick(steps);
    switch (random() % (depth ? 9 : 4)) {
    case 0:
    case 1:
    case 2: {
      const std::string write = "(store s I (u32 1))",
                        read = "(let " + v + " (load s " + neighbor() + "))";
      const bool first = chance(2);
      return (first ? write : read) + "B" + (first ? read : write) + "B";
    }
    case 3: {
      const std::string base = "(add (mul (group_id 0) (u32 " + threads + ")) ";
      return "(store y " + base + "I) (u32 1))S(let " + v + " (load y " + base +
             neighbor() + ")))S";
    }
    case 4:
      return "(if (" + pick({"lt", "eq"}) + " " + counter + " (u32 " +
             number(3) + ")) (then " + moves(depth - 1, 1 + random() % 2) +
             ")" + (chance(3) ? " (else " + moves(depth - 1, 1) + ")" : "") +
             ")";
    case 5:
      return "(set r (u32 0)) (while (test (lt r (u32 3))) " +
             moves(depth - 1, 1 + random() % 2) + "(set r (add r (u32 1))))";
    default: {
      steps.push_back(v);
      const auto body = moves(depth - 1, 1 + random() % 2);
      steps.pop_back();
      return "(for " + v + " (u32 0) (u32 " + number(4) + ") " + body + ")";
    }
    }
  }
  std::vector<std::string> names, mutables;
  size_t next = 0;
  bool chance(int n) { return random() % n == 0; }
  std::string pick(const std::vector<std::string> &x) {
    return x[random() % x.size()];
  }
  std::string number(uint32_t limit) {
    return std::to_string(random() % limit);
  }
  std::string leaf() {
    if (!names.empty() && chance(3))
      return pick(names);
    return pick({"(global_id 0)", "(global_id 1)", "(local_id 0)",
                 "(local_index)", "(local_index)", "(group_id 0)", "p",
                 "(u32 " + number(9) + ")", "(lane)", "(global_count 0)",
                 "(convert u32 q)"});
  }
  std::string value(int depth) {
    if (!depth || chance(3))
      return leaf();
    const auto a = value(depth - 1);
    switch (random() % 9) {
    case 0:
    case 1:
      return "(add " + a + " " + value(depth - 1) + ")";
    case 2:
      return "(mul " + a + " " + pick({"(u32 2)", "(u32 4)", "p"}) + ")";
    case 3:
      return "(" + pick({"rem", "div"}) + " " + a + " " +
             pick({"(u32 2)", "(u32 4)", "(u32 8)", "p"}) + ")";
    case 4:
      return "(" + pick({"and", "xor", "or", "shl", "shr"}) + " " + a +
             " (u32 " + number(8) + "))";
    case 5:
      return "(sub " + a + " " + leaf() + ")";
    case 6:
      return "(" + pick({"min", "max"}) + " " + a + " " + leaf() + ")";
    case 7:
      return "(select " + condition() + " " + a + " " + leaf() + ")";
    default:
      if (chance(3)) {
        const std::string wide = pick({"2", "4"});
        return "(component (load " + pick({"x", "s", "y"}) + " " + a + " " +
               wide + ") " + pick({"0", "1"}) + ")";
      }
      return "(load " + pick({"x", "x", "s", "y"}) + " " + a + ")";
    }
  }
  std::string condition() {
    const auto a = value(1);
    return "(" + pick({"lt", "le", "eq", "ne"}) + " " + a + " " +
           pick({"(length y)", "(u32 " + number(8) + ")", leaf()}) + ")";
  }
  // Conditions that are equal in a group, so that barriers may depend on them.
  std::string uniform() {
    return "(lt " + pick({"p", "(group_id 0)", "r", "(load x (u32 0))"}) +
           " (u32 " + number(6) + "))";
  }
  std::string statements(int depth, int count) {
    std::string result;
    const auto outer = names;
    for (int i = 0; i < count; ++i)
      result += statement(depth) + "\n";
    names = outer;
    return result;
  }
  std::string statement(int depth) {
    switch (random() % (depth ? 13 : 8)) {
    case 0:
    case 1:
    case 2:
      return "(store " + pick({"s", "s", "y", "z"}) + " " + value(2) + " " +
             value(1) + ")";
    case 3:
      return pick({"(barrier)", "(barrier)", "(storage_barrier)"});
    case 4:
      return "(set r " + value(1) + ")";
    case 5: {
      const auto text = value(2), v = "v" + std::to_string(next++);
      names.push_back(v);
      return "(let " + v + " " + text + ")";
    }
    case 6: {
      const auto text = value(1), v = "v" + std::to_string(next++);
      return "(let " + v + " (atomic_add " + pick({"s", "y"}) + " " + text +
             " (u32 1)))";
    }
    case 7:
      return "(set r (add r (u32 1)))";
    case 8:
    case 9:
      return "(if " + (chance(2) ? condition() : uniform()) + " (then " +
             statements(depth - 1, 1 + random() % 2) + ")" +
             (chance(2)
                  ? " (else " + statements(depth - 1, 1 + random() % 2) + ")"
                  : "") +
             ")";
    case 10:
    case 11: {
      const auto last = pick({"(u32 1)", "(u32 3)", "(rem p (u32 4))", "r"}),
                 v = "i" + std::to_string(next++);
      const auto outer = names;
      names.push_back(v);
      const auto body = statements(depth - 1, 1 + random() % 3);
      names = outer;
      return "(for " + v + " " + pick({"(u32 0)", "(u32 1)"}) + " " + last +
             " " + body + ")";
    }
    default:
      return std::string("(while (test ") +
             (chance(3) ? "(store s (local_index) r) " : "") + "(lt r (u32 " +
             number(6) + "))) " + statements(depth - 1, 1 + random() % 2) +
             "(set r (add r (u32 1))))";
    }
  }
};
void fuzz(uint32_t seed, size_t kernels, bool verbose) {
  std::array<std::atomic<size_t>, 3> races{}, bounds{}, reads{}, loops{};
  std::atomic<size_t> rejected = 0, runs = 0, unmet = 0, dynamic = 0;
  parallel(kernels, [&](size_t i) {
    Generator g(seed + uint32_t(i));
    const auto text = g.kernel();
    std::optional<Kernel> kernel;
    try {
      kernel = parseKernel(text);
    } catch (const std::invalid_argument &) {
      ++rejected; // a barrier that not all threads reach
      return;
    }
    KernelVerification result;
    try {
      result = verifyKernel(*kernel, 300);
    } catch (const std::invalid_argument &) {
      ++rejected; // requirements that exclude each other
      return;
    } catch (const std::exception &error) {
      throw std::runtime_error(std::string(error.what()) + "\n" + text);
    }
    ++races[size_t(result.races)];
    ++bounds[size_t(result.bounds)];
    ++reads[size_t(result.reads)];
    ++loops[size_t(result.loops)];
    bool found = false;
    for (int launch = 0; launch < 60; ++launch) {
      const auto small = [&](uint32_t n) { return uint32_t(g.random() % n); };
      std::vector<std::vector<uint32_t>> contents(3);
      for (auto &c : contents) {
        c.resize(small(3) ? 8 + small(40) : small(8));
        for (auto &v : c)
          v = small(4) ? small(8) : uint32_t(g.random());
      }
      const std::vector<uint32_t> parameters{small(8) ? small(12)
                                                      : uint32_t(g.random()),
                                             uint32_t(int(small(12)) - 6)};
      const std::array<uint32_t, 3> groups{1 + small(3), 1 + small(2),
                                           1 + small(2)};
      for (int errors = 0; errors < 3; ++errors)
        try {
          ++runs;
          run(*kernel, contents, parameters, groups,
              {.reportRaces = errors < 2,
               .reportUndefined = errors == 2,
               .reportEndless = errors == 2,
               .reportBounds = errors == 1,
               .steps = 2000});
        } catch (const KernelRace &error) {
          found = true;
          require(result.races != Proven,
                  "refuted proof: " + std::string(error.what()) + "\n" + text);
        } catch (const KernelIndexError &error) {
          require(result.bounds != Proven,
                  "refuted bounds: " + std::string(error.what()) + "\n" + text);
        } catch (const KernelUndefinedRead &error) {
          require(result.reads != Proven,
                  "refuted reads: " + std::string(error.what()) + "\n" + text);
        } catch (const KernelEndlessLoop &error) {
          require(result.loops != Proven,
                  "refuted loops: " + std::string(error.what()) + "\n" + text);
        } catch (const std::invalid_argument &) {
          ++unmet;
        } catch (const std::runtime_error &) {
        }
    }
    dynamic += found;
    if (verbose && result.races == Unproven) {
      static std::mutex guard;
      std::lock_guard lock(guard);
      std::cout << (found ? "race" : "no race found")
                << " but unproven: " << result.raceDetail << "\n"
                << text << "\n";
    }
  });
  std::cout << "Random kernels: " << kernels - rejected << " verified, races "
            << races[1] << " proven, " << races[2] << " refuted, " << races[0]
            << " open; bounds " << bounds[1] << " proven, " << bounds[2]
            << " refuted, " << bounds[0] << " open; reads " << reads[1]
            << " proven, " << reads[2] << " refuted, " << reads[0]
            << " open; loops " << loops[1] << " proven, " << loops[2]
            << " refuted, " << loops[0] << " open; " << runs - unmet
            << " launches, races found in " << dynamic << " kernels\n";
  if (kernels >= 60)
    require(races[1] && races[2] && bounds[1] && bounds[2] && reads[1] &&
                reads[2] && loops[1],
            "random kernels cover too little");
}
// One run of a kernel on symbols gives what the interpreter gives for all
// contents, also where threads race, since both follow one schedule.
void symbolic(uint32_t seed, size_t kernels) {
  std::atomic<size_t> compared = 0, unknown = 0, dependent = 0, launches = 0;
  parallel(kernels, [&](size_t i) {
    Generator g(seed + uint32_t(i));
    const auto text = g.kernel();
    std::optional<Kernel> kernel;
    try {
      kernel = parseKernel(text);
    } catch (const std::invalid_argument &) {
      return;
    }
    const auto small = [&](uint32_t n) { return uint32_t(g.random() % n); };
    for (int launch = 0; launch < 8; ++launch) {
      std::vector<uint32_t> lengths;
      for (int k = 0; k < 3; ++k)
        lengths.push_back(small(3) ? 8 + small(20) : small(8));
      const std::vector<uint32_t> parameters{small(12),
                                             uint32_t(int(small(12)) - 6)};
      const std::array<uint32_t, 3> groups{1 + small(3), 1 + small(2), 1};
      Values values(Tiny::Exact);
      std::vector<std::vector<ValueId>> results;
      try {
        results = runKernelSymbolic(*kernel, {lengths, parameters, groups},
                                    values, {.steps = 2000});
      } catch (const KernelDataDependence &) {
        ++dependent;
        continue;
      } catch (const KernelLoopLimit &) {
        continue;
      } catch (const std::invalid_argument &) {
        continue;
      }
      ++launches;
      std::vector<ValueId> roots;
      for (const auto &r : results)
        roots.insert(roots.end(), r.begin(), r.end());
      std::vector<uint8_t> isKnown;
      const auto zero = [](uint32_t, uint32_t) { return 0u; };
      for (auto root : roots)
        isKnown.push_back(!values.evaluate(std::array{root}, zero).hasUnknown);
      for (int round = 0; round < 8; ++round) {
        std::vector<std::vector<uint32_t>> contents;
        for (auto length : lengths)
          for (auto &x : contents.emplace_back(length))
            x = small(3) ? small(9) : uint32_t(g.random());
        const auto after =
            run(*kernel, contents, parameters, groups,
                {.reportRaces = false, .reportUndefined = false});
        const auto e = values.evaluate(roots, [&](uint32_t array, uint32_t k) {
          return contents[array][k];
        });
        size_t at = 0;
        for (size_t k = 0; k < results.size(); ++k)
          for (size_t n = 0; n < results[k].size(); ++n, ++at) {
            ++(isKnown[at] ? compared : unknown);
            require(!isKnown[at] || e.bits[roots[at]] == after[k][n],
                    "a run on symbols gives another element " +
                        std::to_string(n) + " of buffer " + std::to_string(k) +
                        "\n" + text);
          }
      }
    }
  });
  std::cout << "Symbolic runs: " << launches << " launches, " << compared
            << " elements agree, " << unknown << " are unknown, " << dependent
            << " launches depend on contents\n";
  require(launches > dependent / 2 && compared > unknown,
          "symbolic runs cover too little");
}
} // namespace
int main(int argc, char **argv) {
  try {
    // known [verbose] | requirements | fuzz COUNT [SEED [verbose]] |
    // symbolic COUNT [SEED]
    const std::string part = argc > 1 ? argv[1] : "";
    if (part == "known")
      known(argc > 2);
    else if (part == "requirements") {
      requirements();
      withoutSolver();
    } else if (part == "fuzz" && argc > 2)
      fuzz(argc > 3 ? uint32_t(std::stoul(argv[3])) : 34, std::stoul(argv[2]),
           argc > 4);
    else if (part == "symbolic" && argc > 2)
      symbolic(argc > 3 ? uint32_t(std::stoul(argv[3])) : 1,
               std::stoul(argv[2]));
    else
      throw std::invalid_argument(
          "expected known, requirements, fuzz COUNT or symbolic COUNT");
    std::cout << "Kernel verification contracts passed: " << part << "\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << "\n";
    return 1;
  }
}
