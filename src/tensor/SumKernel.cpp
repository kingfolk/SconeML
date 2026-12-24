// The reductions in the kernel form (docs/kernels.md).
#include "src/tensor/SumGPU.h"
#include <bit>
#include <stdexcept>
namespace sconeml::tensor {
namespace {
std::string word(size_t n) { return "(u32 " + std::to_string(n) + ")"; }
std::string call(const char *operation, const std::string &a,
                 const std::string &b) {
  return "(" + std::string(operation) + " " + a + " " + b + ")";
}
// What a reduction does with numbers. Extrema compare integers that order as
// the elements do; NaNs become the extreme one.
class Arithmetic {
public:
  Arithmetic(const SumKernelShape &s)
      : half(s.type == MetalElementType::F16),
        f32(half || s.type == MetalElementType::F32),
        sum(s.reduction == Reduction::Sum),
        maximum(s.reduction == Reduction::Maximum) {
    stored = !f32 ? (sum ? "u32" : "i32") : sum ? "f32" : "u32";
    partial = f32 && sum ? "f32" : sum ? "u32" : "i32";
    input = half && s.first ? "f16" : stored;
    output = half && s.last ? "f16" : stored;
    least = "(i32 -2147483648)", greatest = "(i32 2147483647)";
  }
  bool half, f32, sum, maximum;
  // Element types: of the buffers of this pass, between passes, and of the
  // numbers that are added.
  std::string input, output, stored, partial;
  std::string least, greatest;
  std::string identity() const {
    return !sum ? (maximum ? least : greatest) : f32 ? "(f32 0x0)" : word(0);
  }
};
class Writer {
public:
  explicit Writer(const SumKernelShape &s) : s(s), a(s) {}
  std::string run() {
    const bool alone = s.threads == 1;
    // Threads that reduce rows alone share a group only for the dispatch.
    text = "(kernel sum (group " +
           std::to_string(alone ? SumRowsPerGroup : s.threads) +
           " 1 1)\n(input input " + a.input + ")\n(output output " + a.output +
           ")\n(parameter rows u32)\n";
    if (!alone)
      text += "(parameter length u32)\n(parameter parts u32)\n";
    if (s.layout == SumLayout::Between)
      text += "(parameter inner u32)\n(parameter stride u32)\n"
              "(parameter outer u32)\n";
    const auto length = alone ? word(s.length) : "length";
    text += "(requires (and (eq (group_count 1) (u32 1)) (eq (group_count 2) "
            "(u32 1))))\n";
    if (alone)
      text += "(requires (le rows (length output)))\n";
    else
      text += "(requires (eq (group_count 0) (mul rows parts)))\n"
              "(requires (le (group_count 0) (length output)))\n";
    if (s.layout == SumLayout::Between)
      text += "(requires (eq (mul outer inner) rows))\n(requires (eq (mul " +
              length +
              " inner) stride))\n"
              "(requires (le (mul outer stride) (length input)))\n";
    else
      text += "(requires (le (mul rows " + length + ") (length input)))\n";
    if (alone)
      row(length);
    else
      chunk(length);
    return text + ")\n";
  }

private:
  const SumKernelShape &s;
  const Arithmetic a;
  std::string text;
  // The index of element 0 of the row, and the distance of the others unless 1.
  std::string base, step;
  size_t names = 0;
  void line(const std::string &statement) { text += statement + "\n"; }
  std::string let(const std::string &value) {
    const auto name = "t" + std::to_string(names++);
    line("(let " + name + " " + value + ")");
    return name;
  }
  // Numbers.
  std::string normalize(const std::string &x) {
    if (!a.f32)
      return x;
    if (a.sum) {
      const auto magnitude =
          let(call("and", "(bits u32 " + x + ")", word(0x7fffffff)));
      return let("(select " + call("lt", magnitude, word(0x00800000)) +
                 " (f32 0x0) " + x + ")");
    }
    const auto magnitude = let(call("and", x, word(0x7fffffff)));
    const auto flushed =
        let("(select " + call("lt", magnitude, word(0x00800000)) + " " +
            call("and", x, word(0x80000000)) + " " + x + ")");
    return let("(select " + call("lt", word(0x7f800000), magnitude) + " " +
               (a.maximum ? a.greatest : a.least) + " (bits i32 (select " +
               call("lt", flushed, word(0x80000000)) + " " + flushed + " " +
               call("xor", flushed, word(0x7fffffff)) + ")))");
  }
  std::string combine(const std::string &x, const std::string &y) {
    if (!a.sum)
      return let(call(a.maximum ? "max" : "min", x, y));
    const auto result = let(call("add", x, y));
    return normalize(result);
  }
  // The element that a result stands for, as the output holds it.
  std::string element(const std::string &x) {
    std::string result = x;
    if (a.f32 && !a.sum) {
      const auto bits = let("(bits u32 " + x + ")");
      result = let(
          "(select " + call("eq", x, a.maximum ? a.greatest : a.least) + " " +
          word(0x7fc00000) + " (select " + call("lt", bits, word(0x80000000)) +
          " " + bits + " " + call("xor", bits, word(0x7fffffff)) + "))");
    }
    if (a.output == "f16")
      return "(convert f16 " + (a.sum ? result : "(bits f32 " + result + ")") +
             ")";
    return result;
  }
  // Elements of the row.
  void locate(const std::string &length) {
    base = "row", step = "";
    if (s.layout == SumLayout::Rows)
      base = let(call("mul", "row", length));
    else if (s.layout == SumLayout::Columns)
      step = "rows";
    else {
      base = let(call("add", call("mul", call("div", "row", "inner"), "stride"),
                      call("rem", "row", "inner")));
      step = "inner";
    }
  }
  std::string index(const std::string &from, const std::string &k) const {
    return call("add", from, step.empty() ? k : call("mul", k, step));
  }
  std::string load(const std::string &at) const {
    const auto value = "(load input " + at + ")";
    if (a.input != "f16")
      return value;
    return a.sum ? "(convert f32 " + value + ")"
                 : "(bits u32 (convert f32 " + value + "))";
  }
  // Leaf k + at. One thread steps from leaf k of a block, whose index is
  // `first`, which is faster than an index from scratch.
  std::string leaf(size_t at, bool guarded) {
    if (!guarded)
      return normalize(let(load(at ? index("first", word(at)) : "first")));
    const auto k = at ? let(call("add", "k", word(at))) : "k";
    // An infinity in place of a missing f32 number does not change an extremum.
    const auto missing = a.f32 && !a.sum
                             ? word(a.maximum ? 0xff800000 : 0x7f800000)
                             : a.identity();
    return normalize(let("(select " + call("lt", k, "length") + " " +
                         load(index(base, k)) + " " + missing + ")"));
  }
  // Adjacent pairs of the leaves [at, at + size), a power of two. Leaves from
  // `present` on are identities and need no operation.
  std::string leaves(size_t at, size_t size, size_t present, bool guarded) {
    if (size == 1)
      return leaf(at, guarded);
    if (at + size / 2 >= present)
      return leaves(at, size / 2, present, guarded);
    const auto x = leaves(at, size / 2, present, guarded);
    const auto y = leaves(at + size / 2, size / 2, present, guarded);
    return combine(x, y);
  }

  // One of the chunks of 256 leaves, by several threads.
  void chunk(const std::string &length) {
    line("(shared scratch " + a.partial + " " + std::to_string(s.threads) +
         ")");
    line("(let row (div (group_id 0) parts))");
    line("(let k (add (mul (rem (group_id 0) parts) (u32 256)) (mul "
         "(local_index) " +
         word(s.leaves) + ")))");
    locate(length);
    line("(store scratch (local_index) " + leaves(0, s.leaves, s.leaves, true) +
         ")");
    line("(barrier)");
    for (size_t stride = 1; stride < s.threads; stride *= 2) {
      line("(if (eq (rem (local_index) " + word(2 * stride) +
           ") (u32 0)) (then");
      const auto x = let("(load scratch (local_index))");
      const auto y =
          let("(load scratch (add (local_index) " + word(stride) + "))");
      line("(store scratch (local_index) " + combine(x, y) + ")))");
      line("(barrier)");
    }
    line("(if (eq (local_index) (u32 0)) (then");
    const auto x = let("(load scratch (u32 0))");
    line("(store output (group_id 0) " + element(x) + ")))");
  }
  // All leaves of a row by one thread: blocks of eight, whose results combine
  // like the carries of a binary counter.
  void row(const std::string &length) {
    line("(let row (global_id 0))\n(if (lt row rows) (then");
    locate(length);
    std::string x;
    const auto blocks = s.length / 8, rest = s.length % 8;
    if (s.length <= 8) {
      line("(let first " + base + ")");
      x = leaves(0, 8, s.length, false);
      // One addition, as for longer rows, gives NaNs their usual form.
      if (s.length == 1 && a.sum)
        x = combine(x, a.identity());
    } else {
      const auto pending = [](size_t level) {
        return "p" + std::to_string(level);
      };
      for (size_t level = 0; blocks >> level; ++level)
        line("(var " + pending(level) + " " + a.identity() + ")");
      line("(for block (u32 0) " + word(blocks - 1));
      line("(let first " + index(base, call("mul", "block", word(8))) + ")");
      x = leaves(0, 8, 8, false);
      // At level l, x holds 2^l blocks. It waits there for the next ones.
      for (size_t level = 0; blocks >> level; ++level) {
        const bool last = !(blocks >> (level + 1));
        if (!last)
          line("(if (eq (and block " + word(size_t(1) << level) +
               ") (u32 0)) (then");
        line("(set " + pending(level) + " " + x + ")");
        if (last)
          break;
        line(") (else");
        x = combine(pending(level), x);
      }
      for (size_t level = 1; blocks >> level; ++level)
        text += "))";
      line(")");
      x.clear();
      if (rest) {
        line("(let first " + index(base, word(blocks * 8)) + ")");
        x = leaves(0, 8, rest, false);
      }
      for (size_t level = 0; blocks >> level; ++level)
        if (blocks >> level & 1)
          x = x.empty() ? pending(level) : combine(pending(level), x);
    }
    line("(store output row " + element(x) + ")))");
  }
};
} // namespace
std::string sumKernelText(const SumKernelShape &shape) {
  return Writer(shape).run();
}
} // namespace sconeml::tensor
