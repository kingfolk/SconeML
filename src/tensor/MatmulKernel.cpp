// The matmuls in the kernel form (docs/kernels.md).
#include "src/tensor/MatmulGPU.h"
#include <array>
#include <map>
#include <set>
#include <vector>
namespace sconeml::tensor {
namespace {
std::string word(size_t n) { return "(u32 " + std::to_string(n) + ")"; }
std::string call(const char *operation, const std::string &a,
                 const std::string &b) {
  return "(" + std::string(operation) + " " + a + " " + b + ")";
}
std::string sum(const std::vector<std::string> &terms) {
  std::string result;
  for (const auto &term : terms)
    result = result.empty() ? term : call("add", result, term);
  return result;
}
class Writer {
public:
  explicit Writer(const MatmulKernelShape &s) : s(s) {}
  std::string run() {
    text = "(kernel matmul (group " +
           std::string(s.kernel == MatmulKernel::Tiled16   ? "16 16"
                       : s.kernel == MatmulKernel::Blocked ? "8 4"
                                                           : "1 1") +
           " 1)\n(input a " + type(s.left.half) + ")\n(input b " +
           type(s.right.half) + ")\n(output output " + type(s.halfResult) +
           ")\n";
    // `matrix` is the number of elements of a result.
    for (const char *name : {"rows", "columns", "inner", "matrix"})
      parameter(name);
    if (s.kernel == MatmulKernel::Baseline)
      parameter("batches");
    operand(s.left, "left");
    operand(s.right, "right");
    const std::string batches =
        s.kernel == MatmulKernel::Baseline ? "batches" : "(group_count 2)";
    require("(lt (u32 0) inner)");
    require("(eq (mul rows columns) matrix)");
    require(call("le", call("mul", batches, "matrix"), "(length output)"));
    inside(s.left, "left", "a", "rows", batches);
    inside(s.right, "right", "b", "columns", batches);
    if (s.kernel == MatmulKernel::Baseline)
      baseline();
    else if (s.kernel == MatmulKernel::Tiled16)
      tiled();
    else
      blocked();
    defineConstants();
    return text + ")\n";
  }

private:
  const MatmulKernelShape &s;
  std::string text;
  size_t names = 0, loops = 0; // where the first loop begins
  static std::string type(bool half) { return half ? "f16" : "f32"; }
  void line(const std::string &statement) { text += statement + "\n"; }
  void parameter(const std::string &name) {
    line("(parameter " + name + " u32)");
  }
  void require(const std::string &condition) {
    line("(requires " + condition + ")");
  }
  void define(const std::string &name, const std::string &value) {
    line("(let " + name + " " + value + ")");
  }
  std::string let(const std::string &value) {
    const auto name = "t" + std::to_string(names++);
    define(name, value);
    return name;
  }

  // Operands. Element k of line l is at
  //   start of the batch + l * <name>Line + k * <name>Term,
  // where a line is a row of the left matrix or a column of the right one, and
  // a stride that the layout fixes at 1 is not a parameter.
  static bool hasTermStride(const MatmulOperandShape &o) {
    return o.layout != MatmulLayout::Terms;
  }
  static bool hasLineStride(const MatmulOperandShape &o) {
    return o.layout != MatmulLayout::Lines;
  }
  void operand(const MatmulOperandShape &o, const std::string &name) {
    if (hasLineStride(o))
      parameter(name + "Line");
    if (hasTermStride(o))
      parameter(name + "Term");
    if (!o.batchTerms)
      parameter(name + "Batch");
    for (size_t i = 0; i < o.batchTerms; ++i)
      for (const char *part : {"Divisor", "Extent", "Stride"})
        parameter(name + part + std::to_string(i));
  }
  // The last element that the matmul reads lies in the buffer: the sum of
  // (extent - 1) * stride over all directions is less than its length.
  void inside(const MatmulOperandShape &o, const std::string &name,
              const std::string &buffer, const std::string &lines,
              const std::string &batches) {
    std::vector<std::string> spans{word(1)}, strides{"(length " + buffer + ")"};
    const auto direction = [&](const std::string &extent,
                               const std::string &stride) {
      spans.push_back(call("mul", extent, stride));
      strides.push_back(stride);
    };
    direction(lines, hasLineStride(o) ? name + "Line" : word(1));
    direction("inner", hasTermStride(o) ? name + "Term" : word(1));
    if (!o.batchTerms)
      direction(batches, name + "Batch");
    for (size_t i = 0; i < o.batchTerms; ++i) {
      const auto n = std::to_string(i);
      require("(lt (u32 0) " + name + "Extent" + n + ")");
      direction(name + "Extent" + n, name + "Stride" + n);
    }
    require(call("le", sum(spans), sum(strides)));
  }
  // Where the matrix of a batch begins.
  static std::string start(const MatmulOperandShape &o, const std::string &name,
                           const std::string &batch) {
    if (!o.batchTerms)
      return call("mul", batch, name + "Batch");
    std::vector<std::string> terms;
    for (size_t i = 0; i < o.batchTerms; ++i) {
      const auto n = std::to_string(i);
      terms.push_back(call("mul",
                           call("rem", call("div", batch, name + "Divisor" + n),
                                name + "Extent" + n),
                           name + "Stride" + n));
    }
    return sum(terms);
  }
  static std::string lineOffset(const MatmulOperandShape &o,
                                const std::string &name,
                                const std::string &index) {
    return hasLineStride(o) ? call("mul", index, name + "Line") : index;
  }
  static std::string termOffset(const MatmulOperandShape &o,
                                const std::string &name,
                                const std::string &index) {
    return hasTermStride(o) ? call("mul", index, name + "Term") : index;
  }

  // Numbers, of one or more outputs at once: N is the number of components.
  // Operands, products and sums that are tiny become zero, of which a sum is
  // positive.
  static std::string vector(const char *type, size_t N) {
    return N == 1 ? type : type + ("x" + std::to_string(N));
  }
  static std::string all(size_t N, const std::string &type,
                         const std::string &x) {
    return N == 1 ? x
                  : "(vector " + type + "x" + std::to_string(N) + " " + x + ")";
  }
  // Constants have names, which are shorter than vectors of them.
  std::set<std::string> constants;
  std::string constant(const char *name, size_t N) {
    return *constants.insert(name + std::to_string(N)).first;
  }
  // Defines those that the text needs, before its loops.
  void defineConstants() {
    std::string definitions;
    for (size_t N : {1, 2, 4})
      for (const auto &[name, value] :
           {std::pair{std::string("magnitude"), word(0x7fffffff)},
            {"least", word(0x00800000)},
            {"sign", word(0x80000000)},
            {"fraction", word(0x007fffff)},
            {"zero", "(f32 0x0)"}})
        if (const auto known = name + std::to_string(N);
            constants.contains(known))
          definitions += "(let " + known + " " +
                         all(N, value[1] == 'f' ? "f32" : "u32", value) + ")\n";
    text.insert(loops, definitions);
  }
  static std::string bits(const std::string &x, size_t N) {
    return "(bits " + vector("u32", N) + " " + x + ")";
  }
  std::string tiny(const std::string &bits, size_t N) {
    return call("lt", call("and", bits, constant("magnitude", N)),
                constant("least", N));
  }
  std::string signedZero(const std::string &bits, size_t N) {
    return "(bits " + vector("f32", N) + " " +
           call("and", bits, constant("sign", N)) + ")";
  }
  std::string flush(const std::string &x, size_t N) {
    const auto b = let(bits(x, N));
    return let("(select " + tiny(b, N) + " " + signedZero(b, N) + " " + x +
               ")");
  }
  std::string significand(const std::string &x, size_t N) {
    return let(call("or", call("and", bits(x, N), constant("fraction", N)),
                    constant("least", N)));
  }
  // Adds a product of two numbers, given also their significands. The product
  // may be tiny before it is rounded, which takes no 64-bit arithmetic to see.
  // Only a rounded magnitude of exactly 2^-126 is ambiguous. There the 48-bit
  // product of the significands is within 2^31 of a multiple of 2^32, and lies
  // below it exactly when its low word is negative.
  void accumulate(const std::string &total, const std::string &x,
                  const std::string &y, const std::string &significandX,
                  const std::string &significandY, size_t N) {
    const auto raw = let(call("mul", x, y));
    const auto b = let(bits(raw, N));
    const auto low = call("mul", significandX, significandY);
    const auto magnitude = call(
        "add", call("and", b, constant("magnitude", N)),
        bits("(shr (bits " + vector("i32", N) + " " + low + ") (u32 31))", N));
    const auto product = "(select " +
                         call("lt", magnitude, constant("least", N)) + " " +
                         signedZero(b, N) + " " + raw + ")";
    const auto next = let(call("add", total, product));
    line("(set " + total + " (select " + tiny(bits(next, N), N) + " " +
         constant("zero", N) + " " + next + "))");
  }
  void accumulate(const std::string &total, const std::string &x,
                  const std::string &y) {
    accumulate(total, x, y, significand(x, 1), significand(y, 1), 1);
  }
  std::string result(const std::string &total) const {
    return s.halfResult ? "(convert f16 " + total + ")" : total;
  }
  std::string element(bool half, const std::string &buffer,
                      const std::string &index, size_t N = 1) {
    const auto value = "(load " + buffer + " " + index +
                       (N == 1 ? "" : " " + std::to_string(N)) + ")";
    return let(half ? "(convert " + vector("f32", N) + " " + value + ")"
                    : value);
  }

  // One output per thread, whose threads need no groups.
  void baseline() {
    require("(and (eq (group_count 1) (u32 1)) (eq (group_count 2) (u32 1)))");
    define("cell", "(global_id 0)");
    line("(if (lt cell (mul batches matrix)) (then");
    define("batch", "(div cell matrix)");
    define("place", "(rem cell matrix)");
    define("row", "(div place columns)");
    define("column", "(rem place columns)");
    define("leftStart", call("add", start(s.left, "left", "batch"),
                             lineOffset(s.left, "left", "row")));
    define("rightStart", call("add", start(s.right, "right", "batch"),
                              lineOffset(s.right, "right", "column")));
    loops = text.size();
    line("(var total (f32 0x0))\n(for k (u32 0) (sub inner (u32 1))");
    const auto x =
        element(s.left.half, "a",
                call("add", "leftStart", termOffset(s.left, "left", "k")));
    const auto y =
        element(s.right.half, "b",
                call("add", "rightStart", termOffset(s.right, "right", "k")));
    const auto flushed = flush(x, 1);
    accumulate("total", flushed, flush(y, 1));
    line(")\n(store output cell " + result("total") + ")))");
  }

  // 16x16 outputs per group, whose threads load 16 terms of them together.
  void tiled() {
    require("(lt (mul (sub (group_count 1) (u32 1)) (u32 16)) rows)");
    require("(lt (mul (sub (group_count 0) (u32 1)) (u32 16)) columns)");
    line("(shared leftTile f32 256)\n(shared rightTile f32 256)");
    define("row", "(global_id 1)");
    define("column", "(global_id 0)");
    define("inside", "(and (lt row rows) (lt column columns))");
    define("leftStart", call("add", start(s.left, "left", "(group_id 2)"),
                             lineOffset(s.left, "left", "row")));
    define("rightStart", call("add", start(s.right, "right", "(group_id 2)"),
                              lineOffset(s.right, "right", "column")));
    loops = text.size();
    line("(var total (f32 0x0))\n"
         "(for tile (u32 0) (div (sub inner (u32 1)) (u32 16))");
    define("base", "(mul tile (u32 16))");
    const auto load = [&](const MatmulOperandShape &o, const std::string &name,
                          const std::string &buffer, const std::string &line,
                          const std::string &limit, const std::string &axis) {
      const auto k = let(call("add", "base", "(local_id " + axis + ")"));
      auto value = "(load " + buffer + " " +
                   call("add", name + "Start", termOffset(o, name, k)) + ")";
      if (o.half)
        value = "(convert f32 " + value + ")";
      value = let("(select (and " + call("lt", line, limit) + " " +
                  call("lt", k, "inner") + ") " + value + " (f32 0x0))");
      this->line("(store " + name + "Tile (local_index) " + flush(value, 1) +
                 ")");
    };
    load(s.left, "left", "a", "row", "rows", "0");
    load(s.right, "right", "b", "column", "columns", "1");
    line("(barrier)\n(if inside (then\n"
         "(for k (u32 0) (sub (min (sub inner base) (u32 16)) (u32 1))");
    define("x", "(load leftTile (add (mul (local_id 1) (u32 16)) k))");
    define("y", "(load rightTile (add (mul k (u32 16)) (local_id 0)))");
    accumulate("total", "x", "y");
    line(")))\n(barrier))\n(if inside (then\n(store output "
         "(add (add (mul (group_id 2) matrix) (mul row columns)) column) " +
         result("total") + ")))");
  }

  // Each thread owns up to a block of outputs and visits k in ascending order.
  // Blocks that would pass the end of the result move back inside, and store
  // only outputs that no other block owns.
  //
  // The numerical contract flushes every operand, product and accumulator that
  // is tiny. A chunk omits those steps when they provably change nothing. Let
  // ex and ey be lower bounds on the biased exponents of all nonzero operands
  // on each side. If both are normal and ex + ey >= 152, every nonzero product
  // P has |P| >= 2^-102, so P is a multiple of 2^-125. For a normal or zero
  // accumulator A, either |A| >= 2^-103, where A and P are multiples of 2^-126
  // and so is their exact sum, which is therefore zero or normal; or |A| <
  // 2^-103 and |A + P| > 2^-103. The accumulator starts at +0 and nearest
  // rounding never produces -0 from it. Other chunks apply every normalization.
  //
  // All nonzero f16 numbers have biased f32 exponents of at least 103, so an
  // f16 operand needs no test, and the other one passes from 49, that is,
  // 2^-78. A matmul of two f16 operands needs no test at all. Its products are
  // even exact, and fusing them with the sum changes no bit.
  //
  // The threads of a group share rows and columns, and with them the test: each
  // one takes a part of the terms, and the SIMD group combines the results. A
  // group that is not one SIMD group repeats the test in every thread instead.
  static constexpr size_t Chunk = MatmulChunk, Fours = Chunk / 4;
  size_t lines(const MatmulOperandShape &o) const {
    return &o == &s.left ? s.block.rows : s.block.columns;
  }
  // The columns of a block are summed as vectors: four, two or one at a time.
  static size_t together(size_t left) {
    return left >= 4 ? 4 : left >= 2 ? 2 : 1;
  }
  static std::string total(size_t row, size_t column) {
    return "s" + std::to_string(row) + "_" + std::to_string(column);
  }
  template <class F> void eachTotal(F f) const {
    for (size_t i = 0; i < s.block.rows; ++i)
      for (size_t j = 0, N; j < s.block.columns; j += N) {
        N = together(s.block.columns - j);
        f(i, j, N);
      }
  }
  // The elements of a few terms as f32 numbers. Neighbours load as one vector.
  struct Vector {
    std::string name;
    size_t N;
  };
  struct Elements {
    std::vector<Vector> loaded;
    // By term and line, a component of the loaded vectors.
    std::vector<std::vector<std::array<size_t, 2>>> places;
  };
  Elements load(const MatmulOperandShape &o, size_t terms) {
    const std::string name = &o == &s.left ? "left" : "right",
                      buffer = &o == &s.left ? "a" : "b";
    const auto extent = lines(o);
    Elements result;
    result.places.assign(terms, std::vector<std::array<size_t, 2>>(extent));
    const auto from = [&](size_t line) {
      return name + "Start" + (hasLineStride(o) ? std::to_string(line) : "");
    };
    if (terms == 4 && o.layout == MatmulLayout::Terms) {
      for (size_t line = 0; line < extent; ++line) {
        for (size_t term = 0; term < 4; ++term)
          result.places[term][line] = {line, term};
        result.loaded.push_back(
            {element(o.half, buffer, call("add", from(line), "k"), 4), 4});
      }
      return result;
    }
    for (size_t term = 0; term < terms; ++term) {
      const auto offset =
          let(termOffset(o, name, term ? call("add", "k", word(term)) : "k"));
      for (size_t line = 0, N; line < extent; line += N) {
        N = hasLineStride(o) ? 1 : together(extent - line);
        auto at = call("add", from(line), offset);
        if (!hasLineStride(o) && line)
          at = call("add", at, word(line));
        for (size_t lane = 0; lane < N; ++lane)
          result.places[term][line + lane] = {result.loaded.size(), lane};
        result.loaded.push_back({element(o.half, buffer, at, N), N});
      }
    }
    return result;
  }
  Elements flush(Elements x) {
    for (auto &[name, N] : x.loaded)
      name = flush(name, N);
    return x;
  }
  static std::string pick(const Elements &x, size_t term, size_t line) {
    const auto [vector, lane] = x.places[term][line];
    const auto &[name, N] = x.loaded[vector];
    return N == 1 ? name
                  : "(component " + name + " " + std::to_string(lane) + ")";
  }
  // The elements of a term in N lines.
  std::string pick(const Elements &x, size_t term, size_t line, size_t N) {
    const auto [first, lane] = x.places[term][line];
    if (N > 1 && !lane && x.loaded[first].N == N &&
        x.places[term][line + N - 1] == std::array{first, N - 1})
      return x.loaded[first].name;
    std::string parts;
    for (size_t i = 0; i < N; ++i)
      parts += (i ? " " : "") + pick(x, term, line + i);
    return N == 1 ? parts : let(all(N, "f32", parts));
  }
  bool exact() const { return s.left.half && s.right.half; }
  // Adds the terms in ascending order.
  void add(const Elements &xs, const Elements &ys, bool normalize) {
    for (size_t term = 0; term < xs.places.size(); ++term) {
      // Each by its first row or column and its width.
      std::map<std::array<size_t, 2>, std::array<std::string, 2>> x, y;
      const auto both = [&](const std::string &value, size_t N) {
        return std::array{value,
                          normalize ? significand(value, N) : std::string()};
      };
      eachTotal([&](size_t i, size_t j, size_t N) {
        if (!x.contains({i, 1}))
          x[{i, 1}] = both(pick(xs, term, i, 1), 1);
        if (!x.contains({i, N}))
          x[{i, N}] = {let(all(N, "f32", x[{i, 1}][0])),
                       normalize ? let(all(N, "u32", x[{i, 1}][1])) : ""};
        if (!y.contains({j, N}))
          y[{j, N}] = both(pick(ys, term, j, N), N);
        const auto &[a, significandA] = x[{i, N}];
        const auto &[b, significandB] = y[{j, N}];
        const auto sum = total(i, j);
        if (normalize)
          accumulate(sum, a, b, significandA, significandB, N);
        else if (exact())
          line("(set " + sum + " (fma " + a + " " + b + " " + sum + "))");
        else
          line("(set " + sum + " " + call("add", sum, call("mul", a, b)) + ")");
      });
    }
  }
  // Four terms at a time, then the last ones of the chunk one by one.
  template <class F> void terms(F body) {
    line("(for part (u32 0) (sub fours (u32 1))");
    define("k", "(add begin (mul part (u32 4)))");
    body(4);
    line(")\n(for rest (u32 0) (sub tail (u32 1))");
    define("k", "(add whole rest)");
    body(1);
    line(")");
  }
  void accumulateChunk(bool normalize) {
    terms([&](size_t count) {
      const auto xs = load(s.left, count), ys = load(s.right, count);
      if (normalize)
        addNormalized(xs, ys);
      else
        add(xs, ys, false);
    });
  }
  void addNormalized(const Elements &xs, const Elements &ys) {
    const auto x = s.left.half ? xs : flush(xs),
               y = s.right.half ? ys : flush(ys);
    add(x, y, true);
  }
  // The least key of the elements, which orders magnitudes and maps zeros to
  // the greatest one.
  std::string least(const Elements &x, std::string low) {
    std::map<size_t, std::string> by; // width
    for (const auto &[name, N] : x.loaded) {
      const auto key = call("sub", "(shl " + bits(name, N) + " (u32 1))",
                            all(N, "u32", word(1)));
      by[N] = let(by.contains(N) ? call("min", by[N], key) : key);
    }
    for (const auto &[N, keys] : by)
      for (size_t lane = 0; lane < N; ++lane) {
        const auto key =
            N == 1 ? keys
                   : "(component " + keys + " " + std::to_string(lane) + ")";
        low = low.empty() ? key : let(call("min", low, key));
      }
    return low;
  }
  // The least exponent of the terms of a chunk. Threads with other columns
  // share the left operand, and threads with other rows the right one.
  std::string testChunk(const MatmulOperandShape &o) {
    const bool left = &o == &s.left;
    const std::string low = left ? "lowLeft" : "lowRight",
                      axis = left ? "0" : "1";
    const size_t threads = left ? 8 : 4;
    line("(var " + low + " (u32 4294967295))");
    line("(for turn (u32 0) (select shared " + word(Fours / threads - 1) + " " +
         word(Fours - 1) + ")");
    define("part", "(select shared (add (mul turn " + word(threads) +
                       ") (local_id " + axis + ")) turn)");
    line("(if (lt part fours) (then");
    define("k", "(add begin (mul part (u32 4)))");
    line("(set " + low + " " + least(load(o, 4), low) + "))))");
    line("(for rest (u32 0) (sub tail (u32 1))");
    define("k", "(add whole rest)");
    line("(set " + low + " " + least(load(o, 1), low) + "))");
    return let("(subgroup_min " + low + ")");
  }
  // Whether no normalization changes a term, given the least keys.
  std::string isNormal(const std::string &left, const std::string &right) {
    const auto exponent = [&](const std::string &key) {
      return let("(shr " + key + " (u32 24))");
    };
    if (s.left.half || s.right.half)
      return call("le", word(49), exponent(s.left.half ? right : left));
    const auto x = exponent(left), y = exponent(right);
    return "(and (and (ne " + x + " (u32 0)) (ne " + y + " (u32 0))) " +
           call("le", word(152), call("add", x, y)) + ")";
  }
  void blocked() {
    const auto R = s.block.rows, C = s.block.columns;
    // Blocks do not pass the largest number, since their extent divides 2^32
    // or, as the extent of a small result, is that of the result.
    const auto direction = [&](const char *axis, size_t threads, size_t block,
                               const char *extent) {
      require(call("lt",
                   "(mul (sub (group_count " + std::string(axis) +
                       ") (u32 1)) " + word(threads * block) + ")",
                   extent));
      require(call(block & (block - 1) ? "eq" : "le", word(block), extent));
    };
    direction("1", 4, R, "rows");
    direction("0", 8, C, "columns");
    define("firstRow", call("mul", "(global_id 1)", word(R)));
    define("firstColumn", call("mul", "(global_id 0)", word(C)));
    define("inside", "(and (lt firstRow rows) (lt firstColumn columns))");
    const bool alone = exact() || s.held;
    if (alone)
      line("(if inside (then");
    define("row", "(min firstRow (sub rows " + word(R) + "))");
    define("column", "(min firstColumn (sub columns " + word(C) + "))");
    const auto starts = [&](const MatmulOperandShape &o,
                            const std::string &name, const std::string &first) {
      const auto batch = let(start(o, name, "(group_id 2)"));
      if (!hasLineStride(o))
        return define(name + "Start", call("add", batch, first));
      for (size_t i = 0; i < lines(o); ++i)
        define(
            name + "Start" + std::to_string(i),
            call("add", batch,
                 lineOffset(o, name, i ? call("add", first, word(i)) : first)));
    };
    starts(s.left, "left", "row");
    starts(s.right, "right", "column");
    if (!alone)
      define("shared", "(le (u32 32) (lane_count))");
    loops = text.size();
    eachTotal([&](size_t i, size_t j, size_t N) {
      line("(var " + total(i, j) + " " + constant("zero", N) + ")");
    });
    if (alone) { // one chunk of all terms
      define("begin", word(0));
      define("fours", "(div inner (u32 4))");
      define("tail", "(rem inner (u32 4))");
    } else {
      line("(for chunk (u32 0) (div (sub inner (u32 1)) " + word(Chunk) + ")");
      define("begin", "(mul chunk " + word(Chunk) + ")");
      define("count", "(min (sub inner begin) " + word(Chunk) + ")");
      define("fours", "(div count (u32 4))");
      // Zero in every chunk if the compiler knows that `inner` is a multiple.
      define("tail", call("rem",
                          "(select " + call("lt", "count", word(Chunk)) +
                              " inner (u32 0))",
                          word(4)));
    }
    define("whole", "(add begin (mul fours (u32 4)))");
    if (exact())
      accumulateChunk(false);
    else if (s.held)
      terms([&](size_t count) {
        const auto xs = load(s.left, count), ys = load(s.right, count);
        const auto left = s.left.half ? "" : least(xs, ""),
                   right = s.right.half ? "" : least(ys, "");
        line("(if " + isNormal(left, right) + " (then");
        add(xs, ys, false);
        line(") (else");
        addNormalized(xs, ys);
        line("))");
      });
    else {
      const auto left = s.left.half ? "" : testChunk(s.left),
                 right = s.right.half ? "" : testChunk(s.right);
      line("(if inside (then\n(if " + isNormal(left, right) + " (then");
      accumulateChunk(false);
      line(") (else");
      accumulateChunk(true);
      line(")))))\n(if inside (then");
    }
    define("base", "(mul (group_id 2) matrix)");
    eachTotal([&](size_t i, size_t first, size_t N) {
      for (size_t lane = 0; lane < N; ++lane) {
        const auto j = first + lane;
        const auto r = i ? call("add", "row", word(i)) : "row",
                   c = j ? call("add", "column", word(j)) : "column",
                   value = N == 1 ? total(i, j)
                                  : "(component " + total(i, first) + " " +
                                        std::to_string(lane) + ")";
        line("(if (and (le firstRow " + r + ") (le firstColumn " + c +
             ")) (then (store output (add (add base (mul " + r + " columns)) " +
             c + ") " + result(value) + ")))");
      }
    });
    line("))");
  }
};
} // namespace
std::string matmulKernelText(const MatmulKernelShape &shape) {
  return Writer(shape).run();
}
} // namespace sconeml::tensor
