// Gather, ScatterAdd and Concatenate in the kernel form (docs/kernels.md).
#include "src/tensor/MovementKernel.h"
#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>
namespace sconeml::tensor {
namespace {
class Writer {
public:
  Writer(size_t count) { parameter("count", count); }
  void buffer(const char *kind, const std::string &name,
              const std::string &type, size_t length) {
    buffers += "(" + std::string(kind) + " " + name + " " + type + ")\n";
    lengths.push_back(number(length));
  }
  void parameter(const std::string &name, size_t value) {
    parameters += "(parameter " + name + " u32)\n";
    values.push_back(number(value));
  }
  void require(const std::string &condition) {
    requirements += "(requires " + condition + ")\n";
  }
  // `body` is what thread i does for element i.
  MapKernel finish(const std::string &body) {
    auto sizes = std::move(lengths);
    sizes.insert(sizes.end(), values.begin(), values.end());
    return {"(kernel move (group 1 1 1)\n" + buffers + parameters +
                "(requires (and (eq (group_count 1) (u32 1)) "
                "(eq (group_count 2) (u32 1))))\n"
                "(requires (le count (length y0)))\n" +
                requirements +
                "(let i (global_id 0))\n(if (lt i count) (then\n" + body +
                ")))\n",
            std::move(sizes)};
  }

private:
  std::string buffers, parameters, requirements;
  std::vector<uint32_t> lengths, values;
  static uint32_t number(size_t n) {
    if (n > std::numeric_limits<uint32_t>::max())
      throw std::invalid_argument("a movement exceeds the u32 range");
    return uint32_t(n);
  }
};
std::string word(size_t n) { return "(u32 " + std::to_string(n) + ")"; }
// Defines the element `found` of the axis that index k selects: truncated
// toward zero, or 0 for a NaN, and clamped.
std::string select(TensorDType type, const std::string &k) {
  auto index = "(load x1 " + k + ")";
  if (type == TensorDType::I32)
    index = "(max (bits i32 " + index + ") (i32 0))";
  else if (type == TensorDType::F16)
    index = "(convert f32 " + index + ")";
  return "(let found (min (convert u32 " + index + ") (sub extent (u32 1))))\n";
}
void indexedBuffers(Writer &writer, const IndexedMovement &m, size_t count) {
  writer.buffer("input", "x0", kernelType(m.type), m.length);
  writer.buffer("input", "x1", kernelType(m.indexType), m.indices);
  writer.buffer("output", "y0", kernelType(m.type), count);
}
} // namespace
MapKernel gatherKernel(const IndexedMovement &m, size_t count) {
  Writer writer(count);
  indexedBuffers(writer, m, count);
  const auto row = m.indices * m.inner;
  writer.parameter("extent", m.extent);
  writer.parameter("inner", m.inner);
  writer.parameter("outer", count / row);
  writer.parameter("row", row);
  writer.parameter("stride", m.extent * m.inner);
  writer.require("(lt (u32 0) extent)");
  writer.require("(eq (mul (length x1) inner) row)");
  writer.require("(eq (mul extent inner) stride)");
  writer.require("(le count (mul outer row))");
  writer.require("(le (mul outer stride) (length x0))");
  return writer.finish("(let n (rem i row))\n" +
                       select(m.indexType, "(div n inner)") +
                       "(store y0 i (load x0 (add (add (mul (div i row) stride)"
                       " (mul found inner)) (rem n inner))))\n");
}
// The first thread of every ScatterWidth or fewer adjacent elements computes
// them all. It reads all indices, and only the elements that belong to its own.
MapKernel scatterKernel(const IndexedMovement &m, size_t count) {
  Writer writer(count);
  indexedBuffers(writer, m, count);
  const bool number = m.type != TensorDType::I32,
             half = m.type == TensorDType::F16, wide = m.inner > ScatterWidth;
  const auto width = std::min(m.inner, ScatterWidth);
  const auto row = m.extent * m.inner;
  writer.parameter("extent", m.extent);
  writer.parameter("outer", count / row);
  writer.parameter("row", row);
  writer.parameter("stride", m.indices * m.inner);
  // One thread computes a whole short row, whose length is part of the kernel.
  const auto inner = wide ? std::string("inner") : word(width);
  if (wide) {
    writer.parameter("inner", m.inner);
    writer.require("(lt " + word(width) + " inner)");
  }
  writer.require("(lt (u32 0) extent)");
  writer.require("(lt (u32 0) (length x1))");
  writer.require("(eq (mul extent " + inner + ") row)");
  writer.require("(eq (mul (length x1) " + inner + ") stride)");
  writer.require("(eq count (mul outer row))");
  writer.require("(le (mul outer stride) (length x0))");

  std::string body = "(let within (rem i row))\n"
                     "(let slot (div within " +
                     inner +
                     "))\n"
                     "(let column (rem within " +
                     inner + "))\n";
  body += wide ? "(if (eq (rem column " + word(width) +
                     ") (u32 0)) (then\n"
                     "(let last (sub (min " +
                     word(width) +
                     " (sub inner column)) (u32 1)))\n"
                     "(let start (add (mul (div i row) stride) column))\n"
               : "(if (eq column (u32 0)) (then\n"
                 "(let last " +
                     word(width - 1) +
                     ")\n"
                     "(let start (mul (div i row) stride))\n";
  body += "(array total " + std::string(number ? "f32 " : "u32 ") +
          std::to_string(width) +
          ")\n"
          "(for k (u32 0) (sub (length x1) (u32 1))\n" +
          select(m.indexType, "k") +
          "(if (eq found slot) (then\n"
          "(for c (u32 0) last\n"
          "(let x (load x0 (add (add start (mul k " +
          inner + ")) c)))\n";
  // Zeros and tiny numbers become +0, as in a sum.
  const auto flush = [](const std::string &x) {
    return "(select (lt (and (bits u32 " + x +
           ") (u32 2147483647)) (u32 8388608)) (f32 0x0) " + x + ")";
  };
  if (number && !half)
    body += "(let term " + flush("x") +
            ")\n"
            "(let sum (add (load total c) term))\n"
            "(store total c " +
            flush("sum") + ")";
  else // F16 numbers add up without rounding to F16
    body += "(store total c (add (load total c) " +
            std::string(half ? "(convert f32 x)" : "x") + "))";
  body += "))))\n"
          "(for c (u32 0) last\n"
          "(let t (load total c))\n";
  // All backends agree on the bits of a NaN.
  const char *result = !number ? "t"
                       : half ? "(select (ne t t) (f16 0x7e00) (convert f16 t))"
                              : "(select (ne t t) (f32 0x7fc00000) t)";
  body += "(store y0 (add i c) " + std::string(result) + "))))\n";
  return writer.finish(body);
}
MapKernel concatenationKernel(TensorDType type, std::span<const size_t> widths,
                              size_t count) {
  Writer writer(count);
  const auto row = std::accumulate(widths.begin(), widths.end(), size_t{0});
  const auto outer = count / row;
  writer.parameter("outer", outer);
  writer.parameter("row", row);
  std::string body = "(let from (div i row))\n(let n (rem i row))\n", closing;
  std::string begin; // of the operand in a row
  size_t end = 0;
  for (size_t k = 0; k < widths.size(); ++k) {
    const auto id = std::to_string(k), width = "width" + id;
    const bool isLast = k + 1 == widths.size();
    writer.buffer("input", "x" + id, kernelType(type), outer * widths[k]);
    writer.parameter(width, widths[k]);
    writer.require("(le (mul outer " + width + ") (length x" + id + "))");
    std::string next = isLast ? "row" : k ? "end" + id : width;
    end += widths[k];
    if (k && !isLast)
      writer.parameter(next, end);
    if (k)
      writer.require("(eq (add " + begin + " " + width + ") " + next + ")");
    const auto store = "(store y0 i (load x" + id + " (add (mul from " + width +
                       ") " + (k ? "(sub n " + begin + ")" : "n") + ")))";
    body +=
        isLast ? store : "(if (lt n " + next + ") (then " + store + ")\n(else ";
    if (!isLast)
      closing += "))";
    begin = next;
  }
  writer.buffer("output", "y0", kernelType(type), count);
  writer.require("(le count (mul outer row))");
  return writer.finish(body + closing + "\n");
}
} // namespace sconeml::tensor
