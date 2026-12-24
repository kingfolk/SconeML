#include "src/tensor/Movement.h"
#include "src/tensor/TensorIndexing.h"
#include "src/tensor/TensorProgramValidation.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
namespace sconeml::tensor::detail {
namespace {
// Row-major elements around an axis: outer * extent * inner.
struct Axis {
  size_t inner = 1, extent = 0;
};
Axis around(const std::vector<int64_t> &shape, size_t axis) {
  Axis result;
  result.extent = size_t(shape[axis]);
  for (size_t i = axis + 1; i < shape.size(); ++i)
    result.inner *= size_t(shape[i]);
  return result;
}
// Exact truncation toward zero, clamped; NaN and negative numbers give 0.
size_t gatherIndex(uint32_t bits, bool f32, size_t extent) {
  if (!f32)
    return std::min<int64_t>(std::max(int32_t(bits), 0), extent - 1);
  const auto value = std::bit_cast<float>(bits);
  if (!(value > 0))
    return 0;
  return value < 4294967296.0f ? std::min<size_t>(size_t(value), extent - 1)
                               : extent - 1;
}
uint32_t addElements(uint32_t a, uint32_t b, bool f32) {
  if (!f32)
    return a + b;
  auto flushed = [](float v) {
    return std::abs(v) < std::numeric_limits<float>::min() ? 0.0f : v;
  };
  const auto sum =
      flushed(std::bit_cast<float>(a) + flushed(std::bit_cast<float>(b)));
  return std::isnan(sum) ? 0x7fc00000u : std::bit_cast<uint32_t>(sum);
}
std::string number(size_t value) { return std::to_string(value) + "u"; }
std::vector<IndexTerm> broadcastTerms(const std::vector<int64_t> &operand,
                                      const std::vector<int64_t> &result) {
  return makeIndexTerms(operand, rowMajorStrides(operand), result);
}
// Declares the element `found` of an axis that the index `bits` selects.
std::string declareFound(bool f32, size_t extent) {
  const auto last = number(extent - 1);
  // Negative numbers and NaNs, numbers from 2^32, and the rest.
  return f32 ? "  const uint found = bits > 0x7f800000u ? 0u\n"
               "      : bits >= 0x4f800000u ? " +
                   last + " : min(uint(as_type<float>(bits)), " + last + ");\n"
             : "  const uint found = int(bits) > 0 ? min(bits, " + last +
                   ") : 0u;\n";
}
// Elements that one thread of a scatter adds up side by side.
constexpr size_t ScatterWidth = 32;
// Every thread reads all indices, and only the elements that belong to its own.
std::string scatterBody(size_t count, const Axis &to,
                        const std::string &readIndex, bool f32) {
  const auto inner = number(to.inner), extent = number(to.extent),
             width = number(std::min(to.inner, ScatterWidth));
  std::string body =
      "  const uint j = i / " + inner + ", column = i % " + inner + ";\n";
  if (to.inner > 1)
    body += "  if (column % " + width + ")\n    return;\n";
  body += "  const uint row = j % " + extent + ", outer = j / " + extent +
          ", width = min(" + width + ", " + inner + " - column);\n" +
          "  Element total[" + width + "];\n" +
          "  for (uint c = 0u; c < width; ++c)\n    total[c] = 0;\n" +
          "  for (uint k = 0u; k < " + number(count) +
          "; ++k) {\n  const uint bits = " + readIndex + ";\n" +
          declareFound(f32, to.extent) +
          "    if (found != row)\n      continue;\n"
          "    for (uint c = 0u; c < width; ++c)\n"
          "      total[c] = add(total[c], input0[(outer * " +
          number(count) + " + k) * " + inner + " + column + c]);\n  }\n" +
          "  for (uint c = 0u; c < width; ++c)\n"
          "    output[i + c] = bits_of(total[c]);\n";
  return body;
}
// Reads an index as the bits that declareFound expects.
std::string readIndex(TensorDType type, const std::string &at) {
  const auto element = "input1[" + at + "]";
  return type == TensorDType::F16
             ? "as_type<uint>(float(as_type<half>(" + element + ")))"
             : element;
}
} // namespace
std::vector<size_t> movementOperands(std::span<const TensorValue> nodes,
                                     const TensorValue &n) {
  std::vector<size_t> result;
  for (auto id : n.operands)
    if (tensorProgramElements(nodes[id].shape))
      result.push_back(id);
  return result;
}
ShapedMetalProgram exportMovementMetal(std::span<const TensorValue> nodes,
                                       const TensorValue &n) {
  if (!isMovement(n.op))
    throw std::invalid_argument("node does not move elements");
  const auto operands = movementOperands(nodes, n);
  ShapedMetalProgram program{{}, "tensor_move", {}, n.shape};
  auto &layout = program.layout;
  for (auto id : operands)
    layout.inputElementCounts.push_back(tensorProgramElements(nodes[id].shape));
  layout.outputElementCount = tensorProgramElements(n.shape);
  layout.elementType = n.dtype == TensorDType::F16 ? n.dtype : TensorDType::I32;
  layout.elementByteSize = elementBytes(n.dtype);
  // Indices may have another size than the elements.
  const bool indexed = operands.size() == 2 && (n.op == TensorOp::Gather ||
                                                n.op == TensorOp::ScatterAdd);
  const auto indexType = indexed ? nodes[operands[1]].dtype : n.dtype;
  const bool floatIndex = indexType != TensorDType::I32;
  if (elementBytes(indexType) != elementBytes(n.dtype))
    for (auto id : operands)
      layout.inputTypes.push_back(nodes[id].dtype);
  auto word = [](TensorDType type) {
    return std::string(type == TensorDType::F16 ? "ushort" : "uint");
  };
  if (!layout.outputElementCount)
    return program;
  std::string body, helpers;
  if (n.op == TensorOp::ScatterAdd) {
    body = operands.empty() // nothing to add
               ? "  output[i] = 0u;\n"
               : scatterBody(layout.inputElementCounts[1],
                             around(n.shape, *n.axis),
                             readIndex(indexType, "k"), floatIndex);
    // F16 elements add up as F32 numbers, and each total is rounded once.
    helpers = n.dtype != TensorDType::I32
                  ? R"(#pragma STDC FP_CONTRACT OFF
using Element = float;
inline float flush(float v) {
  uint bits = as_type<uint>(v);
  return as_type<float>((bits & 0x7fffffffu) < 0x00800000u ? 0u : bits);
}
inline float add(float a, uint b) { return flush(a + flush(as_type<float>(b))); }
inline float add(float a, ushort b) { return a + float(as_type<half>(b)); }
)"
                  : "using Element = uint;\n"
                    "inline uint add(uint a, uint b) { return a + b; }\n"
                    "inline uint bits_of(uint v) { return v; }\n";
    if (n.dtype != TensorDType::I32)
      layout.floatProfile = MetalFloatProfile::Mixed;
    if (n.dtype == TensorDType::F32)
      helpers += "inline uint bits_of(float v) { return isnan(v) ? 0x7fc00000u "
                 ": as_type<uint>(v); }\n";
    else if (n.dtype == TensorDType::F16)
      helpers += std::string(MetalConversions) +
                 "inline ushort bits_of(float v) { return isnan(v) ? "
                 "ushort(0x7e00) : as_type<ushort>(to_half(v)); }\n";
  } else if (n.op == TensorOp::Slice) {
    const auto from = around(nodes[operands[0]].shape, *n.axis);
    const auto row = number(size_t(n.shape[*n.axis]) * from.inner);
    // The first row alone needs no division.
    body = "i / " + row + " * " + number(from.extent * from.inner) + " + i % " +
           row;
    if (std::all_of(n.shape.begin(), n.shape.begin() + *n.axis,
                    [](auto extent) { return extent == 1; }))
      body = "i";
    body = "  output[i] = input0[" + body + " + " +
           number(n.literal * from.inner) + "];\n";
  } else if (n.op == TensorOp::Broadcast) {
    for (const auto &term : broadcastTerms(nodes[operands[0]].shape, n.shape)) {
      if (!body.empty())
        body += " + ";
      body += "i";
      if (term.divisor != 1)
        body += " / " + number(term.divisor);
      if (term.modulus)
        body += " % " + number(term.modulus);
      if (term.stride != 1)
        body += " * " + number(term.stride);
    }
    body = "  output[i] = input0[" + (body.empty() ? "0u" : body) + "];\n";
  } else if (n.op == TensorOp::Gather) {
    const auto from = around(nodes[operands[0]].shape, *n.axis);
    const auto count = number(layout.inputElementCounts[1]),
               inner = number(from.inner);
    body = "  const uint j = i / " + inner + ", outer = j / " + count +
           ";\n  const uint bits = " + readIndex(indexType, "j % " + count) +
           ";\n";
    body += declareFound(floatIndex, from.extent) +
            "  output[i] = input0[(outer * " + number(from.extent) +
            " + found) * " + inner + " + i % " + inner + "];\n";
  } else {
    const auto to = around(n.shape, *n.axis);
    const auto row = number(to.extent * to.inner);
    body = "  const uint outer = i / " + row + ", n = i % " + row + ";\n";
    size_t end = 0;
    for (size_t k = 0; k < operands.size(); ++k) {
      const auto from = around(nodes[operands[k]].shape, *n.axis);
      const auto width = from.extent * from.inner, begin = end;
      end += width;
      body += k + 1 == operands.size() ? "  else\n"
                                       : std::string(k ? "  else if" : "  if") +
                                             " (n < " + number(end) + ")\n";
      body += "    output[i] = input" + std::to_string(k) + "[outer * " +
              number(width) + " + (n - " + number(begin) + ")];\n";
    }
    if (operands.size() == 1)
      body = "  output[i] = input0[i];\n";
  }
  auto &source = program.source;
  source = "#include <metal_stdlib>\nusing namespace metal;\n" + helpers +
           "kernel void tensor_move(";
  for (size_t i = 0; i < operands.size(); ++i)
    source += "device const " + word(indexed && i == 1 ? indexType : n.dtype) +
              " *input" + std::to_string(i) + " [[buffer(" + std::to_string(i) +
              ")]],\n    ";
  source += "device " + word(n.dtype) + " *output [[buffer(" +
            std::to_string(operands.size()) +
            ")]],\n    constant uint &count [[buffer(" +
            std::to_string(operands.size() + 1) +
            ")]],\n    uint i [[thread_position_in_grid]]) {\n"
            "  if (i >= count)\n    return;\n" +
            body + "}\n";
  return program;
}
void moveCPU(std::span<const TensorValue> nodes, const TensorValue &n,
             std::span<const std::span<const uint32_t>> operands,
             std::span<uint32_t> output) {
  const auto ids = movementOperands(nodes, n);
  bool valid = isMovement(n.op) && operands.size() == ids.size() &&
               output.size() == tensorProgramElements(n.shape);
  for (size_t i = 0; valid && i < ids.size(); ++i)
    valid = operands[i].size() == tensorProgramElements(nodes[ids[i]].shape);
  if (!valid)
    throw std::invalid_argument("movement storage does not match its node");
  if (output.empty())
    return;
  if (n.op == TensorOp::ScatterAdd) {
    std::fill(output.begin(), output.end(), 0);
    if (ids.empty())
      return;
    const bool f32 = n.dtype != TensorDType::I32,
               floatIndex = nodes[ids[1]].dtype != TensorDType::I32;
    const auto to = around(n.shape, *n.axis);
    auto from = operands[0].begin();
    for (size_t outer = 0; from != operands[0].end(); ++outer)
      for (auto bits : operands[1]) {
        auto total =
            output.begin() +
            (outer * to.extent + gatherIndex(bits, floatIndex, to.extent)) *
                to.inner;
        for (size_t c = 0; c < to.inner; ++c, ++total)
          *total = addElements(*total, *from++, f32);
      }
    return;
  }
  if (n.op == TensorOp::Broadcast) {
    const auto terms = broadcastTerms(nodes[ids[0]].shape, n.shape);
    for (size_t i = 0; i < output.size(); ++i)
      output[i] = operands[0][applyIndexTerms(terms, i)];
    return;
  }
  auto to = output.begin();
  if (n.op == TensorOp::Slice) {
    const auto from = around(nodes[ids[0]].shape, *n.axis);
    const auto row = size_t(n.shape[*n.axis]) * from.inner;
    for (auto begin = operands[0].begin() + n.literal * from.inner;
         to != output.end(); begin += from.extent * from.inner)
      to = std::copy_n(begin, row, to);
  } else if (n.op == TensorOp::Gather) {
    const auto from = around(nodes[ids[0]].shape, *n.axis);
    for (auto outer = operands[0].begin(); to != output.end();
         outer += from.extent * from.inner)
      for (auto bits : operands[1])
        to = std::copy_n(
            outer + gatherIndex(bits, nodes[ids[1]].dtype != TensorDType::I32,
                                from.extent) *
                        from.inner,
            from.inner, to);
  } else
    for (size_t outer = 0; to != output.end(); ++outer)
      for (size_t k = 0; k < ids.size(); ++k) {
        const auto from = around(nodes[ids[k]].shape, *n.axis);
        const auto width = from.extent * from.inner;
        to = std::copy_n(operands[k].begin() + outer * width, width, to);
      }
}
} // namespace sconeml::tensor::detail
