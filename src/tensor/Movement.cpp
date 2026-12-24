#include "src/tensor/Movement.h"
#include "src/tensor/TensorIndexing.h"
#include "src/tensor/TensorProgramValidation.h"
#include <algorithm>
#include <bit>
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
std::string number(size_t value) { return std::to_string(value) + "u"; }
std::vector<IndexTerm> broadcastTerms(const std::vector<int64_t> &operand,
                                      const std::vector<int64_t> &result) {
  return makeIndexTerms(operand, rowMajorStrides(operand), result);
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
  if (!layout.outputElementCount)
    return program;
  std::string body;
  if (n.op == TensorOp::Slice) {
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
               inner = number(from.inner), last = number(from.extent - 1);
    body = "  const uint j = i / " + inner + ", outer = j / " + count +
           ";\n  const uint bits = input1[j % " + count + "];\n";
    body += n.dtype == TensorDType::F32
                // Negative numbers and NaNs, numbers from 2^32, and the rest.
                ? "  const uint found = bits > 0x7f800000u ? 0u\n"
                  "      : bits >= 0x4f800000u ? " +
                      last + " : min(uint(as_type<float>(bits)), " + last +
                      ");\n"
                : "  const uint found = int(bits) > 0 ? min(bits, " + last +
                      ") : 0u;\n";
    body += "  output[i] = input0[(outer * " + number(from.extent) +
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
  source = "#include <metal_stdlib>\nusing namespace metal;\n"
           "kernel void tensor_move(";
  for (size_t i = 0; i < operands.size(); ++i)
    source += "device const uint *input" + std::to_string(i) + " [[buffer(" +
              std::to_string(i) + ")]],\n    ";
  source += "device uint *output [[buffer(" + std::to_string(operands.size()) +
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
        to = std::copy_n(outer + gatherIndex(bits, n.dtype == TensorDType::F32,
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
