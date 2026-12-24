#include "src/tensor/Movement.h"
#include "src/tensor/MovementKernel.h"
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
  ShapedMetalProgram program{{}, "compute_kernel", {}, n.shape};
  auto &layout = program.layout;
  for (auto id : operands)
    layout.inputElementCounts.push_back(tensorProgramElements(nodes[id].shape));
  layout.outputElementCount = tensorProgramElements(n.shape);
  // Numbers of 32 bits are words, unless they are added up.
  const auto word = n.dtype == TensorDType::F16 ? n.dtype : TensorDType::I32;
  layout.elementType = word;
  layout.elementByteSize = elementBytes(n.dtype);
  // Indices may have another size than the elements.
  const bool indexed = operands.size() == 2 && (n.op == TensorOp::Gather ||
                                                n.op == TensorOp::ScatterAdd);
  const auto indexType = indexed ? nodes[operands[1]].dtype : n.dtype;
  if (elementBytes(indexType) != elementBytes(n.dtype))
    for (auto id : operands)
      layout.inputTypes.push_back(nodes[id].dtype);
  if (n.op == TensorOp::ScatterAdd && n.dtype != TensorDType::I32)
    layout.floatProfile = MetalFloatProfile::Mixed;
  const auto count = layout.outputElementCount;
  if (!count)
    return program;
  const auto &lengths = layout.inputElementCounts;
  MapKernel moved;
  if (n.op == TensorOp::Gather) {
    const auto from = around(nodes[operands[0]].shape, *n.axis);
    moved = gatherKernel(
        {word, indexType, lengths[0], lengths[1], from.extent, from.inner},
        count);
  } else if (n.op == TensorOp::ScatterAdd && indexed) {
    const auto to = around(n.shape, *n.axis);
    moved = scatterKernel(
        {n.dtype, indexType, lengths[0], lengths[1], to.extent, to.inner},
        count);
  } else if (n.op == TensorOp::Concatenate && operands.size() > 1) {
    std::vector<size_t> widths;
    for (auto id : operands) {
      const auto from = around(nodes[id].shape, *n.axis);
      widths.push_back(from.extent * from.inner);
    }
    moved = concatenationKernel(word, widths, count);
  } else {
    auto &map = program.element;
    map.type = word;
    for (auto length : lengths)
      map.inputs.push_back({word, length});
    if (operands.empty()) // nothing to add
      map.result = n.dtype == TensorDType::F16 ? "(f16 0x0)" : "(u32 0)";
    else if (n.op == TensorOp::Broadcast)
      map.inputs[0].terms = broadcastTerms(nodes[operands[0]].shape, n.shape);
    else if (n.op == TensorOp::Slice) {
      const auto from = around(nodes[operands[0]].shape, *n.axis);
      const auto row = size_t(n.shape[*n.axis]) * from.inner;
      map.inputs[0].offset = n.literal * from.inner;
      if (row != count) // the first row alone needs no division
        map.inputs[0].terms = {{1, row, 1}, {row, 0, from.extent * from.inner}};
    }
    moved = mapKernel(map, count);
  }
  program.source = exportMapMetal(moved);
  program.kernel = std::move(moved.text);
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
