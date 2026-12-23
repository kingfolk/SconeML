#include "src/tensor/TensorProgramValidation.h"
#include <algorithm>
#include <bit>
#include <stdexcept>
namespace sconeml::tensor {
TensorProgram buildTensorProgram(std::span<const ShapedTensorArgumentSpec> args,
                                 std::span<const TensorValue> nodes,
                                 size_t result, TensorDType dtype) {
  verifyTensorProgram(args, nodes, result, dtype);
  TensorProgram p;
  p.type = dtype;
  p.inputs.assign(args.begin(), args.end());
  p.nodes.assign(nodes.begin(), nodes.end());
  p.output = result;
  return p;
}
TensorProgramBuilder::TensorProgramBuilder(
    std::span<const ShapedTensorArgumentSpec> args, TensorDType dtype)
    : type(dtype) {
  detail::verifyTensorProgramSignature(args, type);
  inputs.assign(args.begin(), args.end());
  for (size_t i = 0; i < inputs.size(); ++i)
    nodes.push_back({TensorOp::Input, type, inputs[i].shape, {}, {}, 0, i});
}
size_t TensorProgramBuilder::input(size_t index) const {
  if (index >= inputs.size())
    throw std::invalid_argument("tensor program input index outside signature");
  return index;
}
size_t TensorProgramBuilder::append(TensorValue n) {
  if (nodes.size() >= 4096)
    throw std::invalid_argument("tensor program node limit exceeded");
  n.shape = detail::inferTensorValueShape(n, nodes, inputs, type);
  tensorProgramElements(n.shape);
  nodes.push_back(std::move(n));
  return nodes.size() - 1;
}
size_t TensorProgramBuilder::constantBits(uint32_t bits) {
  return append({TensorOp::Constant, type, {}, {}, {}, bits});
}
size_t TensorProgramBuilder::binary(TensorOp op, size_t a, size_t b) {
  const auto element = elementwiseOperation(op);
  if (op != TensorOp::Matmul && (!element || scalarArity(*element) != 2))
    throw std::invalid_argument(
        "tensor program binary requires arithmetic or matmul");
  return append({op, type, {}, {a, b}, {}});
}
size_t TensorProgramBuilder::unary(TensorOp op, size_t a) {
  const auto element = elementwiseOperation(op);
  if (!element || scalarArity(*element) != 1)
    throw std::invalid_argument(
        "tensor program unary requires an elementary function");
  return append({op, type, {}, {a}, {}});
}
size_t TensorProgramBuilder::select(size_t c, size_t a, size_t b) {
  return append({TensorOp::Select, type, {}, {c, a, b}, {}});
}
size_t TensorProgramBuilder::constant(int32_t value) {
  return constantBits(type == TensorDType::F32
                          ? std::bit_cast<uint32_t>(float(value))
                          : uint32_t(value));
}
size_t TensorProgramBuilder::negate(size_t a) {
  if (a >= nodes.size())
    throw std::invalid_argument("tensor program operand must precede its user");
  return binary(TensorOp::Multiply, a, constant(-1));
}
size_t TensorProgramBuilder::lessEqual(size_t a, size_t b) {
  auto less = binary(TensorOp::Less, a, b);
  return binary(TensorOp::Maximum, less, binary(TensorOp::Equal, a, b));
}
size_t TensorProgramBuilder::notEqual(size_t a, size_t b) {
  auto equal = binary(TensorOp::Equal, a, b);
  return binary(TensorOp::Subtract, constant(1), equal);
}
size_t TensorProgramBuilder::sum(size_t operand, std::optional<int64_t> axis) {
  return append({TensorOp::Sum, type, {}, {operand}, axis});
}
size_t
TensorProgramBuilder::transpose(size_t operand,
                                std::optional<std::span<const int64_t>> axes) {
  if (operand >= nodes.size())
    throw std::invalid_argument("tensor program operand must precede its user");
  const auto rank = nodes[operand].shape.size();
  if (axes && axes->size() != rank)
    throw std::invalid_argument("transpose requires one axis per dimension");
  uint32_t packed = 0;
  for (size_t i = 0; i < rank; ++i) {
    const auto axis = axes ? (*axes)[i] : int64_t(rank - 1 - i);
    if (axis < 0 || uint64_t(axis) >= rank)
      throw std::invalid_argument("transpose axis is outside operand rank");
    packed |= uint32_t(axis) << (4 * i);
  }
  return append({TensorOp::Transpose, type, {}, {operand}, {}, packed});
}
size_t TensorProgramBuilder::reshape(size_t operand,
                                     std::span<const int64_t> shape) {
  if (operand >= nodes.size())
    throw std::invalid_argument("tensor program operand must precede its user");
  std::vector<int64_t> resolved(shape.begin(), shape.end());
  const auto inferred = std::find(resolved.begin(), resolved.end(), -1);
  if (inferred != resolved.end()) {
    *inferred = 1;
    const auto known = tensorProgramElements(resolved),
               count = tensorProgramElements(nodes[operand].shape);
    if (!known || count % known)
      throw std::invalid_argument("reshape cannot infer the -1 extent");
    *inferred = int64_t(count / known);
  }
  return append({TensorOp::Reshape, type, std::move(resolved), {operand}, {}});
}
TensorProgram TensorProgramBuilder::build(size_t result) const {
  return buildTensorProgram(inputs, nodes, result, type);
}
} // namespace sconeml::tensor
