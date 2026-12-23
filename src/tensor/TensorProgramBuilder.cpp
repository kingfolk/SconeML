#include "src/tensor/TensorProgramValidation.h"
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
  if (op != TensorOp::Matmul &&
      (!elementwiseOperation(op) || op == TensorOp::Select))
    throw std::invalid_argument(
        "tensor program binary requires arithmetic or matmul");
  return append({op, type, {}, {a, b}, {}});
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
TensorProgram TensorProgramBuilder::build(size_t result) const {
  return buildTensorProgram(inputs, nodes, result, type);
}
} // namespace sconeml::tensor
