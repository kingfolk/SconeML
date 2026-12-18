#include "src/tensor/TensorProgramValidation.h"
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
  if (op != TensorOp::Add && op != TensorOp::Subtract &&
      op != TensorOp::Multiply && op != TensorOp::Matmul)
    throw std::invalid_argument(
        "tensor program binary requires arithmetic or matmul");
  return append({op, type, {}, {a, b}, {}});
}
size_t TensorProgramBuilder::sum(size_t operand, std::optional<int64_t> axis) {
  return append({TensorOp::Sum, type, {}, {operand}, axis});
}
TensorProgram TensorProgramBuilder::build(size_t result) const {
  return buildTensorProgram(inputs, nodes, result, type);
}
} // namespace sconeml::tensor
