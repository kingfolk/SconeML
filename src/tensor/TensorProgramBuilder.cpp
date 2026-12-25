#include "src/tensor/TensorProgramValidation.h"
#include <algorithm>
#include <bit>
#include <stdexcept>
namespace sconeml::tensor {
TensorProgram buildTensorProgram(std::span<const ShapedTensorArgumentSpec> args,
                                 std::span<const TensorValue> nodes,
                                 std::span<const size_t> results,
                                 TensorDType dtype) {
  verifyTensorProgram(args, nodes, results, dtype);
  TensorProgram p;
  p.type = dtype;
  p.inputs.assign(args.begin(), args.end());
  p.nodes.assign(nodes.begin(), nodes.end());
  p.outputs.assign(results.begin(), results.end());
  return p;
}
TensorProgram buildTensorProgram(std::span<const ShapedTensorArgumentSpec> args,
                                 std::span<const TensorValue> nodes,
                                 size_t result, TensorDType dtype) {
  return buildTensorProgram(args, nodes, std::span(&result, 1), dtype);
}
size_t TensorProgram::result() const {
  if (outputs.size() != 1)
    throw std::invalid_argument("the tensor program has several results");
  return outputs[0];
}
bool TensorProgram::hasFloats() const {
  return std::any_of(nodes.begin(), nodes.end(), [](const auto &n) {
    return n.dtype != TensorDType::I32;
  });
}
bool TensorProgram::isHomogeneous(TensorDType dtype) const {
  for (size_t i = 0; i < inputs.size(); ++i)
    if (argumentType(i) != dtype)
      return false;
  return std::all_of(outputs.begin(), outputs.end(),
                     [&](auto id) { return nodes[id].dtype == dtype; });
}
TensorProgramBuilder::TensorProgramBuilder(
    std::span<const ShapedTensorArgumentSpec> args, TensorDType dtype)
    : type(dtype) {
  detail::verifyTensorProgramSignature(args, type);
  inputs.assign(args.begin(), args.end());
  for (size_t i = 0; i < inputs.size(); ++i)
    nodes.push_back({TensorOp::Input,
                     inputs[i].dtype.value_or(type),
                     inputs[i].shape,
                     {},
                     {},
                     0,
                     i});
}
size_t TensorProgramBuilder::input(size_t index) const {
  if (index >= inputs.size())
    throw std::invalid_argument("tensor program input index outside signature");
  return index;
}
void TensorProgramBuilder::label(std::string text) {
  currentLabel = text.empty()
                     ? nullptr
                     : std::make_shared<const std::string>(std::move(text));
}
size_t TensorProgramBuilder::append(TensorValue n) {
  if (nodes.size() >= MaxProgramNodes)
    throw std::invalid_argument("tensor program node limit exceeded");
  n.shape = detail::inferTensorValueShape(n, nodes, inputs, type);
  tensorProgramElements(n.shape);
  n.label = currentLabel;
  nodes.push_back(std::move(n));
  return nodes.size() - 1;
}
size_t TensorProgramBuilder::constantBits(uint32_t bits,
                                          std::optional<TensorDType> dtype) {
  return append({TensorOp::Constant, dtype.value_or(type), {}, {}, {}, bits});
}
size_t TensorProgramBuilder::binary(TensorOp op, size_t a, size_t b) {
  const auto element = elementwiseOperation(op);
  if (op != TensorOp::Matmul && (!element || scalarArity(*element) != 2))
    throw std::invalid_argument(
        "tensor program binary requires arithmetic or matmul");
  return append({op, dtype(a), {}, {a, b}, {}});
}
size_t TensorProgramBuilder::unary(TensorOp op, size_t a) {
  const auto element = elementwiseOperation(op);
  if (!element || op == TensorOp::Cast || scalarArity(*element) != 1)
    throw std::invalid_argument(
        "tensor program unary requires an elementary function");
  return append({op, dtype(a), {}, {a}, {}});
}
size_t TensorProgramBuilder::select(size_t c, size_t a, size_t b) {
  return append({TensorOp::Select, dtype(c), {}, {c, a, b}, {}});
}
size_t TensorProgramBuilder::cast(size_t a, TensorDType to) {
  return dtype(a) == to ? a : append({TensorOp::Cast, to, {}, {a}, {}});
}
size_t TensorProgramBuilder::constant(int32_t value, TensorDType dtype) {
  return constantBits(detail::integerBits(value, dtype), dtype);
}
const TensorValue &TensorProgramBuilder::node(size_t id) const {
  if (id >= nodes.size())
    throw std::invalid_argument("tensor program operand must precede its user");
  return nodes[id];
}
const std::vector<int64_t> &TensorProgramBuilder::shape(size_t id) const {
  return node(id).shape;
}
TensorDType TensorProgramBuilder::dtype(size_t id) const {
  return node(id).dtype;
}
size_t TensorProgramBuilder::negate(size_t a) {
  return binary(TensorOp::Multiply, a, constant(-1, dtype(a)));
}
size_t TensorProgramBuilder::lessEqual(size_t a, size_t b) {
  auto less = binary(TensorOp::Less, a, b);
  return binary(TensorOp::Maximum, less, binary(TensorOp::Equal, a, b));
}
size_t TensorProgramBuilder::notEqual(size_t a, size_t b) {
  auto equal = binary(TensorOp::Equal, a, b);
  return binary(TensorOp::Subtract, constant(1, dtype(a)), equal);
}
size_t TensorProgramBuilder::sum(size_t operand, std::optional<int64_t> axis) {
  return append({TensorOp::Sum, dtype(operand), {}, {operand}, axis});
}
size_t TensorProgramBuilder::minimum(size_t operand,
                                     std::optional<int64_t> axis) {
  return append({TensorOp::ReduceMinimum, dtype(operand), {}, {operand}, axis});
}
size_t TensorProgramBuilder::maximum(size_t operand,
                                     std::optional<int64_t> axis) {
  return append({TensorOp::ReduceMaximum, dtype(operand), {}, {operand}, axis});
}
size_t
TensorProgramBuilder::transpose(size_t operand,
                                std::optional<std::span<const int64_t>> axes) {
  const auto rank = shape(operand).size();
  if (axes && axes->size() != rank)
    throw std::invalid_argument("transpose requires one axis per dimension");
  uint32_t packed = 0;
  for (size_t i = 0; i < rank; ++i) {
    const auto axis = axes ? (*axes)[i] : int64_t(rank - 1 - i);
    if (axis < 0 || uint64_t(axis) >= rank)
      throw std::invalid_argument("transpose axis is outside operand rank");
    packed |= uint32_t(axis) << (4 * i);
  }
  return append(
      {TensorOp::Transpose, dtype(operand), {}, {operand}, {}, packed});
}
size_t TensorProgramBuilder::reshape(size_t operand,
                                     std::span<const int64_t> shape) {
  const auto count = tensorProgramElements(this->shape(operand));
  std::vector<int64_t> resolved(shape.begin(), shape.end());
  const auto inferred = std::find(resolved.begin(), resolved.end(), -1);
  if (inferred != resolved.end()) {
    *inferred = 1;
    const auto known = tensorProgramElements(resolved);
    if (!known || count % known)
      throw std::invalid_argument("reshape cannot infer the -1 extent");
    *inferred = int64_t(count / known);
  }
  return append(
      {TensorOp::Reshape, dtype(operand), std::move(resolved), {operand}, {}});
}
size_t TensorProgramBuilder::slice(size_t operand, int64_t axis, int64_t start,
                                   int64_t stop) {
  auto result = shape(operand);
  if (axis < 0 || uint64_t(axis) >= result.size())
    throw std::invalid_argument("axis is outside the operand rank");
  if (start < 0 || stop < start || stop > result[axis])
    throw std::invalid_argument("slice is outside the operand axis");
  result[axis] = stop - start;
  return append({TensorOp::Slice,
                 dtype(operand),
                 std::move(result),
                 {operand},
                 axis,
                 uint32_t(start)});
}
size_t TensorProgramBuilder::concatenate(std::span<const size_t> operands,
                                         int64_t axis) {
  if (operands.empty())
    throw std::invalid_argument("concatenation requires 1 to 8 operands");
  return append({TensorOp::Concatenate,
                 dtype(operands[0]),
                 {},
                 {operands.begin(), operands.end()},
                 axis});
}
size_t TensorProgramBuilder::gather(size_t operand, size_t indices,
                                    int64_t axis) {
  return append(
      {TensorOp::Gather, dtype(operand), {}, {operand, indices}, axis});
}
size_t TensorProgramBuilder::scatterAdd(size_t operand, size_t indices,
                                        int64_t axis, int64_t size) {
  auto result = shape(operand);
  const auto rank = shape(indices).size();
  if (axis < 0 || result.size() < rank || uint64_t(axis) > result.size() - rank)
    throw std::invalid_argument("axis is outside the operand rank");
  result.erase(result.begin() + axis, result.begin() + axis + rank);
  result.insert(result.begin() + axis, size);
  return append({TensorOp::ScatterAdd,
                 dtype(operand),
                 std::move(result),
                 {operand, indices},
                 axis});
}
size_t TensorProgramBuilder::range(int64_t count,
                                   std::optional<TensorDType> dtype) {
  return append({TensorOp::Range, dtype.value_or(type), {count}, {}, {}});
}
size_t TensorProgramBuilder::broadcast(size_t operand,
                                       std::span<const int64_t> shape) {
  return append({TensorOp::Broadcast,
                 dtype(operand),
                 {shape.begin(), shape.end()},
                 {operand},
                 {}});
}
TensorProgram TensorProgramBuilder::build(size_t result) const {
  return build(std::span(&result, 1));
}
TensorProgram
TensorProgramBuilder::build(std::span<const size_t> results) const {
  return buildTensorProgram(inputs, nodes, results, type);
}
} // namespace sconeml::tensor
