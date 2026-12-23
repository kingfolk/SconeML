#include "src/tensor/Matmul.h"
#include "src/tensor/Sum.h"
#include "src/tensor/TensorIndexing.h"
#include "src/tensor/TensorProgramValidation.h"
#include <algorithm>
#include <set>
#include <stdexcept>
namespace sconeml::tensor {
size_t tensorProgramElements(std::span<const int64_t> shape) {
  if (shape.size() > MaxTensorRank)
    throw std::invalid_argument("tensor program rank must be at most 8");
  for (auto d : shape)
    if (d < 0 || uint64_t(d) > UINT32_MAX)
      throw std::invalid_argument(
          "tensor program extents require nonnegative u32 range");
  size_t count = 1;
  const auto limit = std::min<uint64_t>(
      UINT32_MAX,
      std::min<uint64_t>(std::vector<float>().max_size(), SIZE_MAX / 4));
  for (size_t i = shape.size(); i-- > 0;) {
    if (shape[i] && count > limit / shape[i])
      throw std::invalid_argument(
          "tensor program shape exceeds index/byte range");
    count *= shape[i];
  }
  return count;
}
namespace detail {
bool letter(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}
bool digit(char c) { return c >= '0' && c <= '9'; }
bool tensorProgramIdentifier(std::string_view s) {
  if (s.empty() || !letter(s[0]))
    return false;
  for (auto c : s)
    if (!letter(c) && !digit(c))
      return false;
  for (auto reserved :
       {"let",  "in",   "matmul", "sum",   "axis",  "nan",  "inf",  "if",
        "then", "else", "fun",    "rec",   "match", "with", "type", "module",
        "open", "true", "false",  "print", "and",   "or"})
    if (s == reserved)
      return false;
  return true;
}
std::vector<int64_t> broadcast(const std::vector<int64_t> &a,
                               const std::vector<int64_t> &b) {
  std::vector<int64_t> shape(std::max(a.size(), b.size()), 1);
  for (const auto *p : {&a, &b})
    for (size_t i = 0; i < p->size(); ++i) {
      auto &d = shape[shape.size() - p->size() + i];
      auto e = (*p)[i];
      if (d == e || e == 1)
        continue;
      if (d != 1)
        throw std::invalid_argument(
            "tensor program incompatible broadcast dimensions");
      d = e;
    }
  tensorProgramElements(shape);
  return shape;
}

void verifyTensorProgramSignature(
    std::span<const ShapedTensorArgumentSpec> args, TensorDType dtype) {
  if (dtype != TensorDType::F32 && dtype != TensorDType::I32)
    throw std::invalid_argument("unknown tensor program dtype");
  if (args.size() > 64)
    throw std::invalid_argument("tensor program input limit exceeded");
  std::set<std::string> names;
  for (const auto &a : args) {
    if (!a.strides.empty())
      throw std::invalid_argument("tensor program inputs must be row-major");
    if (!tensorProgramIdentifier(a.name) || !names.insert(a.name).second)
      throw std::invalid_argument(
          "invalid or duplicate tensor program input name");
    if (tensorProgramElements(a.shape) != a.elementCount)
      throw std::invalid_argument(
          "tensor program storage count does not match shape");
  }
}
std::vector<int64_t> inferTensorValueShape(
    const TensorValue &n, std::span<const TensorValue> previous,
    std::span<const ShapedTensorArgumentSpec> args, TensorDType dtype) {
  if (n.dtype != dtype)
    throw std::invalid_argument("tensor program node dtype mismatch");
  size_t arity;
  switch (n.op) {
  case TensorOp::Input:
  case TensorOp::Constant:
    arity = 0;
    break;
  case TensorOp::Sum:
  case TensorOp::Transpose:
  case TensorOp::Reshape:
  case TensorOp::SquareRoot:
  case TensorOp::Exponential:
  case TensorOp::Logarithm:
  case TensorOp::HyperbolicTangent:
    arity = 1;
    break;
  case TensorOp::Add:
  case TensorOp::Subtract:
  case TensorOp::Multiply:
  case TensorOp::Matmul:
  case TensorOp::Divide:
  case TensorOp::Minimum:
  case TensorOp::Maximum:
  case TensorOp::Less:
  case TensorOp::Equal:
    arity = 2;
    break;
  case TensorOp::Select:
    arity = 3;
    break;
  default:
    throw std::invalid_argument("unknown tensor program operation");
  }
  if (n.operands.size() != arity)
    throw std::invalid_argument("tensor program operand arity mismatch");
  for (auto id : n.operands)
    if (id >= previous.size())
      throw std::invalid_argument(
          "tensor program operand must precede its user");
  if ((n.op != TensorOp::Sum && n.axis) ||
      (n.op != TensorOp::Constant && n.op != TensorOp::Transpose &&
       n.literal != 0) ||
      (n.op != TensorOp::Input && n.input != 0))
    throw std::invalid_argument("tensor program noncanonical node fields");
  if (n.op == TensorOp::Input) {
    if (n.input >= args.size())
      throw std::invalid_argument(
          "tensor program input index outside signature");
    return args[n.input].shape;
  }
  if (n.op == TensorOp::Constant) {
    if (dtype == TensorDType::F32) {
      auto exponent = n.literal & 0x7f800000u;
      auto fraction = n.literal & 0x007fffffu;
      if (exponent == 0x7f800000u || (exponent == 0 && fraction != 0))
        throw std::invalid_argument(
            "tensor program f32 constant requires finite signed-FTZ bits");
    }
    return {};
  }
  const auto &a = previous[n.operands[0]].shape;
  if (n.op == TensorOp::Sum)
    return makeSumPlan(a, n.axis).outputShape;
  if (n.op == TensorOp::Transpose) {
    std::vector<int64_t> shape;
    uint32_t seen = 0;
    for (size_t i = 0; i < a.size(); ++i) {
      const auto axis = n.literal >> (4 * i) & 15u;
      if (axis >= a.size() || seen >> axis & 1u)
        throw std::invalid_argument(
            "transpose axes must be a permutation of the operand axes");
      seen |= 1u << axis;
      shape.push_back(a[axis]);
    }
    if (a.size() < MaxTensorRank && n.literal >> (4 * a.size()))
      throw std::invalid_argument("tensor program noncanonical node fields");
    return shape;
  }
  if (n.op == TensorOp::Reshape) {
    if (tensorProgramElements(n.shape) != tensorProgramElements(a))
      throw std::invalid_argument("reshape must preserve the element count");
    return n.shape;
  }
  if (arity == 1) {
    if (dtype != TensorDType::F32)
      throw std::invalid_argument("elementary functions require f32");
    return a;
  }
  const auto &b = previous[n.operands[1]].shape;
  if (n.op == TensorOp::Matmul) {
    if (dtype != TensorDType::F32)
      throw std::invalid_argument("matmul requires f32");
    return makeMatmulPlan(a, b).outputShape();
  }
  if (n.op == TensorOp::Divide && dtype != TensorDType::F32)
    throw std::invalid_argument("division requires f32");
  auto shape = broadcast(a, b);
  return n.op == TensorOp::Select
             ? broadcast(shape, previous[n.operands[2]].shape)
             : shape;
}
bool transposeMovesData(std::span<const TensorValue> nodes,
                        const TensorValue &n) {
  const auto strides = transposeStrides(nodes, n);
  return tensorProgramElements(n.shape) && !isContiguousView(n.shape, strides);
}
std::vector<int64_t> transposeStrides(std::span<const TensorValue> nodes,
                                      const TensorValue &n) {
  const auto operand = rowMajorStrides(nodes[n.operands[0]].shape);
  std::vector<int64_t> strides;
  for (auto axis : transposeAxes(n))
    strides.push_back(operand[axis]);
  return strides;
}
size_t tensorValueStorage(const TensorProgram &p, size_t id) {
  while (true) {
    const auto &n = p.values()[id];
    if (n.op != TensorOp::Reshape &&
        (n.op != TensorOp::Transpose || transposeMovesData(p.values(), n)))
      return id;
    id = n.operands[0];
  }
}
} // namespace detail
std::vector<int64_t> transposeAxes(const TensorValue &n) {
  std::vector<int64_t> axes;
  for (size_t i = 0; i < n.shape.size(); ++i)
    axes.push_back(n.literal >> (4 * i) & 15u);
  return axes;
}
std::optional<ScalarOp> elementwiseOperation(TensorOp op) {
  switch (op) {
  case TensorOp::Add:
    return ScalarOp::Add;
  case TensorOp::Subtract:
    return ScalarOp::Subtract;
  case TensorOp::Multiply:
    return ScalarOp::Multiply;
  case TensorOp::Divide:
    return ScalarOp::Divide;
  case TensorOp::Minimum:
    return ScalarOp::Minimum;
  case TensorOp::Maximum:
    return ScalarOp::Maximum;
  case TensorOp::Less:
    return ScalarOp::Less;
  case TensorOp::Equal:
    return ScalarOp::Equal;
  case TensorOp::Select:
    return ScalarOp::Select;
  case TensorOp::SquareRoot:
    return ScalarOp::SquareRoot;
  case TensorOp::Exponential:
    return ScalarOp::Exponential;
  case TensorOp::Logarithm:
    return ScalarOp::Logarithm;
  case TensorOp::HyperbolicTangent:
    return ScalarOp::HyperbolicTangent;
  default:
    return std::nullopt;
  }
}
void verifyTensorProgram(std::span<const ShapedTensorArgumentSpec> args,
                         std::span<const TensorValue> nodes, size_t result,
                         TensorDType dtype) {
  detail::verifyTensorProgramSignature(args, dtype);
  if (nodes.empty() || nodes.size() > 4096)
    throw std::invalid_argument("tensor program requires 1..4096 nodes");
  if (result >= nodes.size())
    throw std::invalid_argument("tensor program result outside graph");
  std::vector<bool> inputs(args.size(), false);
  for (size_t i = 0; i < nodes.size(); ++i) {
    const auto &n = nodes[i];
    try {
      auto inferred =
          detail::inferTensorValueShape(n, nodes.first(i), args, dtype);
      tensorProgramElements(n.shape);
      if (n.shape != inferred)
        throw std::invalid_argument(
            "tensor program node shape differs from inferred shape");
      if (n.op == TensorOp::Input) {
        if (inputs[n.input])
          throw std::invalid_argument("duplicate tensor program input node");
        inputs[n.input] = true;
      }
    } catch (const std::invalid_argument &e) {
      throw std::invalid_argument("tensor program node " + std::to_string(i) +
                                  ": " + e.what());
    }
  }
  if (std::find(inputs.begin(), inputs.end(), false) != inputs.end())
    throw std::invalid_argument("tensor program missing declared input node");
}
void verifyTensorProgram(const TensorProgram &p) {
  verifyTensorProgram(p.arguments(), p.values(), p.result(), p.dtype());
}
} // namespace sconeml::tensor
