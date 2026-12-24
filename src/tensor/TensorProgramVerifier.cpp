#include "src/tensor/Half.h"
#include "src/tensor/Matmul.h"
#include "src/tensor/Sum.h"
#include "src/tensor/TensorIndexing.h"
#include "src/tensor/TensorProgramValidation.h"
#include <algorithm>
#include <bit>
#include <cstring>
#include <set>
#include <stdexcept>
#include <utility>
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

static void requireType(TensorDType type) {
  if (type != TensorDType::F32 && type != TensorDType::I32 &&
      type != TensorDType::F16)
    throw std::invalid_argument("unknown tensor program dtype");
}
void verifyTensorProgramSignature(
    std::span<const ShapedTensorArgumentSpec> args, TensorDType dtype) {
  requireType(dtype);
  if (args.size() > MaxProgramInputs)
    throw std::invalid_argument("tensor program input limit exceeded");
  std::set<std::string> names;
  for (const auto &a : args) {
    requireType(a.dtype.value_or(dtype));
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
// Requires arity and topology to be valid.
static void checkTypes(const TensorValue &n,
                       std::span<const TensorValue> previous,
                       std::span<const ShapedTensorArgumentSpec> args,
                       TensorDType dtype) {
  requireType(n.dtype);
  if (n.op == TensorOp::Cast) {
    if (previous[n.operands[0]].dtype == n.dtype)
      throw std::invalid_argument("cast requires an operand of another dtype");
    return;
  }
  auto expected = n.dtype;
  if (n.op == TensorOp::Input && n.input < args.size())
    expected = args[n.input].dtype.value_or(dtype);
  // Indices may have any type.
  const bool indexed = n.op == TensorOp::Gather || n.op == TensorOp::ScatterAdd;
  for (auto id : std::span(n.operands).first(indexed ? 1 : n.operands.size()))
    if (previous[id].dtype != n.dtype)
      expected = previous[id].dtype;
  if (n.dtype != expected)
    throw std::invalid_argument("tensor program node dtype mismatch");
}
std::vector<int64_t> inferTensorValueShape(
    const TensorValue &n, std::span<const TensorValue> previous,
    std::span<const ShapedTensorArgumentSpec> args, TensorDType programType) {
  size_t arity;
  switch (n.op) {
  case TensorOp::Input:
  case TensorOp::Constant:
  case TensorOp::Range:
    arity = 0;
    break;
  case TensorOp::Sum:
  case TensorOp::ReduceMinimum:
  case TensorOp::ReduceMaximum:
  case TensorOp::Slice:
  case TensorOp::Broadcast:
  case TensorOp::Transpose:
  case TensorOp::Reshape:
  case TensorOp::SquareRoot:
  case TensorOp::Exponential:
  case TensorOp::Logarithm:
  case TensorOp::HyperbolicTangent:
  case TensorOp::Cast:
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
  case TensorOp::Gather:
  case TensorOp::ScatterAdd:
    arity = 2;
    break;
  case TensorOp::Select:
    arity = 3;
    break;
  case TensorOp::Concatenate:
    if (n.operands.empty() || n.operands.size() > MaxMapInputs)
      throw std::invalid_argument("concatenation requires 1 to 8 operands");
    arity = n.operands.size();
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
  checkTypes(n, previous, args, programType);
  const auto dtype = n.dtype;
  const bool positioned = n.op == TensorOp::Slice ||
                          n.op == TensorOp::Concatenate ||
                          n.op == TensorOp::Gather;
  if ((!positioned && !reductionOperation(n.op) &&
       n.op != TensorOp::ScatterAdd && n.axis) ||
      (n.op != TensorOp::Constant && n.op != TensorOp::Transpose &&
       n.op != TensorOp::Slice && n.literal != 0) ||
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
    if (dtype == TensorDType::F16 &&
        (n.literal > 0xffffu || (n.literal & 0x7c00u) == 0x7c00u))
      throw std::invalid_argument(
          "tensor program f16 constant requires finite binary16 bits");
    return {};
  }
  if (n.op == TensorOp::Range) {
    // Larger counts would repeat numbers that are not exact.
    const auto limit = int64_t(1) << (dtype == TensorDType::F32   ? 24
                                      : dtype == TensorDType::F16 ? 11
                                                                  : 31);
    if (n.shape.size() != 1 || n.shape[0] < 0 || n.shape[0] > limit)
      throw std::invalid_argument("range count is outside its dtype's limit");
    return n.shape;
  }
  const auto &a = previous[n.operands[0]].shape;
  if (auto reduction = reductionOperation(n.op))
    return makeSumPlan(a, n.axis, *reduction).outputShape;
  if (positioned) {
    if (!n.axis || *n.axis < 0 || uint64_t(*n.axis) >= a.size())
      throw std::invalid_argument("axis is outside the operand rank");
    const auto axis = size_t(*n.axis);
    auto shape = a;
    if (n.op == TensorOp::Slice) {
      if (n.shape.size() != a.size() || n.shape[axis] < 0 ||
          n.shape[axis] > a[axis] ||
          int64_t(n.literal) > a[axis] - n.shape[axis])
        throw std::invalid_argument("slice is outside the operand axis");
      shape[axis] = n.shape[axis];
    } else if (n.op == TensorOp::Concatenate) {
      shape[axis] = 0;
      for (auto id : n.operands) {
        auto other = previous[id].shape;
        if (other.size() == a.size())
          shape[axis] += std::exchange(other[axis], a[axis]);
        if (other != a)
          throw std::invalid_argument(
              "concatenated shapes may differ only in the axis");
      }
    } else {
      const auto &indices = previous[n.operands[1]].shape;
      if (!a[axis] && tensorProgramElements(indices))
        throw std::invalid_argument("gather from an empty axis");
      shape.erase(shape.begin() + axis);
      shape.insert(shape.begin() + axis, indices.begin(), indices.end());
    }
    return shape;
  }
  if (n.op == TensorOp::ScatterAdd) {
    const auto &indices = previous[n.operands[1]].shape;
    if (!n.axis || *n.axis < 0 || uint64_t(*n.axis) >= n.shape.size())
      throw std::invalid_argument("axis is outside the result rank");
    const auto axis = n.shape.begin() + *n.axis;
    if (*axis < 0 || (!*axis && tensorProgramElements(indices)))
      throw std::invalid_argument("scatter into an empty axis");
    std::vector<int64_t> scattered(n.shape.begin(), axis);
    scattered.insert(scattered.end(), indices.begin(), indices.end());
    scattered.insert(scattered.end(), axis + 1, n.shape.end());
    if (a != scattered)
      throw std::invalid_argument(
          "scattered shape must hold the shape of the indices at the axis");
    return n.shape;
  }
  if (n.op == TensorOp::Broadcast) {
    if (broadcast(a, n.shape) != n.shape)
      throw std::invalid_argument("operand does not broadcast to the shape");
    return n.shape;
  }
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
    if (dtype == TensorDType::I32 && n.op != TensorOp::Cast)
      throw std::invalid_argument("elementary functions require f32 or f16");
    return a;
  }
  const auto &b = previous[n.operands[1]].shape;
  if (n.op == TensorOp::Matmul) {
    if (dtype == TensorDType::I32)
      throw std::invalid_argument("matmul requires f32 or f16");
    return makeMatmulPlan(a, b).outputShape();
  }
  if (n.op == TensorOp::Divide && dtype == TensorDType::I32)
    throw std::invalid_argument("division requires f32 or f16");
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
bool keepsStorageOrder(std::span<const TensorValue> nodes,
                       const TensorValue &n) {
  switch (n.op) {
  case TensorOp::Reshape:
    return true;
  case TensorOp::Transpose:
    return !transposeMovesData(nodes, n);
  case TensorOp::Slice:
  case TensorOp::Broadcast:
    return tensorProgramElements(n.shape) ==
           tensorProgramElements(nodes[n.operands[0]].shape);
  default:
    return false;
  }
}
size_t tensorValueStorage(const TensorProgram &p, size_t id) {
  while (keepsStorageOrder(p.values(), p.values()[id]))
    id = p.values()[id].operands[0];
  return id;
}
bool isLeaf(TensorOp op) {
  return op == TensorOp::Input || op == TensorOp::Constant ||
         op == TensorOp::Range;
}
uint32_t integerBits(int32_t value, TensorDType type) {
  return type == TensorDType::I32   ? uint32_t(value)
         : type == TensorDType::F32 ? std::bit_cast<uint32_t>(float(value))
                                    : roundHalf(float(value));
}
void writeLeaf(const TensorValue &n, std::span<std::byte> output) {
  const auto size = elementBytes(n.dtype);
  if (output.size() != tensorProgramElements(n.shape) * size ||
      (n.op != TensorOp::Constant && n.op != TensorOp::Range))
    throw std::logic_error("only constants and ranges have known elements");
  // Little-endian: the lower half of an F16 word comes first.
  static_assert(std::endian::native == std::endian::little);
  for (size_t i = 0; i < output.size() / size; ++i) {
    const uint32_t bits = n.op == TensorOp::Constant
                              ? n.literal
                              : integerBits(int32_t(i), n.dtype);
    std::memcpy(&output[size * i], &bits, size);
  }
}
bool isMovement(TensorOp op) {
  return op == TensorOp::Slice || op == TensorOp::Concatenate ||
         op == TensorOp::Gather || op == TensorOp::Broadcast ||
         op == TensorOp::ScatterAdd;
}
} // namespace detail
std::vector<int64_t> transposeAxes(const TensorValue &n) {
  std::vector<int64_t> axes;
  for (size_t i = 0; i < n.shape.size(); ++i)
    axes.push_back(n.literal >> (4 * i) & 15u);
  return axes;
}
std::optional<Reduction> reductionOperation(TensorOp op) {
  switch (op) {
  case TensorOp::Sum:
    return Reduction::Sum;
  case TensorOp::ReduceMinimum:
    return Reduction::Minimum;
  case TensorOp::ReduceMaximum:
    return Reduction::Maximum;
  default:
    return std::nullopt;
  }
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
  case TensorOp::Cast:
    return ScalarOp::Cast;
  default:
    return std::nullopt;
  }
}
void verifyTensorProgram(std::span<const ShapedTensorArgumentSpec> args,
                         std::span<const TensorValue> nodes,
                         std::span<const size_t> results, TensorDType dtype) {
  detail::verifyTensorProgramSignature(args, dtype);
  if (nodes.empty() || nodes.size() > MaxProgramNodes)
    throw std::invalid_argument("tensor program requires 1..16384 nodes");
  if (results.empty() || results.size() > MaxProgramResults)
    throw std::invalid_argument("tensor program requires 1..1024 results");
  for (auto result : results)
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
void verifyTensorProgram(std::span<const ShapedTensorArgumentSpec> args,
                         std::span<const TensorValue> nodes, size_t result,
                         TensorDType dtype) {
  verifyTensorProgram(args, nodes, std::span(&result, 1), dtype);
}
void verifyTensorProgram(const TensorProgram &p) {
  verifyTensorProgram(p.arguments(), p.values(), p.results(), p.dtype());
}
} // namespace sconeml::tensor
