#include "src/tensor/Matmul.h"
#include <algorithm>
#include <array>
#include <limits>
#include <regex>
#include <stdexcept>
namespace sconeml::tensor {
namespace {
size_t elements(std::span<const int64_t> shape) {
  if (shape.size() < 2 || shape.size() > MaxTensorRank)
    throw std::invalid_argument("matmul input rank must be between 2 and 8");
  for (auto d : shape)
    if (d < 0 ||
        static_cast<uint64_t>(d) > std::numeric_limits<uint32_t>::max())
      throw std::invalid_argument(
          "matmul extents require nonnegative u32 range");
  const auto limit = std::min<size_t>(std::numeric_limits<uint32_t>::max(),
                                      std::numeric_limits<size_t>::max() / 4);
  size_t count = 1;
  for (size_t i = shape.size(); i-- > 0;) {
    if (shape[i] && count > limit / static_cast<size_t>(shape[i]))
      throw std::invalid_argument(
          "matmul element/byte count exceeds supported range");
    count *= static_cast<size_t>(shape[i]);
  }
  return count;
}
std::vector<int64_t> matrixShape(std::vector<int64_t> axes, size_t rows,
                                 size_t columns) {
  axes.push_back(static_cast<int64_t>(rows));
  axes.push_back(static_cast<int64_t>(columns));
  return axes;
}
} // namespace
std::vector<int64_t> MatmulPlan::batchAxes() const {
  std::vector<int64_t> axes(std::max(leftAxes.size(), rightAxes.size()), 1);
  for (const auto *side : {&leftAxes, &rightAxes})
    for (size_t i = 0; i < side->size(); ++i) {
      auto &extent = axes[axes.size() - side->size() + i];
      if ((*side)[i] == extent || (*side)[i] == 1)
        continue;
      if (extent != 1)
        throw std::invalid_argument("matmul batch dimensions must broadcast");
      extent = (*side)[i];
    }
  return axes;
}
std::vector<int64_t> MatmulPlan::outputShape() const {
  return matrixShape(batchAxes(), m, n);
}
std::vector<IndexTerm> MatmulPlan::leftBatch() const {
  return makeIndexTerms(leftAxes, rowMajorStrides(leftAxes), batchAxes());
}
std::vector<IndexTerm> MatmulPlan::rightBatch() const {
  return makeIndexTerms(rightAxes, rowMajorStrides(rightAxes), batchAxes());
}
namespace {
MatmulOperand operand(const std::vector<int64_t> &shape,
                      std::vector<int64_t> strides,
                      std::span<const int64_t> batchAxes) {
  if (strides.empty())
    strides = rowMajorStrides(shape);
  const auto axes = shape.size() - 2;
  MatmulOperand result{size_t(strides[axes]), size_t(strides[axes + 1])};
  // Strides of unit axes are arbitrary. One of 1 permits more kernels.
  if (shape[axes + 1] == 1)
    result.columnStride = 1;
  else if (shape[axes] == 1 && result.columnStride != 1)
    result.rowStride = 1;
  result.batch = makeIndexTerms(std::span(shape).first(axes),
                                std::span(strides).first(axes), batchAxes);
  return result;
}
} // namespace
MatmulOperand MatmulPlan::left() const {
  return operand(matrixShape(leftAxes, m, k), leftStrides, batchAxes());
}
MatmulOperand MatmulPlan::right() const {
  return operand(matrixShape(rightAxes, k, n), rightStrides, batchAxes());
}
MatmulPlan makeMatmulPlan(std::span<const int64_t> a,
                          std::span<const int64_t> b) {
  MatmulPlan p;
  p.leftCount = elements(a);
  p.rightCount = elements(b);
  const auto rows = a.last(2), columns = b.last(2);
  if (rows[1] != columns[0])
    throw std::invalid_argument("matmul contracting dimensions must match");
  p.m = static_cast<size_t>(rows[0]);
  p.k = static_cast<size_t>(rows[1]);
  p.n = static_cast<size_t>(columns[1]);
  p.leftAxes.assign(a.begin(), a.end() - 2);
  p.rightAxes.assign(b.begin(), b.end() - 2);
  p.outputCount = elements(p.outputShape());
  if (p.outputCount)
    p.batch = p.outputCount / (p.m * p.n);
  return p;
}
void validateMatmulPlan(const MatmulPlan &p) {
  for (auto d : {p.m, p.k, p.n})
    if (d > std::numeric_limits<uint32_t>::max())
      throw std::invalid_argument(
          "matmul extents require nonnegative u32 range");
  const auto left = matrixShape(p.leftAxes, p.m, p.k),
             right = matrixShape(p.rightAxes, p.k, p.n);
  auto canonical = makeMatmulPlan(left, right);
  canonical.leftStrides = p.leftStrides;
  canonical.rightStrides = p.rightStrides;
  canonical.leftType = p.leftType;
  canonical.rightType = p.rightType;
  canonical.outputType = p.outputType;
  for (auto type : {p.leftType, p.rightType, p.outputType})
    if (type != TensorDType::F32 && type != TensorDType::F16)
      throw std::invalid_argument("matmul elements must be f32 or f16");
  if (p != canonical)
    throw std::invalid_argument("matmul metadata does not match dimensions");
  if ((!p.leftStrides.empty() && !isPermutedView(left, p.leftStrides)) ||
      (!p.rightStrides.empty() && !isPermutedView(right, p.rightStrides)))
    throw std::invalid_argument(
        "matmul operand strides must permute the axes of its buffer");
}
PreparedMatmul prepareMatmul(const std::string &source,
                             std::span<const ShapedTensorArgumentSpec> args) {
  if (args.size() != 2)
    throw std::invalid_argument(
        "matmul requires exactly two argument bindings");
  static const std::regex identifier("[A-Za-z_][A-Za-z0-9_]*");
  for (const auto &a : args) {
    if (!std::regex_match(a.name, identifier) || a.name == "matmul" ||
        a.name == "let" || a.name == "in")
      throw std::invalid_argument("invalid matmul argument name");
    if (elements(a.shape) != a.elementCount)
      throw std::invalid_argument("matmul storage count does not match shape");
  }
  if (args[0].name == args[1].name)
    throw std::invalid_argument("duplicate matmul argument name");
  static const std::regex grammar(
      R"(^\s*matmul\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*,\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)\s*$)");
  std::smatch match;
  if (!std::regex_match(source, match, grammar))
    throw std::invalid_argument("matmul requires matmul(name, name)");
  auto find = [&](std::string name) -> size_t {
    for (size_t i = 0; i < 2; ++i)
      if (args[i].name == name)
        return i;
    throw std::invalid_argument("unknown matmul operand name");
  };
  size_t left = find(match[1]), right = find(match[2]);
  if (left == right)
    throw std::invalid_argument("matmul requires two distinct operand names");
  return {makeMatmulPlan(args[left].shape, args[right].shape), left, right};
}
PreparedMatmul
validateMatmulArguments(const std::string &source,
                        std::span<const ShapedTensorF32Argument> args) {
  std::vector<ShapedTensorArgumentSpec> specs;
  for (const auto &a : args) {
    if (!a.values.empty() && !a.values.data())
      throw std::invalid_argument(
          "matmul nonempty inputs require nonnull storage");
    specs.push_back({a.name, a.values.size(), a.shape});
  }
  return prepareMatmul(source, specs);
}
detail::MatmulSignature
detail::compileMatmulSignature(const std::string &source,
                               std::span<const ShapedTensorArgumentSpec> args) {
  auto prepared = prepareMatmul(source, args);
  return {{args.begin(), args.end()}, prepared};
}
PreparedMatmul
detail::validateMatmulSignature(const MatmulSignature &signature,
                                std::span<const ShapedTensorF32Argument> args) {
  if (args.size() != signature.arguments.size())
    throw std::invalid_argument(
        "compiled matmul requires exactly two bindings");
  std::array<size_t, 2> positions{};
  for (size_t i = 0; i < args.size(); ++i) {
    const auto &arg = args[i];
    if (!arg.values.empty() && !arg.values.data())
      throw std::invalid_argument(
          "matmul nonempty inputs require nonnull storage");
    auto found =
        std::find_if(signature.arguments.begin(), signature.arguments.end(),
                     [&](const auto &spec) { return spec.name == arg.name; });
    if (found == signature.arguments.end())
      throw std::invalid_argument("compiled matmul unknown argument name");
    if (i && args[0].name == arg.name)
      throw std::invalid_argument("compiled matmul duplicate argument name");
    if (arg.shape != found->shape || arg.values.size() != found->elementCount)
      throw std::invalid_argument(
          "compiled matmul shape/storage differs from signature");
    positions[found - signature.arguments.begin()] = i;
  }
  return {signature.prepared.plan, positions[signature.prepared.left],
          positions[signature.prepared.right]};
}
} // namespace sconeml::tensor
