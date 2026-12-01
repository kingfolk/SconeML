#include "src/tensor/Matmul.h"
#include <algorithm>
#include <array>
#include <limits>
#include <regex>
#include <stdexcept>
namespace sconeml::tensor {
namespace {
size_t elements(std::span<const int64_t> shape) {
  if (shape.size() != 2)
    throw std::invalid_argument("matmul input rank must be 2");
  for (auto d : shape)
    if (d < 0 ||
        static_cast<uint64_t>(d) > std::numeric_limits<uint32_t>::max())
      throw std::invalid_argument(
          "matmul extents require nonnegative u32 range");
  auto a = static_cast<size_t>(shape[0]), b = static_cast<size_t>(shape[1]);
  auto limit = std::min<size_t>(std::numeric_limits<uint32_t>::max(),
                                std::numeric_limits<size_t>::max() / 4);
  if (b && a > limit / b)
    throw std::invalid_argument(
        "matmul element/byte count exceeds supported range");
  return a * b;
}
} // namespace
MatmulPlan makeMatmulPlan(std::span<const int64_t> a,
                          std::span<const int64_t> b) {
  auto left = elements(a), right = elements(b);
  if (a[1] != b[0])
    throw std::invalid_argument("matmul contracting dimensions must match");
  std::array<int64_t, 2> output{a[0], b[1]};
  return {static_cast<size_t>(a[0]),
          static_cast<size_t>(a[1]),
          static_cast<size_t>(b[1]),
          left,
          right,
          elements(output)};
}
void validateMatmulPlan(const MatmulPlan &p) {
  for (auto d : {p.m, p.k, p.n})
    if (d > std::numeric_limits<uint32_t>::max())
      throw std::invalid_argument(
          "matmul extents require nonnegative u32 range");
  std::array<int64_t, 2> a{static_cast<int64_t>(p.m),
                           static_cast<int64_t>(p.k)},
      b{static_cast<int64_t>(p.k), static_cast<int64_t>(p.n)};
  if (p != makeMatmulPlan(a, b))
    throw std::invalid_argument("matmul metadata does not match dimensions");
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
    throw std::invalid_argument(
        "matmul requires matmul(name, name); no batching or transpose");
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
