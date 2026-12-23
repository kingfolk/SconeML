#ifndef SCONEML_TENSOR_PROGRAM_EXECUTION_INTERNAL_H
#define SCONEML_TENSOR_PROGRAM_EXECUTION_INTERNAL_H
#include "src/tensor/TensorProgramExecution.h"
#include "src/tensor/TensorProgramValidation.h"
#include <bit>
#include <stdexcept>
namespace sconeml::tensor::detail {
template <class Args>
std::vector<ShapedTensorArgumentSpec> programSpecs(Args args) {
  std::vector<ShapedTensorArgumentSpec> specs;
  for (const auto &a : args) {
    if (!a.values.empty() && !a.values.data())
      throw std::invalid_argument(
          "tensor program nonempty input requires nonnull storage");
    specs.push_back({a.name, a.values.size(), a.shape});
  }
  return specs;
}
template <class Args>
std::vector<size_t> bindProgram(const TensorProgram &p, Args args,
                                TensorDType dtype) {
  if (p.dtype() != dtype || p.values().empty() ||
      p.result() >= p.values().size())
    throw std::invalid_argument(
        "tensor program dtype or moved-from owner mismatch");
  auto specs = programSpecs(args);
  if (specs.size() != p.arguments().size())
    throw std::invalid_argument("tensor program input binding count mismatch");
  std::vector<size_t> bindings;
  for (const auto &expected : p.arguments()) {
    size_t found = specs.size();
    for (size_t j = 0; j < specs.size(); ++j)
      if (specs[j].name == expected.name) {
        if (found != specs.size())
          throw std::invalid_argument("duplicate tensor program binding");
        found = j;
      }
    if (found == specs.size() || specs[found].shape != expected.shape ||
        specs[found].elementCount != expected.elementCount)
      throw std::invalid_argument("tensor program binding signature mismatch");
    bindings.push_back(found);
  }
  return bindings;
}
inline std::vector<int64_t> programMapShape(const std::vector<int64_t> &s) {
  return s.empty() ? std::vector<int64_t>{1} : s;
}
inline std::string programSumSource(const TensorValue &n) {
  return n.axis ? "sum(a,axis=" + std::to_string(*n.axis) + ")" : "sum(a)";
}
// One elementwise node over arguments bound in operand order.
inline ScalarProgram programMap(const TensorValue &n) {
  ScalarProgram map;
  std::vector<size_t> operands;
  for (size_t i = 0; i < n.operands.size(); ++i) {
    map.nodes.push_back({ScalarOp::Input, {}, i});
    operands.push_back(i);
  }
  map.nodes.push_back({elementwiseOperation(n.op).value(), operands});
  return map;
}
template <class T> T programLiteral(uint32_t bits) {
  return std::bit_cast<T>(bits);
}
} // namespace sconeml::tensor::detail
#endif
