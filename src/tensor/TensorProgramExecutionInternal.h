#ifndef SCONEML_TENSOR_PROGRAM_EXECUTION_INTERNAL_H
#define SCONEML_TENSOR_PROGRAM_EXECUTION_INTERNAL_H
#include "src/tensor/TensorProgramExecution.h"
#include "src/tensor/TensorProgramValidation.h"
#include <algorithm>
#include <map>
#include <stdexcept>
#include <string_view>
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
  if (p.dtype() != dtype || p.values().empty() || p.results().empty())
    throw std::invalid_argument(
        "tensor program dtype or moved-from owner mismatch");
  auto specs = programSpecs(args);
  if (specs.size() != p.arguments().size())
    throw std::invalid_argument("tensor program input binding count mismatch");
  std::map<std::string_view, size_t> names;
  for (size_t i = 0; i < specs.size(); ++i)
    if (!names.emplace(specs[i].name, i).second)
      throw std::invalid_argument("duplicate tensor program binding");
  std::vector<size_t> bindings;
  for (const auto &expected : p.arguments()) {
    const auto found = names.find(expected.name);
    if (found == names.end() || specs[found->second].shape != expected.shape ||
        specs[found->second].elementCount != expected.elementCount)
      throw std::invalid_argument("tensor program binding signature mismatch");
    bindings.push_back(found->second);
  }
  return bindings;
}
// The program's results out of the values of all nodes.
template <class Result>
std::vector<Result> takeResults(const TensorProgram &p,
                                std::vector<Result> values) {
  const auto &ids = p.results();
  std::vector<Result> results;
  for (size_t i = 0; i < ids.size(); ++i)
    if (std::find(ids.begin() + i + 1, ids.end(), ids[i]) == ids.end())
      results.push_back(std::move(values[ids[i]]));
    else
      results.push_back(values[ids[i]]);
  return results;
}
template <class Execute> auto single(const TensorProgram &p, Execute execute) {
  p.result(); // rejects several results
  return std::move(execute().front());
}
inline std::vector<int64_t> programMapShape(const std::vector<int64_t> &s) {
  return s.empty() ? std::vector<int64_t>{1} : s;
}
// The elements of an input, a constant or a range.
template <class T, class Arg>
std::vector<T> leafValues(const TensorValue &n, std::span<const Arg> args,
                          const std::vector<size_t> &bindings) {
  if (n.op == TensorOp::Input) {
    const auto &a = args[bindings[n.input]].values;
    return {a.begin(), a.end()};
  }
  std::vector<T> values(tensorProgramElements(n.shape));
  writeLeaf(n, std::as_writable_bytes(std::span(values)));
  return values;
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
} // namespace sconeml::tensor::detail
#endif
