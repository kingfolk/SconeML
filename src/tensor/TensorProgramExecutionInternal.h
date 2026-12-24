#ifndef SCONEML_TENSOR_PROGRAM_EXECUTION_INTERNAL_H
#define SCONEML_TENSOR_PROGRAM_EXECUTION_INTERNAL_H
#include "src/tensor/TensorProgramExecution.h"
#include "src/tensor/TensorProgramValidation.h"
#include <algorithm>
#include <map>
#include <stdexcept>
#include <string_view>
#include <type_traits>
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
  if (p.values().empty() || p.results().empty() || !p.isHomogeneous(dtype))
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
using ByteInput = std::span<const std::byte>;
using ByteOutput = std::span<std::byte>;
inline size_t valueBytes(const TensorValue &n) {
  return tensorProgramElements(n.shape) * elementBytes(n.dtype);
}
// The boundary of every backend: the bytes of one tensor for each argument and
// for each result, in the order of the program.
inline void checkBytes(const TensorProgram &p,
                       std::span<const ByteInput> inputs,
                       std::span<const ByteOutput> outputs) {
  auto require = [](bool valid) {
    if (!valid)
      throw std::invalid_argument("tensor program byte signature mismatch");
  };
  require(!p.values().empty() && inputs.size() == p.arguments().size() &&
          outputs.size() == p.results().size());
  for (size_t i = 0; i < inputs.size(); ++i)
    require(inputs[i].size() == p.arguments()[i].elementCount *
                                    elementBytes(p.argumentType(i)) &&
            (inputs[i].empty() || inputs[i].data()));
  for (size_t i = 0; i < outputs.size(); ++i)
    require(outputs[i].size() == valueBytes(p.values()[p.results()[i]]) &&
            (outputs[i].empty() || outputs[i].data()));
}
// Runs `execute` on named tensors of one type.
template <class Result, class Arg, class Execute>
std::vector<Result> executeTyped(const TensorProgram &p,
                                 std::span<const Arg> args, Execute execute) {
  constexpr bool f32 = std::is_same_v<Result, ShapedTensorF32Result>;
  std::vector<ByteInput> inputs;
  for (auto i : bindProgram(p, args, f32 ? TensorDType::F32 : TensorDType::I32))
    inputs.push_back(std::as_bytes(args[i].values));
  std::vector<Result> results(p.results().size());
  std::vector<ByteOutput> outputs;
  for (size_t i = 0; i < results.size(); ++i) {
    auto &r = results[i];
    r.shape = p.values()[p.results()[i]].shape;
    r.values.resize(tensorProgramElements(r.shape));
    outputs.push_back(std::as_writable_bytes(std::span(r.values)));
  }
  execute(std::span<const ByteInput>(inputs),
          std::span<const ByteOutput>(outputs));
  return results;
}
template <class Execute> auto single(const TensorProgram &p, Execute execute) {
  p.result(); // rejects several results
  return std::move(execute().front());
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
  map.nodes.push_back(
      {elementwiseOperation(n.op).value(), operands, 0, n.dtype});
  return map;
}
} // namespace sconeml::tensor::detail
#endif
