#include "src/tensor/CPURunner.h"
#include "src/tensor/Matmul.h"
#include "src/tensor/Sum.h"
#include "src/tensor/TensorIndexing.h"
#include "src/tensor/TensorProgramExecutionInternal.h"
#include <array>
#include <type_traits>
namespace sconeml::tensor {
namespace {
template <class Result, class Arg>
Result execute(const TensorProgram &p, std::span<const Arg> args) {
  constexpr bool f32 = std::is_same_v<Result, ShapedTensorF32Result>;
  using T = std::conditional_t<f32, float, int32_t>;
  auto bindings =
      detail::bindProgram(p, args, f32 ? TensorDType::F32 : TensorDType::I32);
  std::vector<Result> values;
  values.reserve(p.values().size());
  for (const auto &n : p.values()) {
    Result r;
    if (n.op == TensorOp::Input) {
      const auto &a = args[bindings[n.input]];
      r.values.assign(a.values.begin(), a.values.end());
    } else if (n.op == TensorOp::Constant)
      r.values = {detail::programLiteral<T>(n.literal)};
    else if (n.op == TensorOp::Reshape)
      r.values = values[n.operands[0]].values;
    else if (n.op == TensorOp::Transpose) {
      const auto &from = values[n.operands[0]].values;
      r.values.resize(from.size());
      if (!from.empty()) {
        const auto terms = makeIndexTerms(
            n.shape, detail::transposeStrides(p.values(), n), n.shape);
        for (size_t i = 0; i < from.size(); ++i)
          r.values[i] = from[applyIndexTerms(terms, i)];
      }
    } else if (n.op == TensorOp::Sum) {
      const auto &a = values[n.operands[0]];
      std::array<Arg, 1> inputs{{{"a", a.values, a.shape}}};
      if constexpr (f32) {
        auto out = runSumF32CPU(detail::programSumSource(n), inputs);
        r.values = std::move(out.values);
      } else {
        auto out = runSumI32CPU(detail::programSumSource(n), inputs);
        r.values = std::move(out.values);
      }
    } else {
      std::vector<Arg> inputs;
      for (size_t i = 0; i < n.operands.size(); ++i) {
        const auto &v = values[n.operands[i]];
        inputs.push_back({std::string(1, char('a' + i)), v.values,
                          detail::programMapShape(v.shape)});
      }
      if (n.op == TensorOp::Matmul) {
        if constexpr (f32)
          r = runMatmulF32CPU("matmul(a,b)", inputs);
        else
          throw std::invalid_argument("matmul requires f32");
      } else if constexpr (f32)
        r = runShapedTensorF32CPU(detail::programMap(n), inputs);
      else
        r = runShapedTensorCPU(detail::programMap(n), inputs);
    }
    if (r.values.size() != tensorProgramElements(n.shape))
      throw std::runtime_error("tensor program stage result size mismatch");
    r.shape = n.shape;
    values.push_back(std::move(r));
  }
  return std::move(values[p.result()]);
}
} // namespace
ShapedTensorF32Result
executeTensorProgramF32CPU(const TensorProgram &p,
                           std::span<const ShapedTensorF32Argument> args) {
  return execute<ShapedTensorF32Result>(p, args);
}
ShapedTensorResult
executeTensorProgramI32CPU(const TensorProgram &p,
                           std::span<const ShapedTensorArgument> args) {
  return execute<ShapedTensorResult>(p, args);
}
ShapedTensorF32Result
runTensorProgramF32CPU(const std::string &s,
                       std::span<const ShapedTensorF32Argument> args) {
  return executeTensorProgramF32CPU(
      prepareTensorProgram(s, detail::programSpecs(args)), args);
}
ShapedTensorResult
runTensorProgramI32CPU(const std::string &s,
                       std::span<const ShapedTensorArgument> args) {
  return executeTensorProgramI32CPU(
      prepareTensorProgram(s, detail::programSpecs(args), TensorDType::I32),
      args);
}
} // namespace sconeml::tensor
