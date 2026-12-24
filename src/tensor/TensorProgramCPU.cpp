#include "src/tensor/CPURunner.h"
#include "src/tensor/Matmul.h"
#include "src/tensor/Movement.h"
#include "src/tensor/Sum.h"
#include "src/tensor/TensorIndexing.h"
#include "src/tensor/TensorProgramExecutionInternal.h"
#include <array>
#include <type_traits>
namespace sconeml::tensor {
template <class Result, class Arg>
std::vector<Result> executeTensorProgramCPU(const TensorProgram &p,
                                            std::span<const Arg> args) {
  constexpr bool f32 = std::is_same_v<Result, ShapedTensorF32Result>;
  using T = std::conditional_t<f32, float, int32_t>;
  auto bindings =
      detail::bindProgram(p, args, f32 ? TensorDType::F32 : TensorDType::I32);
  std::vector<Result> values;
  values.reserve(p.values().size());
  for (const auto &n : p.values()) {
    Result r;
    auto bits = [](const std::vector<T> &v) {
      return std::span(reinterpret_cast<const uint32_t *>(v.data()), v.size());
    };
    auto output = [&] {
      r.values.resize(tensorProgramElements(n.shape));
      return std::span(reinterpret_cast<uint32_t *>(r.values.data()),
                       r.values.size());
    };
    if (detail::isLeaf(n.op))
      r.values = detail::leafValues<T>(n, args, bindings);
    else if (detail::keepsStorageOrder(p.values(), n))
      r.values = values[n.operands[0]].values;
    else if (detail::isMovement(n.op)) {
      std::vector<std::span<const uint32_t>> operands;
      for (auto id : detail::movementOperands(p.values(), n))
        operands.push_back(bits(values[id].values));
      detail::moveCPU(p.values(), n, operands, output());
    } else if (const auto reduction = reductionOperation(n.op);
               reduction && *reduction != Reduction::Sum) {
      const auto &a = values[n.operands[0]];
      reduceExtremumCPU(makeSumPlan(a.shape, n.axis, *reduction), f32,
                        bits(a.values), output());
    } else if (n.op == TensorOp::Transpose) {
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
  return detail::takeResults(p, std::move(values));
}
template std::vector<ShapedTensorF32Result>
executeTensorProgramCPU(const TensorProgram &,
                        std::span<const ShapedTensorF32Argument>);
template std::vector<ShapedTensorResult>
executeTensorProgramCPU(const TensorProgram &,
                        std::span<const ShapedTensorArgument>);
ShapedTensorF32Result
executeTensorProgramF32CPU(const TensorProgram &p,
                           std::span<const ShapedTensorF32Argument> args) {
  return detail::single(p, [&] {
    return executeTensorProgramCPU<ShapedTensorF32Result>(p, args);
  });
}
ShapedTensorResult
executeTensorProgramI32CPU(const TensorProgram &p,
                           std::span<const ShapedTensorArgument> args) {
  return detail::single(
      p, [&] { return executeTensorProgramCPU<ShapedTensorResult>(p, args); });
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
