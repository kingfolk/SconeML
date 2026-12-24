#include "src/tensor/GPURunner.h"
#include "src/tensor/Movement.h"
#include "src/tensor/SumGPU.h"
#include "src/tensor/TensorProgramExecutionInternal.h"
#include "src/tensor/TensorProgramMetalStages.h"
#include <array>
#include <type_traits>
#include <variant>
namespace sconeml::tensor {
namespace detail {
ProgramMetalStages prepareTensorProgramStages(const TensorProgram &p,
                                              MatmulKernel kernel) {
  if (!matmulKernelIsKnown(kernel))
    throw std::invalid_argument("unknown tensor program matmul kernel");
  if (p.values().empty())
    throw std::invalid_argument("moved-from tensor program");
  kernel = supportedMatmulKernel(kernel);
  ProgramMetalStages result;
  bool f32 = p.dtype() == TensorDType::F32;
  for (const auto &n : p.values()) {
    ProgramMetalStage stage;
    if (const auto reduction = reductionOperation(n.op)) {
      const auto &a = p.values()[n.operands[0]];
      auto s = exportSumMetal(makeSumPlan(a.shape, n.axis, *reduction), f32);
      validateSumMetal(s, f32 ? MetalElementType::F32 : MetalElementType::I32,
                       tensorProgramElements(a.shape),
                       tensorProgramElements(n.shape));
      result.device |= !s.dispatches.empty();
      stage = std::move(s);
    } else if (n.op == TensorOp::Matmul) {
      auto s =
          exportMatmulMetal(makeMatmulPlan(p.values()[n.operands[0]].shape,
                                           p.values()[n.operands[1]].shape),
                            kernel);
      validateMatmulMetal(s, MetalElementType::F32, s.layout.inputElementCounts,
                          s.plan.outputCount);
      result.device |= s.plan.k && s.plan.outputCount;
      stage = std::move(s);
    } else if (isMovement(n.op)) {
      if (!keepsStorageOrder(p.values(), n)) {
        stage = exportMovementMetal(p.values(), n);
        result.device |= tensorProgramElements(n.shape) != 0;
      }
    } else if (n.op == TensorOp::Transpose) {
      // Integer elements move every bit pattern unchanged. Transposes that
      // keep the element order share their operand's storage instead.
      if (detail::transposeMovesData(p.values(), n)) {
        std::vector<ShapedTensorArgumentSpec> args{
            {"a", tensorProgramElements(n.shape), n.shape,
             detail::transposeStrides(p.values(), n)}};
        stage = prepareShapedMetal({{{ScalarOp::Input, {}, 0}}}, args, false);
        result.device = true;
      }
    } else if (elementwiseOperation(n.op)) {
      std::vector<ShapedTensorArgumentSpec> args;
      for (size_t i = 0; i < n.operands.size(); ++i) {
        const auto &shape = p.values()[n.operands[i]].shape;
        args.push_back({std::string(1, char('a' + i)),
                        tensorProgramElements(shape),
                        detail::programMapShape(shape)});
      }
      auto s = prepareShapedMetal(detail::programMap(n), args, f32);
      planShapedMetalLaunch(s.layout, s.layout.inputElementCounts,
                            tensorProgramElements(n.shape),
                            tensorProgramElements(n.shape));
      result.device |= tensorProgramElements(n.shape) != 0;
      stage = std::move(s);
    }
    result.stages.push_back(std::move(stage));
  }
  return result;
}
std::vector<size_t> stageOperands(const TensorProgram &p, size_t id) {
  const auto &n = p.values()[id];
  return isMovement(n.op) ? movementOperands(p.values(), n) : n.operands;
}
} // namespace detail
template <class Result, class Arg>
std::vector<Result>
executeTensorProgramGPU(const TensorProgram &p, std::span<const Arg> args,
                        MatmulKernel kernel,
                        TensorProgramMetalStatistics *statistics) {
  if (statistics)
    *statistics = {};
  constexpr bool f32 = std::is_same_v<Result, ShapedTensorF32Result>;
  using T = std::conditional_t<f32, float, int32_t>;
  auto bindings =
      detail::bindProgram(p, args, f32 ? TensorDType::F32 : TensorDType::I32);
  auto prepared = detail::prepareTensorProgramStages(p, kernel);
  if (prepared.device && !metalIsAvailable())
    throw std::runtime_error(
        "tensor program requires Metal device; no fallback");
  TensorProgramMetalStatistics measured;
  std::vector<Result> values;
  values.reserve(p.values().size());
  for (size_t i = 0; i < p.values().size(); ++i) {
    const auto &n = p.values()[i];
    Result r;
    r.shape = n.shape;
    if (detail::isLeaf(n.op))
      r.values = detail::leafValues<T>(n, args, bindings);
    else if (detail::isMovement(n.op) && !tensorProgramElements(n.shape))
      r.values.clear();
    else if (std::holds_alternative<std::monostate>(prepared.stages[i]))
      r.values = values[n.operands[0]].values;
    else {
      r.values.resize(tensorProgramElements(n.shape));
      auto out = std::as_writable_bytes(std::span<T>(r.values));
      MetalExecutionStats stats;
      if (auto *s = std::get_if<SumMetalProgram>(&prepared.stages[i])) {
        detail::runSumMetalBytes(
            *s, f32 ? MetalElementType::F32 : MetalElementType::I32,
            std::as_bytes(std::span<const T>(values[n.operands[0]].values)),
            out, &stats);
      } else {
        std::vector<detail::MetalByteInput> in;
        for (auto id : detail::stageOperands(p, i))
          in.push_back(std::as_bytes(std::span<const T>(values[id].values)));
        if (auto *s = std::get_if<MatmulMetalProgram>(&prepared.stages[i]))
          detail::runMatmulMetalBytes(*s, MetalElementType::F32, in, out, {},
                                      &stats);
        else {
          const auto &map = std::get<ShapedMetalProgram>(prepared.stages[i]);
          detail::runShapedMetalBytes(map.source, map.entrypoint, map.layout,
                                      in, out, r.values.size(), {}, &stats);
        }
      }
      measured.stages.push_back({i, stats});
    }
    if (r.values.size() != tensorProgramElements(n.shape))
      throw std::runtime_error("tensor program stage result size mismatch");
    values.push_back(std::move(r));
  }
  if (statistics)
    *statistics = std::move(measured);
  return detail::takeResults(p, std::move(values));
}
template std::vector<ShapedTensorF32Result>
executeTensorProgramGPU(const TensorProgram &,
                        std::span<const ShapedTensorF32Argument>, MatmulKernel,
                        TensorProgramMetalStatistics *);
template std::vector<ShapedTensorResult>
executeTensorProgramGPU(const TensorProgram &,
                        std::span<const ShapedTensorArgument>, MatmulKernel,
                        TensorProgramMetalStatistics *);
bool validateTensorProgramGPU(const TensorProgram &p, MatmulKernel kernel) {
  return detail::prepareTensorProgramStages(p, kernel).device;
}
ShapedTensorF32Result executeTensorProgramF32GPU(
    const TensorProgram &p, std::span<const ShapedTensorF32Argument> a,
    MatmulKernel kernel, TensorProgramMetalStatistics *s) {
  return detail::single(p, [&] {
    return executeTensorProgramGPU<ShapedTensorF32Result>(p, a, kernel, s);
  });
}
ShapedTensorResult
executeTensorProgramI32GPU(const TensorProgram &p,
                           std::span<const ShapedTensorArgument> a,
                           TensorProgramMetalStatistics *s) {
  return detail::single(p, [&] {
    return executeTensorProgramGPU<ShapedTensorResult>(
        p, a, MatmulKernel::Baseline, s);
  });
}
ShapedTensorF32Result
runTensorProgramF32GPU(const std::string &source,
                       std::span<const ShapedTensorF32Argument> a,
                       MatmulKernel kernel, TensorProgramMetalStatistics *s) {
  if (s)
    *s = {};
  return executeTensorProgramF32GPU(
      prepareTensorProgram(source, detail::programSpecs(a)), a, kernel, s);
}
ShapedTensorResult
runTensorProgramI32GPU(const std::string &source,
                       std::span<const ShapedTensorArgument> a,
                       TensorProgramMetalStatistics *s) {
  if (s)
    *s = {};
  return executeTensorProgramI32GPU(
      prepareTensorProgram(source, detail::programSpecs(a), TensorDType::I32),
      a, s);
}
} // namespace sconeml::tensor
