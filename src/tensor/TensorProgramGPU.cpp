#include "src/tensor/GPURunner.h"
#include "src/tensor/Movement.h"
#include "src/tensor/SumGPU.h"
#include "src/tensor/TensorProgramExecutionInternal.h"
#include "src/tensor/TensorProgramMetalStages.h"
#include <algorithm>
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
  for (const auto &n : p.values()) {
    ProgramMetalStage stage;
    const bool f32 = n.dtype == TensorDType::F32;
    if (const auto reduction = reductionOperation(n.op)) {
      const auto &a = p.values()[n.operands[0]];
      auto s =
          exportSumMetal(makeSumPlan(a.shape, n.axis, *reduction), n.dtype);
      validateSumMetal(s, n.dtype, tensorProgramElements(a.shape),
                       tensorProgramElements(n.shape));
      result.device |= !s.dispatches.empty();
      stage = std::move(s);
    } else if (n.op == TensorOp::Matmul) {
      auto plan = makeMatmulPlan(p.values()[n.operands[0]].shape,
                                 p.values()[n.operands[1]].shape);
      plan.leftType = plan.rightType = plan.outputType = n.dtype;
      auto s = exportMatmulMetal(plan, kernel);
      validateMatmulMetal(s, n.dtype, s.layout.inputElementCounts,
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
             detail::transposeStrides(p.values(), n), n.dtype}};
        stage = prepareShapedMetal({{{ScalarOp::Input, {}, 0}}}, args, false);
        result.device = true;
      }
    } else if (elementwiseOperation(n.op)) {
      std::vector<ShapedTensorArgumentSpec> args;
      for (size_t i = 0; i < n.operands.size(); ++i) {
        const auto &shape = p.values()[n.operands[i]].shape;
        args.push_back({std::string(1, char('a' + i)),
                        tensorProgramElements(shape),
                        detail::programMapShape(shape),
                        {},
                        p.values()[n.operands[i]].dtype});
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
void executeTensorProgramBytesGPU(
    const TensorProgram &p, std::span<const std::span<const std::byte>> inputs,
    std::span<const std::span<std::byte>> outputs, MatmulKernel kernel,
    TensorProgramMetalStatistics *statistics) {
  if (statistics)
    *statistics = {};
  detail::checkBytes(p, inputs, outputs);
  auto prepared = detail::prepareTensorProgramStages(p, kernel);
  if (prepared.device && !metalIsAvailable())
    throw std::runtime_error(
        "tensor program requires Metal device; no fallback");
  TensorProgramMetalStatistics measured;
  std::vector<std::vector<std::byte>> values(p.values().size());
  for (size_t i = 0; i < values.size(); ++i) {
    const auto &n = p.values()[i];
    auto &r = values[i];
    r.resize(detail::valueBytes(n));
    if (r.empty())
      continue;
    if (n.op == TensorOp::Input)
      std::ranges::copy(inputs[n.input], r.begin());
    else if (detail::isLeaf(n.op))
      detail::writeLeaf(n, r);
    else if (std::holds_alternative<std::monostate>(prepared.stages[i]))
      r = values[n.operands[0]];
    else {
      MetalExecutionStats stats;
      if (auto *s = std::get_if<SumMetalProgram>(&prepared.stages[i]))
        detail::runSumMetalBytes(*s, n.dtype, values[n.operands[0]], r, &stats);
      else {
        std::vector<detail::MetalByteInput> in;
        for (auto id : detail::stageOperands(p, i))
          in.push_back(values[id]);
        if (auto *s = std::get_if<MatmulMetalProgram>(&prepared.stages[i]))
          detail::runMatmulMetalBytes(*s, n.dtype, in, r, {}, &stats);
        else {
          const auto &map = std::get<ShapedMetalProgram>(prepared.stages[i]);
          detail::runShapedMetalBytes(map.source, map.entrypoint, map.layout,
                                      in, r, tensorProgramElements(n.shape), {},
                                      &stats);
        }
      }
      measured.stages.push_back({i, stats});
    }
  }
  for (size_t i = 0; i < outputs.size(); ++i)
    std::ranges::copy(values[p.results()[i]], outputs[i].begin());
  if (statistics)
    *statistics = std::move(measured);
}
bool validateTensorProgramGPU(const TensorProgram &p, MatmulKernel kernel) {
  return detail::prepareTensorProgramStages(p, kernel).device;
}
ShapedTensorF32Result executeTensorProgramF32GPU(
    const TensorProgram &p, std::span<const ShapedTensorF32Argument> a,
    MatmulKernel kernel, TensorProgramMetalStatistics *s) {
  if (s)
    *s = {};
  return detail::single(p, [&] {
    return detail::executeTyped<ShapedTensorF32Result>(
        p, a, [&](auto inputs, auto outputs) {
          executeTensorProgramBytesGPU(p, inputs, outputs, kernel, s);
        });
  });
}
ShapedTensorResult
executeTensorProgramI32GPU(const TensorProgram &p,
                           std::span<const ShapedTensorArgument> a,
                           TensorProgramMetalStatistics *s) {
  if (s)
    *s = {};
  return detail::single(p, [&] {
    return detail::executeTyped<ShapedTensorResult>(
        p, a, [&](auto inputs, auto outputs) {
          executeTensorProgramBytesGPU(p, inputs, outputs,
                                       MatmulKernel::Baseline, s);
        });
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
  if (s)
    *s = {};
  return executeTensorProgramI32GPU(
      prepareTensorProgram(source, detail::programSpecs(a), TensorDType::I32),
      a, s);
}
} // namespace sconeml::tensor
