#include "src/tensor/TensorProgramGPU.h"
#include "src/tensor/GPURunner.h"
#include "src/tensor/SumGPU.h"
#include "src/tensor/TensorProgramExecutionInternal.h"
#include <array>
#include <type_traits>
#include <variant>
namespace sconeml::tensor {
namespace {
using Stage = std::variant<std::monostate, ShapedMetalProgram, SumMetalProgram,
                           MatmulMetalProgram>;
struct Prepared {
  std::vector<Stage> stages;
  bool device = false;
};
Prepared prepare(const TensorProgram &p, MatmulKernel kernel) {
  if (kernel != MatmulKernel::Baseline && kernel != MatmulKernel::Tiled16)
    throw std::invalid_argument("unknown tensor program matmul kernel");
  if (p.values().empty() || p.result() >= p.values().size())
    throw std::invalid_argument("moved-from tensor program");
  Prepared result;
  bool f32 = p.dtype() == TensorDType::F32;
  for (const auto &n : p.values()) {
    Stage stage;
    if (n.op == TensorOp::Sum) {
      const auto &a = p.values()[n.operands[0]];
      auto s = exportSumMetal(makeSumPlan(a.shape, n.axis), f32);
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
    } else if (n.op != TensorOp::Input && n.op != TensorOp::Constant) {
      const auto &a = p.values()[n.operands[0]], &b = p.values()[n.operands[1]];
      std::array<ShapedTensorArgumentSpec, 2> args{
          {{"a", tensorProgramElements(a.shape),
            detail::programMapShape(a.shape)},
           {"b", tensorProgramElements(b.shape),
            detail::programMapShape(b.shape)}}};
      auto s = prepareShapedMetal(detail::programMapSource(n.op), args, f32);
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
template <class Result, class Arg>
Result execute(const TensorProgram &p, std::span<const Arg> args,
               MatmulKernel kernel, TensorProgramMetalStatistics *statistics) {
  if (statistics)
    *statistics = {};
  constexpr bool f32 = std::is_same_v<Result, ShapedTensorF32Result>;
  using T = std::conditional_t<f32, float, int32_t>;
  auto bindings =
      detail::bindProgram(p, args, f32 ? TensorDType::F32 : TensorDType::I32);
  auto prepared = prepare(p, kernel);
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
    if (n.op == TensorOp::Input) {
      const auto &a = args[bindings[n.input]];
      r.values.assign(a.values.begin(), a.values.end());
    } else if (n.op == TensorOp::Constant)
      r.values = {detail::programLiteral<T>(n.literal)};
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
        std::array<detail::MetalByteInput, 2> in{
            {std::as_bytes(std::span<const T>(values[n.operands[0]].values)),
             std::as_bytes(std::span<const T>(values[n.operands[1]].values))}};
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
  return std::move(values[p.result()]);
}
} // namespace
bool validateTensorProgramGPU(const TensorProgram &p, MatmulKernel kernel) {
  return prepare(p, kernel).device;
}
ShapedTensorF32Result executeTensorProgramF32GPU(
    const TensorProgram &p, std::span<const ShapedTensorF32Argument> a,
    MatmulKernel kernel, TensorProgramMetalStatistics *s) {
  return execute<ShapedTensorF32Result>(p, a, kernel, s);
}
ShapedTensorResult
executeTensorProgramI32GPU(const TensorProgram &p,
                           std::span<const ShapedTensorArgument> a,
                           TensorProgramMetalStatistics *s) {
  return execute<ShapedTensorResult>(p, a, MatmulKernel::Baseline, s);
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
