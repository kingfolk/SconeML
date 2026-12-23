#include "src/tensor/TensorProgramExecutionInternal.h"
#include "src/tensor/TensorProgramResidentMetal.h"
#include <type_traits>
namespace sconeml::tensor {
namespace {
void validatePlan(const TensorProgramResidentPlan &plan) {
  const auto &p = plan.program();
  if (p.values().empty() || p.result() >= p.values().size() ||
      plan.buffers().size() < p.values().size() ||
      plan.shaders().stages.size() != p.values().size())
    throw std::invalid_argument("moved-from resident tensor plan");
  if (plan.needsMetal()) {
    if (plan.allocationForBuffers().size() != plan.buffers().size())
      throw std::invalid_argument("resident physical allocation map mismatch");
    for (size_t i = 0; i < plan.buffers().size(); ++i)
      if (plan.buffers()[i].needed) {
        size_t slot = plan.allocationForBuffers()[i];
        if (slot >= plan.allocations().size() ||
            plan.allocations()[slot].elements < plan.buffers()[i].elements)
          throw std::invalid_argument("resident physical capacity mismatch");
      }
  }
}
} // namespace
void detail::validateResidentTensorBytes(const TensorProgramResidentPlan &plan,
                                         std::span<const MetalByteInput> inputs,
                                         std::span<std::byte> output) {
  validatePlan(plan);
  const auto &p = plan.program();
  if (inputs.size() != p.arguments().size() ||
      output.size() != tensorProgramElements(p.values()[p.result()].shape) * 4)
    throw std::invalid_argument("resident tensor byte signature mismatch");
  if (!output.empty() && !output.data())
    throw std::invalid_argument(
        "resident tensor output requires nonnull storage");
  for (size_t i = 0; i < inputs.size(); ++i)
    if (inputs[i].size() != p.arguments()[i].elementCount * 4 ||
        (!inputs[i].empty() && !inputs[i].data()))
      throw std::invalid_argument(
          "resident tensor input byte signature mismatch");
}
void detail::validateResidentTensorBuffers(
    const TensorProgramResidentPlan &plan,
    std::span<runtime::DeviceBuffer *const> inputs,
    const runtime::DeviceBuffer &output) {
  validatePlan(plan);
  const auto &p = plan.program();
  if (inputs.size() != p.arguments().size() ||
      output.size() != tensorProgramElements(p.values()[p.result()].shape) * 4)
    throw std::invalid_argument("device tensor signature mismatch");
  for (size_t i = 0; i < inputs.size(); ++i) {
    if (!inputs[i] || inputs[i]->size() != p.arguments()[i].elementCount * 4)
      throw std::invalid_argument("device tensor input signature mismatch");
    if (inputs[i] == &output)
      throw std::invalid_argument("the output must not be an input");
  }
}
void detail::storeLeafResult(const TensorProgramResidentPlan &plan,
                             std::span<runtime::DeviceBuffer *const> inputs,
                             runtime::DeviceBuffer &output) {
  const auto &result = plan.program().values()[plan.resultBuffer()];
  if (result.op == TensorOp::Input)
    runtime::copy(*inputs[result.input], output);
  else if (result.op == TensorOp::Constant)
    output.write(0, std::as_bytes(std::span(&result.literal, 1)));
  else
    output.clear();
}
namespace {
template <class Result, class Arg>
Result execute(const TensorProgramResidentPlan &plan, std::span<const Arg> args,
               TensorProgramResidentStatistics *stats) {
  if (stats)
    *stats = {};
  constexpr bool f32 = std::is_same_v<Result, ShapedTensorF32Result>;
  using T = std::conditional_t<f32, float, int32_t>;
  const auto &p = plan.program();
  auto bindings =
      detail::bindProgram(p, args, f32 ? TensorDType::F32 : TensorDType::I32);
  if (!plan.needsMetal()) {
    if constexpr (f32)
      return executeTensorProgramF32GPU(p, args);
    else
      return executeTensorProgramI32GPU(p, args);
  }
  if (!detail::residentMetalAvailable())
    throw std::runtime_error(
        "resident tensor program requires Metal device; no fallback");
  std::vector<detail::MetalByteInput> inputs;
  for (auto i : bindings)
    inputs.push_back(std::as_bytes(args[i].values));
  Result r;
  r.shape = p.values()[p.result()].shape;
  r.values.resize(tensorProgramElements(r.shape));
  TensorProgramResidentStatistics measured;
  detail::executeResidentTensorMetal(
      plan, inputs, std::as_writable_bytes(std::span<T>(r.values)), &measured);
  if (stats)
    *stats = measured;
  return r;
}
} // namespace
bool residentTensorMetalIsAvailable() {
  return detail::residentMetalAvailable();
}
ShapedTensorF32Result
executeTensorProgramF32ResidentGPU(const TensorProgramResidentPlan &p,
                                   std::span<const ShapedTensorF32Argument> a,
                                   TensorProgramResidentStatistics *s) {
  return execute<ShapedTensorF32Result>(p, a, s);
}
ShapedTensorResult
executeTensorProgramI32ResidentGPU(const TensorProgramResidentPlan &p,
                                   std::span<const ShapedTensorArgument> a,
                                   TensorProgramResidentStatistics *s) {
  return execute<ShapedTensorResult>(p, a, s);
}
ShapedTensorF32Result runTensorProgramF32ResidentGPU(
    const std::string &source, std::span<const ShapedTensorF32Argument> a,
    MatmulKernel kernel, TensorProgramResidentStatistics *s) {
  if (s)
    *s = {};
  return executeTensorProgramF32ResidentGPU(
      planTensorProgramResident(
          prepareTensorProgram(source, detail::programSpecs(a)), kernel),
      a, s);
}
ShapedTensorResult
runTensorProgramI32ResidentGPU(const std::string &source,
                               std::span<const ShapedTensorArgument> a,
                               TensorProgramResidentStatistics *s) {
  if (s)
    *s = {};
  return executeTensorProgramI32ResidentGPU(
      planTensorProgramResident(prepareTensorProgram(
          source, detail::programSpecs(a), TensorDType::I32)),
      a, s);
}
ShapedTensorF32Result runTensorProgramF32OptimizedGPU(
    const std::string &source, std::span<const ShapedTensorF32Argument> args,
    ResidentOptimizationOptions options, MatmulKernel kernel,
    TensorProgramResidentStatistics *stats) {
  if (stats)
    *stats = {};
  return executeTensorProgramF32ResidentGPU(
      optimizeTensorProgramResident(
          planTensorProgramResident(
              prepareTensorProgram(source, detail::programSpecs(args)), kernel),
          options),
      args, stats);
}
ShapedTensorResult
runTensorProgramI32OptimizedGPU(const std::string &source,
                                std::span<const ShapedTensorArgument> args,
                                ResidentOptimizationOptions options,
                                TensorProgramResidentStatistics *stats) {
  if (stats)
    *stats = {};
  return executeTensorProgramI32ResidentGPU(
      optimizeTensorProgramResident(
          planTensorProgramResident(prepareTensorProgram(
              source, detail::programSpecs(args), TensorDType::I32)),
          options),
      args, stats);
}
} // namespace sconeml::tensor
