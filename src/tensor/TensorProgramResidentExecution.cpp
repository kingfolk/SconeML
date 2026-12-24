#include "src/tensor/TensorProgramExecutionInternal.h"
#include "src/tensor/TensorProgramResidentMetal.h"
#include <type_traits>
namespace sconeml::tensor {
namespace {
void validatePlan(const TensorProgramResidentPlan &plan) {
  const auto &p = plan.program();
  if (p.values().empty() || p.results().empty() ||
      plan.resultBuffers().size() != p.results().size() ||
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
void detail::validateResidentTensorBytes(
    const TensorProgramResidentPlan &plan,
    std::span<const MetalByteInput> inputs,
    std::span<const std::span<std::byte>> outputs) {
  validatePlan(plan);
  const auto &p = plan.program();
  if (inputs.size() != p.arguments().size() ||
      outputs.size() != p.results().size())
    throw std::invalid_argument("resident tensor byte signature mismatch");
  for (size_t i = 0; i < outputs.size(); ++i) {
    if (outputs[i].size() !=
        tensorProgramElements(p.values()[p.results()[i]].shape) * 4)
      throw std::invalid_argument("resident tensor byte signature mismatch");
    if (!outputs[i].empty() && !outputs[i].data())
      throw std::invalid_argument(
          "resident tensor output requires nonnull storage");
  }
  for (size_t i = 0; i < inputs.size(); ++i)
    if (inputs[i].size() != p.arguments()[i].elementCount * 4 ||
        (!inputs[i].empty() && !inputs[i].data()))
      throw std::invalid_argument(
          "resident tensor input byte signature mismatch");
}
void detail::validateResidentTensorBuffers(
    const TensorProgramResidentPlan &plan,
    std::span<runtime::DeviceBuffer *const> inputs,
    std::span<runtime::DeviceBuffer *const> outputs) {
  validatePlan(plan);
  const auto &p = plan.program();
  if (inputs.size() != p.arguments().size() ||
      outputs.size() != p.results().size())
    throw std::invalid_argument("device tensor signature mismatch");
  std::set<const runtime::DeviceBuffer *> written;
  for (size_t i = 0; i < outputs.size(); ++i) {
    if (!outputs[i] ||
        outputs[i]->size() !=
            tensorProgramElements(p.values()[p.results()[i]].shape) * 4)
      throw std::invalid_argument("device tensor signature mismatch");
    if (!written.insert(outputs[i]).second)
      throw std::invalid_argument("two outputs must not be one buffer");
  }
  for (size_t i = 0; i < inputs.size(); ++i) {
    if (!inputs[i] || inputs[i]->size() != p.arguments()[i].elementCount * 4)
      throw std::invalid_argument("device tensor input signature mismatch");
    if (written.contains(inputs[i]))
      throw std::invalid_argument("the output must not be an input");
  }
}
size_t detail::firstOutput(const TensorProgramResidentPlan &plan,
                           size_t output) {
  const auto &buffers = plan.resultBuffers();
  return size_t(std::find(buffers.begin(), buffers.end(), buffers[output]) -
                buffers.begin());
}
void detail::storeUncomputedResults(
    const TensorProgramResidentPlan &plan,
    std::span<runtime::DeviceBuffer *const> inputs,
    std::span<runtime::DeviceBuffer *const> outputs) {
  for (size_t i = 0; i < outputs.size(); ++i) {
    const auto &result = plan.program().values()[plan.resultBuffers()[i]];
    const auto first = firstOutput(plan, i);
    if (result.op == TensorOp::Input)
      runtime::copy(*inputs[result.input], *outputs[i]);
    else if (first != i)
      runtime::copy(*outputs[first], *outputs[i]);
    else if (isLeaf(result.op)) {
      std::vector<std::byte> bytes(outputs[i]->size());
      writeLeaf(result, bytes);
      outputs[i]->write(0, bytes);
    } else if (!plan.needsMetal())
      outputs[i]->clear();
  }
}
template <class Result, class Arg>
std::vector<Result>
executeTensorProgramResidentGPU(const TensorProgramResidentPlan &plan,
                                std::span<const Arg> args,
                                TensorProgramResidentStatistics *stats) {
  if (stats)
    *stats = {};
  constexpr bool f32 = std::is_same_v<Result, ShapedTensorF32Result>;
  using T = std::conditional_t<f32, float, int32_t>;
  const auto &p = plan.program();
  auto bindings =
      detail::bindProgram(p, args, f32 ? TensorDType::F32 : TensorDType::I32);
  if (!plan.needsMetal())
    return executeTensorProgramGPU<Result>(p, args, MatmulKernel::Baseline,
                                           nullptr);
  if (!detail::residentMetalAvailable())
    throw std::runtime_error(
        "resident tensor program requires Metal device; no fallback");
  std::vector<detail::MetalByteInput> inputs;
  for (auto i : bindings)
    inputs.push_back(std::as_bytes(args[i].values));
  std::vector<Result> results(p.results().size());
  std::vector<std::span<std::byte>> outputs;
  for (size_t i = 0; i < results.size(); ++i) {
    auto &r = results[i];
    r.shape = p.values()[p.results()[i]].shape;
    r.values.resize(tensorProgramElements(r.shape));
    outputs.push_back(std::as_writable_bytes(std::span<T>(r.values)));
  }
  TensorProgramResidentStatistics measured;
  detail::executeResidentTensorMetal(plan, inputs, outputs, &measured);
  if (stats)
    *stats = measured;
  return results;
}
template std::vector<ShapedTensorF32Result>
executeTensorProgramResidentGPU(const TensorProgramResidentPlan &,
                                std::span<const ShapedTensorF32Argument>,
                                TensorProgramResidentStatistics *);
template std::vector<ShapedTensorResult>
executeTensorProgramResidentGPU(const TensorProgramResidentPlan &,
                                std::span<const ShapedTensorArgument>,
                                TensorProgramResidentStatistics *);
bool residentTensorMetalIsAvailable() {
  return detail::residentMetalAvailable();
}
ShapedTensorF32Result
executeTensorProgramF32ResidentGPU(const TensorProgramResidentPlan &p,
                                   std::span<const ShapedTensorF32Argument> a,
                                   TensorProgramResidentStatistics *s) {
  return detail::single(p.program(), [&] {
    return executeTensorProgramResidentGPU<ShapedTensorF32Result>(p, a, s);
  });
}
ShapedTensorResult
executeTensorProgramI32ResidentGPU(const TensorProgramResidentPlan &p,
                                   std::span<const ShapedTensorArgument> a,
                                   TensorProgramResidentStatistics *s) {
  return detail::single(p.program(), [&] {
    return executeTensorProgramResidentGPU<ShapedTensorResult>(p, a, s);
  });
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
