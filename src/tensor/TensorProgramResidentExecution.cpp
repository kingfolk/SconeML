#include "src/tensor/TensorProgramExecutionInternal.h"
#include "src/tensor/TensorProgramResidentMetal.h"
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
            plan.allocations()[slot].bytes < plan.buffers()[i].bytes())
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
  checkBytes(p, inputs, outputs);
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
        outputs[i]->size() != valueBytes(p.values()[p.results()[i]]))
      throw std::invalid_argument("device tensor signature mismatch");
    if (!written.insert(outputs[i]).second)
      throw std::invalid_argument("two outputs must not be one buffer");
  }
  for (size_t i = 0; i < inputs.size(); ++i) {
    if (!inputs[i] || inputs[i]->size() != p.arguments()[i].elementCount *
                                               elementBytes(p.argumentType(i)))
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
void executeTensorProgramBytesResident(
    const TensorProgramResidentPlan &plan,
    std::span<const std::span<const std::byte>> inputs,
    std::span<const std::span<std::byte>> outputs,
    TensorProgramResidentStatistics *stats) {
  if (stats)
    *stats = {};
  if (!plan.needsMetal())
    return executeTensorProgramBytesGPU(plan.program(), inputs, outputs,
                                        MatmulKernel::Baseline, nullptr);
  detail::checkBytes(plan.program(), inputs, outputs);
  if (!detail::residentMetalAvailable())
    throw std::runtime_error(
        "resident tensor program requires Metal device; no fallback");
  detail::executeResidentTensorMetal(plan, inputs, outputs, stats);
}
bool residentTensorMetalIsAvailable() {
  return detail::residentMetalAvailable();
}
ShapedTensorF32Result
executeTensorProgramF32ResidentGPU(const TensorProgramResidentPlan &p,
                                   std::span<const ShapedTensorF32Argument> a,
                                   TensorProgramResidentStatistics *s) {
  if (s)
    *s = {};
  return detail::single(p.program(), [&] {
    return detail::executeTyped<ShapedTensorF32Result>(
        p.program(), a, [&](auto inputs, auto outputs) {
          executeTensorProgramBytesResident(p, inputs, outputs, s);
        });
  });
}
ShapedTensorResult
executeTensorProgramI32ResidentGPU(const TensorProgramResidentPlan &p,
                                   std::span<const ShapedTensorArgument> a,
                                   TensorProgramResidentStatistics *s) {
  if (s)
    *s = {};
  return detail::single(p.program(), [&] {
    return detail::executeTyped<ShapedTensorResult>(
        p.program(), a, [&](auto inputs, auto outputs) {
          executeTensorProgramBytesResident(p, inputs, outputs, s);
        });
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
