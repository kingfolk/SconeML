#include "src/tensor/TensorProgramSession.h"
#include "src/tensor/MatmulTuning.h"
#include "src/tensor/TensorProgramExecutionInternal.h"
#include "src/tensor/TensorProgramResidentMetal.h"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <set>
#include <type_traits>
namespace sconeml::tensor {
namespace {
// Everything but the times.
std::vector<TensorProgramStepProfile>
describeSteps(const TensorProgramResidentPlan &plan) {
  const auto &nodes = plan.program().values();
  std::vector<TensorProgramStepProfile> result;
  for (const auto &step : plan.steps()) {
    std::set<size_t> results{step.value};
    results.insert(step.moreOutputs.begin(), step.moreOutputs.end());
    auto values = results;
    for (const auto &fusion : plan.fusions())
      if (results.contains(fusion.value))
        values.insert(fusion.members.begin(), fusion.members.end());
    TensorProgramStepProfile entry;
    entry.value = step.value;
    entry.values.assign(values.begin(), values.end());
    const auto maps = std::count_if(values.begin(), values.end(), [&](auto id) {
      return elementwiseOperation(nodes[id].op).has_value();
    });
    entry.operation = tensorOpName(nodes[step.value].op);
    if (step.kind == ResidentTensorStep::Kind::Zero)
      entry.operation = "zero";
    else if (elementwiseOperation(nodes[step.value].op) && maps > 1)
      entry.operation = "map";
    for (auto id : values)
      if (const auto &label = nodes[id].label;
          label && std::find(entry.labels.begin(), entry.labels.end(),
                             *label) == entry.labels.end())
        entry.labels.push_back(*label);
    result.push_back(std::move(entry));
  }
  return result;
}
} // namespace
struct TensorProgramMetalSession::Impl {
  std::shared_ptr<const TensorProgramResidentPlan> plan;
  std::unique_ptr<detail::ResidentMetalExecutor> native;
  TensorProgramRunOptions options;
  TensorProgramMetalCompilationStatistics statistics;

  void executeBytes(std::span<const detail::MetalByteInput> inputs,
                    std::span<const std::span<std::byte>> outputs,
                    TensorProgramResidentStatistics *stats) const {
    if (native)
      return native->execute(inputs, outputs, stats);
    detail::validateResidentTensorBytes(*plan, inputs, outputs);
    for (size_t i = 0; i < outputs.size(); ++i)
      if (!outputs[i].empty())
        store(plan->resultBuffers()[i], inputs, outputs[i]);
  }
  void store(size_t buffer, std::span<const detail::MetalByteInput> inputs,
             std::span<std::byte> output) const {
    // No compute dispatch exists in this plan. Non-leaf nonempty identities
    // are empty reductions or K=0 matmul and produce positive zero.
    const auto &out = plan->program().values()[buffer];
    if (out.op == TensorOp::Input)
      std::memcpy(output.data(), inputs[out.input].data(), output.size());
    else if (detail::isLeaf(out.op))
      detail::writeLeaf(out, output);
    else {
      const auto &stage = plan->shaders().stages[buffer];
      const auto *sum = std::get_if<SumMetalProgram>(&stage);
      const auto *matmul = std::get_if<MatmulMetalProgram>(&stage);
      if (!(sum && !sum->plan.length) && !(matmul && !matmul->plan.k))
        throw std::logic_error(
            "unexpected nonzero host-only session operation");
      std::memset(output.data(), 0, output.size());
    }
  }
  template <class Result, class Arg>
  Result execute(std::span<const Arg> args,
                 TensorProgramResidentStatistics *stats) const {
    const auto &p = plan->program();
    return detail::single(p, [&] {
      return detail::executeTyped<Result>(
          p, args, [&](auto inputs, auto outputs) {
            executeBytes(inputs, outputs, stats);
          });
    });
  }
};
TensorProgramMetalSession::TensorProgramMetalSession(std::unique_ptr<Impl> p)
    : impl(std::move(p)) {}
TensorProgramMetalSession::~TensorProgramMetalSession() = default;
TensorProgramMetalSession::TensorProgramMetalSession(
    TensorProgramMetalSession &&) noexcept = default;
TensorProgramMetalSession &TensorProgramMetalSession::operator=(
    TensorProgramMetalSession &&) noexcept = default;
const TensorProgramResidentPlan &TensorProgramMetalSession::plan() const {
  if (!impl)
    throw std::logic_error("moved-from Metal session");
  return *impl->plan;
}
const TensorProgram &TensorProgramMetalSession::program() const {
  return plan().program();
}
const TensorProgramRunOptions &TensorProgramMetalSession::options() const {
  if (!impl)
    throw std::logic_error("moved-from Metal session");
  return impl->options;
}
const TensorProgramMetalCompilationStatistics &
TensorProgramMetalSession::compilationStatistics() const {
  if (!impl)
    throw std::logic_error("moved-from Metal session");
  return impl->statistics;
}
ShapedTensorF32Result TensorProgramMetalSession::executeF32(
    std::span<const ShapedTensorF32Argument> args,
    TensorProgramResidentStatistics *stats) const {
  if (stats)
    *stats = {};
  if (!impl)
    throw std::logic_error("moved-from Metal session");
  return impl->execute<ShapedTensorF32Result>(args, stats);
}
ShapedTensorResult TensorProgramMetalSession::executeI32(
    std::span<const ShapedTensorArgument> args,
    TensorProgramResidentStatistics *stats) const {
  if (stats)
    *stats = {};
  if (!impl)
    throw std::logic_error("moved-from Metal session");
  return impl->execute<ShapedTensorResult>(args, stats);
}
void TensorProgramMetalSession::executeBytes(
    std::span<const std::span<const std::byte>> inputs,
    std::span<const std::span<std::byte>> outputs,
    TensorProgramResidentStatistics *stats) const {
  if (stats)
    *stats = {};
  if (!impl)
    throw std::logic_error("moved-from Metal session");
  impl->executeBytes(inputs, outputs, stats);
}
void TensorProgramMetalSession::launch(
    std::span<runtime::DeviceBuffer *const> inputs,
    std::span<runtime::DeviceBuffer *const> outputs,
    TensorProgramResidentStatistics *stats) const {
  if (stats)
    *stats = {};
  if (!impl)
    throw std::logic_error("moved-from Metal session");
  if (impl->native)
    return impl->native->launch(inputs, outputs, stats);
  detail::validateResidentTensorBuffers(*impl->plan, inputs, outputs);
  detail::storeUncomputedResults(*impl->plan, inputs, outputs);
}
TensorProgramProfile TensorProgramMetalSession::profile(
    std::span<runtime::DeviceBuffer *const> inputs,
    std::span<runtime::DeviceBuffer *const> outputs, size_t runs) const {
  if (!runs)
    throw std::invalid_argument("a profile requires at least one run");
  if (!impl)
    throw std::logic_error("moved-from Metal session");
  TensorProgramProfile result;
  if (!impl->native) {
    launch(inputs, outputs);
    return result;
  }
  const auto times = impl->native->profile(inputs, outputs, runs);
  result.runMs = times.run;
  result.steps = describeSteps(*impl->plan);
  for (size_t i = 0; i < result.steps.size(); ++i)
    result.steps[i].gpuMs = times.steps[i];
  return result;
}
TensorProgramMetalSession
compileTensorProgramMetal(const TensorProgram &p,
                          TensorProgramRunOptions options,
                          TensorProgramMetalCompilationStatistics *stats) {
  if (stats)
    *stats = {};
  const auto begin = std::chrono::steady_clock::now();
  verifyTensorProgram(p);
  if (options.backend != TensorProgramBackend::MetalResident &&
      options.backend != TensorProgramBackend::MetalOptimized)
    throw std::invalid_argument(
        "Metal session requires resident or optimized backend");
  const bool measured = options.kernel == MatmulKernel::Measured;
  if (!measured && !matmulKernelIsKnown(options.kernel))
    throw std::invalid_argument("unknown Metal session kernel");
  if ((options.kernel == MatmulKernel::Tiled16 ||
       options.kernel == MatmulKernel::Blocked) &&
      !p.hasFloats())
    throw std::invalid_argument("tiled/blocked session requires f32");
  auto state = std::make_unique<TensorProgramMetalSession::Impl>();
  auto plan = planTensorProgramResident(p, measured ? MatmulKernel::Auto
                                                    : options.kernel);
  if (options.backend == TensorProgramBackend::MetalOptimized)
    plan = optimizeTensorProgramResident(plan, options.optimizations);
  MetalCompilationEvents tuning;
  if (measured && plan.needsMetal() && detail::residentMetalAvailable())
    detail::selectMatmulVariants(plan, [&](const MatmulPlan &matmul) {
      return detail::measuredMatmulVariant(matmul, tuning);
    });
  state->plan =
      std::make_shared<const TensorProgramResidentPlan>(std::move(plan));
  state->options = options;
  if (state->plan->needsMetal()) {
    state->native = detail::compileResidentTensorMetal(
        state->plan, options.maxRetainedBufferBytes);
    state->statistics = state->native->compilationStatistics();
    state->statistics.events += tuning;
  }
  state->statistics.prepareMs = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - begin)
                                    .count();
  if (stats)
    *stats = state->statistics;
  return TensorProgramMetalSession(std::move(state));
}
} // namespace sconeml::tensor
