#include "src/tensor/TensorProgramSession.h"
#include "src/tensor/MatmulTuning.h"
#include "src/tensor/TensorProgramExecutionInternal.h"
#include "src/tensor/TensorProgramResidentMetal.h"
#include <chrono>
#include <cstring>
#include <type_traits>
namespace sconeml::tensor {
struct TensorProgramMetalSession::Impl {
  std::shared_ptr<const TensorProgramResidentPlan> plan;
  std::unique_ptr<detail::ResidentMetalExecutor> native;
  TensorProgramRunOptions options;
  TensorProgramMetalCompilationStatistics statistics;

  void executeBytes(std::span<const detail::MetalByteInput> inputs,
                    std::span<std::byte> output,
                    TensorProgramResidentStatistics *stats) const {
    if (native)
      return native->execute(inputs, output, stats);
    detail::validateResidentTensorBytes(*plan, inputs, output);
    if (output.empty())
      return;
    // No compute dispatch exists in this plan. Non-leaf nonempty identities
    // are empty reductions or K=0 matmul and produce positive zero.
    const auto &p = plan->program();
    const auto &out = p.values()[plan->resultBuffer()];
    if (out.op == TensorOp::Input)
      std::memcpy(output.data(), inputs[out.input].data(), output.size());
    else if (out.op == TensorOp::Constant)
      std::memcpy(output.data(), &out.literal, sizeof(out.literal));
    else {
      const auto &stage = plan->shaders().stages[plan->resultBuffer()];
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
    constexpr bool f32 = std::is_same_v<Result, ShapedTensorF32Result>;
    using T = std::conditional_t<f32, float, int32_t>;
    const auto &p = plan->program();
    auto bindings =
        detail::bindProgram(p, args, f32 ? TensorDType::F32 : TensorDType::I32);
    std::vector<detail::MetalByteInput> inputs;
    for (auto index : bindings)
      inputs.push_back(std::as_bytes(args[index].values));
    Result result;
    result.shape = p.values()[p.result()].shape;
    result.values.resize(tensorProgramElements(result.shape));
    executeBytes(inputs, std::as_writable_bytes(std::span<T>(result.values)),
                 stats);
    return result;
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
    std::span<std::byte> output, TensorProgramResidentStatistics *stats) const {
  if (stats)
    *stats = {};
  if (!impl)
    throw std::logic_error("moved-from Metal session");
  impl->executeBytes(inputs, output, stats);
}
void TensorProgramMetalSession::launch(
    std::span<runtime::DeviceBuffer *const> inputs,
    runtime::DeviceBuffer &output,
    TensorProgramResidentStatistics *stats) const {
  if (stats)
    *stats = {};
  if (!impl)
    throw std::logic_error("moved-from Metal session");
  if (impl->native)
    return impl->native->launch(inputs, output, stats);
  detail::validateResidentTensorBuffers(*impl->plan, inputs, output);
  detail::storeLeafResult(*impl->plan, inputs, output);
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
      p.dtype() != TensorDType::F32)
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
