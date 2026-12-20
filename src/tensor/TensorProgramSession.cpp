#include "src/tensor/TensorProgramSession.h"
#include "src/tensor/TensorProgramExecutionInternal.h"
#include "src/tensor/TensorProgramResidentMetal.h"
#include <chrono>
#include <type_traits>
namespace sconeml::tensor {
struct TensorProgramMetalSession::Impl {
  std::shared_ptr<const TensorProgramResidentPlan> plan;
  std::unique_ptr<detail::ResidentMetalExecutor> native;
  TensorProgramRunOptions options;
  TensorProgramMetalCompilationStatistics statistics;

  template <class Result, class Arg>
  Result execute(std::span<const Arg> args,
                 TensorProgramResidentStatistics *stats) const {
    constexpr bool f32 = std::is_same_v<Result, ShapedTensorF32Result>;
    using T = std::conditional_t<f32, float, int32_t>;
    const auto &p = plan->program();
    auto bindings =
        detail::bindProgram(p, args, f32 ? TensorDType::F32 : TensorDType::I32);
    Result result;
    const auto &out = p.values()[p.result()];
    result.shape = out.shape;
    if (!native) {
      // No compute dispatch exists in this plan. Non-leaf nonempty identities
      // are empty reductions or K=0 matmul and produce positive zero.
      if (out.op == TensorOp::Input) {
        auto values = args[bindings[out.input]].values;
        result.values.assign(values.begin(), values.end());
      } else if (out.op == TensorOp::Constant)
        result.values = {detail::programLiteral<T>(out.literal)};
      else {
        auto count = tensorProgramElements(out.shape);
        if (count) {
          const auto &stage = plan->shaders().stages[p.result()];
          const auto *sum = std::get_if<SumMetalProgram>(&stage);
          const auto *matmul = std::get_if<MatmulMetalProgram>(&stage);
          if (!(sum && !sum->plan.length) && !(matmul && !matmul->plan.k))
            throw std::logic_error(
                "unexpected nonzero host-only session operation");
        }
        result.values.resize(count, T{});
      }
      return result;
    }
    result.values.resize(tensorProgramElements(out.shape));
    std::vector<detail::MetalByteInput> inputs;
    for (auto index : bindings)
      inputs.push_back(std::as_bytes(args[index].values));
    native->execute(inputs, std::as_writable_bytes(std::span<T>(result.values)),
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
  if (options.kernel != MatmulKernel::Baseline &&
      options.kernel != MatmulKernel::Tiled16)
    throw std::invalid_argument("unknown Metal session kernel");
  if (options.kernel == MatmulKernel::Tiled16 && p.dtype() != TensorDType::F32)
    throw std::invalid_argument("tiled session requires f32");
  auto state = std::make_unique<TensorProgramMetalSession::Impl>();
  auto plan = planTensorProgramResident(p, options.kernel);
  if (options.backend == TensorProgramBackend::MetalOptimized)
    plan = optimizeTensorProgramResident(plan, options.optimizations);
  state->plan =
      std::make_shared<const TensorProgramResidentPlan>(std::move(plan));
  state->options = options;
  if (state->plan->needsMetal()) {
    state->native = detail::compileResidentTensorMetal(state->plan);
    state->statistics = state->native->compilationStatistics();
  }
  state->statistics.prepareMs = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - begin)
                                    .count();
  if (stats)
    *stats = state->statistics;
  return TensorProgramMetalSession(std::move(state));
}
} // namespace sconeml::tensor
