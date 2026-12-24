#include "src/tensor/MatmulGPU.h"
#include "src/kernel/KernelRuntime.h"
#include "src/tensor/MatmulMetal.h"
#include <array>
#include <chrono>
#include <cstring>
#include <stdexcept>
namespace sconeml::tensor {
bool detail::matmulReadsStrides(const MatmulPlan &plan) {
  const auto left = plan.left(), right = plan.right();
  return (left.rowStride == 1 || left.columnStride == 1) &&
         (right.rowStride == 1 || right.columnStride == 1);
}
MatmulKernel detail::supportedMatmulKernel(MatmulKernel kernel) {
  return kernel == MatmulKernel::Fast && metalIsAvailable() &&
                 !metalHasMatrixInstructions()
             ? MatmulKernel::Auto
             : kernel;
}
MatmulMetalProgram exportMatmulMetal(const MatmulPlan &plan,
                                     MatmulKernel kernel) {
  return exportMatmulMetal(plan, resolveMatmulKernel(kernel, plan));
}
MatmulMetalProgram detail::matmulProgram(const MatmulPlan &plan,
                                         const MatmulVariant &variant) {
  validateMatmulPlan(plan);
  const bool fast = variant.kernel == MatmulKernel::Fast;
  MatmulMetalProgram p{plan,
                       {{plan.leftCount, plan.rightCount},
                        plan.outputCount,
                        plan.outputType,
                        elementBytes(plan.outputType),
                        MetalFloatProfile::SignedFTZ},
                       fast ? MatmulF32FastProfile : MatmulF32Profile,
                       {},
                       fast ? "matmul_fast" : "compute_kernel",
                       variant};
  if (plan.leftType != TensorDType::F32 || plan.rightType != TensorDType::F32 ||
      plan.outputType != TensorDType::F32) {
    p.layout.floatProfile = MetalFloatProfile::Mixed;
    p.layout.inputTypes = {plan.leftType, plan.rightType};
  }
  return p;
}
namespace {
uint32_t number(size_t n) {
  if (n > std::numeric_limits<uint32_t>::max())
    throw std::invalid_argument("matmul extent exceeds the u32 range");
  return uint32_t(n);
}
// Whether the matrices of a batch are one after another, or all the same one.
bool isPlain(const std::vector<IndexTerm> &batch) {
  return batch.empty() ||
         (batch.size() == 1 && batch[0].divisor == 1 && !batch[0].modulus);
}
} // namespace
MatmulKernelShape detail::matmulKernelShape(const MatmulPlan &plan,
                                            const MatmulVariant &variant) {
  MatmulKernelShape s;
  s.kernel = variant.kernel;
  const bool blocked = variant.kernel == MatmulKernel::Blocked;
  const auto operand = [&](const MatmulOperand &o, TensorDType type,
                           size_t line, size_t term) {
    return MatmulOperandShape{type == TensorDType::F16,
                              blocked && term == 1   ? MatmulLayout::Terms
                              : blocked && line == 1 ? MatmulLayout::Lines
                                                     : MatmulLayout::Strided,
                              isPlain(o.batch) ? 0 : o.batch.size()};
  };
  const auto left = plan.left(), right = plan.right();
  s.left = operand(left, plan.leftType, left.rowStride, left.columnStride);
  s.right = operand(right, plan.rightType, right.columnStride, right.rowStride);
  s.halfResult = plan.outputType == TensorDType::F16;
  if (blocked) {
    s.block = matmulOutputs(plan, variant.block);
    s.held = holdsMatmulTerms(plan);
  }
  return s;
}
MatmulMetalProgram exportMatmulMetal(const MatmulPlan &plan,
                                     const MatmulVariant &variant) {
  const auto grid = planMatmulGrid(variant, plan);
  if (variant.kernel == MatmulKernel::Fast)
    return detail::exportMatmulFast(plan, variant.block);
  if (variant.kernel != MatmulKernel::Blocked && variant.block != MatmulBlock{})
    throw std::invalid_argument(
        "only blocked and fast matmul kernels have blocks");
  if (!grid && variant.kernel != MatmulKernel::Baseline)
    throw std::invalid_argument("unsupported matmul kernel");
  auto p = detail::matmulProgram(plan, variant);
  if (!plan.k || !plan.outputCount)
    return p;
  p.shape = detail::matmulKernelShape(plan, variant);
  for (size_t n : {plan.leftCount, plan.rightCount, plan.outputCount, plan.m,
                   plan.n, plan.k, plan.m * plan.n})
    p.arguments.push_back(number(n));
  if (!grid)
    p.arguments.push_back(number(plan.batch));
  const auto operand = [&](const MatmulOperandShape &shape,
                           const MatmulOperand &o, size_t line, size_t term) {
    if (shape.layout != MatmulLayout::Lines)
      p.arguments.push_back(number(line));
    if (shape.layout != MatmulLayout::Terms)
      p.arguments.push_back(number(term));
    if (!shape.batchTerms)
      p.arguments.push_back(o.batch.empty() ? 0 : number(o.batch[0].stride));
    else
      for (const auto &t : o.batch)
        for (size_t n :
             {t.divisor, t.modulus ? t.modulus : plan.batch / t.divisor,
              t.stride})
          p.arguments.push_back(number(n));
  };
  const auto left = plan.left(), right = plan.right();
  operand(p.shape->left, left, left.rowStride, left.columnStride);
  operand(p.shape->right, right, right.columnStride, right.rowStride);
  // Tests prove that a launch that meets the requirements of its kernel has no
  // index outside the buffers and no data race. Threads of the baseline kernel
  // know only their position in the grid, not their group.
  const auto k = kernel::parseKernel(matmulKernelText(*p.shape));
  p.source = exportKernelMetal(k, false, {}, p.arguments).source;
  const std::span arguments(p.arguments);
  std::array<uint32_t, 3> groups{number(plan.outputCount), 1, 1};
  if (grid)
    groups = {number(grid->launch.groupsX), number(grid->launch.groupsY),
              number(grid->launch.groupsZ)};
  kernel::validateKernelLaunch(
      k, {arguments.first(3), arguments.subspan(3), groups});
  return p;
}
MetalLaunch validateMatmulMetal(const MatmulMetalProgram &p,
                                MetalElementType actual,
                                std::span<const size_t> lengths, size_t out,
                                MetalLaunchOptions options, size_t maxBytes) {
  validateMatmulPlan(p.plan);
  auto canonical = exportMatmulMetal(p.plan, p.variant);
  if (actual != p.plan.outputType)
    throw std::invalid_argument("matmul buffer dtype must be that of the plan");
  const auto &a = p.layout, &b = canonical.layout;
  if (p.profile != canonical.profile || p.source != canonical.source ||
      p.entrypoint != canonical.entrypoint ||
      p.arguments != canonical.arguments || p.shape != canonical.shape ||
      a.inputElementCounts != b.inputElementCounts ||
      a.outputElementCount != b.outputElementCount ||
      a.elementType != b.elementType ||
      a.elementByteSize != b.elementByteSize ||
      a.floatProfile != b.floatProfile || a.inputTypes != b.inputTypes)
    throw std::invalid_argument(
        "matmul Metal metadata/source must be canonical");
  if (lengths.size() != 2 || lengths[0] != p.plan.leftCount ||
      lengths[1] != p.plan.rightCount || out != p.plan.outputCount)
    throw std::invalid_argument("matmul buffer lengths do not match metadata");
  if (auto grid = planMatmulGrid(p.variant, p.plan, options,
                                 {.maxBufferBytes = maxBytes}))
    return {static_cast<uint32_t>(out), out * a.elementByteSize,
            uint32_t(grid->threadsX * grid->threadsY),
            grid->launch.groupsX * grid->launch.groupsY * grid->launch.groupsZ};
  for (size_t i = 0; i < 2; ++i)
    planMetalLaunch(lengths[i], lengths[i], lengths[i], {1},
                    std::numeric_limits<uint32_t>::max(), maxBytes,
                    a.inputBytes(i));
  return planMetalLaunch(out, out, out, options,
                         std::numeric_limits<uint32_t>::max(), maxBytes,
                         a.elementByteSize);
}
void detail::runMatmulMetalBytes(const MatmulMetalProgram &p,
                                 MetalElementType type,
                                 std::span<const MetalByteInput> inputs,
                                 std::span<std::byte> output,
                                 MetalLaunchOptions options,
                                 MetalExecutionStats *statistics) {
  if (statistics)
    *statistics = {};
  std::vector<size_t> lengths;
  for (auto in : inputs) {
    const auto size = lengths.empty() ? elementBytes(p.plan.leftType)
                                      : elementBytes(p.plan.rightType);
    if (in.size() % size)
      throw std::invalid_argument("matmul bytes must be whole elements");
    if (!in.empty() && !in.data())
      throw std::invalid_argument(
          "matmul nonempty inputs require nonnull storage");
    lengths.push_back(in.size() / size);
  }
  const auto outputBytes = elementBytes(p.plan.outputType);
  if (output.size() % outputBytes)
    throw std::invalid_argument("matmul bytes must be whole elements");
  if (!output.empty() && !output.data())
    throw std::invalid_argument(
        "matmul nonempty output requires nonnull storage");
  validateMatmulMetal(p, type, lengths, output.size() / outputBytes, options);
  if (!p.plan.outputCount || !p.plan.k) {
    if (!output.empty())
      std::memset(output.data(), 0, output.size());
    return;
  }
  auto start = std::chrono::steady_clock::now();
  auto executor = compileMatmulMetal(p, MatmulBufferPolicy::FreshPerCall);
  auto compileMs = std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - start)
                       .count();
  executor->execute(inputs, output, options, statistics);
  if (statistics)
    statistics->prepareMs += compileMs;
}
struct CompiledMatmulF32GPU::Impl {
  detail::MatmulSignature signature;
  MatmulMetalProgram program;
  std::unique_ptr<detail::MatmulMetalExecutor> executor;
};
CompiledMatmulF32GPU::CompiledMatmulF32GPU(std::unique_ptr<Impl> state)
    : impl(std::move(state)) {}
CompiledMatmulF32GPU::~CompiledMatmulF32GPU() = default;
CompiledMatmulF32GPU::CompiledMatmulF32GPU(CompiledMatmulF32GPU &&) noexcept =
    default;
CompiledMatmulF32GPU &
CompiledMatmulF32GPU::operator=(CompiledMatmulF32GPU &&) noexcept = default;
const std::string &CompiledMatmulF32GPU::metalSource() const {
  if (!impl)
    throw std::logic_error("moved-from compiled matmul GPU object");
  return impl->program.source;
}
CompiledMatmulF32GPU
compileMatmulF32GPU(const std::string &source,
                    std::span<const ShapedTensorArgumentSpec> specs,
                    MatmulBufferPolicy policy, MatmulKernel kernel) {
  if (policy != MatmulBufferPolicy::FreshPerCall &&
      policy != MatmulBufferPolicy::Reuse)
    throw std::invalid_argument("unsupported matmul buffer policy");
  auto state = std::make_unique<CompiledMatmulF32GPU::Impl>();
  state->signature = detail::compileMatmulSignature(source, specs);
  state->program = exportMatmulMetal(state->signature.prepared.plan,
                                     detail::supportedMatmulKernel(kernel));
  if (state->program.plan.k && state->program.plan.outputCount)
    state->executor = detail::compileMatmulMetal(state->program, policy);
  return CompiledMatmulF32GPU(std::move(state));
}
ShapedTensorF32Result
CompiledMatmulF32GPU::execute(std::span<const ShapedTensorF32Argument> args,
                              MetalLaunchOptions options,
                              MetalExecutionStats *statistics) const {
  if (statistics)
    *statistics = {};
  if (!impl)
    throw std::logic_error("moved-from compiled matmul GPU object");
  auto prepared = detail::validateMatmulSignature(impl->signature, args);
  const auto &p = impl->program;
  // Immutable canonical program was checked at compile time. Validate widths on
  // every invocation, even host identities, without rebuilding shader strings.
  if (!planMatmulGrid(p.variant, p.plan, options))
    planMetalLaunch(p.plan.outputCount, p.plan.outputCount, p.plan.outputCount,
                    options);
  ShapedTensorF32Result result{std::vector<float>(p.plan.outputCount),
                               p.plan.outputShape()};
  if (!p.plan.k || !p.plan.outputCount)
    return result;
  std::array<detail::MetalByteInput, 2> inputs{
      std::as_bytes(args[prepared.left].values),
      std::as_bytes(args[prepared.right].values)};
  impl->executor->execute(inputs,
                          std::as_writable_bytes(std::span(result.values)),
                          options, statistics);
  return result;
}
ShapedTensorF32Result
runMatmulF32GPU(const std::string &source,
                std::span<const ShapedTensorF32Argument> args,
                std::string *dump, MetalLaunchOptions options,
                MetalExecutionStats *statistics, MatmulKernel kernel) {
  if (dump)
    dump->clear();
  if (statistics)
    *statistics = {};
  auto prepared = validateMatmulArguments(source, args);
  if (!planMatmulGrid(resolveMatmulKernel(kernel, prepared.plan), prepared.plan,
                      options))
    planMetalLaunch(prepared.plan.outputCount, prepared.plan.outputCount,
                    prepared.plan.outputCount, options);
  std::vector<ShapedTensorArgumentSpec> specs;
  for (const auto &arg : args)
    specs.push_back({arg.name, arg.values.size(), arg.shape});
  auto start = std::chrono::steady_clock::now();
  auto compiled = compileMatmulF32GPU(source, specs,
                                      MatmulBufferPolicy::FreshPerCall, kernel);
  double compileMs = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - start)
                         .count();
  if (dump)
    *dump = compiled.metalSource();
  auto result = compiled.execute(args, options, statistics);
  if (statistics && prepared.plan.outputCount && prepared.plan.k)
    statistics->prepareMs += compileMs;
  return result;
}
} // namespace sconeml::tensor
