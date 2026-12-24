#include "src/tensor/MatmulGPU.h"
#include "src/tensor/MatmulMetal.h"
#include <array>
#include <chrono>
#include <cstring>
#include <stdexcept>
namespace sconeml::tensor {
std::string_view detail::matmulMetalArithmetic() {
  return R"(#include <metal_stdlib>
using namespace metal;
#pragma STDC FP_CONTRACT OFF
inline float matmul_input(float v) {
  uint bits = as_type<uint>(v);
  return as_type<float>((bits & 0x7fffffffu) < 0x00800000u ? (bits & 0x80000000u) : bits);
}
inline float matmul_accumulator(float v) {
  uint bits = as_type<uint>(v);
  return as_type<float>((bits & 0x7fffffffu) < 0x00800000u ? 0u : bits);
}
inline float matmul_product(float a, float b) {
  float raw = a * b;
  uint x = as_type<uint>(a), y = as_type<uint>(b);
  uint exponents = ((x & 0x7f800000u) >> 23u) + ((y & 0x7f800000u) >> 23u);
  ulong significands = ulong((x & 0x007fffffu) | 0x00800000u) * ulong((y & 0x007fffffu) | 0x00800000u);
  bool tiny = exponents < 127u || (exponents == 127u && significands < (ulong(1) << 47u));
  return matmul_input(as_type<float>(tiny ? (as_type<uint>(raw) & 0x80000000u) : as_type<uint>(raw)));
}
)";
}
std::string detail::matmulBatchOffsets(const MatmulPlan &plan,
                                       const std::string &batch) {
  if (plan.batch == 1)
    return "  const uint leftBase = 0u, rightBase = 0u, outputBase = 0u;\n";
  auto declare = [&](const char *name, const std::vector<IndexTerm> &terms) {
    std::string text = std::string("  const uint ") + name + " = ";
    for (size_t i = 0; i < terms.size(); ++i) {
      const auto &t = terms[i];
      auto value = batch;
      if (t.divisor != 1)
        value = "(" + value + " / " + std::to_string(t.divisor) + "u)";
      if (t.modulus)
        value = "(" + value + " % " + std::to_string(t.modulus) + "u)";
      text += (i ? " + " : "") + value + " * " + std::to_string(t.stride) + "u";
    }
    return text + (terms.empty() ? "0u;\n" : ";\n");
  };
  return declare("leftBase", plan.left().batch) +
         declare("rightBase", plan.right().batch) +
         declare("outputBase", {IndexTerm{.stride = plan.m * plan.n}});
}
std::string detail::matmulParameters(const MatmulPlan &plan,
                                     const char *kernel) {
  auto name = [](TensorDType type) {
    return std::string(type == TensorDType::F16 ? "half" : "float");
  };
  const auto start = std::string("kernel void ") + kernel + "(",
             indent = ",\n" + std::string(start.size(), ' ');
  return start + "device const " + name(plan.leftType) + " *a [[buffer(0)]]" +
         indent + "device const " + name(plan.rightType) + " *b [[buffer(1)]]" +
         indent + "device " + name(plan.outputType) + " *output [[buffer(2)]]" +
         indent;
}
std::string detail::matmulConversions(const MatmulPlan &plan) {
  return plan.outputType == TensorDType::F16 ? MetalConversions : "";
}
std::string detail::matmulResult(const MatmulPlan &plan,
                                 const std::string &total) {
  return plan.outputType == TensorDType::F16 ? "to_half(" + total + ")" : total;
}
std::string detail::matmulOffset(const std::string &index, size_t stride,
                                 const char *name, size_t extent) {
  return stride == 1 ? index
                     : index + " * " + matmulStride(stride, name, extent);
}
std::string detail::matmulStride(size_t stride, const char *name,
                                 size_t extent) {
  return stride == extent ? name : std::to_string(stride) + "u";
}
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
MatmulMetalProgram exportMatmulMetal(const MatmulPlan &plan,
                                     const MatmulVariant &variant) {
  if (variant.kernel == MatmulKernel::Blocked)
    return detail::exportMatmulBlocked(plan, variant.block);
  if (variant.kernel == MatmulKernel::Fast)
    return detail::exportMatmulFast(plan, variant.block);
  if (variant.block != MatmulBlock{})
    throw std::invalid_argument(
        "only blocked and fast matmul kernels have blocks");
  if (variant.kernel == MatmulKernel::Tiled16)
    return detail::exportMatmulTiled(plan);
  if (variant.kernel != MatmulKernel::Baseline)
    throw std::invalid_argument("unsupported matmul kernel");
  validateMatmulPlan(plan);
  MatmulMetalProgram p{plan,
                       {{plan.leftCount, plan.rightCount},
                        plan.outputCount,
                        plan.outputType,
                        elementBytes(plan.outputType),
                        MetalFloatProfile::SignedFTZ},
                       MatmulF32Profile,
                       {},
                       "matmul_korder"};
  if (plan.leftType != TensorDType::F32 || plan.rightType != TensorDType::F32 ||
      plan.outputType != TensorDType::F32) {
    p.layout.floatProfile = MetalFloatProfile::Mixed;
    p.layout.inputTypes = {plan.leftType, plan.rightType};
  }
  if (!plan.k || !plan.outputCount)
    return p;
  p.source = detail::matmulMetalArithmetic();
  p.source += detail::matmulConversions(plan) +
              detail::matmulParameters(plan, "matmul_korder") +
              R"(constant uint &count [[buffer(3)]],
                          uint group [[threadgroup_position_in_grid]],
                          uint lane [[thread_position_in_threadgroup]],
                          uint width [[threads_per_threadgroup]]) {
  const uint tid = group * width + lane;
  if (tid >= count) return;
)";
  p.source += "  const uint columns = " + std::to_string(plan.n) + "u;\n";
  p.source += "  const uint inner = " + std::to_string(plan.k) + "u;\n";
  p.source += "  const uint batch = tid / " + std::to_string(plan.m * plan.n) +
              "u;\n" + detail::matmulBatchOffsets(plan, "batch");
  p.source +=
      R"(  const uint row = (tid - outputBase) / columns, column = tid % columns;
  float acc = 0.0f;
  for (uint k = 0u; k < inner; ++k) {
)";
  const auto left = plan.left(), right = plan.right();
  p.source +=
      "    float left = matmul_input(a[leftBase + " +
      detail::matmulOffset("row", left.rowStride, "inner", plan.k) + " + " +
      detail::matmulOffset("k", left.columnStride, "inner", plan.k) +
      "]);\n    float right = matmul_input(b[rightBase + " +
      detail::matmulOffset("k", right.rowStride, "columns", plan.n) + " + " +
      detail::matmulOffset("column", right.columnStride, "columns", plan.n) +
      "]);\n";
  p.source += R"(    float product = matmul_product(left, right);
    acc = matmul_accumulator(acc + product);
  }
  output[tid] = )" +
              detail::matmulResult(plan, "acc") + ";\n}\n";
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
  if (p.variant.kernel != MatmulKernel::Baseline) {
    auto start = std::chrono::steady_clock::now();
    auto executor = compileMatmulMetal(p, MatmulBufferPolicy::FreshPerCall);
    auto compileMs = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - start)
                         .count();
    executor->execute(inputs, output, options, statistics);
    if (statistics)
      statistics->prepareMs += compileMs;
    return;
  }
  runShapedMetalBytes(p.source, p.entrypoint, p.layout, inputs, output,
                      p.plan.outputCount, options, statistics);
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
