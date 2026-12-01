#include "src/tensor/MatmulGPU.h"
#include <array>
#include <cstring>
#include <stdexcept>
namespace sconeml::tensor {
MatmulMetalProgram exportMatmulMetal(const MatmulPlan &plan) {
  validateMatmulPlan(plan);
  MatmulMetalProgram p{plan,
                       {{plan.leftCount, plan.rightCount},
                        plan.outputCount,
                        MetalElementType::F32,
                        4,
                        MetalFloatProfile::SignedFTZ},
                       MatmulF32Profile,
                       {},
                       "matmul_korder"};
  if (!plan.k || !plan.outputCount)
    return p;
  p.source = R"(#include <metal_stdlib>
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
kernel void matmul_korder(device const float *a [[buffer(0)]],
                          device const float *b [[buffer(1)]],
                          device float *output [[buffer(2)]],
                          constant uint &count [[buffer(3)]],
                          uint group [[threadgroup_position_in_grid]],
                          uint lane [[thread_position_in_threadgroup]],
                          uint width [[threads_per_threadgroup]]) {
  const uint tid = group * width + lane;
  if (tid >= count) return;
)";
  p.source += "  const uint columns = " + std::to_string(plan.n) + "u;\n";
  p.source += "  const uint inner = " + std::to_string(plan.k) + "u;\n";
  p.source += R"(  const uint row = tid / columns, column = tid % columns;
  float acc = 0.0f;
  for (uint k = 0u; k < inner; ++k) {
    float left = matmul_input(a[row * inner + k]);
    float right = matmul_input(b[k * columns + column]);
    float product = matmul_product(left, right);
    acc = matmul_accumulator(acc + product);
  }
  output[tid] = acc;
}
)";
  return p;
}
MetalLaunch validateMatmulMetal(const MatmulMetalProgram &p,
                                MetalElementType actual,
                                std::span<const size_t> lengths, size_t out,
                                MetalLaunchOptions options, size_t maxBytes) {
  validateMatmulPlan(p.plan);
  auto canonical = exportMatmulMetal(p.plan);
  if (actual != MetalElementType::F32)
    throw std::invalid_argument("matmul buffer dtype must be f32");
  const auto &a = p.layout, &b = canonical.layout;
  if (p.profile != canonical.profile || p.source != canonical.source ||
      p.entrypoint != canonical.entrypoint ||
      a.inputElementCounts != b.inputElementCounts ||
      a.outputElementCount != b.outputElementCount ||
      a.elementType != b.elementType ||
      a.elementByteSize != b.elementByteSize ||
      a.floatProfile != b.floatProfile)
    throw std::invalid_argument(
        "matmul Metal metadata/source must be canonical");
  if (lengths.size() != 2 || lengths[0] != p.plan.leftCount ||
      lengths[1] != p.plan.rightCount || out != p.plan.outputCount)
    throw std::invalid_argument("matmul buffer lengths do not match metadata");
  for (auto count : lengths)
    planMetalLaunch(count, count, count, {1},
                    std::numeric_limits<uint32_t>::max(), maxBytes);
  return planMetalLaunch(out, out, out, options,
                         std::numeric_limits<uint32_t>::max(), maxBytes);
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
    if (in.size() % 4)
      throw std::invalid_argument("matmul bytes must be whole f32 elements");
    if (!in.empty() && !in.data())
      throw std::invalid_argument(
          "matmul nonempty inputs require nonnull storage");
    lengths.push_back(in.size() / 4);
  }
  if (output.size() % 4)
    throw std::invalid_argument("matmul bytes must be whole f32 elements");
  if (!output.empty() && !output.data())
    throw std::invalid_argument(
        "matmul nonempty output requires nonnull storage");
  validateMatmulMetal(p, type, lengths, output.size() / 4, options);
  if (!p.plan.outputCount || !p.plan.k) {
    if (!output.empty())
      std::memset(output.data(), 0, output.size());
    return;
  }
  runShapedMetalBytes(p.source, p.entrypoint, p.layout, inputs, output,
                      p.plan.outputCount, options, statistics);
}
ShapedTensorF32Result
runMatmulF32GPU(const std::string &source,
                std::span<const ShapedTensorF32Argument> args,
                std::string *dump, MetalLaunchOptions options,
                MetalExecutionStats *statistics) {
  if (dump)
    dump->clear();
  if (statistics)
    *statistics = {};
  auto prepared = validateMatmulArguments(source, args);
  auto p = exportMatmulMetal(prepared.plan);
  std::array<size_t, 2> lengths{args[prepared.left].values.size(),
                                args[prepared.right].values.size()};
  validateMatmulMetal(p, MetalElementType::F32, lengths, p.plan.outputCount,
                      options);
  ShapedTensorF32Result result{
      std::vector<float>(p.plan.outputCount),
      {static_cast<int64_t>(p.plan.m), static_cast<int64_t>(p.plan.n)}};
  std::array<detail::MetalByteInput, 2> inputs{
      std::as_bytes(args[prepared.left].values),
      std::as_bytes(args[prepared.right].values)};
  if (dump)
    *dump = p.source;
  detail::runMatmulMetalBytes(p, MetalElementType::F32, inputs,
                              std::as_writable_bytes(std::span(result.values)),
                              options, statistics);
  return result;
}
} // namespace sconeml::tensor
