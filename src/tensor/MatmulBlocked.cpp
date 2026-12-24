#include "src/tensor/MatmulGPU.h"
#include <algorithm>
#include <stdexcept>
namespace sconeml::tensor {
namespace {
constexpr size_t BlockThreadsX = 8, BlockThreadsY = 4, BlockChunk = 32;
size_t ceilDivide(size_t a, size_t b) { return a / b + (a % b != 0); }
void validateBlock(MatmulBlock block) {
  for (size_t extent : {block.rows, block.columns})
    if (extent != 1 && extent != 2 && extent != 4 && extent != 8)
      throw std::invalid_argument("matmul blocks extend 1, 2, 4 or 8 outputs");
}
} // namespace
MatmulTileLaunch planMatmulBlocked(const MatmulPlan &p,
                                   MetalLaunchOptions options,
                                   MatmulTileLimits limits, MatmulBlock block) {
  validateMatmulPlan(p);
  validateBlock(block);
  if (options.threadsPerThreadgroup != 0 &&
      options.threadsPerThreadgroup != BlockThreadsX * BlockThreadsY)
    throw std::invalid_argument("blocked matmul requires 32 threads (8x4)");
  if (!p.outputCount || !p.k)
    return {};
  if (limits.maxThreads < BlockThreadsX * BlockThreadsY ||
      limits.maxWidth < BlockThreadsX || limits.maxHeight < BlockThreadsY)
    throw std::invalid_argument("blocked matmul exceeds threadgroup limits");
  for (size_t count : {p.leftCount, p.rightCount, p.outputCount})
    planMetalLaunch(count, count, count, {1},
                    std::numeric_limits<uint32_t>::max(),
                    limits.maxBufferBytes);
  const size_t spanX = BlockThreadsX * std::min(p.n, block.columns),
               spanY = BlockThreadsY * std::min(p.m, block.rows);
  MatmulTileLaunch result{ceilDivide(p.n, spanX), ceilDivide(p.m, spanY),
                          ceilDivide(p.k, BlockChunk), 0, p.batch};
  // Padded coordinates cannot wrap: a span is either a power of two, dividing
  // 2^32, or belongs to an extent below the block size.
  return result;
}
// Each thread owns up to a block of outputs and visits k in ascending order.
//
// The numerical contract flushes every operand, product and accumulator that is
// tiny. A chunk omits those steps when they provably change nothing. Let ex and
// ey be lower bounds on the biased exponents of all nonzero operands on each
// side. If both are normal and ex + ey >= 152, every nonzero product P has
// |P| >= 2^-102, so P is a multiple of 2^-125. For a normal or zero accumulator
// A, either |A| >= 2^-103, where A and P are multiples of 2^-126 and so is
// their exact sum, which is therefore zero or normal; or |A| < 2^-103 and
// |A + P| > 2^-103. The accumulator starts at +0 and nearest rounding never
// produces -0 from it. Other chunks restart from the saved accumulator with
// every normalization applied.
//
// All nonzero f16 numbers have biased f32 exponents of at least 103, so a
// matmul of two f16 operands needs no check. Their products are even exact, and
// fusing them with the sum changes no bit.
//
// The exact path detects a product that is tiny before rounding without 64-bit
// arithmetic. Only a rounded magnitude of exactly 2^-126 is ambiguous. There
// the 48-bit significand product is within 2^31 of a multiple of 2^32, and lies
// below it exactly when its low word is negative.
MatmulMetalProgram detail::exportMatmulBlocked(const MatmulPlan &plan,
                                               MatmulBlock block) {
  const auto launch = planMatmulBlocked(plan, {}, {}, block);
  auto p = exportMatmulMetal(plan, MatmulKernel::Baseline);
  p.variant = {MatmulKernel::Blocked, block};
  p.entrypoint = "matmul_blocked";
  if (!plan.k || !plan.outputCount)
    return p;
  auto constant = [](const char *name, size_t value) {
    return std::string("constant uint ") + name + " = " +
           std::to_string(value) + "u;\n";
  };
  p.source = R"(#include <metal_stdlib>
using namespace metal;
#pragma STDC FP_CONTRACT OFF
)";
  p.source +=
      constant("Rows", plan.m) + constant("Columns", plan.n) +
      constant("Inner", plan.k) + constant("R", std::min(plan.m, block.rows)) +
      constant("C", std::min(plan.n, block.columns)) +
      constant("Chunk", BlockChunk) + constant("Chunks", launch.innerTiles);
  p.source += R"(inline float flush(float v) {
  uint bits = as_type<uint>(v);
  return as_type<float>((bits & 0x7fffffffu) < 0x00800000u ? (bits & 0x80000000u) : bits);
}
inline float accumulate(float a, float product) {
  uint bits = as_type<uint>(a + product);
  return as_type<float>((bits & 0x7fffffffu) < 0x00800000u ? 0u : bits);
}
inline float exact_product(float a, float b) {
  uint bits = as_type<uint>(a * b);
  uint low = ((as_type<uint>(a) & 0x007fffffu) | 0x00800000u) *
             ((as_type<uint>(b) & 0x007fffffu) | 0x00800000u);
  uint magnitude = (bits & 0x7fffffffu) + uint(int(low) >> 31);
  return as_type<float>(magnitude < 0x00800000u ? (bits & 0x80000000u) : bits);
}
// Orders magnitudes and maps zeros to the maximum, so a minimum ignores them.
inline uint nonzero_key(float v) { return (as_type<uint>(v) << 1u) - 1u; }
)";
  p.source +=
      matmulConversions(plan) + matmulParameters(plan, "matmul_blocked");
  p.source += R"(constant uint &count [[buffer(3)]],
                           uint3 position [[thread_position_in_grid]]) {
  const uint row = position.y * R, column = position.x * C;
  if (row >= Rows || column >= Columns) return;
)";
  p.source += matmulBatchOffsets(plan, "position.z");
  const auto x = plan.left(), y = plan.right();
  // Elements of term `k` in the rows and columns of the block.
  const auto leftK = "[left[i] + " +
                     matmulOffset("k", x.columnStride, "Inner", plan.k) + "]",
             rightK = "[" + matmulOffset("k", y.rowStride, "Columns", plan.n) +
                      " + right[j]]";
  p.source +=
      "  uint left[R], right[C];\n"
      "  for (uint i = 0u; i < R; ++i) left[i] = leftBase + " +
      matmulOffset("min(row + i, Rows - 1u)", x.rowStride, "Inner", plan.k) +
      ";\n  for (uint j = 0u; j < C; ++j) right[j] = rightBase + " +
      matmulOffset("min(column + j, Columns - 1u)", y.columnStride, "Columns",
                   plan.n) +
      ";\n";
  const bool exact =
      plan.leftType == TensorDType::F16 && plan.rightType == TensorDType::F16;
  if (exact)
    p.source += R"(  float acc[R][C];
  for (uint i = 0u; i < R; ++i)
    for (uint j = 0u; j < C; ++j) acc[i][j] = 0.0f;
  for (uint k = 0u; k < Inner; ++k) {
    float x[R], y[C];
    for (uint i = 0u; i < R; ++i) x[i] = a)" +
                leftK + R"(;
    for (uint j = 0u; j < C; ++j) y[j] = b)" +
                rightK + R"(;
    for (uint i = 0u; i < R; ++i)
      for (uint j = 0u; j < C; ++j) acc[i][j] = fma(x[i], y[j], acc[i][j]);
  }
)";
  else
    p.source += R"(  float acc[R][C];
  for (uint i = 0u; i < R; ++i)
    for (uint j = 0u; j < C; ++j) acc[i][j] = 0.0f;
  for (uint chunk = 0u; chunk < Chunks; ++chunk) {
    const uint begin = chunk * Chunk;
    const uint end = begin + min(Chunk, Inner - begin);
    float saved[R][C];
    for (uint i = 0u; i < R; ++i)
      for (uint j = 0u; j < C; ++j) saved[i][j] = acc[i][j];
    uint minX = ~0u, minY = ~0u;
    for (uint k = begin; k < end; ++k) {
      float x[R], y[C];
      for (uint i = 0u; i < R; ++i) {
        x[i] = a)" +
                leftK + R"(;
        minX = min(minX, nonzero_key(x[i]));
      }
      for (uint j = 0u; j < C; ++j) {
        y[j] = b)" +
                rightK + R"(;
        minY = min(minY, nonzero_key(y[j]));
      }
      for (uint i = 0u; i < R; ++i)
        for (uint j = 0u; j < C; ++j) {
          float product = x[i] * y[j];
          acc[i][j] = acc[i][j] + product;
        }
    }
    minX >>= 24u;
    minY >>= 24u;
    if (minX != 0u && minY != 0u && minX + minY >= 152u) continue;
    for (uint i = 0u; i < R; ++i)
      for (uint j = 0u; j < C; ++j) acc[i][j] = saved[i][j];
    for (uint k = begin; k < end; ++k) {
      float x[R], y[C];
      for (uint i = 0u; i < R; ++i) x[i] = flush(a)" +
                leftK + R"();
      for (uint j = 0u; j < C; ++j) y[j] = flush(b)" +
                rightK + R"();
      for (uint i = 0u; i < R; ++i)
        for (uint j = 0u; j < C; ++j)
          acc[i][j] = accumulate(acc[i][j], exact_product(x[i], y[j]));
    }
  }
)";
  p.source += R"(  for (uint i = 0u; i < R; ++i)
    for (uint j = 0u; j < C; ++j) {
      const uint index = outputBase + (row + i) * Columns + column + j;
      if (row + i < Rows && column + j < Columns && index < count)
        output[index] = )" +
              matmulResult(plan, "acc[i][j]") + ";\n    }\n}\n";
  return p;
}
MatmulVariant resolveMatmulKernel(MatmulKernel kernel, const MatmulPlan &plan) {
  if (kernel == MatmulKernel::Fast) {
    if (const auto block = detail::fastMatmulBlock(plan))
      return {MatmulKernel::Fast, *block};
    kernel = MatmulKernel::Auto;
  }
  if (kernel != MatmulKernel::Auto)
    return {kernel};
  // Few 4x4 blocks leave most of the device idle.
  const size_t blocks = ceilDivide(plan.m, 4) * ceilDivide(plan.n, 4);
  const bool small = blocks <= 1024 && blocks * plan.batch <= 1024;
  return {MatmulKernel::Blocked, small ? MatmulBlock{2, 2} : MatmulBlock{}};
}
bool matmulKernelIsKnown(MatmulKernel kernel) {
  switch (kernel) {
  case MatmulKernel::Baseline:
  case MatmulKernel::Tiled16:
  case MatmulKernel::Blocked:
  case MatmulKernel::Auto:
  case MatmulKernel::Fast:
    return true;
  case MatmulKernel::Measured:
    break;
  }
  return false;
}
std::optional<MatmulGrid> planMatmulGrid(const MatmulVariant &variant,
                                         const MatmulPlan &plan,
                                         MetalLaunchOptions options,
                                         MatmulTileLimits limits) {
  switch (variant.kernel) {
  case MatmulKernel::Tiled16:
    return MatmulGrid{planMatmulTiled(plan, options, limits), 16, 16};
  case MatmulKernel::Blocked:
    return MatmulGrid{planMatmulBlocked(plan, options, limits, variant.block),
                      BlockThreadsX, BlockThreadsY};
  case MatmulKernel::Fast:
    return MatmulGrid{planMatmulFast(plan, options, limits, variant.block), 32,
                      1};
  default:
    return std::nullopt;
  }
}
} // namespace sconeml::tensor
