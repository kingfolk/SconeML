#include "src/tensor/MatmulGPU.h"
#include <algorithm>
#include <bit>
#include <stdexcept>
namespace sconeml::tensor {
namespace {
constexpr size_t BlockThreadsX = 8, BlockThreadsY = 4;
// Up to this many outputs per element, spread operands are not loaded twice.
constexpr size_t FewOutputs = 16;
// Bytes of an operand that the caches of a device may not hold.
constexpr size_t LargeOperand = size_t(4) << 20;
// Bytes that 4x4 blocks load from such an operand before taller ones pay off.
constexpr size_t ManyBytes = size_t(1) << 30;
size_t ceilDivide(size_t a, size_t b) { return a / b + (a % b != 0); }
void validateBlock(MatmulBlock block) {
  for (size_t extent : {block.rows, block.columns})
    if (extent != 1 && extent != 2 && extent != 4 && extent != 8)
      throw std::invalid_argument("matmul blocks extend 1, 2, 4 or 8 outputs");
}
} // namespace
MatmulBlock detail::matmulOutputs(const MatmulPlan &p, MatmulBlock block) {
  const auto extent = [](size_t result, size_t limit) {
    return result >= limit || result == 3 ? std::min(result, limit)
                                          : std::bit_floor(result);
  };
  return {extent(p.m, block.rows), extent(p.n, block.columns)};
}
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
  const auto outputs = detail::matmulOutputs(p, block);
  const size_t spanX = BlockThreadsX * outputs.columns,
               spanY = BlockThreadsY * outputs.rows;
  MatmulTileLaunch result{ceilDivide(p.n, spanX), ceilDivide(p.m, spanY),
                          ceilDivide(p.k, MatmulChunk), 0, p.batch};
  // Padded coordinates cannot wrap: a span is either a power of two, dividing
  // 2^32, or belongs to an extent below the block size.
  return result;
}
// Loading an operand again for the test costs much if few outputs use it and
// its terms lie apart. Then every thread tests the terms that it holds.
bool detail::holdsMatmulTerms(const MatmulPlan &plan) {
  const bool halfLeft = plan.leftType == TensorDType::F16,
             halfRight = plan.rightType == TensorDType::F16;
  const auto costly = [](bool half, size_t termStride, size_t outputs) {
    return !half && termStride != 1 && outputs <= FewOutputs;
  };
  return !(halfLeft && halfRight) &&
         (costly(halfLeft, plan.left().columnStride, plan.n) ||
          costly(halfRight, plan.right().rowStride, plan.m));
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
  const auto atMost = [&](size_t count) {
    return blocks <= count && blocks * plan.batch <= count;
  };
  if (atMost(1024))
    return {MatmulKernel::Blocked, {2, 2}};
  // Every row of blocks reads the right operand. If the caches cannot hold it,
  // taller blocks read it from memory fewer times, but fewer of them run at
  // once.
  const size_t bytes = plan.k * plan.n * elementBytes(plan.rightType);
  if (plan.m >= 32 && !atMost(8191) && bytes >= LargeOperand &&
      bytes > ManyBytes / ceilDivide(plan.m, 4))
    return {MatmulKernel::Blocked, {8, 4}};
  return {MatmulKernel::Blocked, {4, 4}};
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
