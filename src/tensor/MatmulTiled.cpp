#include "src/tensor/MatmulGPU.h"
#include <algorithm>
#include <stdexcept>
namespace sconeml::tensor {
MatmulTileLaunch planMatmulTiled(const MatmulPlan &p,
                                 MetalLaunchOptions options,
                                 MatmulTileLimits limits) {
  validateMatmulPlan(p);
  if (options.threadsPerThreadgroup != 0 &&
      options.threadsPerThreadgroup != 256)
    throw std::invalid_argument("tiled matmul requires 256 threads (16x16)");
  if (!p.outputCount || !p.k)
    return {};
  if (limits.maxThreads < 256 || limits.maxWidth < 16 || limits.maxHeight < 16)
    throw std::invalid_argument("tiled matmul exceeds threadgroup limits");
  constexpr size_t shared = 2 * 16 * 16 * sizeof(float);
  if (limits.maxSharedBytes < shared)
    throw std::invalid_argument("tiled matmul exceeds shared memory limit");
  for (size_t count : {p.leftCount, p.rightCount, p.outputCount})
    planMetalLaunch(count, count, count, {1},
                    std::numeric_limits<uint32_t>::max(),
                    limits.maxBufferBytes);
  auto blocks = [](size_t extent) { return extent / 16 + (extent % 16 != 0); };
  MatmulTileLaunch result{blocks(p.n), blocks(p.m), blocks(p.k), shared,
                          p.batch};
  // Check the largest padded coordinate, including inactive edge lanes. Avoid
  // an overflowing extent+15 or base+16 on a final tile near UINT32_MAX.
  for (auto groups : {result.groupsX, result.groupsY, result.innerTiles})
    if (uint64_t(groups - 1) * 16 + 15 > std::numeric_limits<uint32_t>::max())
      throw std::invalid_argument(
          "tiled matmul padded index exceeds u32 range");
  return result;
}
} // namespace sconeml::tensor
