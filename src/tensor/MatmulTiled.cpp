#include "src/tensor/MatmulGPU.h"
#include "src/tensor/MatmulMetal.h"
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
MatmulMetalProgram detail::exportMatmulTiled(const MatmulPlan &plan) {
  auto launch = planMatmulTiled(plan);
  auto p = exportMatmulMetal(plan, MatmulKernel::Baseline);
  p.variant = {MatmulKernel::Tiled16};
  p.entrypoint = "matmul_tiled16";
  if (!plan.k || !plan.outputCount)
    return p;
  p.source = detail::matmulMetalArithmetic();
  p.source += R"(kernel void matmul_tiled16(device const float *a [[buffer(0)]],
                           device const float *b [[buffer(1)]],
                           device float *output [[buffer(2)]],
                           constant uint &count [[buffer(3)]],
                           uint3 group [[threadgroup_position_in_grid]],
                           uint3 lane [[thread_position_in_threadgroup]]) {
  threadgroup float leftTile[16][16];
  threadgroup float rightTile[16][16];
)";
  p.source += matmulBatchOffsets(plan, "group.z");
  p.source += "  const uint rows = " + std::to_string(plan.m) + "u;\n";
  p.source += "  const uint columns = " + std::to_string(plan.n) + "u;\n";
  p.source += "  const uint inner = " + std::to_string(plan.k) + "u;\n";
  p.source +=
      "  const uint tiles = " + std::to_string(launch.innerTiles) + "u;\n";
  p.source += R"(  const uint row = group.y * 16u + lane.y;
  const uint column = group.x * 16u + lane.x;
  float acc = 0.0f;
  for (uint tile = 0u; tile < tiles; ++tile) {
    const uint base = tile * 16u;
    const uint leftK = base + lane.x, rightK = base + lane.y;
)";
  const auto left = plan.left(), right = plan.right();
  p.source +=
      "    leftTile[lane.y][lane.x] = (row < rows && leftK < inner)\n"
      "        ? matmul_input(a[leftBase + " +
      matmulOffset("row", left.rowStride, "inner", plan.k) + " + " +
      matmulOffset("leftK", left.columnStride, "inner", plan.k) +
      "]) : 0.0f;\n"
      "    rightTile[lane.y][lane.x] = (rightK < inner && column < columns)\n"
      "        ? matmul_input(b[rightBase + " +
      matmulOffset("rightK", right.rowStride, "columns", plan.n) + " + " +
      matmulOffset("column", right.columnStride, "columns", plan.n) +
      "]) : 0.0f;\n";
  p.source += R"(    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (row < rows && column < columns) {
      const uint valid = min(16u, inner - base);
      for (uint k = 0u; k < valid; ++k) {
        float product = matmul_product(leftTile[lane.y][k], rightTile[k][lane.x]);
        acc = matmul_accumulator(acc + product);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (row < rows && column < columns) {
    const uint index = outputBase + row * columns + column;
    if (index < count) output[index] = acc;
  }
}
)";
  return p;
}
} // namespace sconeml::tensor
