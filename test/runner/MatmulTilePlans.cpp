#include "src/tensor/MatmulGPU.h"
#include <array>
#include <fstream>
#include <iostream>
#include <iterator>
using namespace sconeml::tensor;
namespace {
void require(bool ok, const char *why) {
  if (!ok)
    throw std::runtime_error(why);
}
template <class F> void rejects(const char *text, F f) {
  try {
    f();
  } catch (const std::exception &e) {
    require(std::string(e.what()).find(text) != std::string::npos, e.what());
    return;
  }
  throw std::runtime_error("accepted invalid tile plan");
}
MatmulPlan plan(int64_t m, int64_t k, int64_t n) {
  return makeMatmulPlan(std::array<int64_t, 2>{m, k},
                        std::array<int64_t, 2>{k, n});
}
} // namespace
int main(int argc, char **argv) {
  try {
    require(argc == 2, "full shader golden path required");
    for (size_t m : {1, 15, 16, 17, 31, 32, 33})
      for (size_t k : {1, 15, 16, 17, 31, 32, 33})
        for (size_t n : {1, 15, 16, 17, 31, 32, 33}) {
          auto p = plan(m, k, n);
          auto launch = planMatmulTiled(p);
          require(launch == MatmulTileLaunch{(n + 15) / 16, (m + 15) / 16,
                                             (k + 15) / 16, 2048},
                  "wrong 2-D geometry");
          auto program = exportMatmulMetal(p, MatmulKernel::Tiled16);
          std::array<size_t, 2> lengths{m * k, k * n};
          auto summary = validateMatmulMetal(program, MetalElementType::F32,
                                             lengths, m * n, {256});
          require(summary.threadgroupCount == launch.groupsX * launch.groupsY &&
                      summary.threadsPerThreadgroup == 256 &&
                      summary.byteCount == m * n * 4,
                  "wrong aggregate launch");
        }
    auto p = plan(17, 19, 23);
    for (size_t width : std::array<size_t, 6>{
             1, 4, 64, 255, 257, std::numeric_limits<size_t>::max()})
      rejects("256 threads", [&] { planMatmulTiled(p, {width}); });
    rejects("threadgroup",
            [&] { planMatmulTiled(p, {}, {.maxThreads = 255}); });
    rejects("threadgroup", [&] { planMatmulTiled(p, {}, {.maxWidth = 15}); });
    rejects("threadgroup", [&] { planMatmulTiled(p, {}, {.maxHeight = 15}); });
    rejects("shared memory",
            [&] { planMatmulTiled(p, {}, {.maxSharedBytes = 2047}); });
    rejects("limit", [&] {
      planMatmulTiled(p, {}, {.maxBufferBytes = 17 * 19 * 4 - 1});
    });
    require(planMatmulTiled(p, {256}, {256, 16, 16, 2048, 19 * 23 * 4}) ==
                MatmulTileLaunch{2, 2, 2, 2048},
            "exact hardware bounds");
    for (auto empty : {plan(0, 19, 23), plan(17, 0, 23), plan(17, 19, 0)})
      require(planMatmulTiled(empty, {}, {0, 0, 0, 0, 0}) == MatmulTileLaunch{},
              "identity touched device resources");
    auto max = std::numeric_limits<uint32_t>::max();
    require(planMatmulTiled(plan(1, max, 1)).innerTiles == 268435456,
            "inner tail near u32 max");
    require(planMatmulTiled(plan(max, 1, 1)).groupsY == 268435456,
            "row padding near u32 max");
    require(planMatmulTiled(plan(1, 1, max)).groupsX == 268435456,
            "column padding near u32 max");
    auto corrupt = p;
    ++corrupt.outputCount;
    rejects("metadata", [&] { planMatmulTiled(corrupt); });
    rejects("kernel",
            [&] { exportMatmulMetal(p, static_cast<MatmulKernel>(99)); });
    auto shader = exportMatmulMetal(p, MatmulKernel::Tiled16);
    std::ifstream input(argv[1]);
    require(bool(input), "missing golden");
    std::string expected{std::istreambuf_iterator<char>(input), {}};
    require(shader.source == expected,
            "complete tiled shader differs from independent golden");
    std::array<size_t, 2> lengths{p.leftCount, p.rightCount};
    auto bad = shader;
    bad.kernel = MatmulKernel::Baseline;
    rejects("canonical", [&] {
      validateMatmulMetal(bad, MetalElementType::F32, lengths, p.outputCount);
    });
    bad = shader;
    bad.source += " ";
    rejects("canonical", [&] {
      validateMatmulMetal(bad, MetalElementType::F32, lengths, p.outputCount);
    });
    bad = shader;
    bad.entrypoint = "matmul_korder";
    rejects("canonical", [&] {
      validateMatmulMetal(bad, MetalElementType::F32, lengths, p.outputCount);
    });
    rejects("lengths", [&] {
      validateMatmulMetal(shader, MetalElementType::F32, lengths,
                          p.outputCount - 1);
    });
    rejects("dtype", [&] {
      validateMatmulMetal(shader, MetalElementType::I32, lengths,
                          p.outputCount);
    });
    std::cout << "343 tile geometries, limits/u32 tails, canonical metadata "
                 "and full shader verified\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
