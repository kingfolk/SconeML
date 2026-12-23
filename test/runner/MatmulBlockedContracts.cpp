// Blocked matmul geometry, identities and bit equality with the CPU JIT and the
// baseline Metal kernel, including operands around the fast-path boundary.
#include "src/tensor/MatmulGPU.h"
#include <array>
#include <bit>
#include <cmath>
#include <iostream>
#include <random>
using namespace sconeml::tensor;
namespace {
void require(bool ok, const std::string &message) {
  if (!ok)
    throw std::runtime_error(message);
}
template <class F> void rejects(const char *message, F f) {
  try {
    f();
  } catch (const std::exception &e) {
    require(std::string(e.what()).find(message) != std::string::npos, e.what());
    return;
  }
  throw std::runtime_error("invalid blocked matmul accepted");
}
MatmulPlan plan(int64_t m, int64_t k, int64_t n) {
  return makeMatmulPlan(std::array{m, k}, std::array{k, n});
}
float bits(uint32_t v) { return std::bit_cast<float>(v); }
enum class Data { Normal, Boundary, MixedChunks, Bits };
std::vector<float> generate(Data data, size_t count, std::mt19937 &random) {
  std::vector<float> values(count);
  std::normal_distribution<float> normal;
  for (size_t i = 0; i < count; ++i) {
    uint32_t r = random();
    if (data == Data::Normal || (data == Data::MixedChunks && r % 97))
      values[i] = normal(random);
    else if (data == Data::Bits)
      values[i] = bits(r);
    else {
      // Exponents summing to about 127 (tiny products) and 152 (fast path).
      uint32_t exponent = (r >> 8) % 3 ? 60 + (r >> 12) % 20 : (r >> 12) % 3;
      uint32_t fraction = (r >> 20) % 3   ? random() & 0x7fffff
                          : (r >> 22) % 2 ? 0x7fffff
                                          : (r >> 23) % 3;
      values[i] = bits((r << 31) | (exponent << 23) | fraction);
      if (r % 11 == 0)
        values[i] = std::copysign(0.0f, values[i]);
      if (r % 13 == 0)
        values[i] = bits(0x3f800000u - (r >> 16) % 3);
    }
  }
  return values;
}
void same(const ShapedTensorF32Result &a, const ShapedTensorF32Result &b,
          const std::string &where) {
  require(a.shape == b.shape && a.values.size() == b.values.size(), where);
  for (size_t i = 0; i < a.values.size(); ++i)
    require((std::isnan(a.values[i]) && std::isnan(b.values[i])) ||
                std::bit_cast<uint32_t>(a.values[i]) ==
                    std::bit_cast<uint32_t>(b.values[i]),
            where + " differs at " + std::to_string(i));
}
} // namespace
int main(int argc, char **argv) {
  try {
    bool strict = argc == 2 && std::string_view(argv[1]) == "--require-metal";
    require(argc == 1 || strict, "blocked contracts [--require-metal]");
    require(
        planMatmulBlocked(plan(16, 32, 32)) == MatmulTileLaunch{1, 1, 1, 0} &&
            planMatmulBlocked(plan(17, 33, 33)) ==
                MatmulTileLaunch{2, 2, 2, 0} &&
            planMatmulBlocked(plan(1, 1, 9)) == MatmulTileLaunch{1, 1, 1, 0} &&
            planMatmulBlocked(plan(5, 1, 1)) == MatmulTileLaunch{1, 1, 1, 0} &&
            planMatmulBlocked(plan(0, 3, 5)) == MatmulTileLaunch{} &&
            planMatmulBlocked(plan(2, 0, 5)) == MatmulTileLaunch{},
        "blocked geometry");
    rejects("32 threads", [] { planMatmulBlocked(plan(2, 2, 2), {64}); });
    rejects("threadgroup limits",
            [] { planMatmulBlocked(plan(2, 2, 2), {}, {.maxThreads = 31}); });
    rejects("threadgroup limits",
            [] { planMatmulBlocked(plan(2, 2, 2), {}, {.maxHeight = 3}); });
    require(planMatmulBlocked(plan(UINT32_MAX, 1, 1)).groupsY == size_t(1) << 28,
            "largest extent fits exactly in u32 coordinates");
    auto program = exportMatmulMetal(plan(3, 5, 7), MatmulKernel::Auto);
    require(program.kernel == MatmulKernel::Blocked &&
                program.entrypoint == "matmul_blocked" &&
                program.source ==
                    exportMatmulMetal(plan(3, 5, 7), MatmulKernel::Blocked)
                        .source &&
                program.source.find("ulong") == std::string::npos,
            "Auto selects the blocked kernel");
    program.source += ' ';
    rejects("canonical", [&] {
      validateMatmulMetal(program, MetalElementType::F32,
                          std::array<size_t, 2>{15, 35}, 21);
    });
    if (!metalIsAvailable()) {
      require(!strict, "real Metal required for blocked matmul");
      std::cout << "Blocked matmul geometry/source passed; SKIP real Metal\n";
      return 0;
    }
    std::mt19937 random(20261223);
    size_t executions = 0;
    for (auto [m, k, n] :
         std::array<std::array<int64_t, 3>, 14>{{{1, 1, 1},
                                                 {1, 70, 1},
                                                 {1, 33, 37},
                                                 {37, 33, 1},
                                                 {2, 31, 3},
                                                 {3, 32, 2},
                                                 {4, 33, 4},
                                                 {5, 64, 5},
                                                 {16, 65, 32},
                                                 {17, 31, 33},
                                                 {31, 97, 67},
                                                 {129, 3, 5},
                                                 {5, 3, 129},
                                                 {64, 96, 64}}})
      for (auto data :
           {Data::Normal, Data::Boundary, Data::MixedChunks, Data::Bits}) {
        auto a = generate(data, m * k, random),
             b = generate(data, k * n, random);
        std::array<ShapedTensorF32Argument, 2> args{
            {{"a", a, {m, k}}, {"b", b, {k, n}}}};
        MetalExecutionStats stats;
        auto blocked = runMatmulF32GPU("matmul(a,b)", args, nullptr, {}, &stats,
                                       MatmulKernel::Blocked);
        auto where = std::to_string(m) + "x" + std::to_string(k) + "x" +
                     std::to_string(n) + " data " + std::to_string(int(data));
        require(stats.dispatches == 1, "one blocked dispatch");
        same(blocked, runMatmulF32CPU("matmul(a,b)", args), where + " vs CPU");
        same(blocked,
             runMatmulF32GPU("matmul(a,b)", args, nullptr, {}, nullptr,
                             MatmulKernel::Baseline),
             where + " vs baseline");
        ++executions;
      }
    std::cout << "Blocked matmul: " << executions
              << " shape/data combinations equal CPU and baseline bits\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
