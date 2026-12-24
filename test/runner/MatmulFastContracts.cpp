// Fast matmul: selection, geometry, exact results where no rounding occurs, the
// documented error bound elsewhere, and special values.
#include "src/tensor/MatmulGPU.h"
#include <array>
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
  throw std::runtime_error("invalid fast matmul accepted");
}
using Shape = std::vector<int64_t>;
MatmulPlan plan(int64_t m, int64_t k, int64_t n) {
  return makeMatmulPlan(std::array{m, k}, std::array{k, n});
}
MatmulVariant fast(size_t rows, size_t columns) {
  return {MatmulKernel::Fast, {rows, columns}};
}
MatmulVariant select(const MatmulPlan &p) {
  return resolveMatmulKernel(MatmulKernel::Fast, p);
}
size_t elements(const Shape &shape) {
  size_t count = 1;
  for (auto extent : shape)
    count *= extent;
  return count;
}
std::vector<float> run(const MatmulPlan &p, const MatmulVariant &variant,
                       const std::vector<float> &a,
                       const std::vector<float> &b) {
  std::vector<float> output(p.outputCount, -1);
  const std::array<detail::MetalByteInput, 2> inputs{
      std::as_bytes(std::span(a)), std::as_bytes(std::span(b))};
  detail::runMatmulMetalBytes(exportMatmulMetal(p, variant),
                              MetalElementType::F32, inputs,
                              std::as_writable_bytes(std::span(output)));
  return output;
}
std::vector<float> host(const Shape &left, const std::vector<float> &a,
                        const Shape &right, const std::vector<float> &b) {
  const std::array<ShapedTensorF32Argument, 2> args{
      {{"a", a, left}, {"b", b, right}}};
  return runMatmulF32CPU("matmul(a,b)", args).values;
}
// Compares every element with the result in f64.
void bounded(const std::vector<float> &result, const std::vector<float> &a,
             const std::vector<float> &b, size_t m, size_t k, size_t n,
             const std::string &where) {
  for (size_t i = 0; i < m; ++i)
    for (size_t j = 0; j < n; ++j) {
      double sum = 0, size = 0;
      for (size_t t = 0; t < k; ++t) {
        const double term = double(a[i * k + t]) * b[t * n + j];
        sum += term;
        size += std::fabs(term);
      }
      const double error = std::fabs(result[i * n + j] - sum);
      require(error <= (double(k) + 1) * 0x1p-24 * size + 1e-30,
              where + " exceeds the error bound at " + std::to_string(i) + "," +
                  std::to_string(j));
    }
}
} // namespace
int main(int argc, char **argv) {
  try {
    const bool strict =
        argc == 2 && std::string_view(argv[1]) == "--require-metal";
    require(argc == 1 || strict, "fast contracts [--require-metal]");
    const auto exact = [](const MatmulPlan &p) {
      return resolveMatmulKernel(MatmulKernel::Auto, p);
    };
    require(select(plan(1024, 3, 1024)) == fast(64, 32) &&
                select(plan(64, 768, 3072)) == fast(64, 32) &&
                select(plan(63, 768, 3072)) == fast(32, 32) &&
                select(plan(384, 3, 512)) == fast(64, 32) &&
                select(plan(256, 3, 256)) == fast(16, 32) &&
                select(plan(128, 3, 128)) == fast(8, 16) &&
                select(plan(64, 3, 64)) == fast(8, 8) &&
                select(plan(10, 784, 128)) == fast(8, 8) &&
                select(plan(4096, 3, 8)) == fast(32, 8) &&
                select(makeMatmulPlan(std::array<int64_t, 3>{4, 128, 9},
                                      std::array<int64_t, 2>{9, 128})) ==
                    fast(16, 32),
            "blocks depend on the number of outputs");
    for (auto small : {plan(7, 9, 1024), plan(1024, 9, 7), plan(1, 1, 1)})
      require(select(small) == exact(small), "small results stay exact");
    require(planMatmulFast(plan(33, 9, 40), {}, {}, {16, 32}) ==
                    MatmulTileLaunch{2, 3, 2, 256} &&
                planMatmulFast(plan(8, 0, 8), {}, {}, {8, 8}) ==
                    MatmulTileLaunch{},
            "fast geometry");
    rejects("32 columns",
            [&] { exportMatmulMetal(plan(64, 3, 64), fast(8, 24)); });
    rejects("32 columns",
            [&] { exportMatmulMetal(plan(64, 3, 64), fast(64, 64)); });
    rejects("32 columns", [&] {
      exportMatmulMetal(plan(64, 3, 64), MatmulVariant{MatmulKernel::Fast});
    });
    rejects("exceeds the result",
            [&] { exportMatmulMetal(plan(15, 3, 64), fast(16, 8)); });
    rejects("32 threads",
            [] { planMatmulFast(plan(8, 8, 8), {64}, {}, {8, 8}); });
    rejects("threadgroup limits", [] {
      planMatmulFast(plan(8, 8, 8), {}, {.maxSharedBytes = 255}, {8, 8});
    });
    auto program = exportMatmulMetal(plan(64, 3, 64), MatmulKernel::Fast);
    require(program.variant == fast(8, 8) &&
                program.profile == MatmulF32FastProfile &&
                program.entrypoint == "matmul_fast",
            "fast program");
    program.profile = MatmulF32Profile;
    rejects("canonical", [&] {
      validateMatmulMetal(program, MetalElementType::F32,
                          std::array<size_t, 2>{192, 192}, 4096);
    });
    if (!metalIsAvailable() || !metalHasMatrixInstructions()) {
      require(!strict, "matrix instructions required for fast matmul");
      std::cout << "Fast matmul geometry/source passed; SKIP execution\n";
      return 0;
    }
    std::mt19937 random(20261224);
    size_t executions = 0;
    auto generate = [&](size_t count, bool integers) {
      std::vector<float> values(count);
      std::normal_distribution<float> normal;
      for (auto &v : values)
        v = integers ? float(int(random() % 33) - 16) : normal(random);
      return values;
    };
    for (auto [m, k, n] :
         std::array<std::array<int64_t, 3>, 14>{{{8, 1, 8},
                                                 {8, 8, 8},
                                                 {9, 7, 10},
                                                 {15, 9, 17},
                                                 {16, 16, 32},
                                                 {31, 5, 33},
                                                 {32, 24, 32},
                                                 {33, 65, 47},
                                                 {40, 12, 9},
                                                 {10, 784, 128},
                                                 {64, 64, 64},
                                                 {100, 100, 100},
                                                 {129, 31, 257},
                                                 {256, 256, 192}}}) {
      const auto p = plan(m, k, n);
      for (const bool integers : {true, false}) {
        const auto a = generate(m * k, integers), b = generate(k * n, integers);
        std::vector<float> expected;
        if (integers)
          expected = host({m, k}, a, {k, n}, b);
        for (size_t rows : {8, 16, 32, 64})
          for (size_t columns : {8, 16, 32}) {
            if (rows > p.m || columns > p.n)
              continue;
            const auto where = std::to_string(m) + "x" + std::to_string(k) +
                               "x" + std::to_string(n) + " with " +
                               std::to_string(rows) + "x" +
                               std::to_string(columns);
            const auto result = run(p, fast(rows, columns), a, b);
            if (integers)
              require(result == expected, where + " differs without rounding");
            else
              bounded(result, a, b, m, k, n, where);
            ++executions;
          }
      }
    }
    // One special operand decides its row or column in any order of terms.
    for (int64_t k : {9, 16})
      for (float special : {INFINITY, -INFINITY, NAN})
        for (size_t at : {size_t(0), size_t(17 * k - 1), size_t(8 * k + 3)}) {
          auto a = generate(17 * k, false), b = generate(k * 21, true);
          a[at] = special;
          const auto expected = host({17, k}, a, {k, 21}, b),
                     result = run(plan(17, k, 21), fast(8, 16), a, b);
          for (size_t i = 0; i < expected.size(); ++i)
            require(std::isfinite(expected[i])
                        ? std::isfinite(result[i])
                        : (std::isnan(expected[i]) && std::isnan(result[i])) ||
                              expected[i] == result[i],
                    "special values");
          ++executions;
        }
    // Batches, also broadcast ones.
    for (auto [left, right] : {std::pair<Shape, Shape>{{3, 17, 12}, {3, 12, 9}},
                               {{3, 17, 12}, {12, 40}},
                               {{2, 1, 16, 9}, {3, 9, 33}}}) {
      const auto a = generate(elements(left), true),
                 b = generate(elements(right), true);
      const auto p = makeMatmulPlan(left, right);
      for (const auto &variant : {select(p), fast(16, 8)}) {
        require(variant.kernel == MatmulKernel::Fast &&
                    run(p, variant, a, b) == host(left, a, right, b),
                "batched fast matmul");
        ++executions;
      }
    }
    const auto a = generate(40 * 20, true), b = generate(20 * 24, true);
    const std::array<ShapedTensorF32Argument, 2> args{
        {{"a", a, {40, 20}}, {"b", b, {20, 24}}}};
    require(runMatmulF32GPU("matmul(a,b)", args, nullptr, {}, nullptr,
                            MatmulKernel::Fast)
                    .values == host({40, 20}, a, {20, 24}, b),
            "fast expression");
    ++executions;
    std::cout << "Fast matmul: " << executions
              << " executions within the contract\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
