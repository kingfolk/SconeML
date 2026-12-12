#include "src/tensor/MatmulGPU.h"
#include <algorithm>
#include <array>
#include <bit>
#include <iostream>
using namespace sconeml::tensor;
namespace {
void require(bool ok, const char *message) {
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
  throw std::runtime_error("invalid tiled execution accepted");
}
} // namespace
int main(int argc, char **argv) {
  try {
    [[maybe_unused]] bool required =
        argc == 2 && std::string_view(argv[1]) == "--require-metal";
    std::array<ShapedTensorArgumentSpec, 2> specs{
        {{"a", 6, {2, 3}}, {"b", 6, {3, 2}}}};
    rejects("kernel", [&] {
      compileMatmulF32GPU("matmul(a,b)", specs, MatmulBufferPolicy::Reuse,
                          static_cast<MatmulKernel>(99));
    });
    for (auto policy :
         {MatmulBufferPolicy::FreshPerCall, MatmulBufferPolicy::Reuse}) {
      for (auto shape : std::array<std::array<int, 3>, 3>{
               {{0, 19, 23}, {17, 0, 23}, {17, 19, 0}}}) {
        auto [m, k, n] = shape;
        std::vector<float> a(m * k), b(k * n);
        std::array<ShapedTensorArgumentSpec, 2> metadata{
            {{"a", a.size(), {m, k}}, {"b", b.size(), {k, n}}}};
        std::array<ShapedTensorF32Argument, 2> args{
            {{"a", a, {m, k}}, {"b", b, {k, n}}}};
        auto compiled = compileMatmulF32GPU("matmul(a,b)", metadata, policy,
                                            MatmulKernel::Tiled16);
        MetalExecutionStats stats;
        stats.dispatches = 99;
        stats.retainedBufferBytes = 99;
        auto result = compiled.execute(args, {}, &stats);
        require(result.shape == std::vector<int64_t>({m, n}) &&
                    result.values.size() == size_t(m * n) &&
                    stats.dispatches == 0 && stats.retainedBufferBytes == 0 &&
                    stats.bufferAllocations == 0,
                "tiled identity used device");
        for (float x : result.values)
          require(std::bit_cast<uint32_t>(x) == 0,
                  "tiled identity must be positive zero");
        rejects("256 threads", [&] { compiled.execute(args, {64}); });
      }
    }
#ifdef SCONEML_EXPECT_METAL_STUB
    for (auto policy :
         {MatmulBufferPolicy::FreshPerCall, MatmulBufferPolicy::Reuse})
      rejects("only available on macOS", [&] {
        compileMatmulF32GPU("matmul(a,b)", specs, policy,
                            MatmulKernel::Tiled16);
      });
#else
    if (!metalIsAvailable()) {
      require(!required, "real Metal required for tiled execution");
      std::cout << "SKIP tiled dispatch: no Metal GPU\n";
      return 0;
    }
    size_t executions = 0;
    for (auto shape : std::array<std::array<int, 3>, 7>{{{1, 1, 1},
                                                         {15, 15, 15},
                                                         {16, 16, 16},
                                                         {17, 17, 17},
                                                         {31, 33, 17},
                                                         {33, 31, 32},
                                                         {1, 19, 257}}}) {
      auto [m, k, n] = shape;
      for (auto policy :
           {MatmulBufferPolicy::FreshPerCall, MatmulBufferPolicy::Reuse}) {
        size_t left = m * k, right = k * n, out = m * n,
               bytes = (left + right + out) * 4;
        std::vector<float> backing(std::max(left, right + 1));
        std::array<ShapedTensorArgumentSpec, 2> metadata{
            {{"a", left, {m, k}}, {"b", right, {k, n}}}};
        auto compiled = compileMatmulF32GPU("matmul(a,b)", metadata, policy,
                                            MatmulKernel::Tiled16);
        auto source = compiled.metalSource();
        ShapedTensorF32Result saved;
        std::vector<float> firstExpected, lastExpected;
        for (int iteration = 0; iteration < 3; ++iteration) {
          if (iteration == 1) {
            auto replacement = backing;
            backing.swap(replacement);
          }
          for (size_t i = 0; i < backing.size(); ++i)
            backing[i] = int((i + iteration) % 7) - 3;
          auto a = std::span<const float>(backing).first(left),
               b = std::span<const float>(backing).subspan(1, right);
          std::array<ShapedTensorF32Argument, 2> args{
              {{"b", b, {k, n}}, {"a", a, {m, k}}}};
          std::vector<float> expected(out);
          for (int i = 0; i < m; ++i)
            for (int j = 0; j < n; ++j) {
              int64_t sum = 0;
              for (int inner = 0; inner < k; ++inner)
                sum += int64_t(a[i * k + inner]) * int64_t(b[inner * n + j]);
              expected[i * n + j] = float(sum);
            }
          MetalExecutionStats stats;
          auto bad = args;
          ++bad[0].shape[1];
          rejects("shape/storage", [&] { compiled.execute(bad, {}, &stats); });
          rejects("256 threads", [&] { compiled.execute(args, {64}, &stats); });
          auto result = compiled.execute(args,
                                         iteration % 2 ? MetalLaunchOptions{256}
                                                       : MetalLaunchOptions{},
                                         &stats);
          require(result.shape == std::vector<int64_t>({m, n}), "tiled shape");
          for (size_t i = 0; i < out; ++i)
            require(std::bit_cast<uint32_t>(result.values[i]) ==
                        std::bit_cast<uint32_t>(expected[i]),
                    "independent integer tiled result");
          bool allocate =
              policy == MatmulBufferPolicy::FreshPerCall || iteration == 0;
          require(stats.bufferAllocations == (allocate ? 3u : 0u) &&
                      stats.allocatedBytes == (allocate ? bytes : 0u) &&
                      stats.retainedBufferBytes ==
                          (policy == MatmulBufferPolicy::Reuse ? bytes : 0u) &&
                      stats.uploadedBytes == (left + right) * 4 &&
                      stats.readbackBytes == out * 4 &&
                      stats.commandBuffers == 1 && stats.dispatches == 1,
                  "tiled resource/copy footprint");
          if (iteration == 0) {
            saved = std::move(result);
            firstExpected = expected;
          }
          require(compiled.metalSource() == source,
                  "values entered tiled source");
          lastExpected = expected;
          ++executions;
        }
        auto moved = std::move(compiled);
        rejects("moved-from", [&] { compiled.metalSource(); });
        require(moved.metalSource() == source && saved.values == firstExpected,
                "tiled move/result ownership");
        std::array<ShapedTensorF32Argument, 2> movedArgs{
            {{"a", std::span<const float>(backing).first(left), {m, k}},
             {"b", std::span<const float>(backing).subspan(1, right), {k, n}}}};
        MetalExecutionStats movedStats;
        require(moved.execute(movedArgs, {}, &movedStats).values ==
                        lastExpected &&
                    movedStats.bufferAllocations ==
                        (policy == MatmulBufferPolicy::Reuse ? 0u : 3u),
                "moved tiled executor lost geometry or buffers");
        ++executions;
      }
    }
    std::vector<float> a{1, 2, 3, 4, 5, 6}, b{1, 2, 3, 4, 5, 6};
    std::array<ShapedTensorF32Argument, 2> args{
        {{"a", a, {2, 3}}, {"b", b, {3, 2}}}};
    auto result = runMatmulF32GPU("matmul(a,b)", args, nullptr, {}, nullptr,
                                  MatmulKernel::Tiled16);
    require(result.values == std::vector<float>({22, 28, 49, 64}),
            "one-shot tiled result");
    auto p = exportMatmulMetal(makeMatmulPlan(std::array<int64_t, 2>{2, 3},
                                              std::array<int64_t, 2>{3, 2}),
                               MatmulKernel::Tiled16);
    std::array<float, 6> guarded{-99, 0, 0, 0, 0, -99};
    std::array<detail::MetalByteInput, 2> inputs{
        std::as_bytes(std::span<const float>(a)),
        std::as_bytes(std::span<const float>(b))};
    detail::runMatmulMetalBytes(
        p, MetalElementType::F32, inputs,
        std::as_writable_bytes(std::span(guarded).subspan(1, 4)));
    require(guarded == std::array<float, 6>{-99, 22, 28, 49, 64, -99},
            "tiled output guard");
    std::cout << "Tiled real execution: " << executions
              << " independent tail/policy/update cases plus one-shot and "
                 "guarded output; "
              << metalDeviceName() << '\n';
#endif
    std::cout << "Tiled identity, signature, width, ownership and explicit "
                 "stub contracts passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
