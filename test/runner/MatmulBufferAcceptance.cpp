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
template <class F> void rejects(F f) {
  try {
    f();
  } catch (const std::exception &) {
    return;
  }
  throw std::runtime_error("invalid invocation accepted");
}
void expect(const ShapedTensorF32Result &result,
            const std::vector<float> &values, int m, int n) {
  require(result.shape == std::vector<int64_t>({m, n}) &&
              result.values.size() == values.size(),
          "independent output shape");
  for (size_t i = 0; i < values.size(); ++i)
    require(std::bit_cast<uint32_t>(result.values[i]) ==
                std::bit_cast<uint32_t>(values[i]),
            "independent exact integer/positive-zero result");
}
} // namespace
int main(int argc, char **argv) {
  try {
    bool required = argc == 2 && std::string_view(argv[1]) == "--require-metal";
    if (!metalIsAvailable()) {
      require(!required, "real Metal required for buffer acceptance");
      std::cout << "SKIP buffer acceptance: no Metal GPU\n";
      return 0;
    }
    size_t calls = 0, owners = 0, allocationCalls = 0;
    struct Shape {
      int m, k, n;
    };
    for (auto kernel : {MatmulKernel::Baseline, MatmulKernel::Tiled16,
                        MatmulKernel::Blocked, MatmulKernel::Auto})
      for (auto shape : std::array<Shape, 6>{{{2, 3, 2},
                                              {1, 3, 257},
                                              {17, 7, 19},
                                              {17, 33, 19},
                                              {0, 3, 5},
                                              {4, 0, 5}}})
        for (auto policy :
             {MatmulBufferPolicy::FreshPerCall, MatmulBufferPolicy::Reuse})
          for (int cycle = 0; cycle < 3; ++cycle) {
            const auto [m, k, n] = shape;
            size_t left = m * k, right = k * n, out = m * n,
                   bytes = (left + right + out) * 4;
            bool deviceWork = k && out;
            ShapedTensorF32Result saved;
            std::vector<float> savedExpected;
            {
              std::array<ShapedTensorArgumentSpec, 2> specs{
                  {{"a", left, {m, k}}, {"b", right, {k, n}}}};
              auto compiled =
                  compileMatmulF32GPU("matmul(a,b)", specs, policy, kernel);
              ++owners;
              std::vector<float> backing(std::max(left, right + 1));
              for (int iteration = 0; iteration < 32; ++iteration) {
                // Partial overlap, pointer rebinding and alternating binding
                // order.
                if (iteration == 16) {
                  auto replacement = backing;
                  backing.swap(replacement);
                }
                for (size_t i = 0; i < backing.size(); ++i)
                  backing[i] = int((i + iteration + cycle) % 7) - 3;
                auto a = std::span<const float>(backing).first(left);
                auto b = std::span<const float>(backing).subspan(1, right);
                std::array<ShapedTensorF32Argument, 2> args{
                    {{"a", a, {m, k}}, {"b", b, {k, n}}}};
                if (iteration % 2)
                  std::swap(args[0], args[1]);
                std::vector<float> expected(out);
                for (int i = 0; i < m; ++i)
                  for (int j = 0; j < n; ++j) {
                    int64_t sum = 0;
                    for (int inner = 0; inner < k; ++inner)
                      sum +=
                          int64_t(a[i * k + inner]) * int64_t(b[inner * n + j]);
                    expected[i * n + j] = float(sum);
                  }
                MetalExecutionStats stats;
                if (iteration % 8 == 0) {
                  auto bad = args;
                  ++bad[0].shape[1];
                  stats.bufferAllocations = 99;
                  rejects([&] { compiled.execute(bad, {}, &stats); });
                  require(stats.bufferAllocations == 0 && stats.dispatches == 0,
                          "invalid signature touched cached storage");
                  rejects([&] {
                    compiled.execute(args, {std::numeric_limits<size_t>::max()},
                                     &stats);
                  });
                  require(stats.bufferAllocations == 0 && stats.dispatches == 0,
                          "invalid width touched cached storage");
                }
                auto result = compiled.execute(
                    args,
                    {kernel == MatmulKernel::Tiled16 ? size_t(256)
                     : kernel != MatmulKernel::Baseline
                         ? size_t(32)
                         : std::array<size_t, 4>{1, 4, 64, 256}[iteration % 4]},
                    &stats);
                expect(result, expected, m, n);
                ++calls;
                bool allocate =
                    deviceWork && (policy == MatmulBufferPolicy::FreshPerCall ||
                                   iteration == 0);
                require(stats.bufferAllocations == (allocate ? 3u : 0u) &&
                            stats.allocatedBytes == (allocate ? bytes : 0u),
                        "allocation count/bytes grew or cache was lost");
                require(stats.retainedBufferBytes ==
                            (deviceWork && policy == MatmulBufferPolicy::Reuse
                                 ? bytes
                                 : 0u),
                        "cache exceeded fixed shape budget");
                require(stats.uploadedBytes ==
                                (deviceWork ? (left + right) * 4 : 0u) &&
                            stats.readbackBytes ==
                                (deviceWork ? out * 4 : 0u) &&
                            stats.commandBuffers == size_t(deviceWork) &&
                            stats.dispatches == size_t(deviceWork),
                        "copies or dispatches changed under reuse");
                allocationCalls += stats.bufferAllocations;
                if (iteration == 0) {
                  saved = std::move(result);
                  savedExpected = expected;
                }
              }
            } // All borrowed data, signature and native resources are
              // destroyed.
            expect(saved, savedExpected, m, n);
          }
    require(calls == 4608 && owners == 144 && allocationCalls == 4752,
            "long-run coverage/footprint changed");
    std::cout << "Buffer acceptance: " << calls << " independent executions, "
              << owners << " owner lifetimes, " << allocationCalls
              << " buffer creation calls; " << metalDeviceName() << '\n';
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
