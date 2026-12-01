#include "src/tensor/MatmulGPU.h"
#include <array>
#include <bit>
#include <iostream>
using namespace sconeml::tensor;
namespace {
void check(bool ok, const char *why) {
  if (!ok)
    throw std::runtime_error(why);
}
template <class F> void rejects(const char *text, F f) {
  try {
    f();
  } catch (const std::exception &e) {
    check(std::string(e.what()).find(text) != std::string::npos, e.what());
    return;
  }
  throw std::runtime_error("accepted invalid buffer reuse call");
}
} // namespace
int main(int argc, char **argv) {
  try {
    [[maybe_unused]] bool required =
        argc == 2 && std::string_view(argv[1]) == "--require-metal";
    std::array<ShapedTensorArgumentSpec, 2> specs{
        {{"a", 4, {2, 2}}, {"b", 4, {2, 2}}}};
    rejects("buffer policy", [&] {
      compileMatmulF32GPU("matmul(a,b)", specs,
                          static_cast<MatmulBufferPolicy>(99));
    });
    for (auto policy :
         {MatmulBufferPolicy::FreshPerCall, MatmulBufferPolicy::Reuse}) {
      std::array<ShapedTensorArgumentSpec, 2> empty{
          {{"a", 0, {2, 0}}, {"b", 0, {0, 3}}}};
      auto identity = compileMatmulF32GPU("matmul(a,b)", empty, policy);
      std::array<ShapedTensorF32Argument, 2> noData{
          {{"a", {}, {2, 0}}, {"b", {}, {0, 3}}}};
      MetalExecutionStats stats;
      stats.bufferAllocations = 99;
      stats.retainedBufferBytes = 99;
      auto r = identity.execute(noData, {}, &stats);
      check(r.values.size() == 6 && stats.bufferAllocations == 0 &&
                stats.retainedBufferBytes == 0,
            "host identity allocated device buffers");
      for (auto x : r.values)
        check(std::bit_cast<uint32_t>(x) == 0, "identity positive zero");
    }
#ifdef SCONEML_EXPECT_METAL_STUB
    for (auto policy :
         {MatmulBufferPolicy::FreshPerCall, MatmulBufferPolicy::Reuse})
      rejects("only available on macOS",
              [&] { compileMatmulF32GPU("matmul(a,b)", specs, policy); });
#else
    if (!metalIsAvailable()) {
      check(!required, "real Metal required for buffer contracts");
      std::cout << "SKIP device buffer contracts: no Metal GPU\n";
      return 0;
    }
    std::vector<float> data{1, 2, 3, 4};
    std::array<ShapedTensorF32Argument, 2> args{
        {{"a", data, {2, 2}}, {"b", data, {2, 2}}}};
    auto reused =
        compileMatmulF32GPU("matmul(a,b)", specs, MatmulBufferPolicy::Reuse);
    MetalExecutionStats stats;
    rejects("range", [&] { reused.execute(args, {65536}, &stats); });
    check(stats.bufferAllocations == 0 && stats.dispatches == 0,
          "invalid first launch allocated buffers");
    auto first = reused.execute(args, {}, &stats);
    check(first.values == std::vector<float>({7, 10, 15, 22}) &&
              stats.bufferAllocations == 3 && stats.allocatedBytes == 48 &&
              stats.retainedBufferBytes == 48,
          "first use must allocate exactly three buffers");
    data[0] = 2;
    auto next = reused.execute(args, {4}, &stats);
    check(next.values == std::vector<float>({10, 12, 18, 22}) &&
              stats.bufferAllocations == 0 && stats.allocatedBytes == 0 &&
              stats.retainedBufferBytes == 48 && stats.uploadedBytes == 32 &&
              stats.readbackBytes == 16,
          "warm reuse must copy new values without allocation");
    auto bad = args;
    bad[0].shape = {1, 4};
    rejects("shape/storage", [&] { reused.execute(bad, {}, &stats); });
    rejects("range", [&] { reused.execute(args, {65536}, &stats); });
    check(reused.execute(args, {}, &stats).values == next.values &&
              stats.bufferAllocations == 0,
          "rejected call discarded valid cache");
    auto moved = std::move(reused);
    rejects("moved-from", [&] { reused.execute(args); });
    auto replacement =
        compileMatmulF32GPU("matmul(a,b)", specs, MatmulBufferPolicy::Reuse);
    replacement.execute(args);
    replacement = std::move(moved);
    check(replacement.execute(args, {}, &stats).values == next.values &&
              stats.bufferAllocations == 0 && stats.retainedBufferBytes == 48,
          "move did not transfer buffer ownership");
    auto fresh = compileMatmulF32GPU("matmul(a,b)", specs,
                                     MatmulBufferPolicy::FreshPerCall);
    for (int i = 0; i < 2; ++i) {
      check(fresh.execute(args, {}, &stats).values == next.values &&
                stats.bufferAllocations == 3 && stats.allocatedBytes == 48 &&
                stats.retainedBufferBytes == 0,
            "fresh policy retained buffers");
    }
    check(first.values == std::vector<float>({7, 10, 15, 22}),
          "later call overwrote owned result");
#endif
    std::cout << "Matmul fresh/reused buffer allocation, updated data, moves, "
                 "rejection and stub contracts passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
