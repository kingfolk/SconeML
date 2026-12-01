#include "src/tensor/MatmulGPU.h"
#include <array>
#include <iostream>
using namespace sconeml::tensor;
void check(bool ok, const char *why) {
  if (!ok)
    throw std::runtime_error(why);
}
template <class F> void rejects(const char *message, F f) {
  try {
    f();
  } catch (const std::exception &e) {
    check(std::string(e.what()).find(message) != std::string::npos, e.what());
    return;
  }
  throw std::runtime_error("accepted invalid matmul GPU contract");
}
int main() {
  try {
    auto p = exportMatmulMetal(makeMatmulPlan(std::array<int64_t, 2>{2, 2},
                                              std::array<int64_t, 2>{2, 2}));
    std::array<size_t, 2> counts{4, 4};
    validateMatmulMetal(p, MetalElementType::F32, counts, 4);
    auto bad = p;
    bad.source += " ";
    rejects("canonical", [&] {
      validateMatmulMetal(bad, MetalElementType::F32, counts, 4);
    });
    bad = p;
    bad.layout.elementByteSize = 8;
    rejects("canonical", [&] {
      validateMatmulMetal(bad, MetalElementType::F32, counts, 4);
    });
    bad = p;
    bad.profile = "f32-ftz";
    rejects("canonical", [&] {
      validateMatmulMetal(bad, MetalElementType::F32, counts, 4);
    });
    bad = p;
    bad.entrypoint = "other";
    rejects("canonical", [&] {
      validateMatmulMetal(bad, MetalElementType::F32, counts, 4);
    });
    rejects("dtype",
            [&] { validateMatmulMetal(p, MetalElementType::I32, counts, 4); });
    rejects("lengths",
            [&] { validateMatmulMetal(p, MetalElementType::F32, counts, 3); });
    rejects("limit", [&] {
      validateMatmulMetal(p, MetalElementType::F32, counts, 4, {}, 15);
    });
    rejects("range", [&] {
      validateMatmulMetal(p, MetalElementType::F32, counts, 4,
                          {std::numeric_limits<size_t>::max()});
    });
    std::vector<float> data{1, 2, 3, 4};
    auto original = data;
    std::array<ShapedTensorF32Argument, 2> args{
        {{"a", data, {2, 2}}, {"b", data, {2, 2}}}};
    std::array<ShapedTensorF32Argument, 2> empty{
        {{"a", {}, {2, 0}}, {"b", {}, {0, 3}}}};
    MetalExecutionStats stats;
    stats.dispatches = 99;
    std::string source = "stale";
    auto zeros = runMatmulF32GPU("matmul(a,b)", empty, &source, {}, &stats);
    check(zeros.values == std::vector<float>(6) &&
              zeros.shape == std::vector<int64_t>({2, 3}) && source.empty() &&
              stats.dispatches == 0,
          "empty GPU identity or stale observations");
    std::array<detail::MetalByteInput, 2> inputs{
        std::as_bytes(std::span<const float>(data)),
        std::as_bytes(std::span<const float>(data))};
    std::array<float, 6> guarded{-99, 0, 0, 0, 0, -99};
    auto bytes = std::as_writable_bytes(std::span(guarded).subspan(1, 4));
    auto partial = inputs;
    partial[0] = partial[0].first(15);
    rejects("whole", [&] {
      detail::runMatmulMetalBytes(p, MetalElementType::F32, partial, bytes);
    });
    rejects("canonical", [&] {
      detail::runMatmulMetalBytes(bad, MetalElementType::F32, inputs, bytes);
    });
#ifdef SCONEML_EXPECT_METAL_STUB
    rejects("only available on macOS",
            [&] { runMatmulF32GPU("matmul(a,b)", args); });
#else
    if (metalIsAvailable()) {
      auto result = runMatmulF32GPU("matmul(a,b)", args, &source, {4}, &stats);
      check(result.values == std::vector<float>({7, 10, 15, 22}) &&
                data == original,
            "GPU overlap/result");
      check(stats.uploadedBytes == 32 && stats.readbackBytes == 16 &&
                stats.commandBuffers == 1 && stats.dispatches == 1,
            "GPU byte/dispatch footprint");
      detail::runMatmulMetalBytes(p, MetalElementType::F32, inputs, bytes, {4});
      check(guarded == std::array<float, 6>{-99, 7, 10, 15, 22, -99},
            "GPU output guard");
      data[0] = 2;
      std::string laterSource;
      auto later = runMatmulF32GPU("matmul(a,b)", args, &laterSource);
      check(later.values != result.values && laterSource == source,
            "value embedding/stale input");
      std::vector<float> row{1, 2, 3}, matrix(3 * 257), expected(257);
      for (size_t i = 0; i < matrix.size(); ++i)
        matrix[i] = int(i % 7) - 3;
      for (size_t col = 0; col < 257; ++col)
        for (size_t k = 0; k < 3; ++k)
          expected[col] += row[k] * matrix[k * 257 + col];
      std::array<ShapedTensorF32Argument, 2> tailArgs{
          {{"a", row, {1, 3}}, {"b", matrix, {3, 257}}}};
      for (size_t width : {1, 4, 64, 256}) {
        auto tail =
            runMatmulF32GPU("matmul(a,b)", tailArgs, nullptr, {width}, &stats);
        check(tail.values == expected && stats.dispatches == 1 &&
                  stats.readbackBytes == 257 * 4,
              "width/tail must preserve k-order and exact coverage");
      }
      data.clear();
      check(result.values == std::vector<float>({7, 10, 15, 22}),
            "GPU result ownership");
    } else
      std::cout << "SKIP matmul device contracts: no Metal GPU\n";
#endif
    std::cout << "Matmul GPU canonical metadata, typed bytes, ownership and "
                 "launch contracts passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
