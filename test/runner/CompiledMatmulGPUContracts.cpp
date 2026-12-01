#include "src/tensor/MatmulGPU.h"
#include <array>
#include <bit>
#include <iostream>
#include <type_traits>
using namespace sconeml::tensor;
namespace {
void check(bool ok, const char *why) {
  if (!ok)
    throw std::runtime_error(why);
}
template <class F> void rejects(const char *text, F action) {
  try {
    action();
  } catch (const std::exception &e) {
    check(std::string(e.what()).find(text) != std::string::npos, e.what());
    return;
  }
  throw std::runtime_error("accepted invalid compiled GPU execution");
}
auto compile() {
  std::string source = "matmul(a,b)";
  std::array<ShapedTensorArgumentSpec, 2> specs{
      {{"a", 4, {2, 2}}, {"b", 4, {2, 2}}}};
  return compileMatmulF32GPU(source, specs);
}
} // namespace
int main(int argc, char **argv) {
  try {
    static_assert(!std::is_copy_constructible_v<CompiledMatmulF32GPU>);
    static_assert(std::is_nothrow_move_constructible_v<CompiledMatmulF32GPU>);
    [[maybe_unused]] bool required =
        argc == 2 && std::string_view(argv[1]) == "--require-metal";
    std::array<ShapedTensorArgumentSpec, 2> empty{
        {{"a", 0, {2, 0}}, {"b", 0, {0, 3}}}};
    auto zero = compileMatmulF32GPU("matmul(a,b)", empty);
    std::array<ShapedTensorF32Argument, 2> noData{
        {{"a", {}, {2, 0}}, {"b", {}, {0, 3}}}};
    MetalExecutionStats stats;
    stats.dispatches = 99;
    auto identity = zero.execute(noData, {}, &stats);
    check(zero.metalSource().empty() &&
              identity.shape == std::vector<int64_t>({2, 3}) &&
              stats.dispatches == 0,
          "empty specialization");
    for (auto x : identity.values)
      check(std::bit_cast<uint32_t>(x) == 0, "positive zero");
    noData[0].shape = {0, 2};
    rejects("shape/storage", [&] { zero.execute(noData); });
    noData[0].shape = {2, 0};
    rejects("range", [&] {
      zero.execute(noData, {std::numeric_limits<size_t>::max()});
    });
    empty[0].shape = {0, 2};
    rejects("contracting", [&] { compileMatmulF32GPU("matmul(a,b)", empty); });
#ifdef SCONEML_EXPECT_METAL_STUB
    rejects("only available on macOS", [&] { compile(); });
#else
    if (!metalIsAvailable()) {
      if (required)
        throw std::runtime_error("real Metal required for compiled contracts");
      std::cout << "SKIP compiled GPU device contracts: no Metal GPU\n";
      return 0;
    }
    auto compiled = compile();
    auto source = compiled.metalSource();
    std::vector<float> a{1, 2, 3, 4}, b{5, 6, 7, 8};
    std::array<ShapedTensorF32Argument, 2> args{
        {{"b", b, {2, 2}}, {"a", a, {2, 2}}}};
    auto first = compiled.execute(args, {4}, &stats);
    check(first.values == std::vector<float>({19, 22, 43, 50}) &&
              stats.uploadedBytes == 32 && stats.readbackBytes == 16 &&
              stats.commandBuffers == 1 && stats.dispatches == 1 &&
              stats.bufferAllocations == 3 && stats.allocatedBytes == 48 &&
              stats.retainedBufferBytes == 0,
          "binding order or footprint");
    a = {2, 0, 0, 2};
    args[1].values = a;
    check(compiled.execute(args).values == std::vector<float>({10, 12, 14, 16}),
          "stale data");
    a[0] = 3;
    check(compiled.execute(args).values == std::vector<float>({15, 18, 14, 16}),
          "changed data");
    auto bad = args;
    bad[1].shape = {1, 4};
    stats.dispatches = 99;
    rejects("shape/storage", [&] { compiled.execute(bad, {}, &stats); });
    check(stats.dispatches == 0, "stale statistics on error");
    bad = args;
    bad[1].values = std::span(a).first(3);
    rejects("shape/storage", [&] { compiled.execute(bad); });
    bad = args;
    bad[1].name = "b";
    rejects("duplicate", [&] { compiled.execute(bad); });
    bad = args;
    bad[1].name = "c";
    rejects("unknown", [&] { compiled.execute(bad); });
    rejects("two bindings",
            [&] { compiled.execute(std::span(args).first(1)); });
    rejects("range", [&] {
      compiled.execute(args, {std::numeric_limits<size_t>::max()});
    });
    rejects("range", [&] { compiled.execute(args, {65536}); });
    check(compiled.execute(args).values[0] == 15,
          "failed call poisoned object");
    auto moved = std::move(compiled);
    rejects("moved-from", [&] { compiled.execute(args); });
    rejects("moved-from", [&] { compiled.metalSource(); });
    auto replacement = compile();
    replacement = std::move(moved);
    rejects("moved-from", [&] { moved.execute(args); });
    check(replacement.metalSource() == source &&
              replacement.execute(args).values[0] == 15,
          "move ownership");
    args[0].values = a;
    check(replacement.execute(args).values == std::vector<float>({9, 0, 0, 4}),
          "overlap");
    a.clear();
    b.clear();
    args = {};
    check(first.values == std::vector<float>({19, 22, 43, 50}), "owned result");
    for (int i = 0; i < 8; ++i) {
      auto owner = compile();
    }
#endif
    std::cout << "Compiled GPU signature, changed data, moves, launch "
                 "validation and lifetime passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
