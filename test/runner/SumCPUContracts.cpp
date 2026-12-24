#include "src/tensor/CPUKernelCache.h"
#include "src/tensor/Sum.h"
#include "test/runner/TestSpec.h"
#include <array>
#include <atomic>
#include <iostream>
#include <limits>
#include <thread>
using namespace sconeml::tensor;
using namespace sconeml::test;
namespace {
template <typename F> void rejects(const char *message, F action) {
  try {
    action();
  } catch (const std::exception &e) {
    require(std::string(e.what()).find(message) != std::string::npos, e.what());
    return;
  }
  throw std::runtime_error("accepted invalid sum contract");
}
void kernelCache() {
  constexpr size_t limit = detail::MaxCachedCPUKernels;
  std::atomic<size_t> compiled = 0;
  auto get = [&](size_t i) {
    const auto value = *detail::cachedCPU<size_t>(
        "kernel " + std::to_string(i), [&] { return ++compiled, i; });
    require(value == i, "a kernel of another key");
  };
  for (size_t i = 0; i < limit; ++i)
    get(i);
  for (size_t i = 0; i < limit; ++i)
    get(i);
  require(compiled == limit, "a kept kernel was compiled again");
  get(0);
  get(limit); // replaces 1, the least recently used
  get(0);
  get(2);
  require(compiled == limit + 1, "the wrong kernel was replaced");
  get(1);
  require(compiled == limit + 2, "a replaced kernel is still there");
  rejects("cannot compile", [&] {
    detail::cachedCPU<size_t>("failure", []() -> size_t {
      throw std::runtime_error("cannot compile");
    });
  });
  require(*detail::cachedCPU<size_t>("failure", [] { return size_t(7); }) == 7,
          "a failure was kept");
  // More keys than places, so threads also replace kernels that others use.
  std::vector<std::thread> threads;
  std::atomic<bool> failed = false;
  for (size_t t = 0; t < 8; ++t)
    threads.emplace_back([&, t] {
      try {
        for (size_t i = 0; i < 4000; ++i)
          get((i * (t + 1)) % (limit + 40));
      } catch (...) {
        failed = true;
      }
    });
  for (auto &thread : threads)
    thread.join();
  require(!failed, "threads that share the cache");
  // Lists and names that only differ in their borders have different keys.
  std::string left, right;
  detail::appendKey(left, std::vector{1, 23});
  detail::appendKey(right, std::vector{12, 3});
  require(left != right, "keys of lists");
  auto spec = [](std::string name, std::vector<int64_t> shape) {
    std::string key;
    const std::array specs{ShapedTensorArgumentSpec{name, 6, shape}};
    detail::appendKey(key, std::span<const ShapedTensorArgumentSpec>(specs));
    return key;
  };
  require(spec("a", {2, 3}) != spec("a", {3, 2}) &&
              spec("a", {6}) != spec("a1", {6}),
          "keys of arguments");
}
} // namespace
int main(int argc, char **argv) {
  try {
    require(argc == 3, "sum and composition fixtures required");
    kernelCache();
    auto test = readCase(argv[1], "rows");
    auto data = test.runs[0].arguments->at(0).values;
    auto original = data;
    std::array<ShapedTensorArgument, 1> args{{{"a", data, {2, 3}}}};
    std::string ir, changedIR;
    auto first = runSumI32CPU(test.program, args, &ir);
    Number expected;
    for (const auto &a : test.assertions.at("cpu"))
      if (a.kind == "result")
        expected = parseNumber(a.value);
    require(Number{true, first.values} == expected && data == original,
            "direct sum ABI/input preservation");
    data[0] = 99;
    auto later = runSumI32CPU(test.program, args, &changedIR);
    require(later.values != first.values && ir == changedIR,
            "sum IR embedded values or output aliases");
    data.clear();
    args[0].shape = {99};
    require(Number{true, first.values} == expected &&
                first.shape == std::vector<int64_t>({2}),
            "sum output ownership/lifetime");
    auto zeroCase = readCase(argv[1], "empty-0");
    std::array<ShapedTensorArgument, 1> empty{{{"a", {}, {0}}}};
    ir = "stale";
    auto zero = runSumI32CPU(zeroCase.program, empty, &ir);
    require(zero.shape.empty() && zero.values == std::vector<int32_t>{0} &&
                ir.empty(),
            "rank-0 empty identity");
    auto composition = readCase(argv[2], "overlap-i32");
    auto shared = composition.runs.front().arguments->front().values;
    const auto unchanged = shared;
    std::array<ShapedTensorArgument, 2> overlap{
        {{"a", shared, {2, 3}},
         {"b", std::span<const int32_t>(shared).subspan(1, 3), {3}}}};
    auto composed = runSumI32CPU(composition.program, overlap);
    Number composedExpected;
    for (const auto &a : composition.assertions.at("cpu"))
      if (a.kind == "result")
        composedExpected = parseNumber(a.value);
    require(Number{true, composed.values} == composedExpected &&
                shared == unchanged,
            "materialized map/sum overlapping inputs");
    shared.clear();
    require(Number{true, composed.values} == composedExpected,
            "map/sum result lifetime");
    auto plan = makeSumPlan(std::array<int64_t, 2>{2, 3}, 1);
    auto bad = plan;
    bad.inputStride = 3;
    rejects("metadata", [&] { validateSumPlan(bad); });
    bad = plan;
    bad.outputCount = 99;
    rejects("metadata", [&] { validateSumPlan(bad); });
    rejects("u32",
            [&] { makeSumPlan(std::array<int64_t, 2>{65536, 65536}, {}); });
    rejects("outside", [&] { makeSumPlan(std::array<int64_t, 2>{2, 3}, -1); });
    rejects("u32", [&] {
      makeSumPlan(
          std::array<int64_t, 2>{
              0,
              static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) + 1},
          {});
    });
    rejects("scratch", [&] {
      makeSumPlan(std::array<int64_t, 1>{std::numeric_limits<uint32_t>::max()},
                  {});
    });
    mlir::MLIRContext context;
    auto module = mlir::OwningOpRef<mlir::ModuleOp>(
        mlir::ModuleOp::create(mlir::UnknownLoc::get(&context)));
    auto nested = mlir::ModuleOp::create(mlir::UnknownLoc::get(&context));
    module->getBody()->push_back(nested);
    rejects("raw IR is unsupported",
            [&] { buildSumCPU(*module, plan, false); });
    require(parseShape("[]", true).empty(), "sum scalar shape parser");
    rejects("shape assertion", [&] { parseShape("[]"); });
    std::cout
        << "Sum CPU ABI, ownership, scalar/empty and plan contracts passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
