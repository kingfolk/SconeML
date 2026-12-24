#include "src/tensor/TensorProgramResidentExecution.h"
#include <algorithm>
#include <array>
#include <bit>
#include <iostream>
using namespace sconeml::tensor;
void require(bool b, const char *s) {
  if (!b)
    throw std::runtime_error(s);
}
template <class F> void rejects(F f) {
  try {
    f();
  } catch (const std::exception &) {
    return;
  }
  throw std::runtime_error("invalid optimized request accepted");
}
int main(int argc, char **argv) {
  try {
    bool required = argc == 2 && std::string_view(argv[1]) == "--require-metal";
    std::vector<float> x{1, 2, 3, 4, 5, 6},
        w{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, b{1, 2, 3, 4}, empty;
    std::array<ShapedTensorF32Argument, 3> args{
        {{"x", x, {2, 3}}, {"w", w, {3, 4}}, {"b", b, {4}}}};
    std::array<ShapedTensorArgumentSpec, 3> specs{
        {{"x", 6, {2, 3}}, {"w", 12, {3, 4}}, {"b", 4, {4}}}};
    const std::string source = "let y=matmul(x,w)+b in sum(y+b,axis=1)";
    std::array<ShapedTensorF32Argument, 2> e{
        {{"a", empty, {2, 0}}, {"b", empty, {0, 3}}}};
    require(runTensorProgramF32OptimizedGPU("matmul(a,b)", e).values ==
                std::vector<float>(6, 0),
            "optimized host K0 identity");
    TensorProgramResidentStatistics stats;
    stats.metal.commandBuffers = 99;
    rejects([&] {
      runTensorProgramF32OptimizedGPU("unknown", args, {},
                                      MatmulKernel::Baseline, &stats);
    });
    require(stats.metal.commandBuffers == 0,
            "invalid optimized source clears statistics");
#ifdef SCONEML_EXPECT_RESIDENT_STUB
    require(!residentTensorMetalIsAvailable(),
            "optimized stub reports device absent");
#endif
    if (!residentTensorMetalIsAvailable()) {
      require(!required, "real optimized Metal required");
      rejects([&] { runTensorProgramF32OptimizedGPU(source, args); });
      std::cout << "Optimized explicit stub identity/validation/no-fallback "
                   "contracts passed\n";
      return 0;
    }
    size_t calls = 0;
    ShapedTensorF32Result saved;
    for (auto kernel : {MatmulKernel::Baseline, MatmulKernel::Tiled16,
                        MatmulKernel::Blocked, MatmulKernel::Auto})
      for (auto options : {ResidentOptimizationOptions{false, false},
                           {true, false},
                           {false, true},
                           {true, true}}) {
        auto plan = optimizeTensorProgramResident(
            planTensorProgramResident(prepareTensorProgram(source, specs),
                                      kernel),
            options);
        saved = executeTensorProgramF32ResidentGPU(plan, args, &stats);
        ++calls;
        require(saved.values == std::vector<float>{208, 442} &&
                    saved.shape == std::vector<int64_t>{2},
                "independent two-bias epilogue");
        const bool fuse = options.fuseMaps, reuse = options.reuseTemporaries;
        require(stats.metal.commandBuffers == 1 &&
                    stats.metal.dispatches == (fuse ? 2u : 4u) &&
                    stats.metal.bufferAllocations == (fuse    ? 5u
                                                      : reuse ? 6u
                                                              : 7u) &&
                    stats.metal.allocatedBytes == (fuse    ? 128u
                                                   : reuse ? 160u
                                                           : 192u) &&
                    stats.metal.uploadedBytes == 88 &&
                    stats.metal.readbackBytes == 8,
                "actual optimized compute/allocation/copy footprint");
        auto original = x;
        std::fill(x.begin(), x.end(), 0);
        require(executeTensorProgramF32ResidentGPU(plan, args).values ==
                    std::vector<float>{20, 20},
                "updated optimized values");
        ++calls;
        std::copy(original.begin(), original.end(), x.begin());
        auto alias = args;
        alias[2].values = std::span<const float>(x).first(4);
        require(executeTensorProgramF32ResidentGPU(plan, alias).values ==
                    std::vector<float>{208, 442},
                "aliased read-only arguments");
        ++calls;
      }
    require(saved.values == std::vector<float>{208, 442},
            "saved result after all plan lifetimes");
    std::vector<float> a{1, 2, 3, 4}, c{5, 6, 7, 8};
    std::array<ShapedTensorF32Argument, 2> ac{{{"a", a, {4}}, {"b", c, {4}}}};
    require(runTensorProgramF32OptimizedGPU("let y=a*a in let z=y+b in z+y", ac)
                    .values == std::vector<float>{7, 14, 25, 40},
            "shared producer not duplicated");
    ++calls;
    require(runTensorProgramF32OptimizedGPU("(a+b)*b", ac, {},
                                            MatmulKernel::Baseline, &stats)
                        .values == std::vector<float>{30, 48, 70, 96} &&
                stats.metal.dispatches == 1,
            "grouping is preserved in one fused map");
    ++calls;
    std::vector<float> f1{std::bit_cast<float>(0x3f800001u)},
        f2{std::bit_cast<float>(0x3f7ffffeu)}, f3{-1};
    std::array<ShapedTensorF32Argument, 3> f{
        {{"a", f1, {1}}, {"b", f2, {1}}, {"c", f3, {1}}}};
    auto nofma = runTensorProgramF32OptimizedGPU(
        "a*b+c", f, {}, MatmulKernel::Baseline, &stats);
    ++calls;
    require(std::bit_cast<uint32_t>(nofma.values[0]) == 0 &&
                stats.metal.dispatches == 1,
            "fused map retains separate rounding, no FMA");
    f1[0] = std::bit_cast<float>(0x00800000u);
    f2[0] = std::bit_cast<float>(0x3f7fffffu);
    f3[0] = std::bit_cast<float>(0x00800000u);
    require(std::bit_cast<uint32_t>(
                runTensorProgramF32OptimizedGPU("a*b+c", f).values[0]) ==
                0x00800000u,
            "pre-round product FTZ inside fused map");
    ++calls;
    f1[0] = std::bit_cast<float>(0x80000001u);
    f2[0] = 1;
    f3[0] = std::bit_cast<float>(0x80000000u);
    require(std::bit_cast<uint32_t>(
                runTensorProgramF32OptimizedGPU("a*b+c", f).values[0]) ==
                0x80000000u,
            "signed zero at fused boundaries");
    ++calls;
    std::vector<int32_t> ia{INT32_MAX, INT32_MIN}, ib{1, -1};
    std::array<ShapedTensorArgument, 2> ii{{{"a", ia, {2}}, {"b", ib, {2}}}};
    require(runTensorProgramI32OptimizedGPU("let y=a+b in y+b", ii).values ==
                std::vector<int32_t>{INT32_MIN + 1, INT32_MAX - 1},
            "fused i32 wrap");
    ++calls;
    std::cout
        << "Optimized Metal: " << calls
        << " independent calls across policies/kernels/aliases/FTZ/sharing; "
        << metalDeviceName() << '\n';
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
