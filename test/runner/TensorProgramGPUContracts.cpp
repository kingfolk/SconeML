#include "src/tensor/TensorProgramGPU.h"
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
  throw std::runtime_error("invalid request accepted");
}
int main(int argc, char **argv) {
  try {
    bool required = argc == 2 && std::string_view(argv[1]) == "--require-metal";
    std::vector<float> x{1, 2, 3, 4, 5, 6},
        w{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, b{1, 2, 3, 4};
    std::array<ShapedTensorF32Argument, 3> args{
        {{"x", x, {2, 3}}, {"w", w, {3, 4}}, {"b", b, {4}}}};
    const std::string source = "let y=matmul(x,w)+b in sum(y,axis=1)";
    TensorProgramMetalStatistics stats;
    std::vector<float> empty;
    std::array<ShapedTensorF32Argument, 2> e{
        {{"a", empty, {2, 0}}, {"b", empty, {0, 3}}}};
    require(runTensorProgramF32GPU("matmul(a,b)", e).values ==
                std::vector<float>(6, 0),
            "host K0 identity");
    std::array<ShapedTensorF32Argument, 1> zero{{{"a", empty, {0, 3}}}};
    require(
        runTensorProgramF32GPU("sum(a)", zero, MatmulKernel::Baseline, &stats)
                    .values == std::vector<float>{0} &&
            stats.stages.size() == 1 && stats.stages[0].metal.dispatches == 0,
        "host sum identity");
    rejects([&] {
      runTensorProgramF32GPU("a", zero, static_cast<MatmulKernel>(99));
    });
    stats.stages.push_back({99, {}});
    auto bad = args;
    bad[0].shape = {3, 2};
    rejects([&] {
      runTensorProgramF32GPU(source, bad, MatmulKernel::Baseline, &stats);
    });
    require(stats.stages.empty(), "failed validation stale statistics");
#ifdef SCONEML_EXPECT_METAL_STUB
    require(!metalIsAvailable(), "explicit stub must report no GPU");
#endif
    if (!metalIsAvailable()) {
      require(!required, "real Metal required");
      rejects([&] { runTensorProgramF32GPU(source, args); });
      rejects([&] { runTensorProgramF32GPU("matmul(a,b)+1", e); });
      std::cout << "Explicit unavailable-device failures, host identities and "
                   "validation passed\n";
      return 0;
    }
    size_t calls = 0;
    for (auto kernel : {MatmulKernel::Baseline, MatmulKernel::Tiled16,
                        MatmulKernel::Blocked, MatmulKernel::Auto}) {
      auto r = runTensorProgramF32GPU(source, args, kernel, &stats);
      ++calls;
      require(r.shape == std::vector<int64_t>{2} &&
                  r.values == std::vector<float>{198, 432},
              "independent composed result");
      size_t up = 0, read = 0, dispatch = 0, commands = 0;
      for (const auto &stage : stats.stages) {
        up += stage.metal.uploadedBytes;
        read += stage.metal.readbackBytes;
        dispatch += stage.metal.dispatches;
        commands += stage.metal.commandBuffers;
      }
      require(stats.stages.size() == 3 && up == 152 && read == 72 &&
                  dispatch == 3 && commands == 3,
              "materialized three-stage footprint");
      auto original = x;
      std::fill(x.begin(), x.end(), 0);
      require(runTensorProgramF32GPU(source, args, kernel).values ==
                  std::vector<float>{10, 10},
              "updated data");
      ++calls;
      std::copy(original.begin(), original.end(), x.begin());
      require(r.values == std::vector<float>{198, 432},
              "owning output after new execution");
      require(runTensorProgramF32GPU("sum(matmul(a,b)+1,axis=1)", e, kernel)
                      .values == std::vector<float>{3, 3},
              "K0 then real GPU map/sum");
      ++calls;
    }
    std::array<ShapedTensorF32Argument, 1> a{{{"a", b, {4}}}};
    require(runTensorProgramF32GPU("let y=a*a in sum(y+y)", a).values ==
                std::vector<float>{60},
            "shared consumer");
    ++calls;
    require(runTensorProgramF32GPU("sum(a)+0.5", a).values ==
                std::vector<float>{10.5},
            "scalar map");
    ++calls;
    std::vector<int32_t> ints{INT32_MAX, 1};
    std::array<ShapedTensorArgument, 1> ia{{{"a", ints, {2}}}};
    require(runTensorProgramI32GPU("sum(a+1)", ia).values ==
                std::vector<int32_t>{INT32_MIN + 2},
            "i32 wrap composition");
    ++calls;
    std::cout << "Metal tensor program: " << calls
              << " independent composed executions; " << metalDeviceName()
              << '\n';
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
