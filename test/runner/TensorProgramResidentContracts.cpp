#include "src/tensor/TensorProgramResidentExecution.h"
#include <algorithm>
#include <array>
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
  throw std::runtime_error("invalid resident request accepted");
}
int main(int argc, char **argv) {
  try {
    bool required = argc == 2 && std::string_view(argv[1]) == "--require-metal";
    std::vector<float> x{1, 2, 3, 4, 5, 6},
        w{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, b{1, 2, 3, 4}, empty;
    std::array<ShapedTensorF32Argument, 3> args{
        {{"b", b, {4}}, {"x", x, {2, 3}}, {"w", w, {3, 4}}}};
    const std::string source = "let y=matmul(x,w)+b in sum(y,axis=1)";
    TensorProgramResidentStatistics stats;
    std::array<ShapedTensorF32Argument, 2> e{
        {{"a", empty, {2, 0}}, {"b", empty, {0, 3}}}};
    require(runTensorProgramF32ResidentGPU("matmul(a,b)", e,
                                           MatmulKernel::Baseline, &stats)
                        .values == std::vector<float>(6, 0) &&
                stats.metal.commandBuffers == 0,
            "host identity without Metal");
    auto bad = args;
    bad[0].shape = {2, 2};
    stats.metal.commandBuffers = 99;
    rejects([&] {
      runTensorProgramF32ResidentGPU(source, bad, MatmulKernel::Baseline,
                                     &stats);
    });
    require(stats.metal.commandBuffers == 0,
            "failed validation stale statistics");
#ifdef SCONEML_EXPECT_RESIDENT_STUB
    require(!residentTensorMetalIsAvailable(),
            "explicit resident stub availability");
#endif
    if (!residentTensorMetalIsAvailable()) {
      require(!required, "real resident Metal required");
      rejects([&] { runTensorProgramF32ResidentGPU(source, args); });
      rejects([&] {
        runTensorProgramF32ResidentGPU("sum(matmul(a,b)+1,axis=1)", e);
      });
      std::cout << "Resident stub host identities, whole-signature validation "
                   "and no-fallback failures passed\n";
      return 0;
    }
    size_t calls = 0;
    for (auto kernel : {MatmulKernel::Baseline, MatmulKernel::Tiled16,
                        MatmulKernel::Blocked, MatmulKernel::Auto}) {
      auto specs = std::array<ShapedTensorArgumentSpec, 3>{
          {{"x", 6, {2, 3}}, {"w", 12, {3, 4}}, {"b", 4, {4}}}};
      auto plan = planTensorProgramResident(prepareTensorProgram(source, specs),
                                            kernel);
      for (int iteration = 0; iteration < 8; ++iteration) {
        std::fill(x.begin(), x.end(), float(iteration));
        auto r = executeTensorProgramF32ResidentGPU(plan, args, &stats);
        ++calls;
        // Sum column totals of w is78; bias sum10. Each row is78*x+10.
        require(r.shape == std::vector<int64_t>{2} &&
                    r.values ==
                        std::vector<float>(2, float(78 * iteration + 10)),
                "updated resident independent result");
        require(stats.metal.uploadedBytes == 88 &&
                    stats.metal.readbackBytes == 8 &&
                    stats.metal.commandBuffers == 1 &&
                    stats.metal.dispatches == 3 &&
                    stats.metal.bufferAllocations == 6 &&
                    stats.metal.allocatedBytes == 160 &&
                    stats.metal.retainedBufferBytes == 0,
                "actual resident copy/allocation/command footprint");
        if (iteration == 0) {
          auto saved = r;
          auto again = executeTensorProgramF32ResidentGPU(plan, args);
          ++calls;
          require(saved.values == r.values && again.values == r.values,
                  "independent owning results");
        }
      }
      auto z = runTensorProgramF32ResidentGPU("sum(matmul(a,b)+1,axis=1)", e,
                                              kernel, &stats);
      ++calls;
      require(z.values == std::vector<float>{3, 3} &&
                  stats.zeroInitializations == 1 &&
                  stats.constantUploadBytes == 4 &&
                  stats.metal.uploadedBytes == 4 &&
                  stats.metal.readbackBytes == 8 &&
                  stats.metal.dispatches == 2 &&
                  stats.metal.commandBuffers == 1,
              "zero initialized private producer and scalar constant");
    }
    std::vector<float> a(514);
    for (size_t i = 0; i < a.size(); ++i)
      a[i] = int(i % 7) - 3;
    std::array<ShapedTensorF32Argument, 1> aa{{{"a", a, {2, 257}}}};
    std::vector<float> expected;
    for (size_t row = 0; row < 2; ++row) {
      int64_t sum = 0;
      for (size_t j = 0; j < 257; ++j)
        sum += int64_t(a[row * 257 + j]);
      expected.push_back(float(sum));
    }
    require(
        runTensorProgramF32ResidentGPU("sum(a,axis=1)", aa,
                                       MatmulKernel::Baseline, &stats)
                    .values == expected &&
            stats.metal.dispatches == 2 && stats.metal.commandBuffers == 1 &&
            stats.metal.readbackBytes == 8 && stats.metal.uploadedBytes == 2056,
        "resident multi-pass reduction");
    ++calls;
    std::array<ShapedTensorF32Argument, 1> bb{{{"a", b, {4}}}};
    require(
        runTensorProgramF32ResidentGPU("let y=a*a in sum(y+y)", bb).values ==
            std::vector<float>{60},
        "shared fan-out");
    ++calls;
    require(runTensorProgramF32ResidentGPU("let y=a*a in a", bb,
                                           MatmulKernel::Baseline, &stats)
                        .values == b &&
                stats.metal.dispatches == 1 && stats.metal.readbackBytes == 0,
            "strict unused computation and direct host result");
    ++calls;
    require(runTensorProgramF32ResidentGPU("let y=a*a in 2", bb,
                                           MatmulKernel::Baseline, &stats)
                        .values == std::vector<float>{2} &&
                stats.metal.readbackBytes == 0,
            "direct constant after strict computation");
    ++calls;
    std::vector<int32_t> ints{INT32_MAX, 1};
    std::array<ShapedTensorArgument, 1> ia{{{"a", ints, {2}}}};
    require(runTensorProgramI32ResidentGPU("sum(a+1)", ia).values ==
                std::vector<int32_t>{INT32_MIN + 2},
            "resident i32 wrap tree");
    ++calls;
    auto plan = planTensorProgramResident(prepareTensorProgram(
        "sum(a)", std::array<ShapedTensorArgumentSpec, 1>{{{"a", 4, {4}}}}));
    auto moved = std::move(plan);
    rejects([&] { executeTensorProgramF32ResidentGPU(plan, bb); });
    std::cout << "Resident Metal: " << calls
              << " independent executions; input/final copies and private "
                 "intermediates checked; "
              << metalDeviceName() << '\n';
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
