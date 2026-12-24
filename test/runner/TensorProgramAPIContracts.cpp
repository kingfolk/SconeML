#include "src/tensor/TensorProgramAPI.h"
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
  throw std::runtime_error("invalid public API request accepted");
}
int main(int argc, char **argv) {
  try {
    bool required = argc == 2 && std::string_view(argv[1]) == "--require-metal";
    std::vector<float> x{1, 2, 3, 4, 5, 6},
        w{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, b{1, 2, 3, 4}, empty;
    std::array<ShapedTensorF32Argument, 3> args{
        {{"x", x, {2, 3}}, {"w", w, {3, 4}}, {"b", b, {4}}}};
    const std::string source = "let y=matmul(x,w)+b in sum(y+b,axis=1)";
    TensorProgramRunStatistics stats;
    auto cpu = runTensorProgramF32(source, args, {}, &stats);
    std::array<ShapedTensorArgumentSpec, 3> signature{
        {{"x", 6, {2, 3}}, {"w", 12, {3, 4}}, {"b", 4, {4}}}};
    auto prepared = prepareTensorProgram(source, signature);
    require(executeTensorProgramF32(prepared, args).values == cpu.values,
            "prepared and source CPU execution share dispatch");
    require(cpu.values == std::vector<float>{208, 442} && !stats.metal,
            "CPU default result and explicit missing Metal statistics");
    for (auto options :
         {TensorProgramRunOptions{static_cast<TensorProgramBackend>(99)},
          TensorProgramRunOptions{TensorProgramBackend::CPU,
                                  MatmulKernel::Tiled16},
          TensorProgramRunOptions{TensorProgramBackend::CPU,
                                  MatmulKernel::Blocked},
          TensorProgramRunOptions{TensorProgramBackend::MetalResident,
                                  static_cast<MatmulKernel>(99)}}) {
      stats.metal = MetalExecutionStats{};
      rejects([&] { runTensorProgramF32(source, args, options, &stats); });
      require(!stats.metal, "failed public API options clear statistics");
    }
    std::vector<int32_t> a{INT32_MAX, 1};
    std::array<ShapedTensorArgument, 1> ia{{{"a", a, {2}}}};
    require(runTensorProgramI32("sum(a+1)", ia).values ==
                std::vector<int32_t>{INT32_MIN + 2},
            "public i32 CPU wrap");
    rejects([&] {
      runTensorProgramI32(
          "a", ia,
          {TensorProgramBackend::MetalOptimized, MatmulKernel::Tiled16});
    });
    std::array<ShapedTensorF32Argument, 2> e{
        {{"a", empty, {2, 0}}, {"b", empty, {0, 3}}}};
    for (auto backend : {TensorProgramBackend::MetalMaterialized,
                         TensorProgramBackend::MetalResident,
                         TensorProgramBackend::MetalOptimized})
      require(runTensorProgramF32("matmul(a,b)", e, {backend}, &stats).values ==
                      std::vector<float>(6, 0) &&
                  stats.metal && stats.metal->commandBuffers == 0,
              "explicit GPU host-only identities");
    if (!residentTensorMetalIsAvailable()) {
      require(!required, "real public API Metal required");
      for (auto backend : {TensorProgramBackend::MetalMaterialized,
                           TensorProgramBackend::MetalResident,
                           TensorProgramBackend::MetalOptimized})
        rejects([&] { runTensorProgramF32(source, args, {backend}); });
      std::cout << "Public CPU/default/options/identity contracts; required "
                   "GPU unavailable explicitly\n";
      return 0;
    }
    for (auto backend : {TensorProgramBackend::MetalMaterialized,
                         TensorProgramBackend::MetalResident,
                         TensorProgramBackend::MetalOptimized})
      for (auto kernel : {MatmulKernel::Baseline, MatmulKernel::Tiled16,
                          MatmulKernel::Blocked, MatmulKernel::Auto}) {
        auto r = runTensorProgramF32(source, args, {backend, kernel}, &stats);
        require(
            executeTensorProgramF32(prepared, args, {backend, kernel}).values ==
                r.values,
            "prepared and source GPU execution share dispatch");
        require(r.values == cpu.values && r.shape == std::vector<int64_t>{2},
                "independent public backend result");
        bool materialized = backend == TensorProgramBackend::MetalMaterialized;
        bool optimized = backend == TensorProgramBackend::MetalOptimized;
        require(stats.metal &&
                    stats.metal->uploadedBytes == (materialized ? 200u : 88u) &&
                    stats.metal->readbackBytes == (materialized ? 104u : 8u) &&
                    stats.metal->commandBuffers == (materialized ? 4u : 1u) &&
                    stats.metal->dispatches == (optimized ? 2u : 4u),
                "public backend resource reporting");
        require(stats.allocationCountersComplete != materialized &&
                    bool(stats.constantUploadBytes) != materialized,
                "unknown partial counters remain explicit");
      }
    std::cout << "Unified explicit CPU/Metal/resident/optimized API, kernel, "
                 "data and statistics contracts passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
