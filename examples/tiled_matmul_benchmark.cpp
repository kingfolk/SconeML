#include "src/tensor/MatmulGPU.h"
#include <array>
#include <charconv>
#include <chrono>
#include <iomanip>
#include <iostream>
using namespace sconeml::tensor;
namespace {
using Clock = std::chrono::steady_clock;
struct Workload {
  const char *name;
  int m, k, n;
};
} // namespace
int main(int argc, char **argv) {
  try {
    int samples = 7;
    if (argc != 1) {
      if (argc != 3 || std::string_view(argv[1]) != "--samples")
        throw std::invalid_argument(
            "usage: tiled_matmul_benchmark [--samples 2..100]");
      std::string_view text(argv[2]);
      auto [end, error] =
          std::from_chars(text.data(), text.data() + text.size(), samples);
      if (error != std::errc{} || end != text.data() + text.size() ||
          samples < 2 || samples > 100)
        throw std::invalid_argument("samples must be in [2,100]");
    }
    if (!metalIsAvailable())
      throw std::runtime_error("real Metal required for tiled comparison");
    std::cout << "# device=" << metalDeviceName()
              << "; shape-specialized retained code; one warmup/mode/workload; "
                 "new values/sample; rotating order; ms\n";
    std::cout << "mode,workload,sample,m,k,n,total_ms,prepare_ms,allocation_ms,"
                 "upload_ms,encode_ms,wait_ms,gpu_ms,readback_ms,buffer_"
                 "allocations,allocated_bytes,retained_buffer_bytes,uploaded_"
                 "bytes,readback_bytes,command_buffers,dispatches\n"
              << std::fixed << std::setprecision(6);
    for (auto w : std::array<Workload, 13>{{{"tiny", 2, 3, 2},
                                            {"tile15", 15, 15, 15},
                                            {"tile16", 16, 16, 16},
                                            {"tile17", 17, 17, 17},
                                            {"square64", 64, 64, 64},
                                            {"square128", 128, 128, 128},
                                            {"square256", 256, 256, 256},
                                            {"square512", 512, 512, 512},
                                            {"tall", 257, 31, 65},
                                            {"wide", 33, 129, 257},
                                            {"skinny", 512, 17, 3},
                                            {"boundary", 129, 257, 127},
                                            {"tail511", 511, 513, 509}}}) {
      std::vector<float> a(w.m * w.k), b(w.k * w.n);
      std::array<ShapedTensorArgumentSpec, 2> specs{
          {{"a", a.size(), {w.m, w.k}}, {"b", b.size(), {w.k, w.n}}}};
      std::array<ShapedTensorF32Argument, 2> args{
          {{"a", a, {w.m, w.k}}, {"b", b, {w.k, w.n}}}};
      std::array<CompiledMatmulF32GPU, 4> executables{
          compileMatmulF32GPU("matmul(a,b)", specs,
                              MatmulBufferPolicy::FreshPerCall,
                              MatmulKernel::Baseline),
          compileMatmulF32GPU("matmul(a,b)", specs, MatmulBufferPolicy::Reuse,
                              MatmulKernel::Baseline),
          compileMatmulF32GPU("matmul(a,b)", specs,
                              MatmulBufferPolicy::FreshPerCall,
                              MatmulKernel::Tiled16),
          compileMatmulF32GPU("matmul(a,b)", specs, MatmulBufferPolicy::Reuse,
                              MatmulKernel::Tiled16)};
      constexpr std::array<const char *, 4> names{
          "baseline-fresh", "baseline-reuse", "tiled-fresh", "tiled-reuse"};
      for (int sample = -1; sample < samples; ++sample) {
        for (size_t i = 0; i < a.size(); ++i)
          a[i] = int((i + sample + 1) % 7) - 3;
        for (size_t i = 0; i < b.size(); ++i)
          b[i] = float(int((i + sample + 1) % 5) - 2) / 4;
        // Independent integer arithmetic, outside all timers. Products/sums
        // are exactly representable quarters for these bounded inputs/sizes.
        std::vector<int64_t> quarters(w.m * w.n);
        for (int i = 0; i < w.m; ++i)
          for (int j = 0; j < w.n; ++j)
            for (int k = 0; k < w.k; ++k)
              quarters[i * w.n + j] +=
                  int64_t(a[i * w.k + k]) * int64_t(b[k * w.n + j] * 4);
        for (int order = 0; order < 4; ++order) {
          int mode = (sample + order + 1) % 4;
          MetalExecutionStats s;
          auto start = Clock::now();
          auto result = executables[mode].execute(args, {}, &s);
          double total =
              std::chrono::duration<double, std::milli>(Clock::now() - start)
                  .count();
          if (result.shape != std::vector<int64_t>({w.m, w.n}) ||
              result.values.size() != quarters.size())
            throw std::runtime_error("sweep shape mismatch");
          for (size_t i = 0; i < quarters.size(); ++i)
            if (result.values[i] != float(quarters[i]) / 4)
              throw std::runtime_error(
                  "sweep independent integer reference mismatch");
          if (sample < 0)
            continue;
          std::cout << names[mode] << "," << w.name << ',' << sample << ','
                    << w.m << ',' << w.k << ',' << w.n << ',' << total << ','
                    << s.prepareMs << ',' << s.allocationMs << ',' << s.uploadMs
                    << ',' << s.encodeMs << ',' << s.waitMs << ',' << s.gpuMs
                    << ',' << s.readbackMs << ',' << s.bufferAllocations << ','
                    << s.allocatedBytes << ',' << s.retainedBufferBytes << ','
                    << s.uploadedBytes << ',' << s.readbackBytes << ','
                    << s.commandBuffers << ',' << s.dispatches << '\n';
        }
      }
    }
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
