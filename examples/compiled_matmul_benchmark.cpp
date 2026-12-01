#include "src/tensor/MatmulGPU.h"
#include <array>
#include <charconv>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <optional>
using namespace sconeml::tensor;
namespace {
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}
} // namespace
int main(int argc, char **argv) {
  try {
    int batches = 7;
    if (argc != 1) {
      if (argc != 3 || std::string_view(argv[1]) != "--batches")
        throw std::invalid_argument(
            "usage: compiled_matmul_benchmark [--batches 1..100]");
      std::string_view text(argv[2]);
      auto [end, error] =
          std::from_chars(text.data(), text.data() + text.size(), batches);
      if (error != std::errc{} || end != text.data() + text.size() ||
          batches < 1 || batches > 100)
        throw std::invalid_argument("batches must be in [1,100]");
    }
    if (!metalIsAvailable())
      throw std::runtime_error("real Metal required for paired benchmark");
    std::cout << "# device=" << metalDeviceName()
              << "; 1 warmup/backend/workload; compile+first+4 paired "
                 "iterations/batch; changing integer inputs; ms\n";
    std::cout << "backend,workload,batch,iteration,phase,m,k,n,total_ms,"
                 "prepare_ms,upload_ms,encode_ms,wait_ms,gpu_ms,readback_ms,"
                 "uploaded_bytes,readback_bytes,command_buffers,dispatches\n"
              << std::fixed << std::setprecision(6);
    struct Workload {
      const char *name;
      int m, k, n;
    };
    for (auto w : std::array<Workload, 5>{{{"tiny", 2, 3, 2},
                                           {"tail257", 1, 17, 257},
                                           {"rectangular", 16, 31, 19},
                                           {"square64", 64, 64, 64},
                                           {"inner257", 31, 257, 33}}}) {
      std::vector<float> a(w.m * w.k), b(w.k * w.n);
      for (size_t i = 0; i < b.size(); ++i)
        b[i] = float(int(i % 5) - 2) / 4;
      std::array<ShapedTensorArgumentSpec, 2> specs{
          {{"a", a.size(), {w.m, w.k}}, {"b", b.size(), {w.k, w.n}}}};
      std::array<ShapedTensorF32Argument, 2> args{
          {{"a", a, {w.m, w.k}}, {"b", b, {w.k, w.n}}}};
      auto update = [&](int seed) {
        for (size_t i = 0; i < a.size(); ++i)
          a[i] = int((i + seed) % 7) - 3;
      };
      auto expected = [&] {
        std::vector<int64_t> q(w.m * w.n);
        for (int i = 0; i < w.m; ++i)
          for (int j = 0; j < w.n; ++j)
            for (int k = 0; k < w.k; ++k)
              q[i * w.n + j] +=
                  int64_t(a[i * w.k + k]) * (int((k * w.n + j) % 5) - 2);
        return q;
      };
      auto check = [&](const auto &r, const auto &q) {
        if (r.shape != std::vector<int64_t>({w.m, w.n}) ||
            r.values.size() != q.size())
          throw std::runtime_error("benchmark shape mismatch");
        for (size_t i = 0; i < q.size(); ++i)
          if (r.values[i] != float(q[i]) / 4)
            throw std::runtime_error(
                "benchmark independent quarter-integer mismatch");
      };
      auto row = [&](bool gpu, int batch, int iteration, const char *phase,
                     double total,
                     const MetalExecutionStats &s = MetalExecutionStats{}) {
        std::cout << (gpu ? "metal," : "cpu,") << w.name << ',' << batch << ','
                  << iteration << ',' << phase << ',' << w.m << ',' << w.k
                  << ',' << w.n << ',' << total << ',' << s.prepareMs << ','
                  << s.uploadMs << ',' << s.encodeMs << ',' << s.waitMs << ','
                  << s.gpuMs << ',' << s.readbackMs << ',' << s.uploadedBytes
                  << ',' << s.readbackBytes << ',' << s.commandBuffers << ','
                  << s.dispatches << '\n';
      };
      update(0);
      auto q = expected();
      check(runMatmulF32CPU("matmul(a,b)", args), q);
      check(runMatmulF32GPU("matmul(a,b)", args), q);
      for (int batch = 0; batch < batches; ++batch) {
        std::optional<CompiledMatmulF32CPU> cpu;
        std::optional<CompiledMatmulF32GPU> metal;
        for (int order = 0; order < 2; ++order) {
          bool gpu = (batch + order) % 2;
          auto start = Clock::now();
          if (gpu)
            metal.emplace(compileMatmulF32GPU("matmul(a,b)", specs));
          else
            cpu.emplace(compileMatmulF32CPU("matmul(a,b)", specs));
          row(gpu, batch, -1, "compile", elapsed(start));
        }
        // First execution is recorded separately from subsequent reuse.
        for (int iteration = -1; iteration < 4; ++iteration) {
          update(batch * 5 + iteration + 1);
          auto q = expected();
          for (int order = 0; order < (iteration < 0 ? 2 : 4); ++order) {
            // Rotate all four alternatives to balance ordering across pairs.
            int mode = iteration < 0 ? (batch + order) % 2
                                     : (batch + iteration + order) % 4;
            bool gpu = mode % 2;
            bool oneShot = mode >= 2;
            MetalExecutionStats s;
            auto start = Clock::now();
            auto r = oneShot ? (gpu ? runMatmulF32GPU("matmul(a,b)", args,
                                                      nullptr, {}, &s)
                                    : runMatmulF32CPU("matmul(a,b)", args))
                             : (gpu ? metal->execute(args, {}, &s)
                                    : cpu->execute(args));
            double ms = elapsed(start);
            check(r, q);
            row(gpu, batch, iteration,
                iteration < 0 ? "first_execute"
                : oneShot     ? "one_shot"
                              : "execute",
                ms, s);
          }
        }
      }
    }
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
