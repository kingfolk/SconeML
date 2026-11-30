#include "src/tensor/MatmulGPU.h"
#include <array>
#include <charconv>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
using namespace sconeml::tensor;
int main(int argc, char **argv) {
  try {
    int repeats = 5;
    if (argc != 1) {
      if (argc != 3 || std::string_view(argv[1]) != "--repeats")
        throw std::invalid_argument(
            "usage: matmul_benchmark [--repeats 1..100]");
      std::string_view text(argv[2]);
      auto [end, error] =
          std::from_chars(text.data(), text.data() + text.size(), repeats);
      if (error != std::errc{} || end != text.data() + text.size() ||
          repeats < 1 || repeats > 100)
        throw std::invalid_argument("repeats must be in [1,100]");
    }
    std::cout << "# device=" << metalDeviceName()
              << "; one warmup per backend/workload; alternating first "
                 "backend; ms; shared-buffer host-copy bytes\n";
    std::cout << "backend,workload,sample,m,k,n,total_ms,prepare_ms,upload_ms,"
                 "encode_ms,wait_ms,gpu_ms,readback_ms,uploaded_bytes,readback_"
                 "bytes,command_buffers,dispatches\n";
    std::cout << std::fixed << std::setprecision(6);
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
      for (size_t i = 0; i < a.size(); ++i)
        a[i] = int(i % 7) - 3;
      for (size_t i = 0; i < b.size(); ++i)
        b[i] = float(int(i % 5) - 2) / 4;
      std::vector<int64_t> quarters(w.m * w.n);
      for (int i = 0; i < w.m; ++i)
        for (int j = 0; j < w.n; ++j)
          for (int k = 0; k < w.k; ++k)
            quarters[i * w.n + j] +=
                int64_t(a[i * w.k + k]) * (int((k * w.n + j) % 5) - 2);
      std::array<ShapedTensorF32Argument, 2> args{
          {{"a", a, {w.m, w.k}}, {"b", b, {w.k, w.n}}}};
      for (int sample = -1; sample < repeats; ++sample)
        for (int order = 0; order < 2; ++order) {
          bool gpu = (sample + order + 1) % 2;
          MetalExecutionStats s;
          auto start = std::chrono::steady_clock::now();
          auto result =
              gpu ? runMatmulF32GPU("matmul(a,b)", args, nullptr, {}, &s)
                  : runMatmulF32CPU("matmul(a,b)", args);
          double total = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - start)
                             .count();
          if (result.shape != std::vector<int64_t>({w.m, w.n}) ||
              result.values.size() != quarters.size())
            throw std::runtime_error("benchmark output shape mismatch");
          for (size_t i = 0; i < quarters.size(); ++i)
            if (result.values[i] != float(quarters[i]) / 4)
              throw std::runtime_error(
                  "benchmark independent integer reference mismatch");
          if (sample < 0)
            continue;
          std::cout << (gpu ? "metal," : "cpu,") << w.name << ',' << sample
                    << ',' << w.m << ',' << w.k << ',' << w.n << ',' << total
                    << ',' << s.prepareMs << ',' << s.uploadMs << ','
                    << s.encodeMs << ',' << s.waitMs << ',' << s.gpuMs << ','
                    << s.readbackMs << ',' << s.uploadedBytes << ','
                    << s.readbackBytes << ',' << s.commandBuffers << ','
                    << s.dispatches << '\n';
        }
    }
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
