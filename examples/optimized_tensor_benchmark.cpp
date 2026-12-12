#include "src/tensor/TensorProgramResidentExecution.h"
#include <array>
#include <charconv>
#include <chrono>
#include <iomanip>
#include <iostream>
using namespace sconeml::tensor;
namespace {
using Clock = std::chrono::steady_clock;
double ms(Clock::time_point t) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}
} // namespace
int main(int argc, char **argv) {
  try {
    int samples = 7;
    if (argc != 1) {
      if (argc != 3 || std::string_view(argv[1]) != "--samples")
        throw std::invalid_argument(
            "usage: optimized_tensor_benchmark [--samples 2..100]");
      std::string_view t(argv[2]);
      auto r = std::from_chars(t.data(), t.data() + t.size(), samples);
      if (r.ec != std::errc{} || r.ptr != t.data() + t.size() || samples < 2 ||
          samples > 100)
        throw std::invalid_argument("samples require2..100");
    }
    if (!residentTensorMetalIsAvailable())
      throw std::runtime_error("real optimized Metal required");
    std::cout << "# device=" << metalDeviceName()
              << "; prepared plans outside execution timer; native compilation "
                 "included; one warmup/mode/workload; matched new values; "
                 "rotating order; ms\n";
    std::cout << "mode,workload,sample,m,k,n,planning_ms,total_ms,prepare_ms,"
                 "allocation_ms,upload_ms,encode_ms,wait_ms,gpu_ms,readback_ms,"
                 "uploaded_bytes,readback_bytes,commands,dispatches,buffer_"
                 "allocations,allocated_bytes\n"
              << std::fixed << std::setprecision(6);
    struct Work {
      const char *name;
      int m, k, n;
    };
    for (auto s : std::array<Work, 8>{{{"tiny", 2, 3, 4},
                                       {"tile17", 17, 19, 23},
                                       {"square64", 64, 64, 64},
                                       {"square128", 128, 128, 128},
                                       {"square256", 256, 256, 256},
                                       {"wide257", 2, 17, 257},
                                       {"tall", 129, 31, 17},
                                       {"skinny", 257, 17, 3}}}) {
      std::vector<float> x(s.m * s.k), w(s.k * s.n), b(s.n);
      std::array<ShapedTensorF32Argument, 3> args{
          {{"x", x, {s.m, s.k}}, {"w", w, {s.k, s.n}}, {"b", b, {s.n}}}};
      std::array<ShapedTensorArgumentSpec, 3> specs{
          {{"x", x.size(), {s.m, s.k}},
           {"w", w.size(), {s.k, s.n}},
           {"b", b.size(), {s.n}}}};
      auto begin = Clock::now();
      auto canonical = planTensorProgramResident(prepareTensorProgram(
          "let y=matmul(x,w)+b in sum(y+b,axis=1)", specs));
      double baselinePlan = ms(begin);
      std::vector<TensorProgramResidentPlan> plans;
      plans.push_back(canonical);
      std::vector<double> planning{baselinePlan};
      for (auto policy : {ResidentOptimizationOptions{true, false},
                          {false, true},
                          {true, true}}) {
        begin = Clock::now();
        plans.push_back(optimizeTensorProgramResident(canonical, policy));
        planning.push_back(baselinePlan + ms(begin));
      }
      for (int sample = -1; sample < samples; ++sample) {
        for (size_t i = 0; i < x.size(); ++i)
          x[i] = int((i + sample + 1) % 7) - 3;
        for (size_t i = 0; i < w.size(); ++i)
          w[i] = float(int((i + sample + 1) % 5) - 2) / 4;
        for (size_t i = 0; i < b.size(); ++i)
          b[i] = float(int((i + sample + 1) % 3) - 1) / 4;
        std::vector<int64_t> quarters(s.m);
        for (int row = 0; row < s.m; ++row)
          for (int col = 0; col < s.n; ++col) {
            quarters[row] += 2 * int64_t(b[col] * 4);
            for (int inner = 0; inner < s.k; ++inner)
              quarters[row] += int64_t(x[row * s.k + inner]) *
                               int64_t(w[inner * s.n + col] * 4);
          }
        for (int order = 0; order < 4; ++order) {
          int mode = (sample + order + 1) % 4;
          constexpr std::array<const char *, 4> names{"none", "fuse", "reuse",
                                                      "both"};
          TensorProgramResidentStatistics stats;
          begin = Clock::now();
          auto result =
              executeTensorProgramF32ResidentGPU(plans[mode], args, &stats);
          double total = ms(begin);
          if (result.shape != std::vector<int64_t>{s.m} ||
              result.values.size() != quarters.size())
            throw std::runtime_error(
                "optimized benchmark independent shape mismatch");
          for (size_t i = 0; i < quarters.size(); ++i)
            if (result.values[i] != float(quarters[i]) / 4)
              throw std::runtime_error(
                  "optimized benchmark independent quarter mismatch");
          if (sample < 0)
            continue;
          const auto &v = stats.metal;
          std::cout << names[mode] << ',' << s.name << ',' << sample << ','
                    << s.m << ',' << s.k << ',' << s.n << ',' << planning[mode]
                    << ',' << total << ',' << v.prepareMs << ','
                    << v.allocationMs << ',' << v.uploadMs << ',' << v.encodeMs
                    << ',' << v.waitMs << ',' << v.gpuMs << ',' << v.readbackMs
                    << ',' << v.uploadedBytes << ',' << v.readbackBytes << ','
                    << v.commandBuffers << ',' << v.dispatches << ','
                    << v.bufferAllocations << ',' << v.allocatedBytes << '\n';
        }
      }
    }
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
