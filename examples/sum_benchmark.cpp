#include "src/tensor/GPURunner.h"
#include "src/tensor/SumGPU.h"
#include <array>
#include <charconv>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
using namespace sconeml::tensor;
namespace {
int integer(const char *text) {
  int n = 0;
  std::string_view value(text);
  auto [end, error] =
      std::from_chars(value.data(), value.data() + value.size(), n);
  if (error != std::errc{} || end != value.data() + value.size() || n < 1 ||
      n > 100)
    throw std::invalid_argument("repeats must be an integer in [1,100]");
  return n;
}
struct Workload {
  const char *name;
  int rows, columns;
  int axis;
};
} // namespace
int main(int argc, char **argv) {
  try {
    int repeats = 5;
    bool compare = false;
    auto execution = SumGPUExecution::Resident;
    for (int i = 1; i < argc; ++i) {
      if (std::string_view(argv[i]) == "--repeats" && i + 1 < argc)
        repeats = integer(argv[++i]);
      else if (std::string_view(argv[i]) == "--compare")
        compare = true;
      else if (std::string_view(argv[i]) == "--materialized")
        execution = SumGPUExecution::HostMaterialized;
      else
        throw std::invalid_argument("usage: sum_benchmark [--repeats 1..100] "
                                    "[--materialized | --compare]");
    }
    if (compare && execution == SumGPUExecution::HostMaterialized)
      throw std::invalid_argument(
          "--compare and --materialized are mutually exclusive");
    // Each value is an exact multiple of 1/4 and all partials are small enough
    // to be exact in binary32. A separate integer sum checks every sample.
    std::cout << "# device=" << gpuName()
              << "; one warmup per path/workload; ms; shared-buffer host-copy "
                 "bytes\n";
    std::cout << "path,workload,sample,elements,total_ms,frontend_ms,prepare_"
                 "ms,upload_ms,encode_ms,wait_ms,gpu_ms,readback_ms,uploaded_"
                 "bytes,readback_bytes,command_buffers,dispatches\n";
    std::cout << std::fixed << std::setprecision(6);
    for (auto w : std::array<Workload, 5>{{{"tiny", 2, 3, 1},
                                           {"rows257", 64, 257, 1},
                                           {"rows4097", 256, 4097, 1},
                                           {"global65537", 1, 65537, -1},
                                           {"columns257", 257, 64, 0}}}) {
      std::vector<float> a(w.rows * w.columns), b(w.columns);
      for (size_t i = 0; i < a.size(); ++i)
        a[i] = int(i % 9) - 4;
      for (size_t i = 0; i < b.size(); ++i)
        b[i] = float(i % 5) / 4;
      std::vector<int64_t> quarters(
          w.axis < 0 ? 1 : (w.axis == 1 ? w.rows : w.columns));
      for (int r = 0; r < w.rows; ++r)
        for (int c = 0; c < w.columns; ++c)
          quarters[w.axis < 0 ? 0 : (w.axis == 1 ? r : c)] +=
              int64_t(a[r * w.columns + c]) * int64_t(c % 5);
      std::array<ShapedTensorF32Argument, 2> args{
          {{"a", a, {w.rows, w.columns}}, {"b", b, {w.columns}}}};
      const std::string expression =
          w.axis < 0
              ? "sum(a * b)"
              : (w.axis == 1 ? "sum(a * b, axis=1)" : "sum(a * b, axis=0)");
      for (int sample = -1; sample < repeats; ++sample) {
        for (int order = 0; order < (compare ? 2 : 1); ++order) {
          // Alternate which path runs first in every pair, including warmup.
          auto current = compare ? ((sample + 1 + order) % 2
                                        ? SumGPUExecution::HostMaterialized
                                        : SumGPUExecution::Resident)
                                 : execution;
          SumGPUStatistics s;
          auto result =
              runSumF32GPU(expression, args, nullptr, {}, &s, current);
          if (result.shape !=
                  (w.axis < 0
                       ? std::vector<int64_t>{}
                       : std::vector<int64_t>{w.axis == 1 ? w.rows
                                                          : w.columns}) ||
              result.values.size() != quarters.size())
            throw std::runtime_error("benchmark shape mismatch");
          for (size_t i = 0; i < quarters.size(); ++i)
            if (result.values[i] != float(quarters[i]) / 4)
              throw std::runtime_error("benchmark numerical mismatch");
          if (sample < 0)
            continue;
          const auto &m = s.map, &r = s.reduction, &c = s.composed;
          std::cout << (current == SumGPUExecution::Resident ? "resident,"
                                                             : "materialized,")
                    << w.name << ',' << sample << ',' << a.size() << ','
                    << s.totalMs << ',' << s.frontendMs << ','
                    << m.prepareMs + r.prepareMs + c.prepareMs << ','
                    << m.uploadMs + r.uploadMs + c.uploadMs << ','
                    << m.encodeMs + r.encodeMs + c.encodeMs << ','
                    << m.waitMs + r.waitMs + c.waitMs << ','
                    << m.gpuMs + r.gpuMs + c.gpuMs << ','
                    << m.readbackMs + r.readbackMs + c.readbackMs << ','
                    << m.uploadedBytes + r.uploadedBytes + c.uploadedBytes
                    << ','
                    << m.readbackBytes + r.readbackBytes + c.readbackBytes
                    << ','
                    << m.commandBuffers + r.commandBuffers + c.commandBuffers
                    << ',' << m.dispatches + r.dispatches + c.dispatches
                    << '\n';
        }
      }
    }
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
