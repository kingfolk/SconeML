#include "src/tensor/MatmulGPU.h"
#include "test/runner/TestSpec.h"
#include <algorithm>
#include <bit>
#include <iostream>
#include <type_traits>
using namespace sconeml::tensor;
using namespace sconeml::test;
namespace {
Number number(const ShapedTensorF32Result &r) {
  Number n{true, {}, true, {}};
  for (float v : r.values)
    n.f32Bits.push_back(std::bit_cast<uint32_t>(v));
  return n;
}
void expect(const TestCase &c, const ShapedTensorF32Result &result) {
  bool hasResult = false, hasShape = false;
  for (const auto &a : c.assertions.at("cpu")) {
    if (a.kind == "result") {
      require(number(result) == parseNumber(a.value, true),
              c.id() + ": independent bits/classification");
      hasResult = true;
    }
    if (a.kind == "shape") {
      require(result.shape == parseShape(a.value),
              c.id() + ": independent shape");
      hasShape = true;
    }
  }
  require(hasResult && hasShape,
          "acceptance fixture lacks independent assertions");
}
} // namespace
int main(int argc, char **argv) {
  try {
    static_assert(!std::is_constructible_v<std::span<const float>,
                                           std::span<const int32_t>>);
    bool required = false, disabled = false;
    std::vector<std::string> paths;
    for (int i = 1; i < argc; ++i) {
      std::string arg = argv[i];
      if (arg == "--require-metal")
        required = true;
      else if (arg == "--no-metal")
        disabled = true;
      else
        paths.push_back(arg);
    }
    require(!paths.empty(), "acceptance fixture paths required");
    bool gpu = !disabled && metalIsAvailable();
    require(!required || gpu, "real Metal required for compiled acceptance");
    size_t cases = 0, executions = 0;
    for (const auto &path : paths)
      for (const auto &c : readCases(path)) {
        const auto &run = c.runs.front();
        require(run.name == "cpu" && run.pipeline == "matmul-f32-cpu",
                "CPU reference run required");
        std::vector<std::vector<float>> storage;
        std::vector<ShapedTensorArgumentSpec> specs;
        for (const auto &a : *run.arguments) {
          storage.push_back(f32Values(a));
          specs.push_back({a.name, storage.back().size(), *a.shape});
        }
        auto original = storage;
        std::vector<ShapedTensorF32Argument> args;
        auto bind = [&] {
          args.clear();
          for (size_t i = 0; i < specs.size(); ++i)
            args.push_back({specs[i].name, storage[i], specs[i].shape});
          std::reverse(args.begin(), args.end());
        };
        bind();
        ShapedTensorF32Result savedCPU, savedGPU;
        {
          auto cpu = compileMatmulF32CPU(c.program, specs);
          savedCPU = cpu.execute(args);
          expect(c, savedCPU);
          ++executions;
          // Every bit, including NaNs/subnormals, is replaced with +0 in the
          // same input allocations. Independent expectation: all outputs +0.
          auto changed = [&] {
            for (auto &v : storage)
              std::fill(v.begin(), v.end(), 0.0f);
          };
          auto restore = [&] {
            storage = original;
            bind();
          };
          auto zeros = [&](const auto &r) {
            require(r.shape == savedCPU.shape &&
                        r.values.size() == savedCPU.values.size(),
                    "updated-data shape");
            for (float v : r.values)
              require(std::bit_cast<uint32_t>(v) == 0,
                      "stale values or wrong +0 identity");
          };
          changed();
          zeros(cpu.execute(args));
          ++executions;
          restore();
          expect(c, cpu.execute(args));
          ++executions;
          if (gpu)
            for (auto kernel : {MatmulKernel::Baseline, MatmulKernel::Tiled16,
                                MatmulKernel::Blocked, MatmulKernel::Auto})
              for (auto policy : {MatmulBufferPolicy::FreshPerCall,
                                  MatmulBufferPolicy::Reuse}) {
                auto metal =
                    compileMatmulF32GPU(c.program, specs, policy, kernel);
                size_t invocation = 0;
                auto widths = kernel == MatmulKernel::Tiled16
                                  ? std::vector<size_t>{256}
                              : kernel != MatmulKernel::Baseline
                                  ? std::vector<size_t>{32}
                                  : std::vector<size_t>{1, 4, 64, 256};
                for (size_t width : widths) {
                  MetalExecutionStats stats;
                  savedGPU = metal.execute(args, {width}, &stats);
                  expect(c, savedGPU);
                  ++executions;
                  bool deviceWork = !savedCPU.values.empty() &&
                                    !storage[0].empty() && !storage[1].empty();
                  require(stats.dispatches == size_t(deviceWork) &&
                              stats.commandBuffers == size_t(deviceWork),
                          "retained dispatch footprint");
                  require(
                      stats.uploadedBytes ==
                              (deviceWork
                                   ? (storage[0].size() + storage[1].size()) * 4
                                   : 0) &&
                          stats.readbackBytes ==
                              (deviceWork ? savedCPU.values.size() * 4 : 0),
                      "retained host-copy footprint");
                  size_t bytes = (storage[0].size() + storage[1].size() +
                                  savedCPU.values.size()) *
                                 4;
                  bool allocate = deviceWork &&
                                  (policy == MatmulBufferPolicy::FreshPerCall ||
                                   invocation == 0);
                  require(
                      stats.bufferAllocations == (allocate ? 3u : 0u) &&
                          stats.allocatedBytes == (allocate ? bytes : 0u) &&
                          stats.retainedBufferBytes ==
                              (deviceWork && policy == MatmulBufferPolicy::Reuse
                                   ? bytes
                                   : 0u),
                      "independent policy resource footprint");
                  ++invocation;
                }
                changed();
                zeros(metal.execute(args));
                ++executions;
                restore();
                expect(c, metal.execute(args));
                ++executions;
              }
        } // Both native executors are destroyed before saved-result checks.
        storage.clear();
        args.clear();
        specs.clear();
        expect(c, savedCPU);
        if (gpu)
          expect(c, savedGPU);
        ++cases;
      }
    std::cout << "Compiled independent acceptance: " << cases << " cases, "
              << executions << " executions; Metal="
              << (gpu ? metalDeviceName() : "explicitly skipped") << '\n';
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
