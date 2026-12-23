#include "src/tensor/TensorProgramResidentExecution.h"
#include "test/runner/TestSpec.h"
#include <algorithm>
#include <bit>
#include <iostream>
#include <type_traits>
using namespace sconeml::tensor;
using namespace sconeml::test;
namespace {
template <class Result> void expect(const TestCase &c, const Result &r) {
  constexpr bool f32 = std::is_same_v<Result, ShapedTensorF32Result>;
  Number n{true, {}, f32, {}};
  if constexpr (f32)
    for (float x : r.values)
      n.f32Bits.push_back(std::bit_cast<uint32_t>(x));
  else
    n.values = r.values;
  bool value = false, shape = false;
  for (const auto &a : c.assertions.at("cpu")) {
    if (a.kind == "result") {
      require(n == parseNumber(a.value, f32),
              c.id() + ": independent bits/classification");
      value = true;
    }
    if (a.kind == "shape") {
      require(r.shape == parseShape(a.value, true),
              c.id() + ": independent shape");
      shape = true;
    }
  }
  require(value && shape, "independent fixture assertions required");
}
template <class T, class Arg, class Result>
size_t run(const TestCase &c, bool optimized) {
  constexpr bool f32 = std::is_same_v<T, float>;
  std::vector<std::vector<T>> storage;
  std::vector<ShapedTensorArgumentSpec> specs;
  for (const auto &a : *c.runs.front().arguments) {
    if constexpr (f32)
      storage.push_back(f32Values(a));
    else
      storage.push_back(a.values);
    specs.push_back({a.name, storage.back().size(), *a.shape});
  }
  auto original = storage;
  std::vector<Arg> args;
  auto bind = [&] {
    args.clear();
    for (size_t i = 0; i < specs.size(); ++i)
      args.push_back({specs[i].name, storage[i], specs[i].shape});
    std::reverse(args.begin(), args.end());
  };
  bind();
  Result saved;
  size_t calls = 0;
  for (auto kernel :
       (f32 ? std::vector<MatmulKernel>{MatmulKernel::Baseline,
                                        MatmulKernel::Tiled16,
                                        MatmulKernel::Blocked}
            : std::vector<MatmulKernel>{MatmulKernel::Baseline})) {
    for (auto policy :
         (optimized
              ? std::vector<ResidentOptimizationOptions>{{false, false},
                                                         {true, false},
                                                         {false, true},
                                                         {true, true}}
              : std::vector<ResidentOptimizationOptions>{{false, false}})) {
      auto plan = planTensorProgramResident(
          prepareTensorProgram(c.program, specs,
                               f32 ? TensorDType::F32 : TensorDType::I32),
          kernel);
      if (optimized)
        plan = optimizeTensorProgramResident(plan, policy);
      auto execute = [&] {
        TensorProgramResidentStatistics stats;
        Result r;
        if constexpr (f32)
          r = executeTensorProgramF32ResidentGPU(plan, args, &stats);
        else
          r = executeTensorProgramI32ResidentGPU(plan, args, &stats);
        require(stats.metal.allocatedBytes == plan.requestedBytes() &&
                    stats.metal.retainedBufferBytes == 0,
                "per-call allocation capacity/retention");
        size_t uploads = 0, dispatches = 0, fills = 0,
               allocations = plan.allocations().size();
        for (size_t i = 0; i < plan.buffers().size(); ++i)
          if (plan.buffers()[i].needed) {
            if (i < plan.program().values().size()) {
              auto op = plan.program().values()[i].op;
              if (op == TensorOp::Input || op == TensorOp::Constant)
                uploads += plan.buffers()[i].elements * 4;
            }
          }
        for (const auto &step : plan.steps())
          if (step.kind == ResidentTensorStep::Kind::Compute)
            ++dispatches;
          else
            ++fills;
        auto op = plan.program().values()[plan.program().result()].op;
        size_t read = plan.needsMetal() && op != TensorOp::Input &&
                              op != TensorOp::Constant
                          ? r.values.size() * 4
                          : 0;
        require(stats.metal.bufferAllocations == allocations &&
                    stats.metal.uploadedBytes == uploads &&
                    stats.metal.readbackBytes == read &&
                    stats.metal.commandBuffers == size_t(plan.needsMetal()) &&
                    stats.metal.dispatches == dispatches &&
                    stats.zeroInitializations == fills,
                "runtime producer/consumer resource plan mismatch");
        ++calls;
        return r;
      };
      saved = execute();
      expect(c, saved);
      for (auto &v : storage)
        std::fill(v.begin(), v.end(), T(0));
      auto changed = execute();
      require(changed.shape == saved.shape, "changed shape");
      for (auto x : changed.values) {
        if constexpr (f32)
          require(std::bit_cast<uint32_t>(x) ==
                      (c.name == "scalar-broadcast" ? 0x3f000000u : 0u),
                  "changed input independent zero/constant result");
        else
          require(x == 0, "changed integer zero result");
      }
      storage = original;
      bind();
      expect(c, execute());
    }
    expect(c, saved); // Owner/plan destroyed; later calls and input replacement
                      // occurred.
  }
  storage.clear();
  args.clear();
  expect(c, saved);
  return calls;
}
} // namespace
int main(int argc, char **argv) {
  try {
    bool required = false, optimized = false;
    std::string path;
    for (int i = 1; i < argc; ++i)
      if (std::string_view(argv[i]) == "--require-metal")
        required = true;
      else if (std::string_view(argv[i]) == "--optimized")
        optimized = true;
      else
        path = argv[i];
    require(!path.empty(), "resident fixture path required");
    if (!residentTensorMetalIsAvailable()) {
      require(!required, "real resident Metal required");
      std::cout << "SKIP resident independent acceptance: device unavailable\n";
      return 0;
    }
    size_t cases = 0, calls = 0;
    for (const auto &c : readCases(path)) {
      if (c.runs.front().pipeline.starts_with("program-f32-"))
        calls += run<float, ShapedTensorF32Argument, ShapedTensorF32Result>(
            c, optimized);
      else
        calls += run<int32_t, ShapedTensorArgument, ShapedTensorResult>(
            c, optimized);
      ++cases;
    }
    std::cout << "Resident independent acceptance: " << cases << " cases, "
              << calls << " original/changed/restored executions; "
              << metalDeviceName() << '\n';
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
