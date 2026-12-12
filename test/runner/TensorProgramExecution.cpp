#include "test/runner/TensorProgramExecution.h"
#include "src/tensor/TensorProgramResidentExecution.h"
#include <bit>
namespace sconeml::test {
Output executeTensorProgram(const TestCase &test, const Run &run, Output &out,
                            bool disabled) {
  out.stage = "frontend";
  bool f32 = run.pipeline.starts_with("program-f32-");
  std::vector<std::vector<float>> floats;
  if (f32)
    for (const auto &a : *run.arguments)
      floats.push_back(f32Values(a));
  std::vector<tensor::ShapedTensorArgumentSpec> specs;
  std::vector<tensor::ShapedTensorF32Argument> fa;
  std::vector<tensor::ShapedTensorArgument> ia;
  for (size_t i = 0; i < run.arguments->size(); ++i) {
    const auto &a = run.arguments->at(i);
    specs.push_back(
        {a.name, f32 ? floats[i].size() : a.values.size(), *a.shape});
    if (f32)
      fa.push_back({a.name, floats[i], *a.shape});
    else
      ia.push_back({a.name, a.values, *a.shape});
  }
  auto p = tensor::prepareTensorProgram(test.program, specs,
                                        f32 ? tensor::TensorDType::F32
                                            : tensor::TensorDType::I32);
  if (run.pipeline.ends_with("-plan")) {
    out.text = p.dump();
    out.success = true;
    return out;
  }
  bool gpu = run.pipeline.ends_with("-metal");
  bool optimized = run.pipeline.find("-optimized-") != std::string::npos;
  bool resident =
      optimized || run.pipeline.find("-resident-") != std::string::npos;
  std::optional<tensor::TensorProgramResidentPlan> residentPlan;
  auto kernel = run.pipeline.find("-tiled-") != std::string::npos
                    ? tensor::MatmulKernel::Tiled16
                    : tensor::MatmulKernel::Baseline;
  if (gpu) {
    out.stage = "gpu-lowering";
    bool needs;
    if (resident) {
      residentPlan.emplace(tensor::planTensorProgramResident(p, kernel));
      if (optimized)
        *residentPlan = tensor::optimizeTensorProgramResident(*residentPlan);
      needs = residentPlan->needsMetal();
    } else
      needs = tensor::validateTensorProgramGPU(p, kernel);
    if (needs &&
        (disabled || !(resident ? tensor::residentTensorMetalIsAvailable()
                                : tensor::metalIsAvailable()))) {
      out.skipped = true;
      out.stage = "metal-execute";
      out.diagnostic = "Metal device unavailable or disabled";
      return out;
    }
  }
  out.stage = gpu ? "metal-execute" : "cpu-execute";
  if (f32) {
    auto r =
        gpu ? (resident ? tensor::executeTensorProgramF32ResidentGPU(
                              *residentPlan, fa)
                        : tensor::executeTensorProgramF32GPU(p, fa, kernel))
            : tensor::executeTensorProgramF32CPU(p, fa);
    Number n{true, {}, true, {}};
    for (auto v : r.values)
      n.f32Bits.push_back(std::bit_cast<uint32_t>(v));
    out.number = std::move(n);
    out.shape = std::move(r.shape);
  } else {
    auto r = gpu ? (resident ? tensor::executeTensorProgramI32ResidentGPU(
                                   *residentPlan, ia)
                             : tensor::executeTensorProgramI32GPU(p, ia))
                 : tensor::executeTensorProgramI32CPU(p, ia);
    out.number = Number{true, std::move(r.values)};
    out.shape = std::move(r.shape);
  }
  out.success = true;
  return out;
}
} // namespace sconeml::test
