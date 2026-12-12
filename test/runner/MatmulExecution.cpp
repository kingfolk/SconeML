#include "test/runner/MatmulExecution.h"
#include "src/tensor/GPURunner.h"
#include "src/tensor/Matmul.h"
#include "src/tensor/MatmulGPU.h"
#include <array>
#include <bit>
namespace sconeml::test {
Output executeMatmul(const TestCase &test, const Run &run, Output &out,
                     bool disableMetal) {
  out.stage = "frontend";
  std::vector<std::vector<float>> storage;
  for (const auto &a : *run.arguments)
    storage.push_back(f32Values(a));
  std::vector<tensor::ShapedTensorF32Argument> args;
  for (size_t i = 0; i < storage.size(); ++i) {
    auto &a = run.arguments->at(i);
    args.push_back({a.name, storage[i], *a.shape});
  }
  auto prepared = tensor::validateMatmulArguments(test.program, args);
  auto kernel = run.pipeline.find("-tiled-") != std::string::npos
                    ? tensor::MatmulKernel::Tiled16
                    : tensor::MatmulKernel::Baseline;
  if (run.pipeline.ends_with("-ir")) {
    auto ctx = makeContext();
    auto m = mlir::OwningOpRef<mlir::ModuleOp>(
        mlir::ModuleOp::create(mlir::UnknownLoc::get(ctx.get())));
    tensor::buildMatmulCPU(*m, prepared.plan);
    llvm::raw_string_ostream stream(out.ir);
    m->print(stream);
  } else {
    bool gpu =
        run.pipeline.ends_with("-metal") || run.pipeline.ends_with("-msl");
    if (gpu) {
      out.stage = "gpu-lowering";
      auto p = tensor::exportMatmulMetal(prepared.plan, kernel);
      std::array<size_t, 2> lengths{p.plan.leftCount, p.plan.rightCount};
      tensor::validateMatmulMetal(p, tensor::MetalElementType::F32, lengths,
                                  p.plan.outputCount,
                                  {run.threadsPerThreadgroup.value_or(0)});
      out.text = p.source;
      out.entrypoint = p.entrypoint;
      if (run.pipeline.ends_with("-msl")) {
        out.success = true;
        return out;
      }
      if (p.plan.k && p.plan.outputCount &&
          (disableMetal || !tensor::gpuIsAvailable())) {
        out.stage = "metal-execute";
        out.skipped = true;
        out.diagnostic = "Metal device unavailable or disabled";
        return out;
      }
    }
    out.stage = gpu ? "metal-execute" : "cpu-execute";
    auto result =
        gpu ? tensor::runMatmulF32GPU(test.program, args, &out.text,
                                      {run.threadsPerThreadgroup.value_or(0)},
                                      nullptr, kernel)
            : tensor::runMatmulF32CPU(test.program, args, &out.ir);
    Number value{true, {}, true, {}};
    for (auto v : result.values)
      value.f32Bits.push_back(std::bit_cast<uint32_t>(v));
    out.number = std::move(value);
    out.shape = std::move(result.shape);
  }
  out.success = true;
  return out;
}
} // namespace sconeml::test
