#include "test/runner/MatmulExecution.h"
#include "src/tensor/Matmul.h"
#include <bit>
namespace sconeml::test {
Output executeMatmul(const TestCase &test, const Run &run, Output &out, bool) {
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
  if (run.pipeline.ends_with("-ir")) {
    auto ctx = makeContext();
    auto m = mlir::OwningOpRef<mlir::ModuleOp>(
        mlir::ModuleOp::create(mlir::UnknownLoc::get(ctx.get())));
    tensor::buildMatmulCPU(*m, prepared.plan);
    llvm::raw_string_ostream stream(out.ir);
    m->print(stream);
  } else {
    out.stage = "cpu-execute";
    auto result = tensor::runMatmulF32CPU(test.program, args, &out.ir);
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
