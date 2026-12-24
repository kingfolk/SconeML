#include "src/tensor/TensorProgramAPI.h"
#include "src/tensor/TensorProgramExecutionInternal.h"
#include <stdexcept>
namespace sconeml::tensor {
namespace {
void validate(TensorProgramRunOptions o, bool floating) {
  auto known = [](TensorProgramBackend backend) {
    switch (backend) {
    case TensorProgramBackend::CPU:
    case TensorProgramBackend::MetalMaterialized:
    case TensorProgramBackend::MetalResident:
    case TensorProgramBackend::MetalOptimized:
      return true;
    }
    return false;
  };
  if (!known(o.backend))
    throw std::invalid_argument("unknown tensor program backend");
  if (o.kernel == MatmulKernel::Measured)
    throw std::invalid_argument("measured matmul kernels require a session");
  if (!matmulKernelIsKnown(o.kernel))
    throw std::invalid_argument("unknown tensor program matmul kernel");
  if ((o.kernel == MatmulKernel::Tiled16 ||
       o.kernel == MatmulKernel::Blocked) &&
      (!floating || o.backend == TensorProgramBackend::CPU))
    throw std::invalid_argument(
        "tiled/blocked matmul kernel requires an explicit f32 Metal backend");
}
void add(MetalExecutionStats &s, const MetalExecutionStats &v) {
  s.prepareMs += v.prepareMs;
  s.allocationMs += v.allocationMs;
  s.uploadMs += v.uploadMs;
  s.encodeMs += v.encodeMs;
  s.waitMs += v.waitMs;
  s.gpuMs += v.gpuMs;
  s.readbackMs += v.readbackMs;
  s.uploadedBytes += v.uploadedBytes;
  s.readbackBytes += v.readbackBytes;
  s.commandBuffers += v.commandBuffers;
  s.dispatches += v.dispatches;
  s.bufferAllocations += v.bufferAllocations;
  s.allocatedBytes += v.allocatedBytes;
  s.retainedBufferBytes += v.retainedBufferBytes;
}
template <class Result, class Arg>
std::vector<Result> execute(const TensorProgram &program,
                            std::span<const Arg> args,
                            TensorProgramRunOptions options,
                            TensorProgramRunStatistics *statistics) {
  if (statistics)
    *statistics = {};
  validate(options, program.hasFloats());
  return detail::executeTyped<Result>(
      program, args, [&](auto inputs, auto outputs) {
        executeTensorProgramBytes(program, inputs, outputs, options,
                                  statistics);
      });
}
} // namespace
void executeTensorProgramBytes(
    const TensorProgram &program,
    std::span<const std::span<const std::byte>> inputs,
    std::span<const std::span<std::byte>> outputs,
    TensorProgramRunOptions options, TensorProgramRunStatistics *statistics) {
  if (statistics)
    *statistics = {};
  validate(options, program.hasFloats());
  verifyTensorProgram(program);
  detail::checkBytes(program, inputs, outputs);
  TensorProgramRunStatistics report;
  if (options.backend == TensorProgramBackend::CPU)
    executeTensorProgramBytesCPU(program, inputs, outputs);
  else if (options.backend == TensorProgramBackend::MetalMaterialized) {
    TensorProgramMetalStatistics stages;
    executeTensorProgramBytesGPU(program, inputs, outputs, options.kernel,
                                 &stages);
    MetalExecutionStats total;
    for (const auto &stage : stages.stages)
      add(total, stage.metal);
    report.metal = total;
  } else {
    TensorProgramResidentStatistics native;
    auto plan = planTensorProgramResident(program, options.kernel);
    if (options.backend == TensorProgramBackend::MetalOptimized)
      plan = optimizeTensorProgramResident(plan, options.optimizations);
    executeTensorProgramBytesResident(plan, inputs, outputs, &native);
    report.metal = native.metal;
    report.allocationCountersComplete = true;
    report.constantUploadBytes = native.constantUploadBytes;
    report.zeroInitializations = native.zeroInitializations;
  }
  if (statistics)
    *statistics = std::move(report);
}
ShapedTensorF32Result runTensorProgramF32(
    const std::string &s, std::span<const ShapedTensorF32Argument> a,
    TensorProgramRunOptions o, TensorProgramRunStatistics *stats) {
  if (stats)
    *stats = {};
  validate(o, true);
  return executeTensorProgramF32(
      prepareTensorProgram(s, detail::programSpecs(a)), a, o, stats);
}
ShapedTensorResult runTensorProgramI32(const std::string &s,
                                       std::span<const ShapedTensorArgument> a,
                                       TensorProgramRunOptions o,
                                       TensorProgramRunStatistics *stats) {
  if (stats)
    *stats = {};
  validate(o, false);
  return executeTensorProgramI32(
      prepareTensorProgram(s, detail::programSpecs(a), TensorDType::I32), a, o,
      stats);
}
ShapedTensorF32Result executeTensorProgramF32(
    const TensorProgram &p, std::span<const ShapedTensorF32Argument> a,
    TensorProgramRunOptions o, TensorProgramRunStatistics *stats) {
  return detail::single(
      p, [&] { return execute<ShapedTensorF32Result>(p, a, o, stats); });
}
ShapedTensorResult executeTensorProgramI32(
    const TensorProgram &p, std::span<const ShapedTensorArgument> a,
    TensorProgramRunOptions o, TensorProgramRunStatistics *stats) {
  return detail::single(
      p, [&] { return execute<ShapedTensorResult>(p, a, o, stats); });
}
std::vector<ShapedTensorF32Result> executeTensorProgramResultsF32(
    const TensorProgram &p, std::span<const ShapedTensorF32Argument> a,
    TensorProgramRunOptions o, TensorProgramRunStatistics *stats) {
  return execute<ShapedTensorF32Result>(p, a, o, stats);
}
std::vector<ShapedTensorResult> executeTensorProgramResultsI32(
    const TensorProgram &p, std::span<const ShapedTensorArgument> a,
    TensorProgramRunOptions o, TensorProgramRunStatistics *stats) {
  return execute<ShapedTensorResult>(p, a, o, stats);
}
} // namespace sconeml::tensor
