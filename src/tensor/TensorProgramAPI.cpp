#include "src/tensor/TensorProgramAPI.h"
#include <stdexcept>
#include <type_traits>
namespace sconeml::tensor {
namespace {
void validate(TensorProgramRunOptions o, bool f32) {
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
  if (o.kernel != MatmulKernel::Baseline && o.kernel != MatmulKernel::Tiled16)
    throw std::invalid_argument("unknown tensor program matmul kernel");
  if (o.kernel == MatmulKernel::Tiled16 &&
      (!f32 || o.backend == TensorProgramBackend::CPU))
    throw std::invalid_argument(
        "tiled matmul kernel requires an explicit f32 Metal backend");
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
Result run(const std::string &source, std::span<const Arg> args,
           TensorProgramRunOptions options,
           TensorProgramRunStatistics *statistics) {
  if (statistics)
    *statistics = {};
  constexpr bool f32 = std::is_same_v<Result, ShapedTensorF32Result>;
  validate(options, f32);
  Result result;
  TensorProgramRunStatistics report;
  if (options.backend == TensorProgramBackend::CPU) {
    if constexpr (f32)
      result = runTensorProgramF32CPU(source, args);
    else
      result = runTensorProgramI32CPU(source, args);
  } else if (options.backend == TensorProgramBackend::MetalMaterialized) {
    TensorProgramMetalStatistics stages;
    if constexpr (f32)
      result = runTensorProgramF32GPU(source, args, options.kernel, &stages);
    else
      result = runTensorProgramI32GPU(source, args, &stages);
    MetalExecutionStats total;
    for (const auto &stage : stages.stages)
      add(total, stage.metal);
    report.metal = total;
  } else {
    TensorProgramResidentStatistics native;
    if constexpr (f32) {
      if (options.backend == TensorProgramBackend::MetalOptimized)
        result = runTensorProgramF32OptimizedGPU(
            source, args, options.optimizations, options.kernel, &native);
      else
        result = runTensorProgramF32ResidentGPU(source, args, options.kernel,
                                                &native);
    } else {
      if (options.backend == TensorProgramBackend::MetalOptimized)
        result = runTensorProgramI32OptimizedGPU(
            source, args, options.optimizations, &native);
      else
        result = runTensorProgramI32ResidentGPU(source, args, &native);
    }
    report.metal = native.metal;
    report.allocationCountersComplete = true;
    report.constantUploadBytes = native.constantUploadBytes;
    report.zeroInitializations = native.zeroInitializations;
  }
  if (statistics)
    *statistics = std::move(report);
  return result;
}
} // namespace
ShapedTensorF32Result runTensorProgramF32(
    const std::string &s, std::span<const ShapedTensorF32Argument> a,
    TensorProgramRunOptions o, TensorProgramRunStatistics *stats) {
  return run<ShapedTensorF32Result>(s, a, o, stats);
}
ShapedTensorResult runTensorProgramI32(const std::string &s,
                                       std::span<const ShapedTensorArgument> a,
                                       TensorProgramRunOptions o,
                                       TensorProgramRunStatistics *stats) {
  return run<ShapedTensorResult>(s, a, o, stats);
}
} // namespace sconeml::tensor
