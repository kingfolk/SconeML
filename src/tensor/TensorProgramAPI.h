#ifndef SCONEML_TENSOR_PROGRAM_API_H
#define SCONEML_TENSOR_PROGRAM_API_H
#include "src/tensor/TensorProgramResidentExecution.h"
namespace sconeml::tensor {
inline constexpr char TensorProgramVersion[] = "0.3.0-dev";
enum class TensorProgramBackend {
  CPU,
  MetalMaterialized,
  MetalResident,
  MetalOptimized
};
struct TensorProgramRunOptions {
  TensorProgramBackend backend = TensorProgramBackend::CPU;
  MatmulKernel kernel = MatmulKernel::Baseline;
  // Used only when MetalOptimized is explicitly selected.
  ResidentOptimizationOptions optimizations = {};
};
struct TensorProgramRunStatistics {
  std::optional<MetalExecutionStats> metal;
  bool allocationCountersComplete = false;
  std::optional<size_t> constantUploadBytes, zeroInitializations;
};
// Execute an already verified graph through the same explicit backend policy
// as source execution. Revalidates graph/bindings before planning or target
// work.
ShapedTensorF32Result executeTensorProgramF32(
    const TensorProgram &, std::span<const ShapedTensorF32Argument>,
    TensorProgramRunOptions = {}, TensorProgramRunStatistics * = nullptr);
ShapedTensorResult executeTensorProgramI32(
    const TensorProgram &, std::span<const ShapedTensorArgument>,
    TensorProgramRunOptions = {}, TensorProgramRunStatistics * = nullptr);
// Explicit backend dispatch, with no automatic target/kernel fallback. Old
// operator/program APIs remain supported. Statistics clear on failed calls.
ShapedTensorF32Result runTensorProgramF32(
    const std::string &, std::span<const ShapedTensorF32Argument>,
    TensorProgramRunOptions = {}, TensorProgramRunStatistics * = nullptr);
ShapedTensorResult runTensorProgramI32(const std::string &,
                                       std::span<const ShapedTensorArgument>,
                                       TensorProgramRunOptions = {},
                                       TensorProgramRunStatistics * = nullptr);
} // namespace sconeml::tensor
#endif
