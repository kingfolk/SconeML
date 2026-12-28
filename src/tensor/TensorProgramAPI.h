#ifndef SCONEML_TENSOR_PROGRAM_API_H
#define SCONEML_TENSOR_PROGRAM_API_H
#include "src/tensor/TensorProgramResidentExecution.h"
namespace sconeml::tensor {
inline constexpr char TensorProgramVersion[] = "0.11.0-dev";
enum class TensorProgramBackend {
  CPU,
  MetalMaterialized,
  MetalResident,
  MetalOptimized
};
struct TensorProgramRunOptions {
  TensorProgramBackend backend = TensorProgramBackend::CPU;
  MatmulKernel kernel = MatmulKernel::Auto;
  // Used only when MetalOptimized is explicitly selected.
  ResidentOptimizationOptions optimizations = {};
  // Sessions only: device buffers are kept between calls when the plan's whole
  // allocation set fits this limit; otherwise (or with 0) every call allocates
  // and releases its own set. One-shot execution never retains buffers.
  size_t maxRetainedBufferBytes = size_t(1) << 30;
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
// Programs of any types: inputs and outputs are the bytes of the arguments and
// results, in the program's order. Elements are little-endian and dense, and
// outputs must not overlap. Sizes are checked before target work.
void executeTensorProgramBytes(const TensorProgram &,
                               std::span<const std::span<const std::byte>>,
                               std::span<const std::span<std::byte>> outputs,
                               TensorProgramRunOptions = {},
                               TensorProgramRunStatistics * = nullptr);
// All results in the program's order. The functions above and below return one
// result and reject programs with several.
std::vector<ShapedTensorF32Result> executeTensorProgramResultsF32(
    const TensorProgram &, std::span<const ShapedTensorF32Argument>,
    TensorProgramRunOptions = {}, TensorProgramRunStatistics * = nullptr);
std::vector<ShapedTensorResult> executeTensorProgramResultsI32(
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
