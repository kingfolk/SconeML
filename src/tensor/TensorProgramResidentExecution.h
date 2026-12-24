#ifndef SCONEML_TENSOR_PROGRAM_RESIDENT_EXECUTION_H
#define SCONEML_TENSOR_PROGRAM_RESIDENT_EXECUTION_H
#include "src/tensor/TensorProgramResident.h"
namespace sconeml::tensor {
// Counts calls to native library/pipeline/queue creation, not driver-internal
// compilation passes. Warm execution measures the same instrumented call sites.
struct MetalCompilationEvents {
  uint64_t libraryCompilations = 0, pipelineCreations = 0,
           commandQueueCreations = 0;
  bool operator==(const MetalCompilationEvents &) const = default;
  MetalCompilationEvents &operator+=(const MetalCompilationEvents &other) {
    libraryCompilations += other.libraryCompilations;
    pipelineCreations += other.pipelineCreations;
    commandQueueCreations += other.commandQueueCreations;
    return *this;
  }
};
struct TensorProgramMetalCompilationStatistics {
  MetalCompilationEvents events;
  double prepareMs = 0;
};
struct TensorProgramResidentStatistics {
  MetalExecutionStats metal;
  size_t constantUploadBytes = 0, zeroInitializations = 0;
  MetalCompilationEvents compilation;
};
bool residentTensorMetalIsAvailable();
// Results follow the program's order. Functions that return one result reject
// programs with several.
template <class Result, class Arg>
std::vector<Result>
executeTensorProgramResidentGPU(const TensorProgramResidentPlan &,
                                std::span<const Arg>,
                                TensorProgramResidentStatistics *);
ShapedTensorF32Result
executeTensorProgramF32ResidentGPU(const TensorProgramResidentPlan &,
                                   std::span<const ShapedTensorF32Argument>,
                                   TensorProgramResidentStatistics * = nullptr);
ShapedTensorResult
executeTensorProgramI32ResidentGPU(const TensorProgramResidentPlan &,
                                   std::span<const ShapedTensorArgument>,
                                   TensorProgramResidentStatistics * = nullptr);
ShapedTensorF32Result
runTensorProgramF32ResidentGPU(const std::string &,
                               std::span<const ShapedTensorF32Argument>,
                               MatmulKernel = MatmulKernel::Baseline,
                               TensorProgramResidentStatistics * = nullptr);
ShapedTensorResult
runTensorProgramI32ResidentGPU(const std::string &,
                               std::span<const ShapedTensorArgument>,
                               TensorProgramResidentStatistics * = nullptr);
ShapedTensorF32Result runTensorProgramF32OptimizedGPU(
    const std::string &, std::span<const ShapedTensorF32Argument>,
    ResidentOptimizationOptions = {}, MatmulKernel = MatmulKernel::Baseline,
    TensorProgramResidentStatistics * = nullptr);
ShapedTensorResult
runTensorProgramI32OptimizedGPU(const std::string &,
                                std::span<const ShapedTensorArgument>,
                                ResidentOptimizationOptions = {},
                                TensorProgramResidentStatistics * = nullptr);
} // namespace sconeml::tensor
#endif
