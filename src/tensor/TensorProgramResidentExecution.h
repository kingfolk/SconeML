#ifndef SCONEML_TENSOR_PROGRAM_RESIDENT_EXECUTION_H
#define SCONEML_TENSOR_PROGRAM_RESIDENT_EXECUTION_H
#include "src/tensor/TensorProgramResident.h"
namespace sconeml::tensor {
struct TensorProgramResidentStatistics {
  MetalExecutionStats metal;
  size_t constantUploadBytes = 0, zeroInitializations = 0;
};
bool residentTensorMetalIsAvailable();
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
