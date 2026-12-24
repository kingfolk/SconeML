#ifndef SCONEML_TENSOR_PROGRAM_GPU_H
#define SCONEML_TENSOR_PROGRAM_GPU_H
#include "src/tensor/MatmulGPU.h"
#include "src/tensor/TensorProgramExecution.h"
namespace sconeml::tensor {
struct TensorProgramMetalStage {
  size_t value;
  MetalExecutionStats metal;
};
struct TensorProgramMetalStatistics {
  std::vector<TensorProgramMetalStage> stages;
};
// Device-free complete export/preflight; returns whether any stage needs Metal.
// An invalid kernel enum fails even if this program contains no matmul.
bool validateTensorProgramGPU(const TensorProgram &,
                              MatmulKernel = MatmulKernel::Baseline);
// As executeTensorProgramBytesCPU.
void executeTensorProgramBytesGPU(const TensorProgram &,
                                  std::span<const std::span<const std::byte>>,
                                  std::span<const std::span<std::byte>> outputs,
                                  MatmulKernel, TensorProgramMetalStatistics *);
// Functions that return one result reject programs with several.
ShapedTensorF32Result
executeTensorProgramF32GPU(const TensorProgram &,
                           std::span<const ShapedTensorF32Argument>,
                           MatmulKernel = MatmulKernel::Baseline,
                           TensorProgramMetalStatistics * = nullptr);
ShapedTensorResult
executeTensorProgramI32GPU(const TensorProgram &,
                           std::span<const ShapedTensorArgument>,
                           TensorProgramMetalStatistics * = nullptr);
ShapedTensorF32Result
runTensorProgramF32GPU(const std::string &,
                       std::span<const ShapedTensorF32Argument>,
                       MatmulKernel = MatmulKernel::Baseline,
                       TensorProgramMetalStatistics * = nullptr);
ShapedTensorResult
runTensorProgramI32GPU(const std::string &,
                       std::span<const ShapedTensorArgument>,
                       TensorProgramMetalStatistics * = nullptr);
} // namespace sconeml::tensor
#endif
