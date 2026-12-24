#ifndef SCONEML_TENSOR_PROGRAM_EXECUTION_H
#define SCONEML_TENSOR_PROGRAM_EXECUTION_H
#include "src/tensor/TensorArgument.h"
#include "src/tensor/TensorProgram.h"
namespace sconeml::tensor {
// Whole program validation precedes any target work. Each operation uses the
// existing production MLIR/JIT implementation and owns its materialized output.
// Inputs and outputs are the bytes of the program's arguments and results, in
// order. Outputs must not overlap.
void executeTensorProgramBytesCPU(
    const TensorProgram &, std::span<const std::span<const std::byte>>,
    std::span<const std::span<std::byte>> outputs);
// Functions for one type reject programs with other inputs or results.
// Functions that return one result reject programs with several.
ShapedTensorF32Result
executeTensorProgramF32CPU(const TensorProgram &,
                           std::span<const ShapedTensorF32Argument>);
ShapedTensorResult
executeTensorProgramI32CPU(const TensorProgram &,
                           std::span<const ShapedTensorArgument>);
ShapedTensorF32Result
runTensorProgramF32CPU(const std::string &,
                       std::span<const ShapedTensorF32Argument>);
ShapedTensorResult
runTensorProgramI32CPU(const std::string &,
                       std::span<const ShapedTensorArgument>);
} // namespace sconeml::tensor
#endif
