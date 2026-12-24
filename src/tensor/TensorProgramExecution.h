#ifndef SCONEML_TENSOR_PROGRAM_EXECUTION_H
#define SCONEML_TENSOR_PROGRAM_EXECUTION_H
#include "src/tensor/TensorArgument.h"
#include "src/tensor/TensorProgram.h"
namespace sconeml::tensor {
// Whole program validation precedes any target work. Each operation uses the
// existing production MLIR/JIT implementation and owns its materialized output.
// Results follow the program's order.
template <class Result, class Arg>
std::vector<Result> executeTensorProgramCPU(const TensorProgram &,
                                            std::span<const Arg>);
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
