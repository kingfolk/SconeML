#ifndef SCONEML_TENSOR_PROGRAM_METAL_STAGES_H
#define SCONEML_TENSOR_PROGRAM_METAL_STAGES_H
#include "src/tensor/GPURunner.h"
#include "src/tensor/SumGPU.h"
#include "src/tensor/TensorProgramGPU.h"
#include <variant>
namespace sconeml::tensor::detail {
// Values without a stage are leaves or share their operand's storage.
using ProgramMetalStage = std::variant<std::monostate, ShapedMetalProgram,
                                       SumMetalProgram, MatmulMetalProgram>;
struct ProgramMetalStages {
  std::vector<ProgramMetalStage> stages;
  bool device = false;
};
// The operands a node's kernel reads, in the order it binds them.
std::vector<size_t> stageOperands(const TensorProgram &, size_t);
ProgramMetalStages prepareTensorProgramStages(const TensorProgram &,
                                              MatmulKernel);
} // namespace sconeml::tensor::detail
#endif
