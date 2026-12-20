#include "src/tensor/TensorProgramAPI.h"
#include "src/tensor/TensorProgramExecution.h"
#include "src/tensor/TensorProgramSession.h"
#include <array>
#include <iostream>
#include <stdexcept>
int main() {
  using namespace sconeml::tensor;
  static_assert(__cplusplus >= 202002L);
  std::vector<int32_t> data{1, 2, 3};
  std::array<ShapedTensorArgument, 1> inputs{{{"a", data, {3}}}};
  auto result = runTensorProgramI32("sum(a+1)", inputs);
  if (!result.shape.empty() || result.values != std::vector<int32_t>{9})
    throw std::runtime_error("independent consumer result differs");
  std::array<ShapedTensorArgumentSpec, 1> signature{{{"a", 3, {3}}}};
  TensorProgramBuilder builder(signature, TensorDType::I32);
  auto added =
      builder.binary(TensorOp::Add, builder.input(0), builder.constantBits(1));
  auto program = builder.build(builder.sum(added));
  verifyTensorProgram(program);
  auto built = executeTensorProgramI32CPU(program, inputs);
  if (built.values != result.values || built.shape != result.shape)
    throw std::runtime_error("independent builder consumer result differs");
  auto identity = compileTensorProgramMetal(
      prepareTensorProgram("a", signature, TensorDType::I32));
  TensorProgramResidentStatistics stats;
  auto copied = identity.executeI32(inputs, &stats);
  if (copied.values != data || stats.compilation != MetalCompilationEvents{} ||
      identity.compilationStatistics().events != MetalCompilationEvents{})
    throw std::runtime_error("independent compiled-session consumer differs");
  std::cout << "SconeML " << TensorProgramVersion << ": sum(a+1) = 9\n";
}
