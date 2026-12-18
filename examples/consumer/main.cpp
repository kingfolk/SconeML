#include "src/tensor/TensorProgramAPI.h"
#include "src/tensor/TensorProgramExecution.h"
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
  std::cout << "SconeML " << TensorProgramVersion << ": sum(a+1) = 9\n";
}
