#include "src/tensor/TensorProgramAPI.h"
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
  std::cout << "SconeML " << TensorProgramVersion << ": sum(a+1) = 9\n";
}
