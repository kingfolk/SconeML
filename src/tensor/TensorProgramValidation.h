#ifndef SCONEML_TENSOR_PROGRAM_VALIDATION_H
#define SCONEML_TENSOR_PROGRAM_VALIDATION_H
#include "src/tensor/TensorProgram.h"
#include <string_view>
namespace sconeml::tensor::detail {
bool tensorProgramIdentifier(std::string_view);
void verifyTensorProgramSignature(std::span<const ShapedTensorArgumentSpec>,
                                  TensorDType);
// Checks fields, arity and topology before accessing any referenced value.
// Returns the inferred shape; does not trust the supplied result shape.
std::vector<int64_t>
inferTensorValueShape(const TensorValue &,
                      std::span<const TensorValue> previous,
                      std::span<const ShapedTensorArgumentSpec>, TensorDType);
} // namespace sconeml::tensor::detail
#endif
