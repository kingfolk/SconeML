#ifndef SCONEML_TENSOR_PROGRAM_VALIDATION_H
#define SCONEML_TENSOR_PROGRAM_VALIDATION_H
#include "src/tensor/TensorProgram.h"
#include <string_view>
namespace sconeml::tensor::detail {
bool tensorProgramIdentifier(std::string_view);
void verifyTensorProgramSignature(std::span<const ShapedTensorArgumentSpec>,
                                  TensorDType);
// Checks fields, arity and topology before accessing any referenced value.
// Returns the inferred shape; does not trust the supplied result shape. Also
// checks the node's dtype, given that of the program.
std::vector<int64_t>
inferTensorValueShape(const TensorValue &,
                      std::span<const TensorValue> previous,
                      std::span<const ShapedTensorArgumentSpec>, TensorDType);
// Operand strides of a verified Transpose node's axes.
std::vector<int64_t> transposeStrides(std::span<const TensorValue>,
                                      const TensorValue &);
// Whether a verified Transpose node reorders its operand's elements.
bool transposeMovesData(std::span<const TensorValue>, const TensorValue &);
// Whether a verified node has its operand's elements in the same order.
bool keepsStorageOrder(std::span<const TensorValue>, const TensorValue &);
// Nodes without operands. Their elements are known without computation.
bool isLeaf(TensorOp);
// The bits of a number that the type holds exactly.
uint32_t integerBits(int32_t, TensorDType);
// Writes the elements of a Constant or Range node.
void writeLeaf(const TensorValue &, std::span<std::byte>);
// Slice, Concatenate, Gather, Broadcast and ScatterAdd, see Movement.h.
bool isMovement(TensorOp);
// The value whose storage a verified value shares: reshapes, and other nodes
// that keep every element in order, own no storage.
size_t tensorValueStorage(const TensorProgram &, size_t);
} // namespace sconeml::tensor::detail
#endif
