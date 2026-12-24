#ifndef SCONEML_MOVEMENT_H
#define SCONEML_MOVEMENT_H
#include "src/tensor/GPURunner.h"
#include "src/tensor/TensorProgram.h"
#include <span>
#include <vector>
namespace sconeml::tensor::detail {
// Slice, Concatenate, Gather, Broadcast and ScatterAdd nodes of a verified
// graph. Each result element is the bits of one operand element, except that
// ScatterAdd adds elements that meet, as Sum adds two. F16 totals are F32 until
// they are rounded.
//
// The operands that have elements, in order. These are what a node reads.
std::vector<size_t> movementOperands(std::span<const TensorValue>,
                                     const TensorValue &);
// One thread per element, some of which do nothing. Buffers are
// movementOperands, the output and the element count.
ShapedMetalProgram exportMovementMetal(std::span<const TensorValue>,
                                       const TensorValue &);
// `operands` follows movementOperands. F16 elements and indices are given
// widened, and the totals of ScatterAdd are left to the caller to round.
void moveCPU(std::span<const TensorValue>, const TensorValue &,
             std::span<const std::span<const uint32_t>> operands,
             std::span<uint32_t> output);
} // namespace sconeml::tensor::detail
#endif
