#ifndef SCONEML_MOVEMENT_KERNEL_H
#define SCONEML_MOVEMENT_KERNEL_H
#include "src/tensor/MapKernel.h"
#include <span>
namespace sconeml::tensor {
// The kernels that move elements and are no elementwise maps. Each has one
// thread per element of its result, of which there are `count`, one or more.
//
// Elements of a tensor around an axis lie at (outer * extent + k) * inner + c.
// Gather replaces the axis of its operand by the elements k that the indices
// select. ScatterAdd is the reverse and adds what meets in one element.
struct IndexedMovement {
  TensorDType type, indexType;
  size_t length, indices; // of the operand and of the indices
  size_t extent, inner;   // of the axis that the indices select from
};
MapKernel gatherKernel(const IndexedMovement &, size_t count);
MapKernel scatterKernel(const IndexedMovement &, size_t count);
// Rows of two or more operands with these widths, one after another.
MapKernel concatenationKernel(TensorDType, std::span<const size_t> widths,
                              size_t count);
// Elements that one thread of a scatter adds up side by side.
inline constexpr size_t ScatterWidth = 32;
} // namespace sconeml::tensor
#endif
