#ifndef SCONEML_TENSOR_INDEXING_H
#define SCONEML_TENSOR_INDEXING_H
#include "src/tensor/ScalarProgram.h"
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>
namespace sconeml::tensor {
// One addend of a flat load index computed from a flat row-major output index:
// ((index / divisor) % modulus) * stride. Modulus 0 omits the remainder.
struct IndexTerm {
  uint64_t divisor = 1, modulus = 0, stride = 1;
  bool operator==(const IndexTerm &) const = default;
};
inline std::vector<int64_t> rowMajorStrides(std::span<const int64_t> shape) {
  std::vector<int64_t> strides(shape.size());
  int64_t stride = 1;
  for (size_t axis = shape.size(); axis-- > 0; stride *= shape[axis])
    strides[axis] = stride;
  return strides;
}
// Whether a strided view reads each element of its dense buffer exactly once.
// Such views are axis permutations. Strides of unit axes are never used, but
// must stay inside the buffer. Shape products must already be checked.
inline bool isPermutedView(std::span<const int64_t> shape,
                           std::span<const int64_t> strides) {
  if (shape.size() != strides.size())
    return false;
  const auto count = std::accumulate(shape.begin(), shape.end(), int64_t{1},
                                     std::multiplies<>());
  std::vector<size_t> axes;
  for (size_t axis = 0; axis < shape.size(); ++axis) {
    if (strides[axis] < 0 || (count && strides[axis] > count))
      return false;
    if (shape[axis] != 1)
      axes.push_back(axis);
  }
  if (!count)
    return true; // nothing is read
  std::sort(axes.begin(), axes.end(),
            [&](size_t a, size_t b) { return strides[a] < strides[b]; });
  int64_t expected = 1;
  for (auto axis : axes) {
    if (strides[axis] != expected)
      return false;
    expected *= shape[axis];
  }
  return true;
}
// Whether a permuted view visits its buffer in storage order.
inline bool isContiguousView(std::span<const int64_t> shape,
                             std::span<const int64_t> strides) {
  int64_t expected = 1;
  for (size_t axis = shape.size(); axis-- > 0;) {
    if (shape[axis] == 1)
      continue;
    if (strides[axis] != expected)
      return false;
    expected *= shape[axis];
  }
  return true;
}
// Trailing-axis broadcast of a strided input over a nonempty output. Adjacent
// axes that advance together are merged, so terms are few and unique. With an
// in-bounds view every partial sum is smaller than the input element count.
inline std::vector<IndexTerm> makeIndexTerms(std::span<const int64_t> shape,
                                             std::span<const int64_t> strides,
                                             std::span<const int64_t> output) {
  if (shape.size() > output.size() || strides.size() != shape.size())
    throw std::invalid_argument("index view rank exceeds output rank");
  struct Axis {
    uint64_t extent, stride;
  };
  std::vector<Axis> axes; // innermost first
  for (size_t i = output.size(); i-- > 0;) {
    const auto extent = static_cast<uint64_t>(output[i]);
    const size_t missing = output.size() - shape.size();
    const bool present = i >= missing && shape[i - missing] != 1;
    if (present && shape[i - missing] != output[i])
      throw std::invalid_argument("index view does not broadcast to output");
    if (extent == 1)
      continue;
    const uint64_t stride =
        present ? static_cast<uint64_t>(strides[i - missing]) : 0;
    if (!axes.empty() && stride == axes.back().stride * axes.back().extent)
      axes.back().extent *= extent;
    else
      axes.push_back({extent, stride});
  }
  std::vector<IndexTerm> terms;
  uint64_t divisor = 1;
  for (size_t i = 0; i < axes.size(); divisor *= axes[i++].extent)
    if (axes[i].stride)
      terms.push_back(
          {divisor, i + 1 == axes.size() ? 0 : axes[i].extent, axes[i].stride});
  return terms;
}
inline uint64_t applyIndexTerms(std::span<const IndexTerm> terms,
                                uint64_t index) {
  uint64_t result = 0;
  for (const auto &term : terms) {
    auto coordinate = index / term.divisor;
    result +=
        (term.modulus ? coordinate % term.modulus : coordinate) * term.stride;
  }
  return result;
}
} // namespace sconeml::tensor
#endif
