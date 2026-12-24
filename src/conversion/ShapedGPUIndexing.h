#ifndef SCONEML_SHAPED_GPU_INDEXING_H
#define SCONEML_SHAPED_GPU_INDEXING_H
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "src/tensor/MetalRuntime.h"
#include "src/tensor/ScalarProgram.h"
#include "src/tensor/TensorFrontend.h"
#include "src/tensor/TensorIndexing.h"
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <vector>

namespace sconeml {
using tensor::MixedFloatProfile;
// `types` are the elements of all inputs and the output.
inline void describeElements(tensor::MetalKernelLayout &layout,
                             const std::vector<mlir::Type> &types,
                             mlir::StringAttr profile) {
  using tensor::MetalFloatProfile;
  auto name = [](mlir::Type type) {
    return type.isF32()                         ? tensor::MetalElementType::F32
           : type.getIntOrFloatBitWidth() == 16 ? tensor::MetalElementType::F16
                                                : tensor::MetalElementType::I32;
  };
  layout.elementType = name(types.back());
  layout.elementByteSize = tensor::elementBytes(layout.elementType);
  layout.floatProfile = !profile ? MetalFloatProfile::None
                        : profile.getValue() == MixedFloatProfile
                            ? MetalFloatProfile::Mixed
                            : MetalFloatProfile::SignedFTZ;
  if (layout.floatProfile == MetalFloatProfile::Mixed)
    for (size_t i = 0; i + 1 < types.size(); ++i)
      layout.inputTypes.push_back(name(types[i]));
}
// Flattened loads of broadcast and axis-permuted dense inputs. An input without
// terms always loads element zero. This describes target indexing, not a
// general affine/view execution API.
struct BroadcastIndexPlan {
  tensor::MetalKernelLayout layout;
  std::vector<std::vector<tensor::IndexTerm>> inputs;
};
inline size_t checkedGPUShapeCount(const std::vector<int64_t> &shape) {
  if (shape.empty() || shape.size() > tensor::MaxTensorRank)
    throw std::invalid_argument("GPU shape rank must be between 1 and 8");
  for (auto extent : shape)
    if (extent < 0)
      throw std::invalid_argument("GPU shape extents must be nonnegative");
  const auto limit = std::min<uint64_t>(
      std::vector<int32_t>().max_size(),
      std::min<uint64_t>(std::numeric_limits<int64_t>::max(),
                         std::numeric_limits<size_t>::max() / sizeof(int32_t)));
  uint64_t count = 1;
  for (size_t axis = shape.size(); axis-- > 0;) {
    const auto extent = static_cast<uint64_t>(shape[axis]);
    if (extent && count > limit / extent)
      throw std::invalid_argument(
          "GPU shape exceeds host index/byte/capacity range");
    count *= extent;
  }
  if (count > std::numeric_limits<uint32_t>::max())
    throw std::invalid_argument("shaped GPU element count exceeds u32 range");
  return count;
}
inline BroadcastIndexPlan
makeBroadcastIndexPlan(const std::vector<std::vector<int64_t>> &inputs,
                       const std::vector<std::vector<int64_t>> &strides,
                       const std::vector<int64_t> &output) {
  if (inputs.empty() || inputs.size() > tensor::MaxMapInputs ||
      strides.size() != inputs.size())
    throw std::invalid_argument("GPU broadcast input count outside limit");
  BroadcastIndexPlan plan;
  plan.layout.outputElementCount = checkedGPUShapeCount(output);
  size_t rank = 1;
  for (const auto &shape : inputs) {
    plan.layout.inputElementCounts.push_back(checkedGPUShapeCount(shape));
    rank = std::max(rank, shape.size());
  }
  std::vector<int64_t> inferred(rank, 1);
  for (const auto &shape : inputs)
    for (size_t axis = 0; axis < shape.size(); ++axis) {
      auto &extent = inferred[rank - shape.size() + axis];
      if (extent == shape[axis])
        continue;
      if (extent == 1)
        extent = shape[axis];
      else if (shape[axis] != 1)
        throw std::invalid_argument("incompatible GPU broadcast dimensions");
    }
  if (inferred != output)
    throw std::invalid_argument(
        "GPU output shape does not match broadcast inputs");
  for (size_t i = 0; i < inputs.size(); ++i) {
    if (!tensor::isPermutedView(inputs[i], strides[i]))
      throw std::invalid_argument("GPU input strides do not permute storage");
    // Terms sum to an in-bounds index and every divisor, modulus and stride is
    // positive and at most the u32 output count. Empty output never loads.
    if (plan.layout.outputElementCount)
      plan.inputs.push_back(
          tensor::makeIndexTerms(inputs[i], strides[i], output));
    else
      plan.inputs.emplace_back();
  }
  return plan;
}
} // namespace sconeml
#endif
