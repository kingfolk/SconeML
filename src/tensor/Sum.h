#ifndef SCONEML_SUM_H
#define SCONEML_SUM_H
#include "mlir/IR/BuiltinOps.h"
#include "src/tensor/TensorArgument.h"
#include "src/tensor/TensorFrontend.h"
#include <optional>

namespace sconeml::tensor {
// Scalar output is explicit: shape {} owns exactly one element. Inputs have
// rank 1 to MaxTensorRank. Both backends use a fixed 256-lane adjacent-pair
// tree.
template <typename T> struct SumResult {
  std::vector<T> values;
  std::vector<int64_t> shape;
};
using SumI32Result = SumResult<int32_t>;
using SumF32Result = SumResult<float>;
// Extrema are ordered as ScalarOp Minimum and Maximum. Any NaN gives the NaN
// 0x7fc00000, so they do not depend on the order of elements.
enum class Reduction { Sum, Minimum, Maximum };
struct SumExpression {
  std::string map;
  std::optional<int64_t> axis;
};
// Output row r reduces elements
//   (r / inputStride) * baseStride + r % inputStride + k * inputStride
// for ascending k < length. inputStride is the product of the extents inside
// the reduced axis.
struct SumPlan {
  std::vector<int64_t> inputShape, outputShape;
  std::optional<int64_t> axis;
  size_t inputCount = 0, outputCount = 0, length = 0, baseStride = 0,
         inputStride = 1;
  Reduction reduction = Reduction::Sum;
  bool operator==(const SumPlan &) const = default;
};
SumExpression parseSumExpression(const std::string &source);
// Rejects an extremum of no elements.
SumPlan makeSumPlan(std::span<const int64_t> shape, std::optional<int64_t> axis,
                    Reduction = Reduction::Sum);
void validateSumPlan(const SumPlan &plan);
// Translation never embeds input values. Returns a canonical explicit identity
// and reduction-iterator tree module, with flat input/output C ABI buffers.
void buildSumCPU(mlir::ModuleOp module, const SumPlan &plan, bool f32);
// Extrema of row-major elements given as their bits.
void reduceExtremumCPU(const SumPlan &, bool f32, std::span<const uint32_t>,
                       std::span<uint32_t>);
SumPlan prepareSum(const std::string &source,
                   std::span<const ShapedTensorArgumentSpec> arguments,
                   bool f32);
SumI32Result runSumI32CPU(const std::string &,
                          std::span<const ShapedTensorArgument>,
                          std::string *llvmIR = nullptr);
SumF32Result runSumF32CPU(const std::string &,
                          std::span<const ShapedTensorF32Argument>,
                          std::string *llvmIR = nullptr);
} // namespace sconeml::tensor
#endif
