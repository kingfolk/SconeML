#ifndef SCONEML_MATMUL_H
#define SCONEML_MATMUL_H
#include "src/tensor/TensorArgument.h"
#include "src/tensor/TensorFrontend.h"
#include "src/tensor/TensorIndexing.h"
#include <memory>
namespace sconeml::tensor {
inline constexpr char MatmulF32Profile[] = "f32-matmul-korder-ftz";
// Element (row, column) of a matrix is `row * rowStride + column *
// columnStride` after the start that the terms give for its batch.
struct MatmulOperand {
  size_t rowStride = 0, columnStride = 0;
  std::vector<IndexTerm> batch = {};
};
// Row-major [batch..., m, k] x [batch..., k, n]. Leading axes broadcast; batch
// b multiplies left matrix leftBatch(b) by right matrix rightBatch(b). Counts
// cover whole buffers.
struct MatmulPlan {
  size_t m = 0, k = 0, n = 0, leftCount = 0, rightCount = 0, outputCount = 0;
  size_t batch = 1;
  std::vector<int64_t> leftAxes = {}, rightAxes = {};
  // Elements between neighbours along [batch..., rows, columns] of an operand
  // whose buffer holds its axes in another order; empty if row-major.
  std::vector<int64_t> leftStrides = {}, rightStrides = {};
  // F32 or F16, on Metal. F16 elements are multiplied and added as F32 numbers,
  // and F16 results are rounded once.
  TensorDType leftType = TensorDType::F32, rightType = TensorDType::F32,
              outputType = TensorDType::F32;
  bool operator==(const MatmulPlan &) const = default;
  std::vector<int64_t> batchAxes() const;
  std::vector<int64_t> outputShape() const;
  // Batch-index terms; meaningful for a nonempty output.
  std::vector<IndexTerm> leftBatch() const;
  std::vector<IndexTerm> rightBatch() const;
  MatmulOperand left() const;
  MatmulOperand right() const;
};
struct PreparedMatmul {
  MatmulPlan plan;
  size_t left = 0, right = 1;
};
MatmulPlan makeMatmulPlan(std::span<const int64_t> left,
                          std::span<const int64_t> right);
void validateMatmulPlan(const MatmulPlan &);
PreparedMatmul prepareMatmul(const std::string &,
                             std::span<const ShapedTensorArgumentSpec>);
PreparedMatmul
validateMatmulArguments(const std::string &,
                        std::span<const ShapedTensorF32Argument>);
namespace detail {
// Owned compile-time signature; execution matches by name without reparsing.
struct MatmulSignature {
  std::vector<ShapedTensorArgumentSpec> arguments;
  PreparedMatmul prepared;
};
MatmulSignature
compileMatmulSignature(const std::string &,
                       std::span<const ShapedTensorArgumentSpec>);
PreparedMatmul
validateMatmulSignature(const MatmulSignature &,
                        std::span<const ShapedTensorF32Argument>);
} // namespace detail

// Move-only owner of a shape-specialized JIT. No input storage is retained.
// Calls are synchronous; callers must serialize use/move/destruction.
class CompiledMatmulF32CPU {
public:
  ~CompiledMatmulF32CPU();
  CompiledMatmulF32CPU(CompiledMatmulF32CPU &&) noexcept;
  CompiledMatmulF32CPU &operator=(CompiledMatmulF32CPU &&) noexcept;
  ShapedTensorF32Result execute(std::span<const ShapedTensorF32Argument>) const;
  const std::string &llvmIR() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl;
  explicit CompiledMatmulF32CPU(std::unique_ptr<Impl>);
  friend CompiledMatmulF32CPU
  compileMatmulF32CPU(const std::string &,
                      std::span<const ShapedTensorArgumentSpec>);
};
CompiledMatmulF32CPU
compileMatmulF32CPU(const std::string &,
                    std::span<const ShapedTensorArgumentSpec>);

// Empty module only. Flat borrowed input/output ABI; linalg parallel i,j and
// reduction k lower to sequential ascending-k accumulation, with no fast math.
void buildMatmulCPU(mlir::ModuleOp, const MatmulPlan &);
ShapedTensorF32Result runMatmulF32CPU(const std::string &,
                                      std::span<const ShapedTensorF32Argument>,
                                      std::string *llvmIR = nullptr);
} // namespace sconeml::tensor
#endif
