#ifndef SCONEML_MATMUL_H
#define SCONEML_MATMUL_H
#include "src/tensor/TensorArgument.h"
#include "src/tensor/TensorFrontend.h"
namespace sconeml::tensor {
inline constexpr char MatmulF32Profile[] = "f32-matmul-korder-ftz";
struct MatmulPlan {
  size_t m = 0, k = 0, n = 0, leftCount = 0, rightCount = 0, outputCount = 0;
  bool operator==(const MatmulPlan &) const = default;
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
// Empty module only. Flat borrowed input/output ABI; linalg parallel i,j and
// reduction k lower to sequential ascending-k accumulation, with no fast math.
void buildMatmulCPU(mlir::ModuleOp, const MatmulPlan &);
ShapedTensorF32Result runMatmulF32CPU(const std::string &,
                                      std::span<const ShapedTensorF32Argument>,
                                      std::string *llvmIR = nullptr);
} // namespace sconeml::tensor
#endif
