#ifndef SCONEML_MATMUL_METAL_H
#define SCONEML_MATMUL_METAL_H
#include "src/tensor/MatmulGPU.h"
#include <string_view>
namespace sconeml::tensor::detail {
std::string_view matmulMetalArithmetic();
// Private platform boundary. Pipeline resources and optional fixed-size buffers
// live in this owner. Execution and cache mutation must be externally
// serialized.
class MatmulMetalExecutor {
public:
  virtual ~MatmulMetalExecutor() = default;
  virtual void execute(std::span<const MetalByteInput>, std::span<std::byte>,
                       MetalLaunchOptions, MetalExecutionStats *) const = 0;
};
std::unique_ptr<MatmulMetalExecutor>
compileMatmulMetal(const MatmulMetalProgram &, MatmulBufferPolicy);
} // namespace sconeml::tensor::detail
#endif
