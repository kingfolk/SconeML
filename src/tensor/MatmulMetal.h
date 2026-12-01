#ifndef SCONEML_MATMUL_METAL_H
#define SCONEML_MATMUL_METAL_H
#include "src/tensor/MatmulGPU.h"
namespace sconeml::tensor::detail {
// Private platform boundary. Immutable pipeline resources live in this owner;
// per-call buffers/commands are retained through synchronous completion.
class MatmulMetalExecutor {
public:
  virtual ~MatmulMetalExecutor() = default;
  virtual void execute(std::span<const MetalByteInput>, std::span<std::byte>,
                       MetalLaunchOptions, MetalExecutionStats *) const = 0;
};
std::unique_ptr<MatmulMetalExecutor>
compileMatmulMetal(const MatmulMetalProgram &);
} // namespace sconeml::tensor::detail
#endif
