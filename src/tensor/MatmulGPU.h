#ifndef SCONEML_MATMUL_GPU_H
#define SCONEML_MATMUL_GPU_H
#include "src/tensor/Matmul.h"
#include "src/tensor/MetalRuntime.h"
namespace sconeml::tensor {
enum class MatmulBufferPolicy { FreshPerCall, Reuse };
// Explicit, move-only pipeline owner. Calls are synchronous and must be
// serialized.
class CompiledMatmulF32GPU {
public:
  ~CompiledMatmulF32GPU();
  CompiledMatmulF32GPU(CompiledMatmulF32GPU &&) noexcept;
  CompiledMatmulF32GPU &operator=(CompiledMatmulF32GPU &&) noexcept;
  ShapedTensorF32Result
      execute(std::span<const ShapedTensorF32Argument>, MetalLaunchOptions = {},
              MetalExecutionStats *statistics = nullptr) const;
  const std::string &metalSource() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl;
  explicit CompiledMatmulF32GPU(std::unique_ptr<Impl>);
  friend CompiledMatmulF32GPU
  compileMatmulF32GPU(const std::string &,
                      std::span<const ShapedTensorArgumentSpec>,
                      MatmulBufferPolicy);
};
CompiledMatmulF32GPU
compileMatmulF32GPU(const std::string &,
                    std::span<const ShapedTensorArgumentSpec>,
                    MatmulBufferPolicy = MatmulBufferPolicy::FreshPerCall);

struct MatmulMetalProgram {
  MatmulPlan plan;
  MetalKernelLayout layout;
  std::string profile, source, entrypoint;
};
MatmulMetalProgram exportMatmulMetal(const MatmulPlan &);
MetalLaunch
validateMatmulMetal(const MatmulMetalProgram &, MetalElementType actual,
                    std::span<const size_t> inputElements,
                    size_t outputElements, MetalLaunchOptions = {},
                    size_t maxBytes = std::numeric_limits<size_t>::max());
namespace detail {
void runMatmulMetalBytes(const MatmulMetalProgram &, MetalElementType,
                         std::span<const MetalByteInput>, std::span<std::byte>,
                         MetalLaunchOptions = {},
                         MetalExecutionStats *statistics = nullptr);
}
ShapedTensorF32Result
runMatmulF32GPU(const std::string &, std::span<const ShapedTensorF32Argument>,
                std::string *source = nullptr, MetalLaunchOptions = {},
                MetalExecutionStats *statistics = nullptr);
} // namespace sconeml::tensor
#endif
