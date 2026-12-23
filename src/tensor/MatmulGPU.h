#ifndef SCONEML_MATMUL_GPU_H
#define SCONEML_MATMUL_GPU_H
#include "src/tensor/Matmul.h"
#include "src/tensor/MetalRuntime.h"
#include <optional>
namespace sconeml::tensor {
// All kernels produce identical bits under MatmulF32Profile. Auto selects the
// preferred kernel for the target (currently Blocked).
enum class MatmulKernel { Baseline, Tiled16, Blocked, Auto };
MatmulKernel resolveMatmulKernel(MatmulKernel);
bool matmulKernelIsKnown(MatmulKernel);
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
                      MatmulBufferPolicy, MatmulKernel);
};
CompiledMatmulF32GPU
compileMatmulF32GPU(const std::string &,
                    std::span<const ShapedTensorArgumentSpec>,
                    MatmulBufferPolicy = MatmulBufferPolicy::FreshPerCall,
                    MatmulKernel = MatmulKernel::Baseline);

struct MatmulMetalProgram {
  MatmulPlan plan;
  MetalKernelLayout layout;
  std::string profile, source, entrypoint;
  MatmulKernel kernel = MatmulKernel::Baseline;
};
MatmulMetalProgram exportMatmulMetal(const MatmulPlan &,
                                     MatmulKernel = MatmulKernel::Baseline);
// Fixed 16x16 threads, two 16x16 f32 shared tiles. All indices remain u32.
struct MatmulTileLimits {
  size_t maxThreads = std::numeric_limits<uint32_t>::max();
  size_t maxWidth = std::numeric_limits<uint32_t>::max();
  size_t maxHeight = std::numeric_limits<uint32_t>::max();
  size_t maxSharedBytes = std::numeric_limits<size_t>::max();
  size_t maxBufferBytes = std::numeric_limits<size_t>::max();
};
struct MatmulTileLaunch {
  size_t groupsX = 0, groupsY = 0, innerTiles = 0, sharedBytes = 0;
  size_t groupsZ = 1; // one layer of groups per batch
  bool operator==(const MatmulTileLaunch &) const = default;
};
// Pure checked geometry. Zero/K=0 identities require no device resources.
// Tiled launch options accept only 0 (default) or 256 total threads.
MatmulTileLaunch planMatmulTiled(const MatmulPlan &, MetalLaunchOptions = {},
                                 MatmulTileLimits = {});
// Register-blocked: 8x4 threads per group, each owning up to 4x4 outputs.
// Launch options accept only 0 (default) or 32 total threads.
MatmulTileLaunch planMatmulBlocked(const MatmulPlan &, MetalLaunchOptions = {},
                                   MatmulTileLimits = {});
struct MatmulGrid {
  MatmulTileLaunch launch;
  size_t threadsX, threadsY;
};
// Two-dimensional geometry; empty for the linear baseline kernel.
std::optional<MatmulGrid> planMatmulGrid(MatmulKernel, const MatmulPlan &,
                                         MetalLaunchOptions = {},
                                         MatmulTileLimits = {});
namespace detail {
MatmulMetalProgram exportMatmulTiled(const MatmulPlan &);
MatmulMetalProgram exportMatmulBlocked(const MatmulPlan &);
// MSL declarations of element offsets leftBase, rightBase and outputBase for a
// batch index expression.
std::string matmulBatchOffsets(const MatmulPlan &, const std::string &batch);
} // namespace detail
// Returns count/bytes/total groups; use planMatmulTiled for tiled x/y geometry.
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
ShapedTensorF32Result runMatmulF32GPU(const std::string &,
                                      std::span<const ShapedTensorF32Argument>,
                                      std::string *source = nullptr,
                                      MetalLaunchOptions = {},
                                      MetalExecutionStats *statistics = nullptr,
                                      MatmulKernel = MatmulKernel::Baseline);
} // namespace sconeml::tensor
#endif
