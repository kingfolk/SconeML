#ifndef SCONEML_MATMUL_GPU_H
#define SCONEML_MATMUL_GPU_H
#include "src/tensor/Matmul.h"
#include "src/tensor/MetalRuntime.h"
#include <optional>
namespace sconeml::tensor {
// All kernels but Fast produce identical bits under MatmulF32Profile. Auto
// selects one of them from the shape alone. Measured, for sessions only,
// selects the fastest one on the device. Fast permits fused operations and any
// order of terms, and uses the matrix instructions of the device where they
// apply; other matmuls behave as under Auto.
enum class MatmulKernel { Baseline, Tiled16, Blocked, Auto, Measured, Fast };
// Tested, since Metal does not specify the rounding of matrix instructions:
// every output is within (K+1) * 2^-24 * sum |a||b| of the exact result if
// neither tiny values nor overflow are involved.
inline constexpr const char *MatmulF32FastProfile = "f32-fast-1";
// Whether a kernel applies outside sessions.
bool matmulKernelIsKnown(MatmulKernel);
// Outputs that one thread of the blocked kernel computes: 1, 2, 4 or 8 in each
// direction. Larger blocks load less per output, smaller ones occupy more
// threads.
struct MatmulBlock {
  size_t rows = 4, columns = 4;
  bool operator==(const MatmulBlock &) const = default;
};
struct MatmulVariant {
  MatmulKernel kernel = MatmulKernel::Baseline; // not Auto or Measured
  // Of the blocked kernel, or for a SIMD group of the fast kernel: 8, 16 or 32,
  // and also 64 rows.
  MatmulBlock block = {};
  bool operator==(const MatmulVariant &) const = default;
};
MatmulVariant resolveMatmulKernel(MatmulKernel, const MatmulPlan &);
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
  MatmulVariant variant = {};
};
MatmulMetalProgram exportMatmulMetal(const MatmulPlan &, const MatmulVariant &);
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
// Register-blocked: 8x4 threads per group, each owning up to a block of
// outputs. Launch options accept only 0 (default) or 32 total threads.
MatmulTileLaunch planMatmulBlocked(const MatmulPlan &, MetalLaunchOptions = {},
                                   MatmulTileLimits = {}, MatmulBlock = {});
// Register-blocked: a group of 32 threads for each block of outputs.
MatmulTileLaunch planMatmulFast(const MatmulPlan &, MetalLaunchOptions,
                                MatmulTileLimits, MatmulBlock);
struct MatmulGrid {
  MatmulTileLaunch launch;
  size_t threadsX, threadsY;
};
// Two-dimensional geometry; empty for the linear baseline kernel.
std::optional<MatmulGrid> planMatmulGrid(const MatmulVariant &,
                                         const MatmulPlan &,
                                         MetalLaunchOptions = {},
                                         MatmulTileLimits = {});
namespace detail {
MatmulMetalProgram exportMatmulTiled(const MatmulPlan &);
MatmulMetalProgram exportMatmulBlocked(const MatmulPlan &, MatmulBlock);
MatmulMetalProgram exportMatmulFast(const MatmulPlan &, MatmulBlock);
// Auto in place of Fast if the device lacks matrix instructions.
MatmulKernel supportedMatmulKernel(MatmulKernel);
// The block of the fast kernel, or nothing if the result is too small for it.
std::optional<MatmulBlock> fastMatmulBlock(const MatmulPlan &);
// MSL declarations of element offsets leftBase, rightBase and outputBase for a
// batch index expression.
std::string matmulBatchOffsets(const MatmulPlan &, const std::string &batch);
// A stride in MSL: `name` holds `extent`.
std::string matmulStride(size_t stride, const char *name, size_t extent);
// The product of an index and a stride.
std::string matmulOffset(const std::string &index, size_t stride,
                         const char *name, size_t extent);
// The parameters of a kernel for the operands and the result.
std::string matmulParameters(const MatmulPlan &, const char *kernel);
// Functions for the conversion of results, if they are F16.
std::string matmulConversions(const MatmulPlan &);
// A total as an element of the result.
std::string matmulResult(const MatmulPlan &, const std::string &total);
// Whether a kernel reads operands with the strides of the plan efficiently:
// rows or columns must be contiguous.
bool matmulReadsStrides(const MatmulPlan &);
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
