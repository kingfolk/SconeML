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

// Which elements of an operand are neighbours in memory: those of one line (a
// row of the left matrix, a column of the right one) for successive terms,
// those of one term for successive lines, or neither.
enum class MatmulLayout { Terms, Lines, Strided };
struct MatmulOperandShape {
  bool half = false;
  MatmulLayout layout = MatmulLayout::Strided;
  // Matrix b begins at b * stride, or, if some axes of the batch broadcast but
  // not all, at the sum of so many terms b / divisor % extent * stride.
  size_t batchTerms = 0;
  bool operator==(const MatmulOperandShape &) const = default;
};
// Everything that a kernel other than Fast depends on. All sizes of tensors are
// parameters. So there are finitely many kernels for each number of batch
// terms, and tests prove for them that no launch that meets their requirements
// has a data race or an index outside a buffer.
struct MatmulKernelShape {
  MatmulKernel kernel = MatmulKernel::Baseline;
  MatmulOperandShape left, right;
  bool halfResult = false;
  // Of the blocked kernel: the outputs of a thread, 1, 2, 3, 4 or 8 in each
  // direction, and whether each thread tests the terms that it holds.
  MatmulBlock block{1, 1};
  bool held = false;
  bool operator==(const MatmulKernelShape &) const = default;
};
inline constexpr size_t MatmulChunk = 32; // terms that are tested together
// In the text form of docs/kernels.md. The buffers are a, b and output.
std::string matmulKernelText(const MatmulKernelShape &);
struct MatmulMetalProgram {
  MatmulPlan plan;
  MetalKernelLayout layout;
  std::string profile, source, entrypoint;
  MatmulVariant variant = {};
  // Constants of the source: the lengths of the buffers, then the parameters of
  // the kernel.
  std::vector<uint32_t> arguments = {};
  // Not of the fast kernel, or if there is nothing to compute.
  std::optional<MatmulKernelShape> shape = {};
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
// All but the source, for the fast kernel and for the others.
MatmulMetalProgram matmulProgram(const MatmulPlan &, const MatmulVariant &);
MatmulMetalProgram exportMatmulFast(const MatmulPlan &, MatmulBlock);
// The kernel that computes a nonempty result other than Fast.
MatmulKernelShape matmulKernelShape(const MatmulPlan &, const MatmulVariant &);
// Outputs of a thread of the blocked kernel. Results smaller than the block
// take a smaller one.
MatmulBlock matmulOutputs(const MatmulPlan &, MatmulBlock);
// Whether threads of the blocked kernel test the terms that they hold.
bool holdsMatmulTerms(const MatmulPlan &);
// Auto in place of Fast if the device lacks matrix instructions.
MatmulKernel supportedMatmulKernel(MatmulKernel);
// The block of the fast kernel, or nothing if the result is too small for it.
std::optional<MatmulBlock> fastMatmulBlock(const MatmulPlan &);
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
