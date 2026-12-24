#ifndef SCONEML_SUM_GPU_H
#define SCONEML_SUM_GPU_H
#include "src/kernel/KernelProgram.h"
#include "src/tensor/MetalRuntime.h"
#include "src/tensor/Sum.h"
namespace sconeml::tensor {
struct ShapedMetalProgram;
struct MapElement;
enum class SumGPUExecution { Resident, HostMaterialized };
struct SumGPUStatistics {
  double frontendMs = 0, totalMs = 0;
  MetalExecutionStats map, reduction, composed;
};
// Where the elements of row r are, by ascending k:
//   Rows     r * length + k
//   Columns  r + k * rows
//   Between  r / inner * (length * inner) + r % inner + k * inner
enum class SumLayout { Rows, Columns, Between };
// Everything that a reduction kernel depends on. All sizes of tensors are
// parameters, but for the rows of at most 256 elements that one thread reduces.
// So there are finitely many kernels, and tests prove for each that no launch
// that meets its requirements has a data race or an index outside a buffer.
struct SumKernelShape {
  MetalElementType type = MetalElementType::I32;
  Reduction reduction = Reduction::Sum;
  // Whether the kernel reads elements, not partial results, and writes them.
  bool first = true, last = true;
  SumLayout layout = SumLayout::Rows;
  size_t threads = 1; // that share a tree of 256 leaves
  size_t leaves = 4;  // of each of several threads
  size_t length = 0;  // of a row, for one thread
  bool operator==(const SumKernelShape &) const = default;
};
inline constexpr size_t SumRowsPerGroup = 64; // if one thread reduces each
// In the text form of docs/kernels.md. The buffers are input and output.
std::string sumKernelText(const SumKernelShape &);
struct SumKernel {
  SumKernelShape shape;
  std::string text, source;
  bool operator==(const SumKernel &) const = default;
};
inline constexpr char SumEntrypoint[] = "compute_kernel";
// One launch of a kernel. Its results are the elements or, for more than one
// part, the input of the next dispatch.
struct SumDispatch {
  size_t kernel = 0, length = 0, parts = 0, groupCount = 0; // of results
  size_t groups = 0, threads = 0;                           // per group
  // The block that follows the buffers: their lengths, then the parameters.
  std::vector<uint32_t> arguments{};
  bool operator==(const SumDispatch &) const = default;
};
struct SumMetalProgram {
  SumPlan plan;
  MetalElementType dtype = MetalElementType::I32;
  size_t width = 256, elementBytes = 4; // leaves of one tree
  std::string profile;
  std::vector<SumKernel> kernels; // in the order of their first dispatch
  std::vector<SumDispatch> dispatches;
  const std::string &sourceOf(size_t dispatch) const {
    return kernels.at(dispatches.at(dispatch).kernel).source;
  }
  // Of the first dispatch.
  std::string source() const { return kernels.empty() ? "" : sourceOf(0); }
};
// F16 elements are reduced as F32 numbers, also between dispatches, and the
// result is rounded once.
SumMetalProgram exportSumMetal(const SumPlan &, MetalElementType,
                               MetalLaunchOptions = {});
inline SumMetalProgram exportSumMetal(const SumPlan &plan, bool f32,
                                      MetalLaunchOptions options = {}) {
  return exportSumMetal(
      plan, f32 ? MetalElementType::F32 : MetalElementType::I32, options);
}
// Reduces the elements that a map computes, without storing them. The buffers
// of the map take the place of the input in the first dispatch.
SumMetalProgram exportMapSumMetal(const SumPlan &, MetalElementType,
                                  const MapElement &);
// Of the partial results that one dispatch leaves to the next.
inline constexpr size_t SumPartialBytes = 4;
// Verifies canonical metadata, dispatch dependencies/source, typed capacities
// and checked byte limits before any device access or buffer allocation.
void validateSumMetal(
    const SumMetalProgram &, MetalElementType actualType, size_t inputElements,
    size_t outputElements,
    size_t maxBufferBytes = std::numeric_limits<size_t>::max());
namespace detail {
// Checks the map->sum shape/type boundary and every host span before Metal.
ShapedMetalLaunch validateMapSumMetalBytes(
    const ShapedMetalProgram &, const SumMetalProgram &, MetalElementType,
    std::span<const MetalByteInput>, std::span<std::byte>,
    size_t maxBufferBytes = std::numeric_limits<size_t>::max());
void runMapSumMetalBytes(const ShapedMetalProgram &, const SumMetalProgram &,
                         MetalElementType, std::span<const MetalByteInput>,
                         std::span<std::byte>,
                         MetalExecutionStats *statistics = nullptr);
void runSumMetalBytes(const SumMetalProgram &, MetalElementType actualType,
                      std::span<const std::byte> input,
                      std::span<std::byte> output,
                      MetalExecutionStats *statistics = nullptr);
} // namespace detail
SumI32Result
runSumI32GPU(const std::string &, std::span<const ShapedTensorArgument>,
             std::string *source = nullptr, MetalLaunchOptions = {},
             SumGPUStatistics *statistics = nullptr,
             SumGPUExecution execution = SumGPUExecution::Resident);
SumF32Result
runSumF32GPU(const std::string &, std::span<const ShapedTensorF32Argument>,
             std::string *source = nullptr, MetalLaunchOptions = {},
             SumGPUStatistics *statistics = nullptr,
             SumGPUExecution execution = SumGPUExecution::Resident);
} // namespace sconeml::tensor
#endif
