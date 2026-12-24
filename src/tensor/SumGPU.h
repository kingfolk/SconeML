#ifndef SCONEML_SUM_GPU_H
#define SCONEML_SUM_GPU_H
#include "src/tensor/MetalRuntime.h"
#include "src/tensor/Sum.h"
namespace sconeml::tensor {
struct ShapedMetalProgram;
enum class SumGPUExecution { Resident, HostMaterialized };
struct SumGPUStatistics {
  double frontendMs = 0, totalMs = 0;
  MetalExecutionStats map, reduction, composed;
};
struct SumDispatch {
  size_t length = 0, parts = 0, groupCount = 0, baseStride = 0, inputStride = 1;
  bool operator==(const SumDispatch &) const = default;
};
struct SumMetalProgram {
  SumPlan plan;
  MetalElementType dtype = MetalElementType::I32;
  // Leaves of one tree, and the threads that share them.
  size_t width = 256, threads = 1, elementBytes = 4;
  std::string profile, source;
  std::vector<SumDispatch> dispatches;
  // Of a map that the first dispatch computes itself: the number of its
  // buffers, and the source of the other dispatches.
  size_t mapInputs = 0;
  std::string laterSource;
  const std::string &sourceOf(size_t dispatch) const {
    return dispatch && mapInputs ? laterSource : source;
  }
};
// F16 elements are reduced as F32 numbers, also between dispatches, and the
// result is rounded once. The program tells the dispatches apart.
SumMetalProgram exportSumMetal(const SumPlan &, MetalElementType,
                               MetalLaunchOptions = {});
inline SumMetalProgram exportSumMetal(const SumPlan &plan, bool f32,
                                      MetalLaunchOptions options = {}) {
  return exportSumMetal(
      plan, f32 ? MetalElementType::F32 : MetalElementType::I32, options);
}
// Reduces the elements that a map computes, without storing them.
SumMetalProgram exportMapSumMetal(const SumPlan &, MetalElementType,
                                  const MetalElementFunction &);
// Of the partial results that one dispatch leaves to the next.
inline constexpr size_t SumPartialBytes = 4;
struct SumGrid {
  size_t groups, threads; // per group
};
SumGrid sumGrid(const SumMetalProgram &, const SumDispatch &);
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
