#ifndef SCONEML_METAL_RUNTIME_H
#define SCONEML_METAL_RUNTIME_H

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <vector>

namespace sconeml::tensor {

bool metalIsAvailable();
// Whether kernels can use 8x8 matrices of a SIMD group.
bool metalHasMatrixInstructions();
std::string metalDeviceName();
using MetalInput = std::span<const int32_t>;

struct MetalLaunchOptions {
  // Zero selects min(256, the device/pipeline limit).
  std::size_t threadsPerThreadgroup = 0;
};

struct MetalLaunch {
  uint32_t count;
  std::size_t byteCount, threadsPerThreadgroup, threadgroupCount;
};

// Pure preflight, also used by the non-Apple stub. Checks capacities, bytes,
// device limits and every padded thread's u32 index without allocating buffers.
MetalLaunch planMetalLaunch(
    std::size_t elementCount, std::size_t inputCapacity,
    std::size_t outputCapacity, MetalLaunchOptions options = {},
    std::size_t maxThreads = std::numeric_limits<uint32_t>::max(),
    std::size_t maxBufferBytes = std::numeric_limits<std::size_t>::max());

// Owned shape-specialized counts exported from verified device IR. Each input
// retains its own size; no MLIR/context references escape into the runtime.
enum class MetalElementType { I32, F32 };
enum class MetalFloatProfile { None, SignedFTZ };
struct MetalKernelLayout {
  std::vector<std::size_t> inputElementCounts;
  std::size_t outputElementCount = 0;
  MetalElementType elementType = MetalElementType::I32;
  std::size_t elementByteSize = 4;
  MetalFloatProfile floatProfile = MetalFloatProfile::None;
};
struct ShapedMetalLaunch {
  MetalLaunch output;
  std::vector<std::size_t> inputByteCounts;
};
// Exact input lengths and requested count must agree with the specialization.
// Capacity-only preflight supports synthetic range checks without fake spans.
ShapedMetalLaunch planShapedMetalLaunch(
    const MetalKernelLayout &layout, std::span<const std::size_t> inputLengths,
    std::size_t outputCapacity, std::size_t elementCount,
    MetalLaunchOptions options = {},
    std::size_t maxThreads = std::numeric_limits<uint32_t>::max(),
    std::size_t maxBufferBytes = std::numeric_limits<std::size_t>::max());
void runShapedMetalKernel(const std::string &source, const std::string &entrypoint,
    const MetalKernelLayout &layout, std::span<const MetalInput> inputs,
    std::span<int32_t> output, std::size_t elementCount,
    MetalLaunchOptions options = {});
// Shared real/stub validation (including nonnull pointer checks).
ShapedMetalLaunch validateShapedMetalInputs(
    const MetalKernelLayout &layout, std::span<const MetalInput> inputs,
    std::span<int32_t> output, std::size_t elementCount,
    MetalLaunchOptions options = {});

// Explicit f32 boundary; byte sharing never reinterprets integer spans.
using MetalF32Input = std::span<const float>;
void runShapedMetalKernelF32(const std::string &source,
                             const std::string &entrypoint,
                             const MetalKernelLayout &layout,
                             std::span<const MetalF32Input> inputs,
                             std::span<float> output, std::size_t elementCount,
                             MetalLaunchOptions options = {});
ShapedMetalLaunch
validateShapedMetalF32Inputs(const MetalKernelLayout &layout,
                             std::span<const MetalF32Input> inputs,
                             std::span<float> output, std::size_t elementCount,
                             MetalLaunchOptions options = {});

// Optional per-call observations. Byte counts measure host copies into/out of
// shared Metal buffers, not physical bus traffic on unified-memory devices.
// gpuMs is command-buffer GPUStartTime..GPUEndTime; waitMs also includes submit
// and scheduling. Host phase times are milliseconds, never correctness gates.
struct MetalExecutionStats {
  double prepareMs = 0, uploadMs = 0, encodeMs = 0, waitMs = 0,
         gpuMs = 0, readbackMs = 0;
  size_t uploadedBytes = 0, readbackBytes = 0, commandBuffers = 0,
         dispatches = 0;
  // Matmul compiled execution only: allocation is separate from host memcpy.
  // Older map/sum paths leave these fields zero (their uploadMs is combined).
  double allocationMs = 0;
  size_t bufferAllocations = 0, allocatedBytes = 0, retainedBufferBytes = 0;
};
namespace detail {
using MetalByteInput = std::span<const std::byte>;
ShapedMetalLaunch validateShapedMetalBytes(
    const MetalKernelLayout &layout, std::span<const MetalByteInput> inputs,
    std::span<std::byte> output, std::size_t count, MetalLaunchOptions options);
void runShapedMetalBytes(const std::string &source,
                         const std::string &entrypoint,
                         const MetalKernelLayout &layout,
                         std::span<const MetalByteInput> inputs,
                         std::span<std::byte> output, std::size_t count,
                         MetalLaunchOptions options,
                         MetalExecutionStats *statistics = nullptr);
} // namespace detail

// Synchronous one-shot compilation and dispatch. Empty input is a no-op even
// without a device. Only the first elementCount elements are read/written.
void runMetalKernel(const std::string &source, const std::string &entrypoint,
                    std::span<const int32_t> input, std::span<int32_t> output,
                    std::size_t elementCount, MetalLaunchOptions options = {});

// Export metadata must agree with the actual 1–3 input buffers. Each buffer
// covers elementCount elements. Inputs bind at 0..K-1, output at K, count K+1.
void validateMetalInputs(std::size_t exportedInputCount,
                         std::span<const MetalInput> inputs, std::size_t count);
void runMetalKernel(const std::string &source, const std::string &entrypoint,
                    std::size_t exportedInputCount,
                    std::span<const MetalInput> inputs, std::span<int32_t> output,
                    std::size_t elementCount, MetalLaunchOptions options = {});

} // namespace sconeml::tensor

#endif
