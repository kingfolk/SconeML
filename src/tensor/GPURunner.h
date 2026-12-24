#ifndef SCONEML_GPU_RUNNER_H
#define SCONEML_GPU_RUNNER_H

#include "src/tensor/MapKernel.h"
#include "src/tensor/MetalRuntime.h"
#include "src/tensor/ScalarProgram.h"
#include "src/tensor/TensorArgument.h"
#include <cstdint>
#include <string>
#include <vector>

namespace sconeml::tensor {

// Owned exporter result; no MLIR context escapes. Used when a consumer needs
// device-resident composition rather than an immediate owning host result.
struct ShapedTensorArgumentSpec;
struct ShapedMetalProgram {
  std::string source, entrypoint;
  MetalKernelLayout layout;
  std::vector<int64_t> shape;
  std::string kernel = {}; // in the kernel form
  MapElement element = {}; // what an elementwise map computes
};
ShapedMetalProgram prepareShapedMetal(const std::string &expression,
    std::span<const ShapedTensorArgumentSpec> arguments, bool f32);
ShapedMetalProgram prepareShapedMetal(const ScalarProgram &program,
    std::span<const ShapedTensorArgumentSpec> arguments, bool f32);

std::vector<int32_t> runTensorLiteralGPU(const std::string &source,
                                       std::string *gpuSource = nullptr,
                                       MetalLaunchOptions options = {});
// 1-3 equal-length read-only host tensors, using the shared expression frontend.
// Returns owning host output after synchronous Metal execution. Empty inputs
// still validate/lower/export, but do not access a device or dispatch.
std::vector<int32_t> runTensorGPU(
    const std::string &expression, std::span<const TensorArgument> arguments,
    std::string *gpuSource = nullptr, MetalLaunchOptions options = {});
// Shape-specialized i32 Metal execution with trailing-axis
// broadcasting over all declared inputs.
// Empty output validates but emits no kernel/MSL and needs no device.
ShapedTensorResult runShapedTensorGPU(
    const std::string &expression, std::span<const ShapedTensorArgument> arguments,
    std::string *gpuSource = nullptr, MetalLaunchOptions options = {});
ShapedTensorF32Result
runShapedTensorF32GPU(const std::string &expression,
                      std::span<const ShapedTensorF32Argument> arguments,
                      std::string *gpuSource = nullptr,
                      MetalLaunchOptions options = {});
bool gpuIsAvailable();
std::string gpuName();

} // namespace sconeml::tensor

#endif
