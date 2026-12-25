#ifndef SCONEML_TENSOR_PROGRAM_SESSION_H
#define SCONEML_TENSOR_PROGRAM_SESSION_H
#include "src/runtime/DeviceBuffer.h"
#include "src/tensor/TensorProgramAPI.h"
#include <memory>
namespace sconeml::tensor {
// Move-only owner of a fixed graph, resident/optimized plan, libraries and
// pipelines; the process shares one device and command queue. Execute calls are
// synchronous: inputs are borrowed and outputs own their data. Device buffers
// are retained between calls up to options().maxRetainedBufferBytes, and
// discarded on failure.
// Serialize execute/use/move/destruction. A moved-from session rejects use.
// What one step of a plan computes, and how long the device takes for it.
struct TensorProgramStepProfile {
  // As in TensorProgram::dump, "map" for several elementwise operations, or
  // "zero" for the result of an empty sum or product.
  std::string operation;
  size_t value = 0; // the node that it computes, or the first of several
  // With the nodes that are fused into it, ascending. Later passes of a large
  // reduction repeat those of the first.
  std::vector<size_t> values;
  // The different labels of these nodes in the same order.
  std::vector<std::string> labels;
  double gpuMs = 0;
};
struct TensorProgramProfile {
  double runMs = 0; // of an ordinary run, whose steps may overlap
  std::vector<TensorProgramStepProfile> steps; // of the plan, in order
};
class TensorProgramMetalSession {
public:
  ~TensorProgramMetalSession();
  TensorProgramMetalSession(TensorProgramMetalSession &&) noexcept;
  TensorProgramMetalSession &operator=(TensorProgramMetalSession &&) noexcept;
  const TensorProgram &program() const;
  const TensorProgramResidentPlan &plan() const;
  const TensorProgramRunOptions &options() const;
  const TensorProgramMetalCompilationStatistics &compilationStatistics() const;
  ShapedTensorF32Result
  executeF32(std::span<const ShapedTensorF32Argument>,
             TensorProgramResidentStatistics * = nullptr) const;
  ShapedTensorResult
  executeI32(std::span<const ShapedTensorArgument>,
             TensorProgramResidentStatistics * = nullptr) const;

  // executeF32 and executeI32 reject programs with several results.

  // Copy-free host boundary: signature-ordered raw input bits and caller-owned
  // output storage of exactly the result's byte size. Sizes are validated
  // before native work. Output must not overlap an input. On failure its
  // contents are unspecified.
  void executeBytes(std::span<const std::span<const std::byte>> inputs,
                    std::span<std::byte> output,
                    TensorProgramResidentStatistics *stats = nullptr) const {
    program().result(); // rejects several results
    executeBytes(inputs, std::span(&output, 1), stats);
  }
  // One output for each of the program's results. Outputs must not overlap.
  void executeBytes(std::span<const std::span<const std::byte>>,
                    std::span<const std::span<std::byte>> outputs,
                    TensorProgramResidentStatistics * = nullptr) const;

  // Computes from and into device memory without host copies. Inputs follow the
  // signature; the output has the result's size and is not an input. Returns
  // after submission: later launches and host reads of the output see the
  // result. Statistics have no device times.
  void launch(std::span<runtime::DeviceBuffer *const> inputs,
              runtime::DeviceBuffer &output,
              TensorProgramResidentStatistics *stats = nullptr) const {
    program().result(); // rejects several results
    runtime::DeviceBuffer *outputs[] = {&output};
    launch(inputs, outputs, stats);
  }
  // One output for each of the program's results, all distinct.
  void launch(std::span<runtime::DeviceBuffer *const> inputs,
              std::span<runtime::DeviceBuffer *const> outputs,
              TensorProgramResidentStatistics * = nullptr) const;

  // Measures the device time of every step. Computes like launch, but waits:
  // `runs` times and once before, in turn as an ordinary run and with the steps
  // strictly one after another. Gives the medians. Measure while the device is
  // otherwise idle.
  TensorProgramProfile profile(std::span<runtime::DeviceBuffer *const> inputs,
                               std::span<runtime::DeviceBuffer *const> outputs,
                               size_t runs = 5) const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl;
  explicit TensorProgramMetalSession(std::unique_ptr<Impl>);
  friend TensorProgramMetalSession
  compileTensorProgramMetal(const TensorProgram &, TensorProgramRunOptions,
                            TensorProgramMetalCompilationStatistics *);
};
// Resident is the default; Optimized is also supported. CPU/materialized
// policies are rejected. No target fallback or process-wide cache. Shape,
// dtype, kernel/optimization policy and device are fixed for this owner.
// Host-only identities retain no native resources and work on the stub.
TensorProgramMetalSession compileTensorProgramMetal(
    const TensorProgram &,
    TensorProgramRunOptions = {TensorProgramBackend::MetalResident},
    TensorProgramMetalCompilationStatistics * = nullptr);
} // namespace sconeml::tensor
#endif
