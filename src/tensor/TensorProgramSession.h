#ifndef SCONEML_TENSOR_PROGRAM_SESSION_H
#define SCONEML_TENSOR_PROGRAM_SESSION_H
#include "src/tensor/TensorProgramAPI.h"
#include <memory>
namespace sconeml::tensor {
// Move-only owner of a fixed graph, resident/optimized plan, native device,
// libraries, pipelines and command queue. Inputs are borrowed for each
// synchronous call; outputs own their data. Buffers remain per call (M19).
// Serialize execute/use/move/destruction. A moved-from session rejects use.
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
