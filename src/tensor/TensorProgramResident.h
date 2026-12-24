#ifndef SCONEML_TENSOR_PROGRAM_RESIDENT_H
#define SCONEML_TENSOR_PROGRAM_RESIDENT_H
#include "src/tensor/TensorProgramMetalStages.h"
#include "src/tensor/TensorProgramValidation.h"
#include <functional>
namespace sconeml::tensor {
struct ResidentTensorBuffer {
  size_t elements = 0;
  TensorDType dtype = TensorDType::F32;
  bool needed = false;
  size_t firstUse = 0, lastUse = 0;
  size_t bytes() const { return elements * elementBytes(dtype); }
};
struct ResidentTensorStep {
  enum class Kind { Compute, Zero };
  Kind kind;
  size_t value, output;
  std::vector<size_t> inputs;
  size_t sumPass = 0;
  // Buffers after `output` that one dispatch of several maps writes too.
  std::vector<size_t> moreOutputs = {};
  std::vector<size_t> outputs() const {
    std::vector<size_t> all{output};
    all.insert(all.end(), moreOutputs.begin(), moreOutputs.end());
    return all;
  }
};
struct ResidentTensorAllocation {
  size_t bytes;
  bool hostVisible;
};
struct ResidentMapFusion {
  size_t value;
  std::vector<size_t> members;
  std::string expression;
};
struct ResidentOptimizationOptions {
  bool fuseMaps = true, reuseTemporaries = true;
};
class TensorProgramResidentPlan;
namespace detail {
// Replaces the implementation of every matmul that computes something.
void selectMatmulVariants(
    TensorProgramResidentPlan &,
    const std::function<MatmulVariant(const MatmulPlan &)> &);
} // namespace detail
// Immutable per-call allocation/dispatch dependency plan; no storage reuse,
// fusion, physical allocation, pipeline compilation or target execution here.
class TensorProgramResidentPlan {
public:
  const TensorProgram &program() const { return graph; }
  const detail::ProgramMetalStages &shaders() const { return exported; }
  const std::vector<ResidentTensorBuffer> &buffers() const { return storage; }
  const std::vector<ResidentTensorStep> &steps() const { return work; }
  size_t requestedBytes() const { return bytes; }
  bool needsMetal() const { return exported.device; }
  const std::vector<ResidentTensorAllocation> &allocations() const {
    return physical;
  }
  const std::vector<size_t> &allocationForBuffers() const { return placement; }
  const std::vector<ResidentMapFusion> &fusions() const { return fused; }
  bool isOptimized() const { return optimized; }
  // Whether each step must wait for the ones before it. The steps from one that
  // waits to the next may run at the same time: none uses an allocation that
  // another of them writes.
  const std::vector<bool> &waits() const { return waiting; }
  // The buffer that holds each program result: an input, a constant, a range or
  // a computed one. Results may share a buffer.
  const std::vector<size_t> &resultBuffers() const { return outputs; }
  // Whether a computed buffer holds a result.
  bool isComputedResult(size_t buffer) const;

private:
  explicit TensorProgramResidentPlan(const TensorProgram &);
  bool isHostVisible(size_t buffer) const;
  // Recomputes which buffers exist and their lifetimes from the steps.
  void trackLifetimes();
  // Finds `waits` from the steps and the placement of their buffers.
  void findWaits();
  TensorProgram graph;
  detail::ProgramMetalStages exported;
  std::vector<size_t> outputs;
  std::vector<ResidentTensorBuffer> storage;
  std::vector<ResidentTensorStep> work;
  size_t bytes = 0;
  std::vector<ResidentTensorAllocation> physical;
  std::vector<size_t> placement;
  std::vector<bool> waiting;
  std::vector<ResidentMapFusion> fused;
  bool optimized = false;
  friend TensorProgramResidentPlan
  planTensorProgramResident(const TensorProgram &, MatmulKernel, size_t,
                            size_t);
  friend TensorProgramResidentPlan
  optimizeTensorProgramResident(const TensorProgramResidentPlan &,
                                ResidentOptimizationOptions, size_t, size_t);
  friend void detail::selectMatmulVariants(
      TensorProgramResidentPlan &,
      const std::function<MatmulVariant(const MatmulPlan &)> &);
};
TensorProgramResidentPlan planTensorProgramResident(
    const TensorProgram &, MatmulKernel = MatmulKernel::Baseline,
    size_t maxBufferBytes = SIZE_MAX, size_t maxTotalBytes = SIZE_MAX);
// Opt-in bounded map fusion, also into reductions and into one dispatch for
// several results, and strictly disjoint private lifetimes.
// Sum/matmul numerical order and shared/final buffer ownership are preserved.
TensorProgramResidentPlan optimizeTensorProgramResident(
    const TensorProgramResidentPlan &, ResidentOptimizationOptions = {},
    size_t maxBufferBytes = SIZE_MAX, size_t maxTotalBytes = SIZE_MAX);
} // namespace sconeml::tensor
#endif
