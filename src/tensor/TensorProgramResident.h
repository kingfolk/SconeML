#ifndef SCONEML_TENSOR_PROGRAM_RESIDENT_H
#define SCONEML_TENSOR_PROGRAM_RESIDENT_H
#include "src/tensor/TensorProgramMetalStages.h"
#include "src/tensor/TensorProgramValidation.h"
#include <functional>
namespace sconeml::tensor {
struct ResidentTensorBuffer {
  size_t elements = 0;
  bool needed = false;
  size_t firstUse = 0, lastUse = 0;
};
struct ResidentTensorStep {
  enum class Kind { Compute, Zero };
  Kind kind;
  size_t value, output;
  std::vector<size_t> inputs;
  size_t sumPass = 0;
};
struct ResidentTensorAllocation {
  size_t elements;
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
  // Buffer holding the program result: an input, a constant or a computed one.
  size_t resultBuffer() const {
    return detail::tensorValueStorage(graph, graph.result());
  }

private:
  explicit TensorProgramResidentPlan(const TensorProgram &p) : graph(p) {}
  TensorProgram graph;
  detail::ProgramMetalStages exported;
  std::vector<ResidentTensorBuffer> storage;
  std::vector<ResidentTensorStep> work;
  size_t bytes = 0;
  std::vector<ResidentTensorAllocation> physical;
  std::vector<size_t> placement;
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
// Opt-in bounded adjacent map fusion and strictly disjoint private lifetimes.
// Sum/matmul numerical order and shared/final buffer ownership are preserved.
TensorProgramResidentPlan optimizeTensorProgramResident(
    const TensorProgramResidentPlan &, ResidentOptimizationOptions = {},
    size_t maxBufferBytes = SIZE_MAX, size_t maxTotalBytes = SIZE_MAX);
} // namespace sconeml::tensor
#endif
