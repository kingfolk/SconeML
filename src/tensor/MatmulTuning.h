#ifndef SCONEML_MATMUL_TUNING_H
#define SCONEML_MATMUL_TUNING_H
#include "src/tensor/MatmulGPU.h"
#include "src/tensor/TensorProgramResidentExecution.h"
#include <vector>
namespace sconeml::tensor::detail {
struct MatmulCandidate {
  const char *name;
  MatmulVariant variant;
};
const std::vector<MatmulCandidate> &matmulCandidates();
// The remembered choice for the shape, or else the fastest candidate on
// synthetic operands. Extents above 1024 are measured, and remembered, as 1024.
// Adds the compilations of a measurement to the events.
MatmulVariant measuredMatmulVariant(const MatmulPlan &,
                                    MetalCompilationEvents &);
} // namespace sconeml::tensor::detail
#endif
