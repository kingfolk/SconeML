#include "src/tensor/MatmulMetal.h"
#include <stdexcept>
namespace sconeml::tensor::detail {
std::unique_ptr<MatmulMetalExecutor>
compileMatmulMetal(const MatmulMetalProgram &p, MatmulBufferPolicy) {
  validateMatmulMetal(p, MetalElementType::F32, p.layout.inputElementCounts,
                      p.plan.outputCount);
  throw std::runtime_error("the Metal GPU backend is only available on macOS");
}
} // namespace sconeml::tensor::detail
