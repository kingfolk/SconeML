#include "src/tensor/TensorProgramResidentMetal.h"
#include <stdexcept>
namespace sconeml::tensor::detail {
bool residentMetalAvailable() { return false; }
std::unique_ptr<ResidentMetalExecutor>
compileResidentTensorMetal(std::shared_ptr<const TensorProgramResidentPlan>,
                           size_t) {
  throw std::runtime_error("resident Metal backend unavailable; no fallback");
}
void executeResidentTensorMetal(const TensorProgramResidentPlan &p,
                                std::span<const MetalByteInput> inputs,
                                std::span<const std::span<std::byte>> out,
                                TensorProgramResidentStatistics *s) {
  if (s)
    *s = {};
  validateResidentTensorBytes(p, inputs, out);
  throw std::runtime_error("resident Metal backend unavailable; no fallback");
}
} // namespace sconeml::tensor::detail
