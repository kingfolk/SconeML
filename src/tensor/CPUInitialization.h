#ifndef SCONEML_CPU_INITIALIZATION_H
#define SCONEML_CPU_INITIALIZATION_H
#include "llvm/Support/TargetSelect.h"
#include <mutex>
#include <stdexcept>
namespace sconeml::tensor::detail {
// One inline-function-local guard is shared across map, sum and matmul TUs.
// Separate per-operator guards cannot serialize first registration of LLVM's
// process-wide native target registry when independent callers start together.
inline void initializeTensorCPU() {
  static std::once_flag initialized;
  std::call_once(initialized, [] {
    if (llvm::InitializeNativeTarget() ||
        llvm::InitializeNativeTargetAsmPrinter())
      throw std::runtime_error("native CPU target initialization failed");
  });
}
} // namespace sconeml::tensor::detail
#endif
