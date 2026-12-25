#ifndef SCONEML_KERNEL_VERIFIER_H
#define SCONEML_KERNEL_VERIFIER_H
#include "src/kernel/KernelProgram.h"
#include <cstdint>
#include <string>
namespace sconeml::kernel {
enum class Verdict : uint8_t {
  Unproven, // neither of the others was found
  Proven,   // for every launch that meets the requirements of the kernel
  Refuted   // by a launch on which the interpreter reports the error
};
struct KernelVerification {
  // No two threads touch an element without a barrier between them if one of
  // them writes, except that both may be atomic.
  Verdict races = Verdict::Unproven;
  // No index lies outside its array, so unchecked kernels behave as checked.
  Verdict bounds = Verdict::Unproven;
  // No thread reads an element of a shared array that no thread has written.
  Verdict reads = Verdict::Unproven;
  // Every loop ends.
  Verdict loops = Verdict::Unproven;
  // The failing launch or the open questions; empty where proven.
  std::string raceDetail{}, boundsDetail{}, readDetail{}, loopDetail{};
  bool proven() const {
    return races == Verdict::Proven && bounds == Verdict::Proven &&
           reads == Verdict::Proven && loops == Verdict::Proven;
  }
};
// Considers all inputs, parameters, sizes and schedules at once with the solver
// z3. The time limit is for one of its queries; what they leave open for five
// times as long stays unproven. Throws std::runtime_error without z3.
KernelVerification verifyKernel(const Kernel &, uint32_t timeoutMs = 5000);
} // namespace sconeml::kernel
#endif
