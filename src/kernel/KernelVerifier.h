#ifndef SCONEML_KERNEL_VERIFIER_H
#define SCONEML_KERNEL_VERIFIER_H
#include "src/kernel/KernelProgram.h"
#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>
namespace sconeml::kernel {
enum class Verdict : uint8_t {
  Unproven, // neither of the others was found
  Proven,   // for every launch that meets the requirements of the kernel
  Refuted   // by a launch on which the interpreter reports the error
};
enum class KernelProperty : uint8_t { Races, Bounds, Reads, Loops, Lanes };
// A launch on which a kernel fails. Elements of the buffers that are not named
// are zero.
struct KernelCounterexample {
  struct Content {
    uint32_t buffer, index, component, bits;
  };
  std::array<uint32_t, 3> groups{};
  std::vector<uint32_t> lengths, parameters;
  std::vector<Content> contents;
};
// An error, or a question that stays open.
struct KernelFinding {
  KernelProperty property;
  // What is wrong, or what cannot be excluded.
  std::string message;
  // Of the error and, for a race, of the other access.
  std::vector<Place> places;
  // Only for errors: the thread that the interpreter reports.
  struct Refutation {
    KernelCounterexample launch;
    std::array<uint32_t, 3> thread, group;
  };
  std::optional<Refutation> refutation{};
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
  // Broadcast and shuffle read participating lanes.
  Verdict lanes = Verdict::Unproven;
  // The failing launch or the open questions; empty where proven.
  std::string raceDetail{}, boundsDetail{}, readDetail{}, loopDetail{}, laneDetail{};
  // One error for each property that is refuted, and all open questions of
  // those that are unproven.
  std::vector<KernelFinding> findings{};
  bool proven() const {
    return races == Verdict::Proven && bounds == Verdict::Proven &&
           reads == Verdict::Proven && loops == Verdict::Proven &&
           lanes == Verdict::Proven;
  }
};
// Considers all inputs, parameters, sizes and schedules at once with the solver
// z3. The time limit is for one of its queries; what they leave open for five
// times as long stays unproven. Throws std::runtime_error without z3, and
// KernelError if no launch meets the requirements.
KernelVerification verifyKernel(const Kernel &, uint32_t timeoutMs = 5000);
} // namespace sconeml::kernel
#endif
