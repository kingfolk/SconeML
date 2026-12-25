#ifndef SCONEML_EQUALITY_KERNEL_EQUALITY_H
#define SCONEML_EQUALITY_KERNEL_EQUALITY_H
#include "src/kernel/KernelVerifier.h"
#include "src/tensor/TensorProgram.h"
#include <optional>
#include <string>
#include <vector>
namespace sconeml::equality {
// A launch of a kernel that must compute the results of a tensor program.
// Buffers hold the elements of arguments and results in row-major order, and
// have their number of bytes. A kernel may read them as another type of number
// or as vectors.
struct EqualityCase {
  const tensor::TensorProgram &program;
  std::array<uint32_t, 3> groups{1, 1, 1};
  std::vector<uint32_t> parameters{};
  // The buffers of the arguments, of which some may have none, and of the
  // results. Every buffer of the kernel belongs to one of them.
  std::vector<std::optional<size_t>> arguments{};
  std::vector<size_t> results{};
};
struct EqualityOptions {
  uint32_t timeoutMs = 5000; // for each question to z3; 0 asks none
  // Accepts kernels that are equal unless a tiny number occurs: an f32 number
  // below 2^-126 but not zero, as an input or as the exact value of an
  // operation.
  bool ignoreTiny = false;
};
struct EqualityResult {
  // Proven: every element has the bits that the program defines, except that
  // NaNs may differ, for all inputs and on every device. Refuted: by a launch
  // on which the interpreter and the CPU backend give different elements, or
  // because the kernel does not accept the launch.
  kernel::Verdict verdict = kernel::Verdict::Unproven;
  std::string message{}; // empty if proven
  // Where the kernel does something that a proof cannot follow.
  std::vector<kernel::Place> places{};
  // Whether the kernel is proven equal if tiny numbers are left aside.
  bool equalUnlessTiny = false;
  struct Difference {
    kernel::KernelCounterexample launch;
    size_t result, index; // of the element
    uint32_t expected, actual;
  };
  // Empty if the kernel does not accept the launch.
  std::optional<Difference> difference{};
};
// Runs the kernel once with values that stand for all contents of the buffers,
// and compares what it computes with the definition of the program. This needs
// verifyKernel to prove all properties of the kernel, or else it holds only for
// one schedule. z3 decides small differences. Without it they stay open.
EqualityResult verifyKernelResult(const kernel::Kernel &, const EqualityCase &,
                                  const EqualityOptions & = {});
} // namespace sconeml::equality
#endif
