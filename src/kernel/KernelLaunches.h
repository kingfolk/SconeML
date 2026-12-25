#ifndef SCONEML_KERNEL_LAUNCHES_H
#define SCONEML_KERNEL_LAUNCHES_H
#include "src/kernel/KernelTerms.h"
#include "src/kernel/KernelVerifier.h"
#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <vector>
namespace sconeml::kernel {
// A number that depends on named sizes. Division rounds down.
struct SizeExpression {
  enum class Kind : uint8_t {
    Number,
    Size,
    Add,
    Subtract,
    Multiply,
    Divide,
    Remainder
  };
  Kind kind = Kind::Number;
  int64_t number = 0;
  std::string name{};
  std::vector<SizeExpression> operands{};
  // Throws std::invalid_argument for a missing size, a division by zero or a
  // negative number, and numbers beyond 64 bits.
  int64_t value(const std::map<std::string, int64_t> &sizes) const;
};
// How a kernel is launched for all sizes in some ranges.
struct LaunchFamily {
  struct Range {
    uint32_t low = 0, high = UINT32_MAX;
  };
  std::map<std::string, Range> sizes;
  std::array<SizeExpression, 3> extent; // threads, or groups
  bool countsThreads = false;           // which fill up the last groups
  struct Buffer {
    SizeExpression elements;
    uint32_t bytes = 4; // of each, which the kernel may see as another type
  };
  std::vector<Buffer> buffers;
  // Those that are floating-point numbers do not matter.
  std::vector<SizeExpression> parameters;
};
struct LaunchVerification {
  // Proven: the kernel accepts all launches of the family. Refuted: not the one
  // with `sizes`. Launches do not count if they do not exist: with a number
  // that is not one of its type, without threads or with more than 2^32 - 1.
  Verdict verdict = Verdict::Unproven;
  std::string message{}; // empty if proven
  std::vector<Place> places{};
  std::map<std::string, int64_t> sizes{};
};
// `tries` sizes, all of them if they are few, before it asks the solver.
// Without this nothing is refuted.
LaunchVerification verifyKernelLaunches(const Kernel &, const LaunchFamily &,
                                        uint32_t timeoutMs = 5000,
                                        bool tries = true);
namespace smt {
// The exact value for sizes that are integers. What must hold so that there is
// such a number is added to `exists`.
Term sizeTerm(Terms &, const SizeExpression &,
              const std::map<std::string, Term> &sizes, Term &exists);
} // namespace smt
} // namespace sconeml::kernel
#endif
