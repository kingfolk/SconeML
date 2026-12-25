#ifndef SCONEML_KERNEL_CONDITIONS_H
#define SCONEML_KERNEL_CONDITIONS_H
#include "src/kernel/KernelProgram.h"
#include "src/kernel/KernelTerms.h"
#include <array>
#include <string>
#include <vector>
namespace sconeml::kernel::smt {
// All that a requirement speaks of, as exact integers.
struct LaunchIntegers {
  std::array<Term, 3> groups;
  std::vector<Term> lengths, parameters;
};
Term condition(Terms &, const Expression &, const LaunchIntegers &);
// Whether the solver shows that a fact is false for all values of its unknowns.
bool isImpossible(const Terms &, Term fact, uint32_t timeoutMs);
// The verdicts in its output, in their order. Throws if it reports an error.
std::vector<std::string> answers(const std::string &output);
} // namespace sconeml::kernel::smt
#endif
