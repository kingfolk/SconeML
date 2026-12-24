#ifndef SCONEML_KERNEL_SOLVER_H
#define SCONEML_KERNEL_SOLVER_H
#include <cstddef>
#include <cstdint>
#include <string>
namespace sconeml::kernel::smt {
// Runs the solver z3, or the program that SCONEML_Z3 names, on SMT-LIB text and
// returns its output. Each query stops after the time limit. Throws if there is
// no such program.
std::string solve(const std::string &script, uint32_t timeoutMs,
                  size_t queries = 1);
} // namespace sconeml::kernel::smt
#endif
