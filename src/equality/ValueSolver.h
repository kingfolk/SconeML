#ifndef SCONEML_EQUALITY_VALUE_SOLVER_H
#define SCONEML_EQUALITY_VALUE_SOLVER_H
#include "src/kernel/KernelValues.h"
#include <span>
#include <vector>
namespace sconeml::equality {
struct ValuePair {
  kernel::ValueId a, b;
  // The type of both, of which all NaNs count as equal.
  kernel::Element element;
};
// Asks z3 which pairs are equal for all inputs. Integers, bits, comparisons and
// the rules for tiny numbers are exact. The other operations on floats are
// unknown functions, of which only a few facts are used. So a pair without
// proof may still be equal. Pairs that differ only in the names of their inputs
// are asked once, and large ones not at all. Throws std::runtime_error without
// z3.
std::vector<bool> proveEqual(const kernel::Values &, std::span<const ValuePair>,
                             uint32_t timeoutMs);
} // namespace sconeml::equality
#endif
