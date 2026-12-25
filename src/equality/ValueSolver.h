#ifndef SCONEML_EQUALITY_VALUE_SOLVER_H
#define SCONEML_EQUALITY_VALUE_SOLVER_H
#include "src/kernel/KernelValues.h"
#include <map>
#include <optional>
#include <span>
#include <vector>
namespace sconeml::equality {
// A part of a pair that stands for any number, of which only this is known.
struct ValueLeaf {
  kernel::ValueId value;
  bool normal; // it is not subnormal
};
struct ValuePair {
  kernel::ValueId a, b;
  // The type of both, of which all NaNs count as equal.
  kernel::Element element;
  // A proof for any numbers in place of these parts is one for the pair.
  std::vector<ValueLeaf> leaves = {};
};
// Answers to earlier questions by their form.
using KnownPairs = std::map<std::vector<uint32_t>, bool>;
// Asks z3 which pairs are equal for all inputs. Integers, bits, comparisons and
// the rules for tiny numbers are exact, and so is f16 as f32. The other
// operations on floats are unknown functions, of which only a few facts are
// used. So a pair without proof may still be equal. Pairs that differ only in
// the names of their inputs are asked once, and large ones not at all. Throws
// std::runtime_error without z3.
std::vector<bool> proveEqual(const kernel::Values &, std::span<const ValuePair>,
                             uint32_t timeoutMs, KnownPairs *known = nullptr);
// Whether a value is 0 or 1 by its form, as far as a few steps show it.
bool isCondition(const kernel::Values &, kernel::ValueId, int depth = 4);
// The largest parts that both values have in common, as leaves. Nothing if what
// remains has more than `limit` values, or if only one of them depends on an
// input that is left.
std::optional<std::vector<ValueLeaf>> commonParts(const kernel::Values &,
                                                  kernel::ValueId a,
                                                  kernel::ValueId b,
                                                  size_t limit);
} // namespace sconeml::equality
#endif
