#ifndef SCONEML_EQUALITY_VALUE_PROVER_H
#define SCONEML_EQUALITY_VALUE_PROVER_H
#include "src/equality/ValueSolver.h"
#include <functional>
#include <optional>
#include <span>
#include <vector>
namespace sconeml::equality {
// What the arrays hold in a trial.
using Trial = std::function<uint32_t(uint32_t array, uint32_t component)>;
using Trials = std::function<Trial(size_t)>;
// Proves pairs equal in small steps, so that large ones can be proven too. The
// first number of a pair is the one that a tensor program defines.
//   - Parts of both that have the same bits in all trials are proven equal, the
//     smallest ones first, and are one number from then on.
//   - Where the program has the greatest or least number of a row, each step of
//     the kernel is proven to give that of two numbers, however it is written.
//   - The rest goes to the solver as it is.
// Trials only select the questions, and every answer is a proof.
//
// Gives nothing for a pair that is proven, and otherwise the smallest part of
// it that is open. Adds values. Throws as proveEqual does, and
// std::length_error if there are too many values.
struct OpenPart {
  // Numbers that are equal in all trials. If all such parts were, then the pair
  // would be.
  kernel::ValueId a, b;
  // Of a step to the greatest or least number of a row: b should be that of
  // these one or two numbers. With none, the program has a in the row where the
  // kernel has b, which need not be equal.
  enum class Kind : uint8_t { Any, Greatest, Least } kind = Kind::Any;
  std::vector<kernel::ValueId> of = {};
};
std::vector<std::optional<OpenPart>> proveInSteps(kernel::Values &,
                                                  std::vector<ValuePair>,
                                                  const Trials &,
                                                  uint32_t timeoutMs);
} // namespace sconeml::equality
#endif
