#ifndef SCONEML_EQUALITY_GENERAL_EQUALITY_H
#define SCONEML_EQUALITY_GENERAL_EQUALITY_H
#include "src/kernel/KernelLaunches.h"
#include "src/tensor/TensorProgram.h"
#include <optional>
#include <string>
#include <vector>
namespace sconeml::equality {
// Launches of a kernel for all sizes in some ranges, which must compute the
// results of a tensor program.
struct GeneralCase {
  using Shape = std::vector<kernel::SizeExpression>;
  // The program at some of the sizes, at least one. Only the extents of its
  // values may depend on the sizes.
  std::vector<const tensor::TensorProgram *> programs;
  kernel::LaunchFamily launches;
  // Of the arguments and results of the program: their extents and buffers. An
  // argument may have no buffer.
  std::vector<Shape> argumentShapes, resultShapes;
  std::vector<std::optional<size_t>> arguments;
  std::vector<size_t> results;
  // The bits of parameters that are floating-point numbers.
  std::vector<uint32_t> parameters;
  bool ignoreTiny = false; // as in EqualityOptions
};
struct GeneralResult {
  // Without a proof the message says what is open. This never shows an error.
  bool proven = false;
  std::string message{};
  std::vector<kernel::Place> places{};
};
// Shows that every write of a result stores the element that the program
// defines, and that every element is written. What a loop computes follows from
// its invariants, which must hold at first and after each iteration. This
// assumes that the kernel accepts these launches and that verifyKernel proves
// all its properties. Throws std::runtime_error without z3.
GeneralResult verifyGeneralResult(const kernel::Kernel &, const GeneralCase &,
                                  uint32_t timeoutMs = 5000);
} // namespace sconeml::equality
#endif
