#ifndef SCONEML_TOOLS_KERNEL_SPECIFICATION_H
#define SCONEML_TOOLS_KERNEL_SPECIFICATION_H
#include "src/equality/GeneralEquality.h"
#include "src/equality/KernelEquality.h"
#include "src/kernel/KernelLaunches.h"
#include "src/tensor/TensorProgram.h"
#include "llvm/Support/JSON.h"
#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>
namespace sconeml::tools {
// What a kernel must compute, in the JSON form of docs/kernel-check.md: a
// tensor program, how a launch for given sizes looks, and the sizes in
// question. All errors are std::invalid_argument.
class KernelSpecification {
public:
  explicit KernelSpecification(const std::string &json);
  using Sizes = std::map<std::string, int64_t>;
  struct Case {
    Sizes sizes;
    tensor::TensorProgram program;
    std::array<int64_t, 3> extent; // threads or groups
    std::map<std::string, llvm::json::Value> parameters;
    bool sampled = false; // not named in the specification
    double work = 0;      // about the number of operations, if sampled
  };
  std::vector<Case> cases;
  bool ignoreTiny = false;
  // The sizes for which a kernel must accept its launch; empty if there is no
  // such statement.
  std::map<std::string, kernel::LaunchFamily::Range> supports;
  // Whether the results must be right for all sizes that are supported, not
  // only for the cases.
  bool general = false;

  Case at(const Sizes &) const;
  // Up to `count` other cases of moderate size among those that are supported,
  // and some in which a size is next to one of the numbers. Without a statement
  // about support there are none, or `beyond` it those up to twice the sizes of
  // the cases for which there is a program.
  std::vector<Case> sample(uint32_t seed, size_t count,
                           const std::set<uint32_t> &numbers = {},
                           bool beyond = false) const;

  // What keeps a kernel from being launched as stated, or nothing. The next two
  // need such a kernel.
  std::string mismatch(const kernel::Kernel &) const;
  equality::EqualityCase launch(const kernel::Kernel &, const Case &) const;
  kernel::LaunchFamily family(const kernel::Kernel &) const;
  // Of all supported sizes. It refers to the programs of the cases.
  equality::GeneralCase generalCase(const kernel::Kernel &) const;
  // Names of buffers, in the order of the results of the program.
  const std::vector<std::string> &results() const { return outputs; }

private:
  // An expression, or bits of a floating-point number.
  struct Number {
    std::string text;
    kernel::SizeExpression expression;
    std::optional<llvm::json::Value> bits{};
    int64_t value(const Sizes &) const;
  };
  struct Input {
    std::string name;
    std::vector<Number> shape;
    tensor::TensorDType dtype;
  };
  // The text of the program, and an expression after each part but the last.
  std::vector<std::string> text;
  std::vector<Number> holes;
  tensor::TensorDType dtype = tensor::TensorDType::F32;
  std::vector<Input> inputs;
  std::vector<std::string> outputs;
  std::vector<std::vector<Number>> shapes; // of the outputs, or empty
  std::array<Number, 3> extent;
  bool countsThreads = false; // not groups
  std::map<std::string, Number> parameters;

  Number number(const llvm::json::Value &, const char *what) const;
  std::vector<Number> numbers(const llvm::json::Array &,
                              const char *what) const;
};
// Bits of one number of a kernel in JSON: strings such as "0x3f800000" for
// floating-point numbers, integers otherwise.
uint32_t parseNumber(kernel::Element, const llvm::json::Value &);
} // namespace sconeml::tools
#endif
