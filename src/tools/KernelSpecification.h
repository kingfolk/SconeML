#ifndef SCONEML_TOOLS_KERNEL_SPECIFICATION_H
#define SCONEML_TOOLS_KERNEL_SPECIFICATION_H
#include "src/tensor/TensorProgram.h"
#include "llvm/Support/JSON.h"
#include <array>
#include <cstdint>
#include <map>
#include <string>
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
  };
  std::vector<Case> cases;
  std::vector<std::string> inputs, outputs; // buffers
  bool countsThreads = false;               // not groups
  bool ignoreTiny = false;
};
} // namespace sconeml::tools
#endif
