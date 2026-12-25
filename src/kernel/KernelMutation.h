#ifndef SCONEML_KERNEL_MUTATION_H
#define SCONEML_KERNEL_MUTATION_H
#include "src/kernel/KernelProgram.h"
#include <string>
#include <string_view>
#include <vector>
namespace sconeml::kernel {
// A kernel with one small change that usually makes it wrong.
struct KernelMutation {
  std::string text;
  std::string change; // such as "add becomes sub"
  Place place;        // in the original text
};
// All small changes of the body of a kernel that are kernels again: other
// operations, numbers, axes and bounds of loops, conditions that are reversed,
// and statements that are missing. The first one has no statements at all. The
// header stays as it is.
std::vector<KernelMutation> mutateKernel(std::string_view text);
} // namespace sconeml::kernel
#endif
