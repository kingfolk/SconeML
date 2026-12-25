#ifndef SCONEML_TOOLS_KERNEL_MUTANTS_H
#define SCONEML_TOOLS_KERNEL_MUTANTS_H
#include "src/kernel/KernelMutation.h"
#include "src/tools/KernelSpecification.h"
#include <string>
#include <vector>
namespace sconeml::tools {
// Whether a specification notices that a kernel is wrong. A kernel that it
// accepts is changed in small ways. If it also accepts such a change, and this
// one gives wrong results for other sizes, the specification is too weak.
struct MutantReport {
  // Rejected are those that the specification does not accept. The others are
  // equal as far as anyone knows, or weak spots of the specification.
  size_t tried = 0, rejected = 0, equal = 0;
  struct Weak {
    kernel::KernelMutation mutation;
    kernel::Kernel kernel;
    KernelSpecification::Case wrong; // where it is wrong
    equality::EqualityResult result;
  };
  std::vector<Weak> weak;
};
// `cases` are those that the kernel has passed. The numbers of the seed choose
// at most `count` changes and further sizes.
MutantReport tryMutants(const std::string &kernel, const KernelSpecification &,
                        const std::vector<KernelSpecification::Case> &cases,
                        std::pair<uint32_t, uint32_t> seed, size_t count,
                        uint32_t timeoutMs);
} // namespace sconeml::tools
#endif
