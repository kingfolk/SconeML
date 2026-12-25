#ifndef SCONEML_TOOLS_KERNEL_CHECK_H
#define SCONEML_TOOLS_KERNEL_CHECK_H
#include "llvm/Support/raw_ostream.h"
#include <span>
namespace sconeml::tools {
// The command `sconeml check`, without these two words. Returns 0 if the kernel
// is accepted and 3 if it is not; both print one JSON object. Throws
// std::invalid_argument for wrong arguments, and other exceptions if there is
// no answer.
int kernelCheck(std::span<char *const> arguments, llvm::raw_ostream &);
} // namespace sconeml::tools
#endif
