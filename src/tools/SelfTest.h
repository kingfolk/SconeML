#ifndef SCONEML_TOOLS_SELF_TEST_H
#define SCONEML_TOOLS_SELF_TEST_H
#include "llvm/Support/raw_ostream.h"
#include <cstddef>
#include <functional>
#include <span>
#include <string>
namespace sconeml::tools {
// Sees each result before it is checked, with the name of its program and of
// what computed it. Tests change results here.
using SelfTestObserver =
    std::function<void(const std::string &program, const std::string &target,
                       std::span<std::byte>)>;
// Runs fixed programs with fixed data on this machine. Results of the CPU must
// have the digests in the source, and those of the GPU the same bits. Prints a
// line for each group and all that is wrong. Returns whether nothing is.
bool selfTest(llvm::raw_ostream &, const SelfTestObserver & = {});
} // namespace sconeml::tools
#endif
