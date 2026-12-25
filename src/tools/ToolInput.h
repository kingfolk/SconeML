#ifndef SCONEML_TOOLS_TOOL_INPUT_H
#define SCONEML_TOOLS_TOOL_INPUT_H
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/JSON.h"
#include <cstdint>
#include <initializer_list>
#include <string>
namespace sconeml::tools {
// What the commands of the tool share. All errors are std::invalid_argument.
[[noreturn]] void bad(const std::string &message);
// "-" is the standard input.
std::string readFile(const std::string &path, size_t limit);
llvm::json::Value parseJSON(const std::string &text);
void onlyFields(const llvm::json::Object &,
                std::initializer_list<std::string> allowed);
// Exact bits of an f32 or f16 value: 0x and 8 or 4 hex digits.
std::string floatBits(uint32_t bits, int digits);
uint32_t parseFloatBits(llvm::StringRef, int digits);
} // namespace sconeml::tools
#endif
