#include "src/tools/ToolInput.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/MemoryBuffer.h"
#include <algorithm>
#include <charconv>
#include <filesystem>
#include <stdexcept>
namespace sconeml::tools {
void bad(const std::string &message) { throw std::invalid_argument(message); }
std::string readFile(const std::string &path, size_t limit) {
  std::error_code error;
  if (path != "-") {
    const auto size = std::filesystem::file_size(path, error);
    if (error)
      bad("cannot read " + path + ": " + error.message());
    if (size > limit)
      bad("file exceeds supported size: " + path);
  }
  auto file = llvm::MemoryBuffer::getFileOrSTDIN(path);
  if (!file)
    bad("cannot read " + path + ": " + file.getError().message());
  if ((*file)->getBufferSize() > limit)
    bad("file exceeds supported size: " + path);
  return (*file)->getBuffer().str();
}
llvm::json::Value parseJSON(const std::string &text) {
  auto value = llvm::json::parse(text);
  if (!value)
    bad(llvm::toString(value.takeError()));
  return std::move(*value);
}
void onlyFields(const llvm::json::Object &o,
                std::initializer_list<std::string> allowed) {
  for (const auto &entry : o)
    if (std::find(allowed.begin(), allowed.end(), entry.first.str()) ==
        allowed.end())
      bad("unknown JSON field: " + entry.first.str());
}
std::string floatBits(uint32_t v, int digits) {
  std::string s = "0x" + std::string(digits, '0');
  for (int i = 0; i < digits; ++i)
    s[digits + 1 - i] = "0123456789abcdef"[(v >> (i * 4)) & 15];
  return s;
}
uint32_t parseFloatBits(llvm::StringRef s, int digits) {
  if (s.size() != size_t(digits) + 2 || !s.starts_with("0x"))
    bad(digits == 4 ? "f16 values require 0x followed by four hex digits"
                    : "f32 values require 0x followed by eight hex digits");
  uint32_t v = 0;
  const auto r = std::from_chars(s.data() + 2, s.data() + s.size(), v, 16);
  if (r.ec != std::errc{} || r.ptr != s.data() + s.size())
    bad("invalid floating-point bit string");
  return v;
}
} // namespace sconeml::tools
