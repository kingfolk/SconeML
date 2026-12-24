#ifndef SCONEML_CPU_KERNEL_CACHE_H
#define SCONEML_CPU_KERNEL_CACHE_H
#include "mlir/ExecutionEngine/ExecutionEngine.h"
#include "src/tensor/ScalarProgram.h"
#include "src/tensor/TensorFrontend.h"
#include <algorithm>
#include <concepts>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>
namespace sconeml::tensor::detail {
// Machine code of one CPU stage. It holds no data, so threads can share it.
struct CPUKernel {
  std::unique_ptr<mlir::ExecutionEngine> engine;
  void *function = nullptr;   // null if there is nothing to compute
  std::vector<int64_t> shape; // of the result, for maps
};
// Compiling takes milliseconds, and programs repeat few distinct stages. Keeps
// the most recently used results of `compile`, by a key that names everything
// they depend on. An exception leaves no entry.
inline constexpr size_t MaxCachedCPUKernels = 256;
template <class T, class Compile>
std::shared_ptr<const T> cachedCPU(const std::string &key, Compile compile) {
  struct Entry {
    std::shared_ptr<const T> value;
    uint64_t lastUse;
  };
  struct Cache {
    std::mutex mutex;
    std::map<std::string, Entry> entries;
    uint64_t clock = 0;
  };
  // Never destroyed: LLVM's own globals may go first.
  static auto &cache = *new Cache;
  {
    std::lock_guard lock(cache.mutex);
    if (auto found = cache.entries.find(key); found != cache.entries.end()) {
      found->second.lastUse = ++cache.clock;
      return found->second.value;
    }
  }
  auto made = std::make_shared<const T>(compile());
  std::shared_ptr<const T> evicted; // destroyed without the lock
  std::lock_guard lock(cache.mutex);
  // Another thread may have been faster.
  auto entry = cache.entries.try_emplace(key, Entry{made, 0}).first;
  entry->second.lastUse = ++cache.clock;
  auto result = entry->second.value;
  if (cache.entries.size() > MaxCachedCPUKernels) {
    auto oldest = std::min_element(
        cache.entries.begin(), cache.entries.end(),
        [](auto &a, auto &b) { return a.second.lastUse < b.second.lastUse; });
    evicted = std::move(oldest->second.value);
    cache.entries.erase(oldest);
  }
  return result;
}
// Lengths come first, so that different lists never have the same text.
template <std::integral T>
void appendKey(std::string &key, const std::vector<T> &list) {
  key += std::to_string(list.size()) + ":";
  for (const auto &value : list)
    key += std::to_string(value) + ",";
}
inline void appendKey(std::string &key, const std::string &text) {
  key += std::to_string(text.size()) + ":" + text;
}
inline void appendKey(std::string &key,
                      std::span<const ShapedTensorArgumentSpec> specs) {
  for (const auto &spec : specs) {
    key += '|' + std::to_string(spec.elementCount) + ' ';
    appendKey(key, spec.name);
    appendKey(key, spec.shape);
    appendKey(key, spec.strides);
  }
}
inline void appendKey(std::string &key, const ScalarProgram &program) {
  for (const auto &node : program.nodes) {
    key += ';' + std::to_string(int(node.op)) + ' ' +
           std::to_string(node.input) + ' ';
    appendKey(key, node.operands);
  }
}
} // namespace sconeml::tensor::detail
#endif
