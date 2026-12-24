#ifndef SCONEML_TEST_SUM_TREE_H
#define SCONEML_TEST_SUM_TREE_H
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
namespace sconeml::test {
inline float normalizeLeaf(float v) {
  return std::abs(v) < std::numeric_limits<float>::min() ? 0.0f : v;
}
// The documented tree: chunks of 256 padded leaves, adjacent pairs first.
inline uint32_t treeSum(std::vector<uint32_t> v, bool f32) {
  do {
    v.resize((v.size() + 255) / 256 * 256);
    if (f32)
      for (auto &bits : v)
        bits =
            std::bit_cast<uint32_t>(normalizeLeaf(std::bit_cast<float>(bits)));
    for (int level = 0; level < 8; ++level) {
      for (size_t i = 0; i < v.size() / 2; ++i)
        v[i] = f32 ? std::bit_cast<uint32_t>(
                         normalizeLeaf(std::bit_cast<float>(v[2 * i]) +
                                       std::bit_cast<float>(v[2 * i + 1])))
                   : v[2 * i] + v[2 * i + 1];
      v.resize(v.size() / 2);
    }
  } while (v.size() > 1);
  return v[0];
}
} // namespace sconeml::test
#endif
