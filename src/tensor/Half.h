#ifndef SCONEML_HALF_H
#define SCONEML_HALF_H
#include <bit>
#include <cstdint>
#include <span>
namespace sconeml::tensor {
// F16 values on the host. NaNs keep their sign and payload in both directions,
// so that widening and rounding a value gives its bits back.
inline float widenHalf(uint16_t bits) {
  if ((bits & 0x7fffu) > 0x7c00u)
    return std::bit_cast<float>(uint32_t(bits & 0x8000u) << 16 | 0x7f800000u |
                                uint32_t(bits & 0x3ffu) << 13);
  return float(std::bit_cast<_Float16>(bits));
}
inline uint16_t roundHalf(float value) {
  const auto bits = std::bit_cast<uint32_t>(value);
  if ((bits & 0x7fffffffu) > 0x7f800000u) {
    const auto payload = bits >> 13 & 0x3ffu;
    return uint16_t((bits >> 16 & 0x8000u) | 0x7c00u |
                    (payload ? payload : 512u));
  }
  return std::bit_cast<uint16_t>(static_cast<_Float16>(value));
}
} // namespace sconeml::tensor
#endif
