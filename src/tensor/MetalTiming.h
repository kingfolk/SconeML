#ifndef SCONEML_METAL_TIMING_H
#define SCONEML_METAL_TIMING_H
#include <chrono>
namespace sconeml::tensor::detail {
using MetalClock = std::chrono::steady_clock;
inline double metalElapsed(MetalClock::time_point start) {
  return std::chrono::duration<double, std::milli>(MetalClock::now() - start)
      .count();
}
} // namespace sconeml::tensor::detail
#endif
