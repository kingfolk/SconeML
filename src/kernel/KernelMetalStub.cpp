#include "src/kernel/KernelRuntime.h"
#include <stdexcept>
namespace sconeml::kernel {
struct KernelMetal::Impl {};
KernelMetal::KernelMetal(const Kernel &, bool) {
  throw std::runtime_error("Metal kernels are unavailable on this platform");
}
KernelMetal::~KernelMetal() = default;
KernelMetal::KernelMetal(KernelMetal &&) noexcept = default;
KernelMetal &KernelMetal::operator=(KernelMetal &&) noexcept = default;
void KernelMetal::run(const KernelLaunch &, KernelStatistics *) const {}
size_t KernelMetal::laneCount() const { return 0; }
} // namespace sconeml::kernel
