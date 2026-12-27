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
void KernelMetal::launch(const KernelLaunch &) const {}
size_t KernelMetal::laneCount() const { return 0; }
const std::string &KernelMetal::source() const {
  throw std::logic_error("no Metal kernel");
}
} // namespace sconeml::kernel
