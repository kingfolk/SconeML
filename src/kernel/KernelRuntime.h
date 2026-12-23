#ifndef SCONEML_KERNEL_RUNTIME_H
#define SCONEML_KERNEL_RUNTIME_H
#include "src/kernel/KernelProgram.h"
#include "src/runtime/DeviceBuffer.h"
#include <memory>
#include <span>
namespace sconeml::kernel {
// Buffers follow the kernel's binding order and hold whole 32-bit elements. A
// buffer bound as an output must not be bound twice. Zero groups do nothing.
struct KernelLaunch {
  std::span<runtime::DeviceBuffer *const> buffers;
  std::span<const uint32_t> parameters;
  std::array<uint32_t, 3> groups{1, 1, 1};
};
void validateKernelLaunch(const Kernel &, const KernelLaunch &);

// Reference execution on the host, one group after another with its threads in
// lockstep. It rejects programs whose result depends on the schedule: data
// races, reads of undefined shared memory and runaway loops, reported with the
// thread that found them. Subgroups have `subgroup` lanes, or 32.
void runKernelCPU(const Kernel &, const KernelLaunch &);

struct KernelStatistics {
  double prepareMs = 0, gpuMs = 0;
};
// Compiled for the default Metal device. Launches are synchronous.
class KernelMetal {
public:
  explicit KernelMetal(const Kernel &, bool checked = true);
  ~KernelMetal();
  KernelMetal(KernelMetal &&) noexcept;
  KernelMetal &operator=(KernelMetal &&) noexcept;
  void run(const KernelLaunch &, KernelStatistics * = nullptr) const;
  size_t laneCount() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl;
};
} // namespace sconeml::kernel
#endif
