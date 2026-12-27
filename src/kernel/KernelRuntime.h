#ifndef SCONEML_KERNEL_RUNTIME_H
#define SCONEML_KERNEL_RUNTIME_H
#include "src/kernel/KernelProgram.h"
#include "src/kernel/KernelValues.h"
#include "src/runtime/DeviceBuffer.h"
#include <memory>
#include <span>
#include <stdexcept>
namespace sconeml::kernel {
// Buffers follow the kernel's binding order and hold whole elements. A
// buffer bound as an output must not be bound twice. Zero groups do nothing.
struct KernelLaunch {
  std::span<runtime::DeviceBuffer *const> buffers;
  std::span<const uint32_t> parameters;
  std::array<uint32_t, 3> groups{1, 1, 1};
};
// All that the requirements of a kernel speak of: the numbers of elements of
// its buffers, its parameters and its groups.
struct KernelLaunchSizes {
  std::span<const uint32_t> lengths, parameters;
  std::array<uint32_t, 3> groups{1, 1, 1};
};
// Also checks the requirements of the kernel, unless there are no groups.
void validateKernelLaunch(const Kernel &, const KernelLaunch &);
void validateKernelLaunch(const Kernel &, const KernelLaunchSizes &);

// What the interpreter reports. `what` also names the kernel, the place and the
// thread.
struct KernelFault : std::runtime_error {
  struct Details {
    std::vector<Place> places; // of the fault, and for a race of the other
                               // access
    std::array<uint32_t, 3> thread, group;
    std::string message;
  };
  KernelFault(const std::string &what, Details details)
      : std::runtime_error(what), details(std::move(details)) {}
  Details details;
};
struct KernelRace : KernelFault {
  using KernelFault::KernelFault;
};
struct KernelIndexError : KernelFault {
  using KernelFault::KernelFault;
};
struct KernelUndefinedRead : KernelFault {
  using KernelFault::KernelFault;
};
struct KernelEndlessLoop : KernelFault {
  using KernelFault::KernelFault;
};
struct KernelLoopLimit : KernelFault {
  using KernelFault::KernelFault;
};
struct KernelInactiveLane : KernelFault {
  using KernelFault::KernelFault;
};
struct KernelDataDependence : KernelFault {
  using KernelFault::KernelFault;
};
struct InterpreterOptions {
  bool reportRaces = true;     // throws KernelRace
  bool reportUndefined = true; // reads of shared memory before any write;
                               // throws KernelUndefinedRead
  bool reportEndless = false;  // throws KernelEndlessLoop for a loop that
                               // returns to an earlier state
  bool reportBounds = false;   // throws KernelIndexError for outer indices
  size_t steps = 10'000'000;   // of all loops together, then throws
                               // KernelLoopLimit
};
// Reference execution on the host, one group after another with its threads in
// lockstep. It rejects programs whose result depends on the schedule: data
// races, reads of undefined shared memory and runaway loops, reported with the
// thread that found them. Subgroups have `subgroup` lanes, or 32.
void runKernelCPU(const Kernel &, const KernelLaunch &,
                  InterpreterOptions = {});

struct SymbolicOptions {
  // What the buffers hold before the launch, by component. Without an entry, or
  // with an empty one, a buffer holds Input(buffer, component).
  std::span<const std::vector<ValueId>> contents{};
  // The lane count that all threads see, unless the kernel requires one. If it
  // is 0, the lane count is an unknown value.
  uint32_t lanes = 0;
  size_t steps = 10'000'000; // of all loops together
};
// What the output buffers hold after a launch, by component, and nothing for
// inputs. The result holds for all contents and, if verifyKernel proves races
// and reads, for every schedule. What depends on how a device forms subgroups
// or orders atomic operations is an unknown value. Throws KernelDataDependence
// if contents or subgroups decide which elements are used or how often a loop
// runs, KernelLoopLimit, and std::length_error for too many values.
std::vector<std::vector<ValueId>>
runKernelSymbolic(const Kernel &, const KernelLaunchSizes &, Values &,
                  const SymbolicOptions & = {});

// Compiled for the default Metal device. A launch returns once it is submitted;
// the host waits when it accesses a buffer of the launch.
class KernelMetal {
public:
  explicit KernelMetal(const Kernel &, bool checked = true);
  ~KernelMetal();
  KernelMetal(KernelMetal &&) noexcept;
  KernelMetal &operator=(KernelMetal &&) noexcept;
  void launch(const KernelLaunch &) const;
  size_t laneCount() const;
  const std::string &source() const; // the text that Metal compiled

private:
  struct Impl;
  std::unique_ptr<Impl> impl;
};
} // namespace sconeml::kernel
#endif
