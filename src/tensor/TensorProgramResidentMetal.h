#ifndef SCONEML_TENSOR_PROGRAM_RESIDENT_METAL_H
#define SCONEML_TENSOR_PROGRAM_RESIDENT_METAL_H
#include "src/runtime/DeviceBuffer.h"
#include "src/tensor/TensorProgramResidentExecution.h"
#include <memory>
namespace sconeml::tensor::detail {
class ResidentMetalExecutor {
public:
  virtual ~ResidentMetalExecutor() = default;
  virtual const TensorProgramMetalCompilationStatistics &
  compilationStatistics() const = 0;
  virtual void execute(std::span<const MetalByteInput>,
                       std::span<const std::span<std::byte>> outputs,
                       TensorProgramResidentStatistics *) const = 0;
  virtual void launch(std::span<runtime::DeviceBuffer *const>,
                      std::span<runtime::DeviceBuffer *const> outputs,
                      TensorProgramResidentStatistics *) const = 0;
  // Device milliseconds of ordinary runs and of each step of the plan without
  // overlap, as medians of `runs` runs. The steps run in one command, whose
  // times are sampled between them, or without `sample` and on devices that
  // cannot do so each in a command of its own.
  struct Times {
    double run = 0;
    std::vector<double> steps;
  };
  virtual Times profile(std::span<runtime::DeviceBuffer *const>,
                        std::span<runtime::DeviceBuffer *const> outputs,
                        size_t runs, bool sample = true) const = 0;
};
std::unique_ptr<ResidentMetalExecutor>
compileResidentTensorMetal(std::shared_ptr<const TensorProgramResidentPlan>,
                           size_t maxRetainedBufferBytes = 0);
bool residentMetalAvailable();
// Outputs follow the program's results.
void validateResidentTensorBytes(const TensorProgramResidentPlan &,
                                 std::span<const MetalByteInput>,
                                 std::span<const std::span<std::byte>>);
void validateResidentTensorBuffers(
    const TensorProgramResidentPlan &, std::span<runtime::DeviceBuffer *const>,
    std::span<runtime::DeviceBuffer *const> outputs);
// The first output that holds the same buffer as this one, which may be itself.
size_t firstOutput(const TensorProgramResidentPlan &, size_t output);
// Stores the results that no kernel writes: inputs, constants, ranges, repeated
// results, and without a device plan the zeros of empty reductions and
// products.
void storeUncomputedResults(const TensorProgramResidentPlan &,
                            std::span<runtime::DeviceBuffer *const>,
                            std::span<runtime::DeviceBuffer *const> outputs);
void executeResidentTensorMetal(const TensorProgramResidentPlan &,
                                std::span<const MetalByteInput>,
                                std::span<const std::span<std::byte>>,
                                TensorProgramResidentStatistics *);
} // namespace sconeml::tensor::detail
#endif
