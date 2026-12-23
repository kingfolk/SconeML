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
  virtual void execute(std::span<const MetalByteInput>, std::span<std::byte>,
                       TensorProgramResidentStatistics *) const = 0;
  virtual void launch(std::span<runtime::DeviceBuffer *const>,
                      runtime::DeviceBuffer &output,
                      TensorProgramResidentStatistics *) const = 0;
};
std::unique_ptr<ResidentMetalExecutor>
compileResidentTensorMetal(std::shared_ptr<const TensorProgramResidentPlan>,
                           size_t maxRetainedBufferBytes = 0);
bool residentMetalAvailable();
void validateResidentTensorBytes(const TensorProgramResidentPlan &,
                                 std::span<const MetalByteInput>,
                                 std::span<std::byte>);
void validateResidentTensorBuffers(const TensorProgramResidentPlan &,
                                   std::span<runtime::DeviceBuffer *const>,
                                   const runtime::DeviceBuffer &output);
// The result of a program that needs no computation for it: an input, a
// constant, or the zeros of an empty reduction or product.
void storeLeafResult(const TensorProgramResidentPlan &,
                     std::span<runtime::DeviceBuffer *const>,
                     runtime::DeviceBuffer &output);
void executeResidentTensorMetal(const TensorProgramResidentPlan &,
                                std::span<const MetalByteInput>,
                                std::span<std::byte>,
                                TensorProgramResidentStatistics *);
} // namespace sconeml::tensor::detail
#endif
