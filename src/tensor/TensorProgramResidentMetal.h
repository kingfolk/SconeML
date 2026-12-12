#ifndef SCONEML_TENSOR_PROGRAM_RESIDENT_METAL_H
#define SCONEML_TENSOR_PROGRAM_RESIDENT_METAL_H
#include "src/tensor/TensorProgramResidentExecution.h"
namespace sconeml::tensor::detail {
bool residentMetalAvailable();
void validateResidentTensorBytes(const TensorProgramResidentPlan &,
                                 std::span<const MetalByteInput>,
                                 std::span<std::byte>);
void executeResidentTensorMetal(const TensorProgramResidentPlan &,
                                std::span<const MetalByteInput>,
                                std::span<std::byte>,
                                TensorProgramResidentStatistics *);
} // namespace sconeml::tensor::detail
#endif
