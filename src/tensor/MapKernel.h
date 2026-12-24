#ifndef SCONEML_MAP_KERNEL_H
#define SCONEML_MAP_KERNEL_H
#include "src/tensor/ScalarProgram.h"
#include "src/tensor/TensorIndexing.h"
#include <span>
#include <string>
#include <vector>
namespace sconeml::tensor {
// The type of the elements in the kernel form, where I32 is u32.
const char *kernelType(TensorDType);
// A buffer that a map reads: element `offset` plus the sum of the terms for
// element i of the map.
struct MapInput {
  TensorDType type = TensorDType::I32;
  size_t length = 0;
  std::vector<IndexTerm> terms = {{}};
  size_t offset = 0;
};
// An elementwise map. `body` is a list of statements in the kernel form
// (docs/kernels.md) that defines names of the form %n. Of these, %0, %1 and so
// on are the elements of the inputs, and exist already.
struct MapElement {
  std::vector<MapInput> inputs;
  TensorDType type = TensorDType::I32; // of the result
  std::string body, result = "%0";
};
// Maps in the order of their outputs, and for each the buffers that it reads.
struct MapUse {
  const MapElement &map;
  std::vector<size_t> buffers;
};
// A kernel with one thread per element. It computes the elements of all maps
// before it stores any, so that the compiler can share loads and arithmetic
// between them. The buffers that they read precede the outputs.
struct MapKernel {
  std::string text;
  // The lengths of all buffers and the parameters, if the outputs have no more
  // than `count` elements. The first parameter is the count.
  std::vector<uint32_t> sizes;
};
MapKernel mapKernel(std::span<const MapUse>, size_t count);
MapKernel mapKernel(const MapElement &, size_t count);
// Its Metal code for these sizes only. Throws if they do not meet the
// requirements of the kernel, which tests prove to be sufficient for accesses
// inside the buffers and without data races.
std::string exportMapMetal(const MapKernel &);
} // namespace sconeml::tensor
#endif
