#ifndef SCONEML_METAL_EXPORTER_H
#define SCONEML_METAL_EXPORTER_H

#include "mlir/IR/BuiltinOps.h"
#include "mlir/Support/LogicalResult.h"
#include "src/tensor/MapKernel.h"
#include "src/tensor/MetalRuntime.h"
#include <cstddef>
#include <optional>
#include <string>

namespace sconeml {

struct MetalKernelSource {
  std::string source;
  std::string entrypoint;
  std::size_t inputCount = 1;
  std::optional<tensor::MetalKernelLayout> shapedLayout;
  std::string kernel; // in the kernel form
  tensor::MapElement element;
};

// Export a verified legacy/same-shape or normalized broadcast GPU map kernel by
// way of the kernel form. No device APIs are used and the input module is not
// modified. Unsupported IR emits an MLIR diagnostic and returns failure, never
// partial executable source. For K inputs, bindings are inputs 0..K-1 and
// output K. A shaped kernel has its sizes as constants. Another one (1-3
// inputs) takes K+2 words at K+1, the lengths of all buffers and the count, all
// of which are the number of elements. inputCount reports the validated arity.
// Indexing uses uint. Launchers must use one-dimensional grids and check
// capacities, count, and padded grid indices against the u32 range before
// execution. Broadcast metadata additionally proves per-input indices/counts;
// div/rem is accepted only on that checked index path.
mlir::FailureOr<MetalKernelSource> exportMetalKernel(mlir::ModuleOp module);

} // namespace sconeml

#endif
