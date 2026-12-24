#ifndef SCONEML_TENSOR_FRONTEND_H
#define SCONEML_TENSOR_FRONTEND_H

#include "mlir/IR/BuiltinOps.h"
#include "src/tensor/ScalarProgram.h"
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace sconeml::tensor {
// Marks maps whose elements have several types, or F16.
inline constexpr char MixedFloatProfile[] = "mixed-ftz";
// Populate and verify a module using the shared CPU/GPU frontend.
// Throws on translation or verification failure; no target code is executed.
void translateTensorSource(mlir::ModuleOp module, const std::string &source);

// Shape/name information only: host element values never enter translation.
struct TensorArgumentSpec {
  std::string name;
  std::size_t elementCount;
};

// Translate constants, 1-3 named tensors, and wrapping + / - / * to a function
// with explicit input/output buffers. Specializes the shape for this call.
// Arguments must have unique names and matching lengths. Empty shapes are valid;
// names and expression syntax are still validated. No execution occurs here.
void translateTensorExpression(mlir::ModuleOp module,
                               const std::string &expression,
                               std::span<const TensorArgumentSpec> arguments);
// Rank 1 to MaxTensorRank. Storage is dense; empty strides mean row-major
// order, other strides describe an axis permutation of that storage and are
// accepted only by translateShapedTensorMap.
struct ShapedTensorArgumentSpec {
  std::string name;
  std::size_t elementCount;
  std::vector<int64_t> shape;
  std::vector<int64_t> strides = {};
  // Empty for the type of the whole expression or tensor program.
  std::optional<TensorDType> dtype = {};
};
// Infers trailing-axis broadcasting over every declared input, validates names,
// shapes and storage, and returns the checked output shape. Builds flat C-ABI
// buffers, canonical views and linalg.generic with broadcast indexing maps.
std::vector<int64_t> translateShapedTensorExpression(
    mlir::ModuleOp module, const std::string &expression,
    std::span<const ShapedTensorArgumentSpec> arguments);
// Homogeneous f32 with explicit signed flush-to-zero at every scalar boundary.
std::vector<int64_t> translateShapedTensorF32Expression(
    mlir::ModuleOp module, const std::string &expression,
    std::span<const ShapedTensorArgumentSpec> arguments);
// Same buffers, broadcasting and scalar normalization for an element program
// over one to MaxMapInputs arguments. Argument names are not interpreted.
// Arguments have their own type, or else F32 or I32 as `f32` says. A lone input
// node with f32 = false moves the bits of any type.
std::vector<int64_t>
translateShapedTensorMap(mlir::ModuleOp module, const ScalarProgram &program,
                         std::span<const ShapedTensorArgumentSpec> arguments,
                         bool f32);
// Narrow production envelope validation, also used before CPU lowering.
// Arbitrary Linalg, captures, output reads and noncanonical views are rejected.
void validateShapedTensorExpression(mlir::ModuleOp module);
// Single-result i32 element operations accepted by that validation and by the
// Metal exporter. Comparisons yield i1, usable only as select conditions.
bool isI32ScalarOperation(mlir::Operation &);
}

#endif
