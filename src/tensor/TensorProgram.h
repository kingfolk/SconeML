#ifndef SCONEML_TENSOR_PROGRAM_H
#define SCONEML_TENSOR_PROGRAM_H
#include "src/tensor/ScalarProgram.h"
#include "src/tensor/TensorFrontend.h"
#include <cstdint>
#include <memory>
#include <optional>
namespace sconeml::tensor {
// Elementwise semantics are defined with ScalarOp. Values are part of the C
// ABI.
enum class TensorOp {
  Input,
  Constant,
  Add,
  Subtract,
  Multiply,
  Matmul,
  Sum,
  Divide,
  Minimum,
  Maximum,
  Less,
  Equal,
  Select,
  Transpose,
  Reshape,
  SquareRoot,
  Exponential,
  Logarithm,
  HyperbolicTangent,
  ReduceMinimum,
  ReduceMaximum,
  Slice,
  Concatenate,
  Gather,
  Range,
  Broadcast,
  ScatterAdd,
  Cast
};
// The name in TensorProgram::dump and in profiles, such as "matmul".
const char *tensorOpName(TensorOp);
// The element operation of a broadcasting map; empty for all other nodes.
std::optional<ScalarOp> elementwiseOperation(TensorOp);
// The combination of a reduction; empty for all other nodes.
enum class Reduction;
std::optional<Reduction> reductionOperation(TensorOp);
// Topological, owning and immutable after preparation. Operand IDs preserve
// sharing; materialization boundaries are part of the numerical contract.
struct TensorValue {
  TensorOp op;
  TensorDType dtype;
  std::vector<int64_t> shape;
  std::vector<size_t> operands;
  // Optional for reductions; required by Slice, Concatenate, Gather and
  // ScatterAdd.
  std::optional<int64_t> axis;
  // Constant bits, the lower 16 for F16, for Transpose the operand axis of
  // result axis i in bits 4i..4i+3, or for Slice the first index. Zero
  // otherwise.
  uint32_t literal = 0;
  size_t input = 0;
  // Where the node comes from, for profiles; may be null.
  std::shared_ptr<const std::string> label = {};
};
class TensorProgram {
public:
  const std::vector<TensorValue> &values() const { return nodes; }
  const std::vector<ShapedTensorArgumentSpec> &arguments() const {
    return inputs;
  }
  // One or more, in the order given to the builder. Repetition is allowed.
  const std::vector<size_t> &results() const { return outputs; }
  // The only result. Throws if there are several.
  size_t result() const;
  // The type of inputs without one of their own.
  TensorDType dtype() const { return type; }
  TensorDType argumentType(size_t input) const {
    return inputs[input].dtype.value_or(type);
  }
  // Whether all inputs and results have this type.
  bool isHomogeneous(TensorDType) const;
  // Whether some value is F32 or F16.
  bool hasFloats() const;
  std::string dump() const;

private:
  TensorProgram() = default;
  std::vector<TensorValue> nodes;
  std::vector<ShapedTensorArgumentSpec> inputs;
  std::vector<size_t> outputs;
  TensorDType type;
  friend TensorProgram
      buildTensorProgram(std::span<const ShapedTensorArgumentSpec>,
                         std::span<const TensorValue>, std::span<const size_t>,
                         TensorDType);
};
// Device-free validation of an untrusted graph, including unused nodes/inputs.
// Operands must precede their users; each declared input appears exactly once.
// Metadata must match inferred shapes and canonical fields. Throws
// std::invalid_argument on failure, without returning a partially valid graph.
void verifyTensorProgram(std::span<const ShapedTensorArgumentSpec>,
                         std::span<const TensorValue>,
                         std::span<const size_t> results,
                         TensorDType = TensorDType::F32);
void verifyTensorProgram(std::span<const ShapedTensorArgumentSpec>,
                         std::span<const TensorValue>, size_t result,
                         TensorDType = TensorDType::F32);
void verifyTensorProgram(const TensorProgram &);
// Copies a completely verified graph/signature. No source parsing, target
// compilation or execution. Node IDs and operation boundaries are preserved.
TensorProgram buildTensorProgram(std::span<const ShapedTensorArgumentSpec>,
                                 std::span<const TensorValue>,
                                 std::span<const size_t> results,
                                 TensorDType = TensorDType::F32);
TensorProgram buildTensorProgram(std::span<const ShapedTensorArgumentSpec>,
                                 std::span<const TensorValue>, size_t result,
                                 TensorDType = TensorDType::F32);

// Frontend-neutral, owning incremental graph builder. IDs are local to this
// builder; input(i) is the node for signature entry i. Operations infer shapes
// through the same rules used by the graph verifier. Failed additions do not
// change the builder. build() returns an independent immutable snapshot and
// leaves the builder reusable. It performs full verification before returning.
class TensorProgramBuilder {
public:
  explicit TensorProgramBuilder(std::span<const ShapedTensorArgumentSpec>,
                                TensorDType = TensorDType::F32);
  size_t input(size_t signatureIndex) const;
  // Labels the nodes created from now on, or none if it is empty. Profiles name
  // the labels of each step. A gradient has the label of the node that it goes
  // through, with " (gradient)" added.
  void label(std::string);
  // I32 accepts all bits (two's-complement). F32 requires finite binary32 bits
  // already normalized to signed FTZ: signed zero is preserved; subnormals,
  // infinities and NaNs are rejected. F16 takes finite binary16 bits. Decimal
  // conversion belongs to a frontend. The default type is that of the program.
  size_t constantBits(uint32_t, std::optional<TensorDType> = {});
  // Matmul or a two-operand elementwise operation.
  size_t binary(TensorOp, size_t left, size_t right);
  // SquareRoot, Exponential, Logarithm or HyperbolicTangent; not I32.
  size_t unary(TensorOp, size_t operand);
  // The operand itself if it has that type.
  size_t cast(size_t operand, TensorDType);
  // Broadcasts all three operands. Both branches are always evaluated.
  size_t select(size_t condition, size_t ifNonzero, size_t ifZero);
  // Compositions of the operations above. negate multiplies by -1, flipping the
  // sign of zero. NaN operands make lessEqual false and notEqual true.
  size_t negate(size_t);
  size_t lessEqual(size_t left, size_t right);
  size_t notEqual(size_t left, size_t right);
  size_t sum(size_t operand, std::optional<int64_t> axis = {});
  // The least or greatest element, ordered as Minimum and Maximum. Any NaN
  // gives the NaN 0x7fc00000. An empty axis is rejected.
  size_t minimum(size_t operand, std::optional<int64_t> axis = {});
  size_t maximum(size_t operand, std::optional<int64_t> axis = {});
  // Result axis i is operand axis axes[i]; all axes are reversed by default.
  size_t transpose(size_t operand,
                   std::optional<std::span<const int64_t>> axes = {});
  // Reinterprets row-major elements. One extent may be -1 and is inferred.
  size_t reshape(size_t operand, std::span<const int64_t> shape);
  // Elements start <= index < stop of one axis.
  size_t slice(size_t operand, int64_t axis, int64_t start, int64_t stop);
  // One to MaxMapInputs operands that differ at most in the extent of the axis.
  size_t concatenate(std::span<const size_t> operands, int64_t axis);
  // Replaces the axis by the shape of `indices` and selects elements of it.
  // Indices of any type truncate toward zero, and are clamped to the axis; NaN
  // selects element 0.
  size_t gather(size_t operand, size_t indices, int64_t axis);
  // The reverse: replaces the axes of `indices`, which begin at `axis`, by one
  // axis of the given size. Adds each element of the operand to the element
  // that gather would select, in ascending order from zero as Sum adds two.
  size_t scatterAdd(size_t operand, size_t indices, int64_t axis, int64_t size);
  // The numbers 0 to count-1; at most 2^24 of them for F32 and 2^11 for F16,
  // which are exact.
  size_t range(int64_t count, std::optional<TensorDType> = {});
  // Repeats elements along new leading axes and axes of extent 1.
  size_t broadcast(size_t operand, std::span<const int64_t> shape);
  // Derivatives of a value of one element with respect to other nodes, as new
  // nodes of their shapes and types; not I32. A comparison, an index and a cast
  // from or to I32 have derivative zero. Of equal operands, Minimum and Maximum
  // choose the first; equal extrema of a reduction share the gradient.
  std::vector<size_t> gradients(size_t scalar, std::span<const size_t> wrt);
  // The inferred shape of an existing node.
  const std::vector<int64_t> &shape(size_t node) const;
  TensorDType dtype(size_t node) const;
  TensorProgram build(size_t result) const;
  TensorProgram build(std::span<const size_t> results) const;

private:
  struct Differentiation;
  size_t append(TensorValue);
  size_t constant(int32_t, TensorDType);
  const TensorValue &node(size_t) const;
  TensorDType type;
  std::vector<ShapedTensorArgumentSpec> inputs;
  std::vector<TensorValue> nodes;
  std::shared_ptr<const std::string> currentLabel;
};
inline constexpr size_t MaxProgramInputs = 1024, MaxProgramNodes = 16384,
                        MaxProgramResults = 1024;
// Rank 0 to MaxTensorRank, dense row-major, checked u32 indexing/counts.
// Reductions require rank 1 or more; matmul is f32 or f16 over the last two
// axes and broadcasts the others. Operations that move elements keep their
// bits. Operands have one type, except indices; only Cast converts. At most 128
// nested expressions and 1MiB source.
TensorProgram prepareTensorProgram(const std::string &,
                                   std::span<const ShapedTensorArgumentSpec>,
                                   TensorDType = TensorDType::F32);
size_t tensorProgramElements(std::span<const int64_t>);
// Operand axes of a verified Transpose node.
std::vector<int64_t> transposeAxes(const TensorValue &);
} // namespace sconeml::tensor
#endif
