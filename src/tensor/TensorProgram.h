#ifndef SCONEML_TENSOR_PROGRAM_H
#define SCONEML_TENSOR_PROGRAM_H
#include "src/tensor/ScalarProgram.h"
#include "src/tensor/TensorFrontend.h"
#include <cstdint>
#include <optional>
namespace sconeml::tensor {
enum class TensorDType { I32, F32 };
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
  HyperbolicTangent
};
// The element operation of a broadcasting map; empty for all other nodes.
std::optional<ScalarOp> elementwiseOperation(TensorOp);
// Topological, owning and immutable after preparation. Operand IDs preserve
// sharing; materialization boundaries are part of the numerical contract.
struct TensorValue {
  TensorOp op;
  TensorDType dtype;
  std::vector<int64_t> shape;
  std::vector<size_t> operands;
  std::optional<int64_t> axis;
  // Constant bits, or for Transpose the operand axis of result axis i in bits
  // 4i..4i+3. Zero otherwise.
  uint32_t literal = 0;
  size_t input = 0;
};
class TensorProgram {
public:
  const std::vector<TensorValue> &values() const { return nodes; }
  const std::vector<ShapedTensorArgumentSpec> &arguments() const {
    return inputs;
  }
  size_t result() const { return output; }
  TensorDType dtype() const { return type; }
  std::string dump() const;

private:
  TensorProgram() = default;
  std::vector<TensorValue> nodes;
  std::vector<ShapedTensorArgumentSpec> inputs;
  size_t output = 0;
  TensorDType type;
  friend TensorProgram
  buildTensorProgram(std::span<const ShapedTensorArgumentSpec>,
                     std::span<const TensorValue>, size_t, TensorDType);
};
// Device-free validation of an untrusted graph, including unused nodes/inputs.
// Operands must precede their users; each declared input appears exactly once.
// Metadata must match inferred shapes and canonical fields. Throws
// std::invalid_argument on failure, without returning a partially valid graph.
void verifyTensorProgram(std::span<const ShapedTensorArgumentSpec>,
                         std::span<const TensorValue>, size_t result,
                         TensorDType = TensorDType::F32);
void verifyTensorProgram(const TensorProgram &);
// Copies a completely verified graph/signature. No source parsing, target
// compilation or execution. Node IDs and operation boundaries are preserved.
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
  // I32 accepts all bits (two's-complement). F32 requires finite binary32 bits
  // already normalized to signed FTZ: signed zero is preserved; subnormals,
  // infinities and NaNs are rejected. Decimal conversion belongs to a frontend.
  size_t constantBits(uint32_t);
  // Matmul or a two-operand elementwise operation.
  size_t binary(TensorOp, size_t left, size_t right);
  // SquareRoot, Exponential, Logarithm or HyperbolicTangent; F32 only.
  size_t unary(TensorOp, size_t operand);
  // Broadcasts all three operands. Both branches are always evaluated.
  size_t select(size_t condition, size_t ifNonzero, size_t ifZero);
  // Compositions of the operations above. negate multiplies by -1, flipping the
  // sign of zero. NaN operands make lessEqual false and notEqual true.
  size_t negate(size_t);
  size_t lessEqual(size_t left, size_t right);
  size_t notEqual(size_t left, size_t right);
  size_t sum(size_t operand, std::optional<int64_t> axis = {});
  // Result axis i is operand axis axes[i]; all axes are reversed by default.
  size_t transpose(size_t operand,
                   std::optional<std::span<const int64_t>> axes = {});
  // Reinterprets row-major elements. One extent may be -1 and is inferred.
  size_t reshape(size_t operand, std::span<const int64_t> shape);
  TensorProgram build(size_t result) const;

private:
  size_t append(TensorValue);
  size_t constant(int32_t);
  TensorDType type;
  std::vector<ShapedTensorArgumentSpec> inputs;
  std::vector<TensorValue> nodes;
};
// Homogeneous rank 0 to MaxTensorRank, dense row-major, checked u32
// indexing/counts. Sum requires rank 1 or more; matmul is f32 over the last two
// axes and broadcasts the others. Transpose and reshape move bits unchanged. No
// implicit promotion.
// At most 64 inputs, 4096 nodes, 128 nested expressions, 1MiB source.
TensorProgram prepareTensorProgram(const std::string &,
                                   std::span<const ShapedTensorArgumentSpec>,
                                   TensorDType = TensorDType::F32);
size_t tensorProgramElements(std::span<const int64_t>);
// Operand axes of a verified Transpose node.
std::vector<int64_t> transposeAxes(const TensorValue &);
} // namespace sconeml::tensor
#endif
