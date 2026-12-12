#ifndef SCONEML_TENSOR_PROGRAM_H
#define SCONEML_TENSOR_PROGRAM_H
#include "src/tensor/TensorFrontend.h"
#include <cstdint>
#include <optional>
namespace sconeml::tensor {
enum class TensorDType { I32, F32 };
enum class TensorOp { Input, Constant, Add, Subtract, Multiply, Matmul, Sum };
// Topological, owning and immutable after preparation. Operand IDs preserve
// sharing; materialization boundaries are part of the numerical contract.
struct TensorValue {
  TensorOp op;
  TensorDType dtype;
  std::vector<int64_t> shape;
  std::vector<size_t> operands;
  std::optional<int64_t> axis;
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
  prepareTensorProgram(const std::string &,
                       std::span<const ShapedTensorArgumentSpec>, TensorDType);
};
// Homogeneous rank 0/1/2, dense row-major, checked u32 indexing/counts.
// Sum operands remain rank 1/2; matmul is rank-2 f32. No implicit promotion.
// At most 64 inputs, 4096 nodes, 128 nested expressions, 1MiB source.
TensorProgram prepareTensorProgram(const std::string &,
                                   std::span<const ShapedTensorArgumentSpec>,
                                   TensorDType = TensorDType::F32);
size_t tensorProgramElements(std::span<const int64_t>);
} // namespace sconeml::tensor
#endif
