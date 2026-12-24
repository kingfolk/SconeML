#ifndef SCONEML_SCALAR_PROGRAM_H
#define SCONEML_SCALAR_PROGRAM_H
#include <cstddef>
#include <vector>
namespace sconeml::tensor {
// Element types of tensors. Values are part of the C ABI.
enum class TensorDType { I32, F32, F16 };
inline size_t elementBytes(TensorDType type) {
  return type == TensorDType::F16 ? 2 : 4;
}
// Element computation of one map. Nodes are topological and shared by ID; the
// last node is the result. Input nodes bind map arguments by position.
//
// F32 operands and results follow the f32-ftz profile: they are normalized to
// signed FTZ, and tininess is detected before rounding.
//   Divide            correctly rounded quotient; F32 only
//   Minimum/Maximum   -0 orders below +0; any NaN operand gives NaN
//   Less/Equal        1 or 0 in the element type; NaN compares false
//   Select            operand 1 if operand 0 is nonzero or NaN, else operand 2
//   SquareRoot        correctly rounded; F32 only
//   Exponential, Logarithm, HyperbolicTangent
//                     F32 only; bounded error with fixed bits, see
//                     docs/elementary-functions.md
//   Cast              converts to the type of the node, see below
// I32 arithmetic wraps and comparisons are signed.
//
// An F16 operation is the F32 operation on the same numbers, rounded once to
// F16: to nearest, ties to even, with infinity from 65520 on. Every F16 value
// is a normal F32 value or zero, so subnormal F16 numbers are kept, and + - * /
// and the square root are correctly rounded. Casts to F32 and F16 round the
// same way. Casts to I32 round toward zero and saturate, and NaN gives 0.
//
// The operands of all other operations have one type.
enum class ScalarOp {
  Input,
  Add,
  Subtract,
  Multiply,
  Divide,
  Minimum,
  Maximum,
  Less,
  Equal,
  Select,
  SquareRoot,
  Exponential,
  Logarithm,
  HyperbolicTangent,
  Cast
};
inline size_t scalarArity(ScalarOp op) {
  switch (op) {
  case ScalarOp::Input:
    return 0;
  case ScalarOp::SquareRoot:
  case ScalarOp::Exponential:
  case ScalarOp::Logarithm:
  case ScalarOp::HyperbolicTangent:
  case ScalarOp::Cast:
    return 1;
  case ScalarOp::Select:
    return 3;
  default:
    return 2;
  }
}
struct ScalarNode {
  ScalarOp op;
  std::vector<size_t> operands;
  size_t input = 0;
  TensorDType type = TensorDType::F32; // of the result of a Cast
};
struct ScalarProgram {
  std::vector<ScalarNode> nodes;
};
// Largest number of buffer views read by one map kernel.
inline constexpr size_t MaxMapInputs = 8;
inline constexpr size_t MaxTensorRank = 8;
} // namespace sconeml::tensor
#endif
