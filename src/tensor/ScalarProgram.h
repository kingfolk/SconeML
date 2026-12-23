#ifndef SCONEML_SCALAR_PROGRAM_H
#define SCONEML_SCALAR_PROGRAM_H
#include <cstddef>
#include <vector>
namespace sconeml::tensor {
// Element computation of one map. Nodes are topological and shared by ID; the
// last node is the result. Input nodes bind map arguments by position.
//
// F32 operands and results follow the f32-ftz profile: they are normalized to
// signed FTZ, and tininess is detected before rounding.
//   Divide            correctly rounded quotient; F32 only
//   Minimum/Maximum   -0 orders below +0; any NaN operand gives NaN
//   Less/Equal        1 or 0 in the element type; NaN compares false
//   Select            operand 1 if operand 0 is nonzero or NaN, else operand 2
// I32 arithmetic wraps and comparisons are signed.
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
  Select
};
struct ScalarNode {
  ScalarOp op;
  std::vector<size_t> operands;
  size_t input = 0;
};
struct ScalarProgram {
  std::vector<ScalarNode> nodes;
};
// Largest number of buffer views read by one map kernel.
inline constexpr size_t MaxMapInputs = 8;
inline constexpr size_t MaxTensorRank = 8;
} // namespace sconeml::tensor
#endif
