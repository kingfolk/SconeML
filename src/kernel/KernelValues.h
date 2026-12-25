#ifndef SCONEML_KERNEL_VALUES_H
#define SCONEML_KERNEL_VALUES_H
#include "src/kernel/KernelProgram.h"
#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <vector>
namespace sconeml::kernel {
// Numbers that depend on the contents of buffers, as a shared graph in which
// operands precede their users. Two equal IDs are equal numbers for all
// contents, whatever the operations on f32 and f16 give, as long as
//   - an operation gives equal results for equal operands,
//   - + and * are commutative, and x + 0 is x for normal numbers x,
//   - all NaNs count as the same number.
// So a device may flush subnormal numbers or not. The rules below are proven
// from this alone, and nothing is reassociated.
using ValueId = uint32_t;
enum class ValueOp : uint8_t {
  Constant, // bits
  Input,    // component of an array
  Unknown,  // different from everything else
  Add,      // on U32 modulo 2^32, which also serves I32
  Multiply,
  Divide,
  Remainder,
  Minimum, // of integers, or of f32 numbers that may be subnormal; others are
  Maximum, // a Less and a Select
  And,     // on the bits; a Bool is 0 or 1
  Or,
  Xor,
  ShiftLeft,
  ShiftRight,
  Less,
  LessEqual, // floats only, as is Equal on F32 and F16
  Equal,
  Select, // operand 1 if operand 0 is not zero
  Convert,
  FusedMultiplyAdd,
  SquareRoot,
  Exponential,
  Logarithm,
  HyperbolicTangent,
  Floor,
  Negate,   // of an f32 number that may be subnormal, otherwise Xor
  Absolute, // likewise, otherwise And
  // The rules of tensor programs for f32. A number is tiny if its magnitude is
  // below 2^-126.
  Flush,         // a tiny number to the zero of its sign
  Positive,      // a tiny number and -0 to +0
  FlushProduct,  // of two numbers that are not subnormal: their product,
  FlushQuotient, // or quotient, to a zero of its sign if the exact one is tiny
};
struct ValueNode {
  ValueOp op;
  Element element; // of the operands of a Convert or comparison, or the result
  Element to;      // of a Convert
  std::array<ValueId, 3> operands{}; // 0 for none
  uint32_t literal = 0;              // bits, or the array of an Input
  uint32_t index = 0;                // component of the whole array
  // What holds of the number, read as f32:
  bool normal = false;   // it is not subnormal
  bool positive = false; // it is not -0
  uint8_t grain = 255;   // it is a multiple of 2^-grain, or not finite
  // Read as i32, it is at most or at least the key of an infinity. Reductions
  // order f32 numbers x by the integers x or, if negative, x ^ 0x7fffffff.
  bool atMostInfinity = false, atLeastInfinity = false;
};
// What the proofs assume about tiny numbers.
enum class Tiny : uint8_t {
  Exact, // nothing
  Never  // no input, result or exact product is a tiny number but zero
};
class Values {
public:
  explicit Values(Tiny);
  const ValueNode &operator[](ValueId v) const { return nodes[v]; }
  size_t size() const { return nodes.size(); }
  Tiny tiny() const { return assumption; }

  ValueId constant(uint32_t bits);
  ValueId input(uint32_t array, uint32_t component, Element);
  ValueId unknown();
  bool isConstant(ValueId v) const { return nodes[v].op == ValueOp::Constant; }
  // An operation of kernels on single numbers. `from` is the type of the first
  // number that is not a condition, `to` that of the result.
  ValueId apply(Op, Element from, Element to, ValueId a, ValueId b = 0,
                ValueId c = 0);
  ValueId select(ValueId condition, ValueId a, ValueId b);
  ValueId add(Element, ValueId, ValueId);
  ValueId multiply(Element, ValueId, ValueId);
  ValueId convert(Element from, Element to, ValueId);
  ValueId negate(Element, ValueId);
  ValueId less(Element, ValueId, ValueId);
  // f32 only.
  ValueId flush(ValueId);
  ValueId positive(ValueId);
  ValueId flushProduct(ValueId, ValueId);
  ValueId flushQuotient(ValueId, ValueId);

  // The operation of a value on other operands.
  ValueId rebuild(ValueId, std::array<ValueId, 3> operands);

  // Equal IDs for integers that are the same sum, product or extremum in
  // another order.
  std::vector<ValueId> canonical(std::span<const ValueId>);

  // The bits of all values that the roots depend on, for given contents of the
  // arrays. Operations on f32 and f16 give the NaNs 0x7fc00000 and 0x7e00.
  // `flushes` is whether the operations of kernels on f32 flush
  // subnormal operands and results. `ordinary` tells whether what Tiny::Never
  // assumes holds.
  struct Evaluation {
    std::vector<uint32_t> bits;
    bool ordinary = true, hasUnknown = false;
  };
  Evaluation
  evaluate(std::span<const ValueId> roots,
           const std::function<uint32_t(uint32_t array, uint32_t component)> &,
           bool flushes = false) const;
  // For people, down to a depth.
  std::string text(ValueId,
                   const std::function<std::string(uint32_t array,
                                                   uint32_t component)> &names,
                   size_t depth = 3) const;

private:
  static constexpr size_t MaxValues = 10'000'000;
  const Tiny assumption;
  std::vector<ValueNode> nodes;
  std::vector<ValueId> table; // by hash, 0 where empty
  uint32_t unknowns = 0;

  static size_t hash(const ValueNode &);

  ValueId make(ValueNode);
  ValueId result(Element, uint32_t bits);
  ValueId make(ValueOp, Element, ValueId a, ValueId b = 0, ValueId c = 0);
  ValueId commutative(ValueOp, Element, ValueId, ValueId);
  void describe(ValueNode &) const;
  bool isOrderKey(const ValueNode &) const;
  ValueId integer(Op, Element, ValueId, ValueId);
  ValueId bitwise(Op, Element, ValueId, ValueId);
  ValueId real(Op, Element, ValueId, ValueId, ValueId);
  ValueId fused(Element, ValueId, ValueId, ValueId);
  ValueId productMagnitude(ValueId product, ValueId, ValueId);
  bool isTinyQuotient(ValueId condition, ValueId quotient);
  static std::optional<uint32_t> reciprocal(uint32_t bits);
  bool isBits(ValueId v, uint32_t bits) const {
    return isConstant(v) && nodes[v].literal == bits;
  }
  // The operand of an operation on it and a constant, or 0.
  ValueId with(ValueId, ValueOp, uint32_t constant) const;
  std::vector<uint8_t> reached(std::span<const ValueId> roots) const;
};
} // namespace sconeml::kernel
#endif
