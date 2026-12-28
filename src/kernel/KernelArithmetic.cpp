#include "src/kernel/KernelArithmetic.h"
#include "src/tensor/ElementaryF32.h"
#include <cmath>
#include <stdexcept>
namespace sconeml::kernel::arithmetic {
uint32_t halfBits(double value) {
  return std::bit_cast<uint16_t>(static_cast<_Float16>(value));
}
float real(Element element, uint32_t bits) {
  return element == Element::F16
             ? float(std::bit_cast<_Float16>(uint16_t(bits)))
             : number(bits);
}
bool less(Element element, uint32_t a, uint32_t b) {
  switch (element) {
  case Element::F32:
  case Element::F16:
    return real(element, a) < real(element, b);
  case Element::I32:
    return int32_t(a) < int32_t(b);
  default:
    return a < b;
  }
}
namespace {
uint32_t ordered(Element element, bool maximum, uint32_t a, uint32_t b) {
  if (element == Element::I32 || element == Element::U32)
    return less(element, a, b) == maximum ? b : a;
  const bool half = element == Element::F16;
  const uint32_t sign = half ? 0x8000u : 0x80000000u,
                 infinity = half ? 0x7c00u : 0x7f800000u;
  // The bits without the sign order the numbers without it.
  const auto key = [&](uint32_t x) {
    const auto magnitude = int64_t(x & (sign - 1));
    return x & sign ? -1 - magnitude : magnitude;
  };
  for (auto *x : {&a, &b})
    if (!half && !(*x & infinity))
      *x &= sign;
  for (const auto x : {a, b})
    if ((x & (sign - 1)) > infinity)
      return x;
  return key(a) < key(b) == maximum ? b : a;
}
uint32_t elementary(Op op, uint32_t x) {
  using namespace tensor::elementary;
  if ((x & 0x7fffffffu) < 0x00800000u)
    x &= 0x80000000u;
  const float v = number(x);
  switch (op) {
  case Op::SquareRoot:
    return bits(elementary_sqrt(v));
  case Op::Exponential:
    return bits(elementary_exp(v));
  case Op::Logarithm:
    return bits(elementary_log(v));
  default:
    return bits(elementary_tanh(v));
  }
}
uint32_t convert(Element from, Element to, uint32_t x) {
  if (from == to)
    return x;
  if (to == Element::F16) {
    const double value = from == Element::I32   ? double(int32_t(x))
                         : from == Element::F32 ? double(number(x))
                                                : double(x);
    return halfBits(value);
  }
  if (to == Element::F32)
    return from == Element::F16   ? bits(real(from, x))
           : from == Element::I32 ? bits(float(int32_t(x)))
                                  : bits(float(x));
  if (from != Element::F32 && from != Element::F16)
    return x;
  const float v = real(from, x);
  if (to == Element::U32)
    return !(v > 0) ? 0 : v >= 0x1p32f ? 0xffffffffu : uint32_t(v);
  if (v != v)
    return 0;
  return v >= 0x1p31f    ? 0x7fffffffu
         : v <= -0x1p31f ? 0x80000000u
                         : uint32_t(int32_t(v));
}
// The f32 result of exact operands, or for f16 the f64 result, which rounds to
// f16 as the exact one does.
uint32_t applyFloat(Op op, Element element, uint32_t a, uint32_t b,
                    uint32_t c) {
  const bool half = element == Element::F16;
  const uint32_t sign = half ? 0x8000u : 0x80000000u;
  const float x = real(element, a), y = real(element, b), z = real(element, c);
  const double dx = x, dy = y;
  switch (op) {
  case Op::Add:
    return half ? halfBits(dx + dy) : bits(x + y);
  case Op::Subtract:
    return half ? halfBits(dx - dy) : bits(x - y);
  case Op::Multiply:
    return half ? halfBits(dx * dy) : bits(x * y);
  case Op::Divide:
    return half ? halfBits(dx / dy) : bits(x / y);
  case Op::FusedMultiplyAdd:
    return half ? halfBits(std::fma(dx, dy, double(z)))
                : bits(std::fma(x, y, z));
  case Op::Negate:
    return a ^ sign;
  case Op::Absolute:
    return a & (sign - 1);
  case Op::Floor:
    return half ? halfBits(std::floor(x)) : bits(std::floor(x));
  case Op::LessEqual:
    return x <= y;
  case Op::Equal:
    return x == y;
  case Op::NotEqual:
    return x != y;
  case Op::SquareRoot:
  case Op::Exponential:
  case Op::Logarithm:
  case Op::HyperbolicTangent: {
    const auto result = elementary(op, bits(x));
    return half ? halfBits(number(result)) : result;
  }
  default:
    throw std::logic_error("unexpected kernel operation");
  }
}
} // namespace
uint32_t apply(Op op, Element element, Element to, uint32_t a, uint32_t b,
               uint32_t c) {
  const bool i32 = element == Element::I32;
  switch (op) {
  case Op::Minimum:
    return less(element, b, a) ? b : a;
  case Op::Maximum:
    return less(element, a, b) ? b : a;
  case Op::OrderedMinimum:
  case Op::OrderedMaximum:
    return ordered(element, op == Op::OrderedMaximum, a, b);
  case Op::Less:
    return less(element, a, b);
  case Op::Convert:
    return convert(element, to, a);
  default:
    break;
  }
  if (element == Element::F32 || element == Element::F16)
    return applyFloat(op, element, a, b, c);
  switch (op) {
  case Op::Add:
    return a + b;
  case Op::Subtract:
    return a - b;
  case Op::Multiply:
    return a * b;
  case Op::Divide:
    if (!b)
      return 0;
    if (i32)
      return b == 0xffffffffu ? 0u - a : uint32_t(int32_t(a) / int32_t(b));
    return a / b;
  case Op::Remainder:
    if (!b || (i32 && b == 0xffffffffu))
      return 0;
    return i32 ? uint32_t(int32_t(a) % int32_t(b)) : a % b;
  case Op::Negate:
    return 0u - a;
  case Op::Absolute:
    return int32_t(a) < 0 ? 0u - a : a;
  case Op::And:
    return a & b;
  case Op::Or:
    return a | b;
  case Op::Xor:
    return a ^ b;
  case Op::Not:
    return element == Element::Bool ? !a : ~a;
  case Op::ShiftLeft:
    return a << (b & 31);
  case Op::ShiftRight:
    return i32 ? uint32_t(int32_t(a) >> (b & 31)) : a >> (b & 31);
  case Op::LessEqual:
    return !less(element, b, a);
  case Op::Equal:
    return a == b;
  case Op::NotEqual:
    return a != b;
  default:
    throw std::logic_error("unexpected kernel operation");
  }
}
} // namespace sconeml::kernel::arithmetic
