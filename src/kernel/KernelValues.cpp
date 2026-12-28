#include "src/kernel/KernelValues.h"
#include "src/kernel/KernelArithmetic.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <map>
#include <stdexcept>
namespace sconeml::kernel {
namespace {
using namespace arithmetic;
constexpr uint32_t Sign = 0x80000000, Magnitude = 0x7fffffff,
                   LeastNormal = 0x00800000, Fraction = 0x007fffff,
                   Infinity = 0x7f800000, MinusInfinityKey = 0x807fffff;
constexpr uint8_t NoGrain = 255;
bool isTiny(uint32_t bits) { // but not zero
  return (bits & Magnitude) && (bits & Magnitude) < LeastNormal;
}
bool isFloat(Element e) { return e == Element::F32 || e == Element::F16; }
uint8_t grainOf(uint32_t bits) {
  const int exponent = int(bits >> 23 & 0xff);
  if (!(bits & Magnitude) || exponent == 0xff)
    return 0;
  const uint32_t significand =
      exponent ? (bits & Fraction) | LeastNormal : bits & Fraction;
  const int last = std::max(exponent, 1) - 150 + std::countr_zero(significand);
  return uint8_t(std::max(0, -last));
}
// Whether the exact product or quotient of two finite numbers is tiny. Both
// comparisons are exact in double precision.
bool tinyProduct(uint32_t a, uint32_t b) {
  const double x = std::fabs(double(number(a)) * double(number(b)));
  return x != 0 && x < 0x1p-126;
}
bool tinyQuotient(uint32_t a, uint32_t b) {
  const double x = std::fabs(double(number(a))),
               y = std::fabs(double(number(b)));
  return x != 0 && std::isfinite(y) && x < y * 0x1p-126;
}
bool isNaN(Element e, uint32_t bits) {
  return e == Element::F32   ? (bits & Magnitude) > 0x7f800000
         : e == Element::F16 ? (bits & 0x7fff) > 0x7c00
                             : false;
}
// Whether an operation on floats computes a number, of which a NaN has no
// particular bits.
bool isArithmetic(ValueOp op) {
  switch (op) {
  case ValueOp::Add:
  case ValueOp::Multiply:
  case ValueOp::Divide:
  case ValueOp::Convert:
  case ValueOp::FusedMultiplyAdd:
  case ValueOp::SquareRoot:
  case ValueOp::Exponential:
  case ValueOp::Logarithm:
  case ValueOp::HyperbolicTangent:
  case ValueOp::Floor:
  case ValueOp::FlushProduct:
  case ValueOp::FlushQuotient:
    return true;
  default:
    return false;
  }
}
uint32_t flushed(uint32_t bits) { return isTiny(bits) ? bits & Sign : bits; }
uint32_t evaluateNode(const ValueNode &n, uint32_t a, uint32_t b, uint32_t c) {
  const auto of = [&](Op op) { return apply(op, n.element, n.to, a, b, c); };
  switch (n.op) {
  case ValueOp::Add:
    return of(Op::Add);
  case ValueOp::Multiply:
    return of(Op::Multiply);
  case ValueOp::Divide:
    return of(Op::Divide);
  case ValueOp::Remainder:
    return of(Op::Remainder);
  case ValueOp::Minimum:
    return of(Op::Minimum);
  case ValueOp::Maximum:
    return of(Op::Maximum);
  case ValueOp::And:
    return a & b;
  case ValueOp::Or:
    return a | b;
  case ValueOp::Xor:
    return a ^ b;
  case ValueOp::ShiftLeft:
    return of(Op::ShiftLeft);
  case ValueOp::ShiftRight:
    return of(Op::ShiftRight);
  case ValueOp::Less:
    return of(Op::Less);
  case ValueOp::LessEqual:
    return of(Op::LessEqual);
  case ValueOp::Equal:
    return of(Op::Equal);
  case ValueOp::Select:
    return a ? b : c;
  case ValueOp::Convert:
    return of(Op::Convert);
  case ValueOp::FusedMultiplyAdd:
    return of(Op::FusedMultiplyAdd);
  case ValueOp::SquareRoot:
    return of(Op::SquareRoot);
  case ValueOp::Exponential:
    return of(Op::Exponential);
  case ValueOp::Logarithm:
    return of(Op::Logarithm);
  case ValueOp::HyperbolicTangent:
    return of(Op::HyperbolicTangent);
  case ValueOp::Floor:
    return of(Op::Floor);
  case ValueOp::Negate:
    return a ^ Sign;
  case ValueOp::Absolute:
    return a & Magnitude;
  case ValueOp::Flush:
    return flushed(a);
  case ValueOp::Positive:
    return (a & Magnitude) < LeastNormal ? 0 : a;
  case ValueOp::FlushProduct:
    return tinyProduct(a, b) ? (a ^ b) & Sign : bits(number(a) * number(b));
  case ValueOp::FlushQuotient:
    return tinyQuotient(a, b) ? (a ^ b) & Sign : bits(number(a) / number(b));
  default:
    throw std::logic_error("a value without operands");
  }
}
} // namespace

Values::Values(Tiny tiny) : assumption(tiny) {
  nodes.push_back({ValueOp::Unknown, Element::U32, Element::U32}); // no value
  table.resize(1 << 12);
}
ValueId Values::make(ValueNode n) {
  if (nodes.size() * 2 > table.size()) {
    std::vector<ValueId> larger(table.size() * 2);
    for (auto id : table)
      if (id) {
        auto at = hash(nodes[id]) & (larger.size() - 1);
        while (larger[at])
          at = (at + 1) & (larger.size() - 1);
        larger[at] = id;
      }
    table = std::move(larger);
  }
  auto at = hash(n) & (table.size() - 1);
  for (; table[at]; at = (at + 1) & (table.size() - 1)) {
    const auto &m = nodes[table[at]];
    if (m.op == n.op && m.element == n.element && m.to == n.to &&
        m.operands == n.operands && m.literal == n.literal &&
        m.index == n.index)
      return table[at];
  }
  if (nodes.size() == MaxValues)
    throw std::length_error("too many values");
  describe(n);
  nodes.push_back(n);
  return table[at] = ValueId(nodes.size() - 1);
}
size_t Values::hash(const ValueNode &n) {
  uint64_t h = uint64_t(n.op) | uint64_t(n.element) << 8 |
               uint64_t(n.to) << 16 | uint64_t(n.literal) << 32;
  for (uint64_t x : {uint64_t(n.operands[0]) | uint64_t(n.operands[1]) << 32,
                     uint64_t(n.operands[2]) | uint64_t(n.index) << 32}) {
    h = (h ^ (h >> 32)) * 0x9e3779b97f4a7c15u;
    h ^= x;
  }
  h = (h ^ (h >> 29)) * 0xbf58476d1ce4e5b9u;
  return size_t(h ^ (h >> 32));
}
ValueId Values::make(ValueOp op, Element element, ValueId a, ValueId b,
                     ValueId c) {
  return make(ValueNode{op, element, element, {a, b, c}});
}
ValueId Values::commutative(ValueOp op, Element element, ValueId a, ValueId b) {
  // A constant comes last.
  if (isConstant(a) || (!isConstant(b) && b < a))
    std::swap(a, b);
  return make(op, element, a, b);
}
// Sets what is known of a number.
void Values::describe(ValueNode &n) const {
  const auto &a = nodes[n.operands[0]], &b = nodes[n.operands[1]],
             &c = nodes[n.operands[2]];
  const bool never = assumption == Tiny::Never;
  const auto coarse = [](unsigned grain) {
    return uint8_t(grain < NoGrain ? grain : NoGrain);
  };
  const auto both = [&](const ValueNode &x, const ValueNode &y) {
    return x.grain == NoGrain || y.grain == NoGrain;
  };
  switch (n.op) {
  case ValueOp::Constant:
    n.normal = !isTiny(n.literal);
    n.positive = n.literal != Sign;
    n.grain = grainOf(n.literal);
    n.atMostInfinity = int32_t(n.literal) <= int32_t(Infinity);
    n.atLeastInfinity = int32_t(n.literal) >= int32_t(MinusInfinityKey);
    return;
  case ValueOp::Input:
    n.normal = never && n.element == Element::F32;
    return;
  case ValueOp::Convert:
    if (n.to != Element::F32)
      return;
    n.normal = true;
    n.positive = n.element != Element::F16;
    n.grain = n.element == Element::F16 ? 24 : 0;
    return;
  case ValueOp::Select:
    n.normal = b.normal && c.normal;
    n.positive = b.positive && c.positive;
    n.grain = std::max(b.grain, c.grain);
    // A NaN has a key of its own.
    if (const bool isKey = isOrderKey(n); isKey || c.atMostInfinity)
      n.atMostInfinity = b.atMostInfinity;
    if (const bool isKey = isOrderKey(n); isKey || c.atLeastInfinity)
      n.atLeastInfinity = b.atLeastInfinity;
    return;
  case ValueOp::Minimum:
  case ValueOp::Maximum: {
    if (n.element != Element::I32)
      return;
    const bool least = n.op == ValueOp::Minimum;
    const auto join = [](bool either, bool x, bool y) {
      return either ? x || y : x && y;
    };
    n.atMostInfinity = join(least, a.atMostInfinity, b.atMostInfinity);
    n.atLeastInfinity = join(!least, a.atLeastInfinity, b.atLeastInfinity);
    return;
  }
  case ValueOp::And:
    if (!isConstant(n.operands[1]))
      return;
    if (b.literal == Sign)
      n.normal = true, n.grain = 0;
    else if (b.literal == Magnitude)
      n.normal = a.normal, n.grain = a.grain, n.positive = true;
    return;
  case ValueOp::Xor:
    if (isConstant(n.operands[1]) && b.literal == Sign)
      n.normal = a.normal, n.grain = a.grain;
    return;
  default:
    break;
  }
  if (n.element != Element::F32)
    return;
  switch (n.op) {
  case ValueOp::Add:
    // Rounding keeps multiples of 2^-g, of which none is tiny if g <= 126. A
    // sum is -0 only if both operands are, unless the device flushes it.
    n.grain = both(a, b) ? NoGrain : std::max(a.grain, b.grain);
    n.normal = never || n.grain <= 126;
    n.positive = n.normal && (a.positive || b.positive);
    return;
  case ValueOp::Multiply:
    n.grain = both(a, b) ? NoGrain : coarse(unsigned(a.grain) + b.grain);
    n.normal = never || n.grain <= 126;
    return;
  case ValueOp::FusedMultiplyAdd:
    n.grain = both(a, b) || c.grain == NoGrain
                  ? NoGrain
                  : std::max(coarse(unsigned(a.grain) + b.grain), c.grain);
    n.normal = never || n.grain <= 126;
    return;
  case ValueOp::Divide:
    // Quotients of two f16 numbers are at least 2^-40.
    n.normal = never || (a.op == ValueOp::Convert && b.op == a.op &&
                         a.element == Element::F16 && b.element == a.element);
    return;
  case ValueOp::Floor:
    n.normal = true, n.grain = 0;
    return;
  case ValueOp::Negate:
    return;
  case ValueOp::SquareRoot:
  case ValueOp::Exponential:
  case ValueOp::Logarithm:
  case ValueOp::HyperbolicTangent:
  case ValueOp::FlushProduct:
  case ValueOp::FlushQuotient:
    n.normal = true;
    return;
  case ValueOp::Flush:
    n.normal = true, n.grain = a.grain;
    return;
  case ValueOp::Positive:
    n.normal = n.positive = true, n.grain = a.grain;
    return;
  default:
    return;
  }
}
// Whether a Select is `if x is NaN then ... else the key of flush(x)`.
bool Values::isOrderKey(const ValueNode &n) const {
  const auto isLess = [&](const ValueNode &c) {
    return c.op == ValueOp::Less && c.element == Element::U32;
  };
  const auto &isNaN = nodes[n.operands[0]], &key = nodes[n.operands[2]];
  const auto x = isLess(isNaN) && isBits(isNaN.operands[0], Infinity)
                     ? with(isNaN.operands[1], ValueOp::And, Magnitude)
                     : 0;
  if (!x || key.op != ValueOp::Select)
    return false;
  const auto y = key.operands[1];
  const auto &isPositive = nodes[key.operands[0]];
  return (y == x ||
          (nodes[y].op == ValueOp::Flush && nodes[y].operands[0] == x)) &&
         isLess(isPositive) && isPositive.operands[0] == y &&
         isBits(isPositive.operands[1], Sign) &&
         with(key.operands[2], ValueOp::Xor, Magnitude) == y;
}

ValueId Values::constant(uint32_t bits) {
  ValueNode n{ValueOp::Constant, Element::U32, Element::U32};
  n.literal = bits;
  return make(n);
}
// Of a constant operation, which gives the same NaN as in evaluate.
ValueId Values::result(Element element, uint32_t bits) {
  return constant(!isNaN(element, bits)     ? bits
                  : element == Element::F16 ? 0x7e00
                                            : 0x7fc00000);
}
ValueId Values::input(uint32_t array, uint32_t component, Element element) {
  ValueNode n{ValueOp::Input, element, element};
  n.literal = array, n.index = component;
  return make(n);
}
ValueId Values::unknown() {
  ValueNode n{ValueOp::Unknown, Element::U32, Element::U32};
  n.index = ++unknowns;
  return make(n);
}
ValueId Values::with(ValueId v, ValueOp op, uint32_t constant) const {
  const auto &n = nodes[v];
  return n.op == op && isBits(n.operands[1], constant) ? n.operands[0] : 0;
}

ValueId Values::flush(ValueId x) {
  if (nodes[x].normal)
    return x;
  return isConstant(x) ? constant(flushed(nodes[x].literal))
                       : make(ValueOp::Flush, Element::F32, x);
}
ValueId Values::positive(ValueId x) {
  if (nodes[x].normal && nodes[x].positive)
    return x;
  if (isConstant(x)) // tiny or -0
    return constant(0);
  if (nodes[x].op == ValueOp::Flush)
    return positive(nodes[x].operands[0]);
  return make(ValueOp::Positive, Element::F32, x);
}
ValueId Values::negate(Element element, ValueId x) {
  if (element == Element::F16)
    return bitwise(Op::Xor, Element::U32, x, constant(0x8000));
  if (element != Element::F32)
    return multiply(Element::U32, x, constant(0xffffffff));
  if (nodes[x].normal)
    return bitwise(Op::Xor, Element::U32, x, constant(Sign));
  return make(ValueOp::Negate, Element::F32, x); // which may flush it
}
ValueId Values::add(Element element, ValueId a, ValueId b) {
  if (element == Element::F16)
    return convert(Element::F32, Element::F16,
                   add(Element::F32, convert(Element::F16, Element::F32, a),
                       convert(Element::F16, Element::F32, b)));
  if (isConstant(a))
    std::swap(a, b);
  if (element != Element::F32) {
    if (!isConstant(b))
      return commutative(ValueOp::Add, Element::U32, a, b);
    const auto c = nodes[b].literal;
    if (isConstant(a))
      return constant(nodes[a].literal + c);
    if (nodes[a].op == ValueOp::Add && nodes[a].element == Element::U32 &&
        isConstant(nodes[a].operands[1]))
      return add(Element::U32, nodes[a].operands[0],
                 constant(nodes[nodes[a].operands[1]].literal + c));
    return c ? make(ValueOp::Add, Element::U32, a, b) : a;
  }
  if (nodes[a].normal && isConstant(b)) {
    if (isConstant(a) && nodes[b].normal)
      if (const auto sum =
              bits(number(nodes[a].literal) + number(nodes[b].literal));
          !isTiny(sum))
        return result(Element::F32, sum);
    if (!(nodes[b].literal & Magnitude))
      return nodes[b].literal ? a : positive(a);
  }
  // Without tiny numbers, Positive only turns -0 into +0. In an operand this
  // matters only if the other one is -0 too, and then it is the sum that is +0
  // instead of -0.
  bool wasPositive = false;
  if (assumption == Tiny::Never)
    for (auto *x : {&a, &b})
      if (nodes[*x].op == ValueOp::Positive &&
          nodes[nodes[*x].operands[0]].normal) {
        *x = nodes[*x].operands[0];
        wasPositive = true;
      }
  const auto sum = commutative(ValueOp::Add, Element::F32, a, b);
  return wasPositive ? positive(sum) : sum;
}
ValueId Values::multiply(Element element, ValueId a, ValueId b) {
  if (element == Element::F16)
    return convert(Element::F32, Element::F16,
                   multiply(Element::F32,
                            convert(Element::F16, Element::F32, a),
                            convert(Element::F16, Element::F32, b)));
  if (isConstant(a))
    std::swap(a, b);
  if (element != Element::F32) {
    if (!isConstant(b))
      return commutative(ValueOp::Multiply, Element::U32, a, b);
    const auto c = nodes[b].literal;
    if (isConstant(a))
      return constant(nodes[a].literal * c);
    if (nodes[a].op == ValueOp::Multiply && nodes[a].element == Element::U32 &&
        isConstant(nodes[a].operands[1]))
      return multiply(Element::U32, nodes[a].operands[0],
                      constant(nodes[nodes[a].operands[1]].literal * c));
    return c == 1 ? a : c ? make(ValueOp::Multiply, Element::U32, a, b) : b;
  }
  if (nodes[a].normal && isConstant(b) && nodes[b].normal) {
    const auto c = nodes[b].literal;
    if (isConstant(a) && !tinyProduct(nodes[a].literal, c))
      return result(Element::F32, bits(number(nodes[a].literal) * number(c)));
    if (c == bits(1.0f))
      return a;
    if (c == bits(-1.0f))
      return negate(Element::F32, a);
  }
  return commutative(ValueOp::Multiply, Element::F32, a, b);
}
ValueId Values::flushProduct(ValueId a, ValueId b) {
  if (!nodes[a].normal || !nodes[b].normal)
    throw std::logic_error("a product of numbers that may be subnormal");
  if (isConstant(a) && isConstant(b))
    return result(
        Element::F32,
        evaluateNode({ValueOp::FlushProduct, Element::F32, Element::F32},
                     nodes[a].literal, nodes[b].literal, 0));
  const auto product = multiply(Element::F32, a, b);
  return nodes[product].normal
             ? product
             : commutative(ValueOp::FlushProduct, Element::F32, a, b);
}
ValueId Values::flushQuotient(ValueId a, ValueId b) {
  if (!nodes[a].normal || !nodes[b].normal)
    throw std::logic_error("a quotient of numbers that may be subnormal");
  if (isConstant(b)) {
    const auto c = nodes[b].literal;
    if (isConstant(a))
      return result(Element::F32, evaluateNode({ValueOp::FlushQuotient,
                                                Element::F32, Element::F32},
                                               nodes[a].literal, c, 0));
    if (const auto r = reciprocal(c))
      return flushProduct(a, constant(*r));
  }
  const auto quotient = make(ValueOp::Divide, Element::F32, a, b);
  return nodes[quotient].normal
             ? quotient
             : make(ValueOp::FlushQuotient, Element::F32, a, b);
}
// Of a power of two, if it is normal.
std::optional<uint32_t> Values::reciprocal(uint32_t bits) {
  const auto exponent = bits >> 23 & 0xff;
  if ((bits & Fraction) || exponent < 1 || exponent > 253)
    return {};
  return (bits & Sign) | (254 - exponent) << 23;
}
ValueId Values::convert(Element from, Element to, ValueId x) {
  if (from == to || (!isFloat(from) && !isFloat(to)))
    return x;
  if (isFloat(to) && from == Element::Bool)
    from = Element::U32;
  // Integers beyond f32 are infinite in f16, and those within are exact.
  if ((from == Element::F16 && to != Element::F32) ||
      (to == Element::F16 && from != Element::F32))
    return convert(Element::F32, to, convert(from, Element::F32, x));
  const auto &n = nodes[x];
  if (n.op == ValueOp::Convert && n.element == to && from == Element::F32 &&
      to == Element::F16)
    return n.operands[0];
  if (isConstant(x) && (from != Element::F32 || n.normal))
    return result(to,
                  arithmetic::apply(Op::Convert, from, to, n.literal, 0, 0));
  // Tiny numbers become zeros in all other types.
  if (from == Element::F32 && n.op == ValueOp::Flush)
    x = n.operands[0];
  ValueNode result{ValueOp::Convert, from, to, {x, 0, 0}};
  return make(result);
}
ValueId Values::less(Element element, ValueId a, ValueId b) {
  return apply(Op::Less, element, Element::Bool, a, b);
}
ValueId Values::select(ValueId c, ValueId a, ValueId b) {
  if (isConstant(c))
    return nodes[c].literal ? a : b;
  if (a == b)
    return a;
  if (const auto opposite = with(c, ValueOp::Xor, 1))
    return select(opposite, b, a);
  // The same choice again.
  if (nodes[a].op == ValueOp::Select && nodes[a].operands[0] == c)
    return select(c, nodes[a].operands[1], b);
  if (nodes[b].op == ValueOp::Select && nodes[b].operands[0] == c)
    return select(c, a, nodes[b].operands[2]);
  if (isBits(a, 1) && isBits(b, 0))
    return c;
  if (isBits(a, 0) && isBits(b, 1))
    return bitwise(Op::Xor, Element::U32, c, constant(1));
  const auto test = nodes[c];
  if (test.op == ValueOp::Or && with(a, ValueOp::And, Sign) == b &&
      isTinyQuotient(c, b))
    return flushQuotient(nodes[b].operands[0], nodes[b].operands[1]);
  if (test.op == ValueOp::Less && test.element != Element::F32) {
    const auto [x, y, _] = test.operands;
    if (x == a && y == b)
      return integer(Op::Minimum, test.element, a, b);
    if (x == b && y == a)
      return integer(Op::Maximum, test.element, a, b);
    // How kernels write the rules for tiny numbers.
    if (isBits(y, LeastNormal)) {
      if (with(x, ValueOp::And, Magnitude) == b) {
        if (isBits(a, 0))
          return positive(b);
        if (with(a, ValueOp::And, Sign) == b)
          return flush(b);
      }
      const auto product = nodes[b];
      if (product.op == ValueOp::Multiply && product.element == Element::F32 &&
          with(a, ValueOp::And, Sign) == b) {
        const auto [p, q, _2] = product.operands;
        if (nodes[p].normal && nodes[q].normal &&
            x == productMagnitude(b, p, q))
          return flushProduct(p, q);
      }
    }
  }
  return make(ValueOp::Select, Element::U32, c, a, b);
}
// A rounded product of magnitude 2^-126 was tiny before exactly if the low word
// of the product of the significands is negative.
ValueId Values::productMagnitude(ValueId product, ValueId a, ValueId b) {
  const auto significand = [&](ValueId x) {
    return bitwise(Op::Or, Element::U32,
                   bitwise(Op::And, Element::U32, x, constant(Fraction)),
                   constant(LeastNormal));
  };
  const auto low = multiply(Element::U32, significand(a), significand(b));
  return add(Element::U32,
             bitwise(Op::And, Element::U32, product, constant(Magnitude)),
             bitwise(Op::ShiftRight, Element::I32, low, constant(31)));
}

// Whether a condition holds exactly if a quotient of numbers that are not
// subnormal was tiny before it was rounded: its magnitude is below 2^-126, or
// it is 2^-126 and |x| < |y| * 2^-126, which only lowers the exponent of y.
bool Values::isTinyQuotient(ValueId condition, ValueId quotient) {
  const auto n = nodes[quotient];
  if (n.op != ValueOp::Divide || n.element != Element::F32 ||
      !nodes[n.operands[0]].normal || !nodes[n.operands[1]].normal)
    return false;
  const auto magnitude = [&](ValueId x) {
    return bitwise(Op::And, Element::U32, x, constant(Magnitude));
  };
  const auto result = magnitude(quotient), least = constant(LeastNormal);
  const auto below = less(Element::U32, result, least),
             edge =
                 apply(Op::Equal, Element::U32, Element::Bool, result, least),
             lower = less(Element::I32, magnitude(n.operands[0]),
                          add(Element::U32, magnitude(n.operands[1]),
                              constant(0u - (126u << 23))));
  return condition == bitwise(Op::Or, Element::U32, below,
                              bitwise(Op::And, Element::U32, edge, lower));
}

ValueId Values::integer(Op op, Element element, ValueId a, ValueId b) {
  if (isConstant(a) && isConstant(b))
    return constant(arithmetic::apply(op, element, element, nodes[a].literal,
                                      nodes[b].literal, 0));
  switch (op) {
  case Op::OrderedMinimum:
    return integer(Op::Minimum, element, a, b);
  case Op::OrderedMaximum:
    return integer(Op::Maximum, element, a, b);
  case Op::Add:
    return add(Element::U32, a, b);
  case Op::Subtract:
    return add(Element::U32, a, negate(Element::U32, b));
  case Op::Multiply:
    return multiply(Element::U32, a, b);
  case Op::Negate:
    return negate(Element::U32, a);
  case Op::Absolute:
    return select(less(Element::I32, a, constant(0)), negate(element, a), a);
  case Op::Minimum:
  case Op::Maximum:
    if (isConstant(a))
      std::swap(a, b);
    if (isConstant(b)) {
      const bool isSigned = element == Element::I32,
                 minimum = op == Op::Minimum;
      const auto c = nodes[b].literal;
      const uint32_t least = isSigned ? Sign : 0,
                     greatest = isSigned ? Magnitude : 0xffffffff;
      if (c == (minimum ? greatest : least))
        return a;
      if (c == (minimum ? least : greatest))
        return b;
    }
    if (const auto c = int32_t(nodes[b].literal);
        isConstant(b) && element == Element::I32 &&
        (op == Op::Minimum
             ? nodes[a].atMostInfinity && c >= int32_t(Infinity)
             : nodes[a].atLeastInfinity && c <= int32_t(MinusInfinityKey)))
      return a;
    return a == b ? a
                  : commutative(op == Op::Minimum ? ValueOp::Minimum
                                                  : ValueOp::Maximum,
                                element, a, b);
  case Op::Divide:
    return isBits(b, 1) ? a : make(ValueOp::Divide, element, a, b);
  case Op::Remainder:
    return isBits(b, 1) ? constant(0) : make(ValueOp::Remainder, element, a, b);
  default:
    return bitwise(op, element, a, b);
  }
}
ValueId Values::bitwise(Op op, Element element, ValueId a, ValueId b) {
  if (op == Op::Not)
    return bitwise(Op::Xor, Element::U32, a,
                   constant(element == Element::Bool ? 1 : 0xffffffff));
  if (isConstant(a) && isConstant(b))
    return constant(arithmetic::apply(op, element, element, nodes[a].literal,
                                      nodes[b].literal, 0));
  if (op == Op::ShiftLeft || op == Op::ShiftRight) {
    if (!isConstant(b))
      return make(op == Op::ShiftLeft ? ValueOp::ShiftLeft
                                      : ValueOp::ShiftRight,
                  op == Op::ShiftLeft ? Element::U32 : element, a, b);
    const auto count = nodes[b].literal & 31;
    if (op == Op::ShiftLeft)
      return multiply(Element::U32, a, constant(1u << count));
    return count ? make(ValueOp::ShiftRight, element, a, constant(count)) : a;
  }
  const auto kind = op == Op::And  ? ValueOp::And
                    : op == Op::Or ? ValueOp::Or
                                   : ValueOp::Xor;
  if (isConstant(a))
    std::swap(a, b);
  if (a == b)
    return op == Op::Xor ? constant(0) : a;
  if (isConstant(b)) {
    const auto c = nodes[b].literal;
    if (op == Op::And ? !c : op == Op::Or && c == 0xffffffff)
      return b;
    if (op == Op::And ? c == 0xffffffff : !c)
      return a;
    if (nodes[a].op == kind && isConstant(nodes[a].operands[1])) {
      const auto d = nodes[nodes[a].operands[1]].literal;
      return bitwise(op, Element::U32, nodes[a].operands[0],
                     constant(op == Op::And  ? c & d
                              : op == Op::Or ? c | d
                                             : c ^ d));
    }
  }
  return commutative(kind, Element::U32, a, b);
}
ValueId Values::apply(Op op, Element from, Element to, ValueId a, ValueId b,
                      ValueId c) {
  switch (op) {
  case Op::Convert:
    return convert(from, to, a);
  case Op::Select:
    return select(a, b, c);
  case Op::NotEqual:
    return bitwise(Op::Not, Element::Bool,
                   apply(Op::Equal, from, Element::Bool, a, b), 0);
  case Op::Less:
  case Op::LessEqual:
  case Op::Equal:
    break;
  default:
    return isFloat(from) ? real(op, from, a, b, c)
                         : integer(op, from, a, b ? b : constant(0));
  }
  // Comparisons.
  if (from == Element::F16) {
    a = convert(from, Element::F32, a), b = convert(from, Element::F32, b);
    from = Element::F32;
  }
  const bool isReal = from == Element::F32;
  if (isConstant(a) && isConstant(b) &&
      (!isReal || (nodes[a].normal && nodes[b].normal)))
    return constant(arithmetic::apply(op, from, Element::Bool, nodes[a].literal,
                                      nodes[b].literal, 0));
  if (isReal) // zeros of both signs compare alike
    for (auto *x : {&a, &b})
      if (nodes[*x].op == ValueOp::Positive &&
          nodes[nodes[*x].operands[0]].normal)
        *x = nodes[*x].operands[0];
  if (op == Op::Equal) {
    if (!isReal && a == b)
      return constant(1);
    if (from == Element::Bool && isConstant(b))
      return nodes[b].literal ? a : bitwise(Op::Not, Element::Bool, a, 0);
    return commutative(ValueOp::Equal, isReal ? from : Element::U32, a, b);
  }
  if (op == Op::Less) {
    if (a == b || (from == Element::U32 && isBits(b, 0)))
      return constant(0);
    return make(ValueOp::Less, from, a, b);
  }
  if (!isReal)
    return bitwise(Op::Not, Element::Bool, less(from, b, a), 0);
  return make(ValueOp::LessEqual, from, a, b);
}
ValueId Values::fused(Element element, ValueId a, ValueId b, ValueId c) {
  // The product of two f16 numbers is exact in f32.
  const auto isHalf = [&](ValueId x) {
    return nodes[x].op == ValueOp::Convert && nodes[x].element == Element::F16;
  };
  if (element == Element::F32 && isHalf(a) && isHalf(b))
    return add(element, multiply(element, a, b), c);
  if (isConstant(a) && isConstant(b) && isConstant(c) && nodes[a].normal &&
      nodes[b].normal && nodes[c].normal) {
    const auto sum =
        arithmetic::apply(Op::FusedMultiplyAdd, element, element,
                          nodes[a].literal, nodes[b].literal, nodes[c].literal);
    if (element == Element::F16 || !isTiny(sum))
      return result(element, sum);
  }
  return make(ValueOp::FusedMultiplyAdd, element, std::max(a, b),
              std::min(a, b), c);
}
// f32 and f16. An operation on f16 numbers rounds the f32 result, which gives
// the correctly rounded one.
ValueId Values::real(Op op, Element element, ValueId a, ValueId b, ValueId c) {
  const bool half = element == Element::F16;
  const auto single = [&](ValueId x) {
    return convert(element, Element::F32, x);
  };
  const auto rounded = [&](ValueId x) {
    return convert(Element::F32, element, x);
  };
  switch (op) {
  case Op::Add:
    return add(element, a, b);
  case Op::Subtract:
    return add(element, a, negate(element, b));
  case Op::Multiply:
    return multiply(element, a, b);
  case Op::Negate:
    return negate(element, a);
  case Op::Absolute:
    if (!half && !nodes[a].normal)
      return make(ValueOp::Absolute, element, a);
    return bitwise(Op::And, Element::U32, a,
                   constant(half ? 0x7fff : Magnitude));
  case Op::Minimum:
  case Op::Maximum: {
    const bool maximum = op == Op::Maximum;
    if (!half && !(nodes[a].normal && nodes[b].normal))
      return make(maximum ? ValueOp::Maximum : ValueOp::Minimum, element, a, b);
    return select(maximum ? less(element, a, b) : less(element, b, a), b, a);
  }
  case Op::OrderedMinimum:
  case Op::OrderedMaximum: {
    // f16 numbers are not subnormal in f32.
    const auto x = half ? single(a) : flush(a), y = half ? single(b) : flush(b);
    // Two numbers of which none is less are equal, or zeros of any sign, or one
    // is a NaN. Then the bits that one of them has are those of -0 or of a NaN,
    // and the bits that both have those of +0.
    const bool maximum = op == Op::OrderedMaximum;
    const auto below = less(Element::F32, x, y),
               above = less(Element::F32, y, x);
    auto tie = bitwise(Op::Or, Element::U32, x, y);
    if (maximum) {
      const auto turned = [&](ValueId v) {
        return bitwise(Op::Xor, Element::U32, v, constant(Sign));
      };
      tie = turned(bitwise(Op::Or, Element::U32, turned(x), turned(y)));
    }
    const auto result = select(maximum ? above : below, x,
                               select(maximum ? below : above, y, tie));
    return half ? rounded(result) : result;
  }
  case Op::Divide: {
    const auto x = single(a), y = single(b);
    if (isConstant(y) && nodes[x].normal && nodes[y].normal) {
      if (isConstant(x) && !tinyQuotient(nodes[x].literal, nodes[y].literal))
        return rounded(result(Element::F32, bits(number(nodes[x].literal) /
                                                 number(nodes[y].literal))));
      // Both are exact, or the same tiny number.
      if (const auto r = reciprocal(nodes[y].literal))
        return rounded(multiply(Element::F32, x, constant(*r)));
    }
    return rounded(make(ValueOp::Divide, Element::F32, x, y));
  }
  case Op::FusedMultiplyAdd:
    return fused(element, a, b, c);
  case Op::SquareRoot:
  case Op::Exponential:
  case Op::Logarithm:
  case Op::HyperbolicTangent:
  case Op::Floor: {
    auto x = single(a);
    // The elementary functions flush their operand themselves.
    if (op != Op::Floor && nodes[x].op == ValueOp::Flush)
      x = nodes[x].operands[0];
    if (isConstant(x) && nodes[x].normal)
      return rounded(
          result(Element::F32, arithmetic::apply(op, Element::F32, Element::F32,
                                                 nodes[x].literal, 0, 0)));
    return rounded(make(op == Op::SquareRoot    ? ValueOp::SquareRoot
                        : op == Op::Exponential ? ValueOp::Exponential
                        : op == Op::Logarithm   ? ValueOp::Logarithm
                        : op == Op::Floor       ? ValueOp::Floor
                                                : ValueOp::HyperbolicTangent,
                        Element::F32, x));
  }
  default:
    throw std::logic_error("unexpected operation on numbers");
  }
}

std::vector<uint8_t> Values::reached(std::span<const ValueId> roots) const {
  std::vector<uint8_t> result(nodes.size());
  for (auto root : roots)
    result[root] = 1;
  for (auto v = ValueId(nodes.size()); v-- > 1;)
    if (result[v])
      for (auto operand : nodes[v].operands)
        result[operand] = 1;
  result[0] = 0;
  return result;
}
std::vector<ValueId> Values::canonical(std::span<const ValueId> roots) {
  // Integer sums with constant factors are linear forms. The other operations
  // join sets, in which a repeated member counts once, or for Xor not at all.
  const auto isLinear = [&](const ValueNode &n) {
    return n.element == Element::U32 &&
           (n.op == ValueOp::Add ||
            (n.op == ValueOp::Multiply && isConstant(n.operands[1])));
  };
  const auto isSet = [&](const ValueNode &n) {
    return n.op == ValueOp::And || n.op == ValueOp::Or ||
           n.op == ValueOp::Xor ||
           (n.element != Element::F32 &&
            (n.op == ValueOp::Minimum || n.op == ValueOp::Maximum));
  };
  using Members = std::map<ValueId, uint32_t>; // with factors or counts
  std::map<ValueId, Members> members;
  std::vector<uint8_t> needed(nodes.size());
  for (auto root : roots)
    needed[root] = 1;
  const auto end = ValueId(nodes.size());
  for (auto v = end; v-- > 1;) {
    if (!needed[v])
      continue;
    const auto &top = nodes[v];
    const bool linear = isLinear(top);
    if (!linear && !isSet(top)) {
      for (auto operand : top.operands)
        needed[operand] = 1;
      continue;
    }
    // Operands precede their users, so each one is complete when it is met.
    auto &found = members[v];
    Members open{{v, 1}};
    while (!open.empty()) {
      const auto [x, factor] = *std::prev(open.end());
      open.erase(std::prev(open.end()));
      const auto &n = nodes[x];
      if (linear ? !isLinear(n) : n.op != top.op || n.element != top.element) {
        if (factor)
          found[x] = factor, needed[x] = 1;
      } else if (linear && n.op == ValueOp::Multiply)
        open[n.operands[0]] += factor * nodes[n.operands[1]].literal;
      else
        for (size_t i = 0; i < 2; ++i)
          open[n.operands[i]] += factor;
    }
  }
  needed[0] = 0;
  std::vector<ValueId> image(end);
  for (ValueId v = 1; v < end; ++v) {
    if (!needed[v])
      continue;
    const auto n = nodes[v];
    const auto set = members.find(v);
    if (set == members.end()) {
      image[v] = rebuild(v, {image[n.operands[0]], image[n.operands[1]],
                             image[n.operands[2]]});
      continue;
    }
    Members mapped;
    for (const auto &[x, factor] : set->second)
      mapped[image[x]] += factor;
    const bool linear = isLinear(n);
    uint32_t constants = 0;
    ValueId result = 0;
    const auto join = [&](ValueId x) {
      result = !result  ? x
               : linear ? add(Element::U32, result, x)
                        : rebuild(v, {result, x, 0});
    };
    for (const auto &[x, factor] : mapped) {
      if (linear && isConstant(x))
        constants += factor * nodes[x].literal;
      else if (linear && factor)
        join(multiply(Element::U32, x, constant(factor)));
      else if (!linear && (n.op != ValueOp::Xor || factor % 2))
        join(x);
    }
    if (constants || !result)
      join(constant(constants));
    image[v] = result;
  }
  std::vector<ValueId> result;
  for (auto root : roots)
    result.push_back(image[root]);
  return result;
}
ValueId Values::rebuild(ValueId v, std::array<ValueId, 3> x) {
  const auto n = nodes[v];
  if (x == n.operands)
    return v;
  const auto again = [&](Op op) {
    return apply(op, n.element, n.to, x[0], x[1], x[2]);
  };
  switch (n.op) {
  case ValueOp::Constant:
  case ValueOp::Input:
  case ValueOp::Unknown:
    return v;
  case ValueOp::Add:
    return again(Op::Add);
  case ValueOp::Multiply:
    return again(Op::Multiply);
  case ValueOp::Divide:
    return again(Op::Divide);
  case ValueOp::Remainder:
    return again(Op::Remainder);
  case ValueOp::Minimum:
    return again(Op::Minimum);
  case ValueOp::Maximum:
    return again(Op::Maximum);
  case ValueOp::And:
    return again(Op::And);
  case ValueOp::Or:
    return again(Op::Or);
  case ValueOp::Xor:
    return again(Op::Xor);
  case ValueOp::ShiftLeft:
    return again(Op::ShiftLeft);
  case ValueOp::ShiftRight:
    return again(Op::ShiftRight);
  case ValueOp::Less:
    return again(Op::Less);
  case ValueOp::LessEqual:
    return again(Op::LessEqual);
  case ValueOp::Equal:
    return again(Op::Equal);
  case ValueOp::Select:
    return select(x[0], x[1], x[2]);
  case ValueOp::Convert:
    return convert(n.element, n.to, x[0]);
  case ValueOp::FusedMultiplyAdd:
    return again(Op::FusedMultiplyAdd);
  case ValueOp::SquareRoot:
    return again(Op::SquareRoot);
  case ValueOp::Exponential:
    return again(Op::Exponential);
  case ValueOp::Logarithm:
    return again(Op::Logarithm);
  case ValueOp::HyperbolicTangent:
    return again(Op::HyperbolicTangent);
  case ValueOp::Floor:
    return again(Op::Floor);
  case ValueOp::Negate:
    return negate(Element::F32, x[0]);
  case ValueOp::Absolute:
    return again(Op::Absolute);
  case ValueOp::Flush:
    return flush(x[0]);
  case ValueOp::Positive:
    return positive(x[0]);
  case ValueOp::FlushProduct:
    // The new operands are the same numbers, but it may not show.
    return nodes[x[0]].normal && nodes[x[1]].normal
               ? flushProduct(x[0], x[1])
               : commutative(n.op, Element::F32, x[0], x[1]);
  case ValueOp::FlushQuotient:
    return nodes[x[0]].normal && nodes[x[1]].normal
               ? flushQuotient(x[0], x[1])
               : make(n.op, Element::F32, x[0], x[1]);
  }
  throw std::logic_error("unknown value");
}

Values::Evaluation
Values::evaluate(std::span<const ValueId> roots,
                 const std::function<uint32_t(uint32_t, uint32_t)> &contents,
                 bool flushes) const {
  const auto used = reached(roots);
  Evaluation result{std::vector<uint32_t>(nodes.size())};
  auto &bits = result.bits;
  for (ValueId v = 1; v < nodes.size(); ++v) {
    if (!used[v])
      continue;
    const auto &n = nodes[v];
    // Integer operations take the same bits.
    const bool device = flushes && n.element == Element::F32 &&
                        n.op < ValueOp::Flush && n.op != ValueOp::Input;
    const auto operand = [&](size_t i) {
      const auto x = bits[n.operands[i]];
      return device ? flushed(x) : x;
    };
    const auto a = operand(0), b = operand(1);
    if (n.op == ValueOp::Constant)
      bits[v] = n.literal;
    else if (n.op == ValueOp::Input)
      bits[v] = contents(n.literal, n.index);
    else if (n.op == ValueOp::Unknown)
      result.hasUnknown = true;
    else
      bits[v] = evaluateNode(n, a, b, operand(2));
    const auto to = n.op == ValueOp::Convert ? n.to : n.element;
    if (isArithmetic(n.op) && isNaN(to, bits[v]))
      bits[v] = to == Element::F16 ? 0x7e00 : 0x7fc00000;
    const bool isResult = n.op == ValueOp::Convert ? n.to == Element::F32
                                                   : n.element == Element::F32;
    if (isResult && n.op != ValueOp::Less && n.op != ValueOp::LessEqual &&
        n.op != ValueOp::Equal && isTiny(bits[v])) {
      result.ordinary = false;
      if (device)
        bits[v] = flushed(bits[v]);
    }
    if (n.element == Element::F32 &&
        ((n.op == ValueOp::Multiply && tinyProduct(a, b)) ||
         (n.op == ValueOp::Divide && tinyQuotient(a, b))))
      result.ordinary = false;
  }
  return result;
}
std::string
Values::text(ValueId v,
             const std::function<std::string(uint32_t, uint32_t)> &names,
             size_t depth) const {
  const auto &n = nodes[v];
  switch (n.op) {
  case ValueOp::Constant:
    if (n.literal < 1000)
      return std::to_string(n.literal);
    if (const auto x = number(n.literal);
        std::fabs(x) >= 0x1p-20f && std::fabs(x) <= 0x1p20f) {
      auto text = std::to_string(x);
      text.erase(text.find_last_not_of('0') + 1);
      return text;
    }
    {
      std::string text = "0x";
      for (int i = 28; i >= 0; i -= 4)
        text += "0123456789abcdef"[n.literal >> i & 15];
      return text;
    }
  case ValueOp::Input:
    return names(n.literal, n.index);
  case ValueOp::Unknown:
    return "an unknown value";
  default:
    break;
  }
  if (!depth)
    return "...";
  const auto operand = [&](size_t i) {
    return text(n.operands[i], names, depth - 1);
  };
  const auto infix = [&](const char *op) {
    return "(" + operand(0) + op + operand(1) + ")";
  };
  const auto call = [&](const char *name) {
    std::string result = name;
    for (size_t i = 0; i < 3 && n.operands[i]; ++i)
      result += (i ? ", " : "(") + operand(i);
    return result + ")";
  };
  switch (n.op) {
  case ValueOp::Add:
    return infix(" + ");
  case ValueOp::Multiply:
  case ValueOp::FlushProduct:
    return infix(" * ");
  case ValueOp::Divide:
  case ValueOp::FlushQuotient:
    return infix(" / ");
  case ValueOp::Remainder:
    return infix(" mod ");
  case ValueOp::Minimum:
    return call("min");
  case ValueOp::Maximum:
    return call("max");
  case ValueOp::And:
    return infix(" and ");
  case ValueOp::Or:
    return infix(" or ");
  case ValueOp::Xor:
    if (isBits(n.operands[1], Sign))
      return "-" + operand(0);
    if (isBits(n.operands[1], 1))
      return "not " + operand(0);
    return infix(" xor ");
  case ValueOp::ShiftLeft:
    return infix(" << ");
  case ValueOp::ShiftRight:
    return infix(" >> ");
  case ValueOp::Less:
    return infix(" < ");
  case ValueOp::LessEqual:
    return infix(" <= ");
  case ValueOp::Equal:
    return infix(" = ");
  case ValueOp::Select:
    return "(if " + operand(0) + " then " + operand(1) + " else " + operand(2) +
           ")";
  case ValueOp::Convert:
    return call(n.to == Element::F32   ? "f32"
                : n.to == Element::F16 ? "f16"
                : n.to == Element::I32 ? "i32"
                                       : "u32");
  case ValueOp::FusedMultiplyAdd:
    return call("fma");
  case ValueOp::SquareRoot:
    return call("sqrt");
  case ValueOp::Exponential:
    return call("exp");
  case ValueOp::Logarithm:
    return call("log");
  case ValueOp::HyperbolicTangent:
    return call("tanh");
  case ValueOp::Floor:
    return call("floor");
  case ValueOp::Negate:
    return "-" + operand(0);
  case ValueOp::Absolute:
    return call("abs");
  case ValueOp::Flush:
    return call("flush");
  default:
    return "(" + operand(0) + " + 0)"; // Positive
  }
}
} // namespace sconeml::kernel
