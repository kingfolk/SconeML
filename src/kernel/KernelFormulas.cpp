#include "src/kernel/KernelFormulas.h"
#include <algorithm>
#include <stdexcept>
#include <string>
namespace sconeml::kernel::smt {
uint64_t largest(Element element) {
  return element == Element::F16 ? 0xffff : Terms::WordMax;
}
Value reinterpret(Terms &t, Type from, Type to, const Value &x) {
  if (from.componentBytes() == to.componentBytes())
    return x;
  Value result;
  const auto half = t.word(1 << 16);
  if (from.componentBytes() == 4)
    for (auto word : x) {
      result.push_back(t.remainder(word, half));
      result.push_back(t.divide(word, half));
    }
  else
    for (size_t i = 0; i < x.size(); i += 2)
      result.push_back(t.add(t.multiply(x[i + 1], half), x[i]));
  return result;
}
Term applyOperation(Terms &t, const Expression &e, const Value &x) {
  const auto from = e.operands[0].type.element, to = e.type.element;
  const auto opaque = [&] {
    static constexpr const char *names[] = {"b", "i", "u", "f", "h"};
    return t.function("f" + std::to_string(int(e.op)) + names[size_t(from)] +
                          names[size_t(to)],
                      x, to == Element::Bool ? Sort::Bool : Sort::Word,
                      largest(to));
  };
  if (e.op == Op::Convert) {
    if (from == Element::Bool && to != Element::F32 && to != Element::F16)
      return t.choose(x[0], t.word(1), t.word(0));
    const bool words = from != Element::F32 && from != Element::F16 &&
                       to != Element::F32 && to != Element::F16;
    return from == to || words ? x[0] : opaque();
  }
  if (from == Element::F32 || from == Element::F16)
    return opaque();
  if (from == Element::Bool)
    switch (e.op) {
    case Op::Not:
      return t.negate(x[0]);
    case Op::Equal:
      return t.equal(x[0], x[1]);
    case Op::Xor:
    case Op::NotEqual:
      return t.negate(t.equal(x[0], x[1]));
    default:
      throw std::logic_error("unexpected operation on bool");
    }
  const bool isSigned = from == Element::I32;
  const auto less = [&](Term a, Term b) {
    return isSigned ? t.lessSigned(a, b) : t.less(a, b);
  };
  const auto zero = t.word(0);
  switch (e.op) {
  case Op::Add:
    return t.add(x[0], x[1]);
  case Op::Subtract:
    return t.subtract(x[0], x[1]);
  case Op::Multiply:
    return t.multiply(x[0], x[1]);
  case Op::Divide:
    return isSigned ? t.divideSigned(x[0], x[1]) : t.divide(x[0], x[1]);
  case Op::Remainder:
    return isSigned ? t.remainderSigned(x[0], x[1]) : t.remainder(x[0], x[1]);
  case Op::Negate:
    return t.subtract(zero, x[0]);
  case Op::Absolute:
    return t.choose(less(x[0], zero), t.subtract(zero, x[0]), x[0]);
  case Op::Minimum:
  case Op::OrderedMinimum:
    return t.choose(less(x[1], x[0]), x[1], x[0]);
  case Op::Maximum:
  case Op::OrderedMaximum:
    return t.choose(less(x[0], x[1]), x[1], x[0]);
  case Op::And:
    return t.bitAnd(x[0], x[1]);
  case Op::Or:
    return t.bitOr(x[0], x[1]);
  case Op::Xor:
    return t.bitXor(x[0], x[1]);
  case Op::Not:
    return t.bitXor(x[0], t.word(0xffffffff));
  case Op::ShiftLeft:
    return t.shiftLeft(x[0], x[1]);
  case Op::ShiftRight:
    return isSigned ? t.shiftRightSigned(x[0], x[1]) : t.shiftRight(x[0], x[1]);
  case Op::Less:
    return less(x[0], x[1]);
  case Op::LessEqual:
    return t.negate(less(x[1], x[0]));
  case Op::Equal:
    return t.equal(x[0], x[1]);
  case Op::NotEqual:
    return t.negate(t.equal(x[0], x[1]));
  default:
    throw std::logic_error("unexpected integer operation");
  }
}

std::map<Term, Term> invert(Terms &t, Term index,
                            const std::vector<Term> &unknowns,
                            const std::vector<Term> &own, Term element,
                            bool lowest) {
  std::map<Term, Term> at; // where all multiples are smallest
  for (auto u : unknowns)
    at[u] = t.word(uint32_t(t[u].low));
  const auto start = t.replace(index, at);
  struct Multiple {
    Term unknown;
    uint32_t factor;
    bool falls;
  };
  std::vector<Multiple> multiples;
  std::map<Term, Term> result;
  for (size_t i = 0; i < unknowns.size(); ++i) {
    const auto u = unknowns[i];
    auto next = at;
    next[u] = t.add(at[u], t.word(1));
    const auto step = t.subtract(t.replace(index, next), start);
    const auto factor =
        t[step].op == TermOp::Constant ? uint32_t(t[step].value) : uint32_t(0);
    if (factor)
      multiples.push_back(
          {u, factor >> 31 ? 0 - factor : factor, bool(factor >> 31)});
    else
      result[u] = lowest ? at[u] : own[i];
  }
  for (const auto &m : multiples)
    if (m.falls)
      at[m.unknown] = t.word(uint32_t(t[m.unknown].high));
  std::stable_sort(
      multiples.begin(), multiples.end(),
      [](const auto &a, const auto &b) { return a.factor > b.factor; });
  auto rest = t.subtract(element, t.replace(index, at));
  for (const auto &m : multiples) {
    const auto n = t[m.unknown]; // a copy, since new terms move it
    const auto low = t.word(uint32_t(n.low)), high = t.word(uint32_t(n.high));
    auto count = t.divide(rest, t.word(m.factor));
    if (n.high - n.low < Terms::WordMax)
      count = t.remainder(count, t.word(uint32_t(n.high - n.low + 1)));
    rest = t.remainder(rest, t.word(m.factor));
    result[m.unknown] = m.falls ? t.subtract(high, count) : t.add(low, count);
  }
  return result;
}
} // namespace sconeml::kernel::smt
