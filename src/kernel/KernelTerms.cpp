#include "src/kernel/KernelTerms.h"
#include <algorithm>
#include <bit>
#include <optional>
#include <stdexcept>
namespace sconeml::kernel::smt {
namespace {
constexpr uint64_t Word = uint64_t(1) << 32, Half = uint64_t(1) << 31;
uint64_t magnitude(const TermNode &n) {
  return int64_t(n.value) < 0 ? 0 - n.value : n.value;
}
} // namespace

// Construction. Folding keeps formulas small; the solver does the rest.
Term Terms::make(TermNode n) {
  Key key{n.op, n.sort, n.value, n.name, n.operands};
  if (n.op != TermOp::Symbol)
    if (auto found = known.find(key); found != known.end())
      return found->second;
  const auto id = Term(nodes.size());
  if (n.op != TermOp::Symbol)
    known.emplace(std::move(key), id);
  nodes.push_back(std::move(n));
  return id;
}
Term Terms::boolean(bool x) { return make({TermOp::Constant, Sort::Bool, x}); }
Term Terms::word(uint32_t x) {
  return make({TermOp::Constant, Sort::Word, x, {}, {}, x, x});
}
Term Terms::symbol(uint64_t low, uint64_t high) {
  if (low == high)
    return word(uint32_t(low));
  return make({TermOp::Symbol, Sort::Word, 0, {}, {}, low, high});
}
Term Terms::condition() { return make({TermOp::Symbol, Sort::Bool}); }
Term Terms::function(const std::string &name, std::vector<Term> operands,
                     Sort sort, uint64_t high) {
  return make({TermOp::Function, sort, 0, name, std::move(operands), 0, high});
}
Term Terms::add(Term a, Term b) {
  if (constant(a))
    std::swap(a, b);
  if (constant(b)) {
    const auto x = nodes[b].value;
    if (constant(a))
      return word(uint32_t(nodes[a].value + x));
    if (x == 0)
      return a;
    if (nodes[a].op == TermOp::Add && constant(nodes[a].operands[1]))
      return add(nodes[a].operands[0],
                 word(uint32_t(nodes[nodes[a].operands[1]].value + x)));
  } else if (a > b)
    std::swap(a, b);
  const auto high = nodes[a].high + nodes[b].high;
  const bool wraps = high >= Word;
  return make({TermOp::Add,
               Sort::Word,
               0,
               {},
               {a, b},
               wraps ? 0 : nodes[a].low + nodes[b].low,
               wraps ? WordMax : high});
}
Term Terms::subtract(Term a, Term b) {
  if (a == b)
    return word(0);
  if (constant(a) && constant(b))
    return word(uint32_t(nodes[a].value - nodes[b].value));
  if (constant(b) && nodes[b].value == 0)
    return a;
  const bool wraps = nodes[a].low < nodes[b].high;
  return make({TermOp::Subtract,
               Sort::Word,
               0,
               {},
               {a, b},
               wraps ? 0 : nodes[a].low - nodes[b].high,
               wraps ? WordMax : nodes[a].high - nodes[b].low});
}
Term Terms::multiply(Term a, Term b) {
  if (constant(a))
    std::swap(a, b);
  if (constant(b)) {
    if (constant(a))
      return word(uint32_t(nodes[a].value * nodes[b].value));
    if (nodes[b].value == 0)
      return b;
    if (nodes[b].value == 1)
      return a;
  } else if (a > b)
    std::swap(a, b);
  const auto high = nodes[a].high * nodes[b].high;
  const bool wraps = high >= Word;
  return make({TermOp::Multiply,
               Sort::Word,
               0,
               {},
               {a, b},
               wraps ? 0 : nodes[a].low * nodes[b].low,
               wraps ? WordMax : high});
}
Term Terms::divide(Term a, Term b) {
  if (constant(b)) {
    const auto d = nodes[b].value;
    if (d <= 1)
      return d ? a : b;
    if (constant(a))
      return word(uint32_t(nodes[a].value / d));
    return make({TermOp::Divide,
                 Sort::Word,
                 0,
                 {},
                 {a, b},
                 nodes[a].low / d,
                 nodes[a].high / d});
  }
  return make({TermOp::Divide, Sort::Word, 0, {}, {a, b}, 0, nodes[a].high});
}
Term Terms::remainder(Term a, Term b) {
  auto high = nodes[a].high;
  if (constant(b)) {
    const auto d = nodes[b].value;
    if (d <= 1)
      return word(0);
    if (constant(a))
      return word(uint32_t(nodes[a].value % d));
    if (nodes[a].high < d)
      return a;
    high = std::min(high, d - 1);
  }
  return make({TermOp::Remainder, Sort::Word, 0, {}, {a, b}, 0, high});
}
Term Terms::bitAnd(Term a, Term b) {
  if (constant(a))
    std::swap(a, b);
  if (a == b)
    return a;
  if (constant(b)) {
    const auto mask = nodes[b].value;
    if (constant(a))
      return word(uint32_t(nodes[a].value & mask));
    if (mask == 0)
      return b;
    if ((mask & (mask + 1)) == 0) // the low bits
      return mask == WordMax ? a : remainder(a, word(uint32_t(mask + 1)));
  } else if (a > b)
    std::swap(a, b);
  return make({TermOp::And,
               Sort::Word,
               0,
               {},
               {a, b},
               0,
               std::min(nodes[a].high, nodes[b].high)});
}
Term Terms::bitOr(Term a, Term b) {
  if (constant(a))
    std::swap(a, b);
  if (a == b)
    return a;
  if (constant(b)) {
    if (constant(a))
      return word(uint32_t(nodes[a].value | nodes[b].value));
    if (nodes[b].value == 0)
      return a;
  } else if (a > b)
    std::swap(a, b);
  return make({TermOp::Or,
               Sort::Word,
               0,
               {},
               {a, b},
               std::max(nodes[a].low, nodes[b].low),
               std::bit_ceil(std::max(nodes[a].high, nodes[b].high) + 1) - 1});
}
Term Terms::bitXor(Term a, Term b) {
  if (constant(a))
    std::swap(a, b);
  if (a == b)
    return word(0);
  if (constant(b)) {
    if (constant(a))
      return word(uint32_t(nodes[a].value ^ nodes[b].value));
    if (nodes[b].value == 0)
      return a;
    if (nodes[b].value == WordMax) // complement
      return subtract(b, a);
  } else if (a > b)
    std::swap(a, b);
  return make({TermOp::Xor,
               Sort::Word,
               0,
               {},
               {a, b},
               0,
               std::bit_ceil(std::max(nodes[a].high, nodes[b].high) + 1) - 1});
}
Term Terms::shiftLeft(Term a, Term n) {
  if (constant(n))
    return multiply(a, word(uint32_t(1) << (nodes[n].value & 31)));
  return make({TermOp::ShiftLeft, Sort::Word, 0, {}, {a, bitAnd(n, word(31))}});
}
Term Terms::shiftRight(Term a, Term n) {
  if (constant(n))
    return divide(a, word(uint32_t(1) << (nodes[n].value & 31)));
  const auto count = bitAnd(n, word(31));
  return make(
      {TermOp::ShiftRight, Sort::Word, 0, {}, {a, count}, 0, nodes[a].high});
}
Term Terms::shiftRightSigned(Term a, Term n) {
  if (nodes[a].high < Half)
    return shiftRight(a, n);
  const auto count = bitAnd(n, word(31));
  if (constant(count) && nodes[count].value == 0)
    return a;
  if (constant(count) && constant(a))
    return word(uint32_t(int32_t(nodes[a].value) >> nodes[count].value));
  return make({TermOp::ShiftRightSigned, Sort::Word, 0, {}, {a, count}});
}
// By magnitudes. The smallest number divided by -1 wraps to itself.
Term Terms::divideSigned(Term a, Term b) {
  const auto zero = word(0), na = lessSigned(a, zero), nb = lessSigned(b, zero);
  const auto q = divide(choose(na, subtract(zero, a), a),
                        choose(nb, subtract(zero, b), b));
  const auto minus = subtract(zero, q);
  return choose(na, choose(nb, q, minus), choose(nb, minus, q));
}
Term Terms::remainderSigned(Term a, Term b) {
  const auto zero = word(0), na = lessSigned(a, zero), nb = lessSigned(b, zero);
  const auto r = remainder(choose(na, subtract(zero, a), a),
                           choose(nb, subtract(zero, b), b));
  return choose(na, subtract(zero, r), r);
}
Term Terms::less(Term a, Term b) {
  if (a == b || nodes[a].low >= nodes[b].high)
    return boolean(false);
  if (nodes[a].high < nodes[b].low)
    return boolean(true);
  return make({TermOp::Less, Sort::Bool, 0, {}, {a, b}});
}
Term Terms::lessSigned(Term a, Term b) {
  if (a == b)
    return boolean(false);
  const auto &x = nodes[a], &y = nodes[b];
  if ((x.high < Half && y.high < Half) || (x.low >= Half && y.low >= Half))
    return less(a, b);
  if (x.low >= Half && y.high < Half)
    return boolean(true);
  if (x.high < Half && y.low >= Half)
    return boolean(false);
  return make({TermOp::LessSigned, Sort::Bool, 0, {}, {a, b}});
}
Term Terms::equal(Term a, Term b) {
  if (a == b)
    return boolean(true);
  if (nodes[a].sort == Sort::Bool)
    return either(both(a, b), both(negate(a), negate(b)));
  if (a > b)
    std::swap(a, b);
  if (nodes[a].sort == Sort::Integer)
    return make({TermOp::IntegerEqual, Sort::Bool, 0, {}, {a, b}});
  if (nodes[a].high < nodes[b].low || nodes[b].high < nodes[a].low)
    return boolean(false);
  return make({TermOp::Equal, Sort::Bool, 0, {}, {a, b}});
}
Term Terms::negate(Term a) {
  if (constant(a))
    return boolean(!nodes[a].value);
  if (nodes[a].op == TermOp::Not)
    return nodes[a].operands[0];
  return make({TermOp::Not, Sort::Bool, 0, {}, {a}});
}
Term Terms::both(Term a, Term b) {
  if (constant(a))
    std::swap(a, b);
  if (constant(b))
    return nodes[b].value ? a : b;
  if (a == b)
    return a;
  if (a == negate(b))
    return boolean(false);
  return make({TermOp::Both, Sort::Bool, 0, {}, {a, b}});
}
Term Terms::either(Term a, Term b) {
  return negate(both(negate(a), negate(b)));
}
Term Terms::choose(Term c, Term a, Term b) {
  if (constant(c))
    return nodes[c].value ? a : b;
  if (a == b)
    return a;
  if (nodes[a].sort == Sort::Bool)
    return either(both(c, a), both(negate(c), b));
  const auto &x = nodes[a], &y = nodes[b];
  return make({TermOp::If,
               x.sort,
               0,
               {},
               {c, a, b},
               x.sort == Sort::Integer ? x.low | y.low : std::min(x.low, y.low),
               std::max(x.high, y.high),
               std::max(x.bits, y.bits)});
}

Term Terms::replace(Term root, const std::map<Term, Term> &symbols) {
  auto done = symbols;
  std::vector<Term> open{root};
  while (!open.empty()) {
    const auto at = open.back();
    if (done.contains(at)) {
      open.pop_back();
      continue;
    }
    const auto n = nodes[at]; // a copy, since making terms moves them
    bool ready = true;
    for (auto operand : n.operands)
      if (!done.contains(operand)) {
        open.push_back(operand);
        ready = false;
      }
    if (!ready)
      continue;
    open.pop_back();
    std::vector<Term> x;
    for (auto operand : n.operands)
      x.push_back(done.at(operand));
    done[at] = x == n.operands ? at : rebuild(n, x);
  }
  return done.at(root);
}
Term Terms::rebuild(const TermNode &n, const std::vector<Term> &x) {
  switch (n.op) {
  case TermOp::Constant:
  case TermOp::Symbol:
    break;
  case TermOp::Function:
    return function(n.name, x, n.sort, n.high);
  case TermOp::Add:
    return add(x[0], x[1]);
  case TermOp::Subtract:
    return subtract(x[0], x[1]);
  case TermOp::Multiply:
    return multiply(x[0], x[1]);
  case TermOp::Divide:
    return divide(x[0], x[1]);
  case TermOp::Remainder:
    return remainder(x[0], x[1]);
  case TermOp::And:
    return bitAnd(x[0], x[1]);
  case TermOp::Or:
    return bitOr(x[0], x[1]);
  case TermOp::Xor:
    return bitXor(x[0], x[1]);
  case TermOp::ShiftLeft:
    return shiftLeft(x[0], x[1]);
  case TermOp::ShiftRight:
    return shiftRight(x[0], x[1]);
  case TermOp::ShiftRightSigned:
    return shiftRightSigned(x[0], x[1]);
  case TermOp::Less:
    return less(x[0], x[1]);
  case TermOp::LessSigned:
    return lessSigned(x[0], x[1]);
  case TermOp::Equal:
  case TermOp::IntegerEqual:
    return equal(x[0], x[1]);
  case TermOp::Not:
    return negate(x[0]);
  case TermOp::Both:
    return both(x[0], x[1]);
  case TermOp::Either:
    return either(x[0], x[1]);
  case TermOp::If:
    return choose(x[0], x[1], x[2]);
  case TermOp::Unsigned:
  case TermOp::Signed:
    return toInteger(x[0], n.op == TermOp::Signed);
  case TermOp::IntegerAdd:
  case TermOp::IntegerSubtract:
  case TermOp::IntegerMultiply:
  case TermOp::IntegerDivide:
  case TermOp::IntegerRemainder:
  case TermOp::IntegerLess:
    return integerOperation(n.op, x[0], x[1]);
  }
  throw std::logic_error("a term without operands has none to replace");
}

// Integers.
Term Terms::integer(int64_t x) {
  TermNode n{TermOp::Constant, Sort::Integer, uint64_t(x)};
  n.low = x < 0; // marks a possible sign
  n.bits = uint32_t(std::bit_width(magnitude(n)));
  return make(std::move(n));
}
Term Terms::toInteger(Term a, bool isSigned) {
  isSigned &= nodes[a].high >= Half;
  if (constant(a))
    return integer(isSigned ? int32_t(nodes[a].value)
                            : int64_t(nodes[a].value));
  TermNode n{
      isSigned ? TermOp::Signed : TermOp::Unsigned, Sort::Integer, 0, {}, {a}};
  n.low = isSigned;
  n.bits = isSigned ? 32 : uint32_t(std::bit_width(nodes[a].high));
  return make(std::move(n));
}
Term Terms::integerOperation(TermOp op, Term a, Term b) {
  // Sums and products that fit a word share their terms with kernel arithmetic.
  if (op == TermOp::IntegerAdd || op == TermOp::IntegerMultiply) {
    const auto asWord = [&](Term i) -> std::optional<Term> {
      const auto &n = nodes[i];
      if (n.op == TermOp::Unsigned)
        return n.operands[0];
      if (n.op == TermOp::Constant && n.value < Word)
        return word(uint32_t(n.value));
      return {};
    };
    if (const auto x = asWord(a), y = asWord(b); x && y) {
      const auto p = nodes[*x].high, q = nodes[*y].high;
      if (op == TermOp::IntegerAdd && p + q < Word)
        return toInteger(add(*x, *y));
      if (op == TermOp::IntegerMultiply && p * q < Word)
        return toInteger(multiply(*x, *y));
    }
  }
  const auto &x = nodes[a], &y = nodes[b];
  TermNode n{op, Sort::Integer, 0, {}, {a, b}};
  n.low = x.low | y.low;
  switch (op) {
  case TermOp::IntegerAdd:
    n.bits = std::max(x.bits, y.bits) + 1;
    break;
  case TermOp::IntegerSubtract:
    n.low = 1;
    n.bits = std::max(x.bits, y.bits) + 1;
    break;
  case TermOp::IntegerMultiply:
    if (constant(a)) // constants second
      n.operands = {b, a};
    n.bits = x.bits + y.bits;
    break;
  case TermOp::IntegerDivide:
    n.bits = x.bits;
    break;
  case TermOp::IntegerRemainder:
    n.bits = std::min(x.bits, y.bits);
    break;
  default: // IntegerLess
    n.sort = Sort::Bool;
    n.low = 0;
  }
  return make(std::move(n));
}

// SMT-LIB text.
namespace {
std::string apply(const char *op, std::initializer_list<std::string> x) {
  std::string result = std::string("(") + op;
  for (const auto &s : x)
    result += " " + s;
  return result + ")";
}
std::string number(int64_t x) {
  return x < 0 ? "(- " + std::to_string(0 - uint64_t(x)) + ")"
               : std::to_string(x);
}
std::string wordBits(uint64_t x) {
  static constexpr char digits[] = "0123456789abcdef";
  std::string result = "#x";
  for (int shift = 28; shift >= 0; shift -= 4)
    result += digits[x >> shift & 15];
  return result;
}
const std::string WordText = std::to_string(Word),
                  HalfText = std::to_string(Half);
const std::string LastText = std::to_string(Word - 1);
} // namespace
Script::Script(const Terms &terms, Encoding encoding,
               std::span<const Term> roots)
    : terms(terms), encoding(encoding), used(terms.size()) {
  for (auto root : roots)
    used[root] = true;
  for (size_t i = used.size(); i-- > 0;)
    if (used[i])
      for (auto operand : terms[Term(i)].operands)
        used[operand] = true;
  for (size_t i = 0; i < used.size(); ++i)
    if (used[i])
      define(Term(i));
  compareProducts();
}
std::string Script::name(Term t) const {
  const auto &n = terms[t];
  if (n.op != TermOp::Constant)
    return "t" + std::to_string(t);
  if (n.sort == Sort::Bool)
    return n.value ? "true" : "false";
  if (encoding == Encoding::Linear)
    return n.sort == Sort::Word ? std::to_string(n.value)
                                : number(int64_t(n.value));
  if (n.sort == Sort::Word)
    return wordBits(n.value);
  const auto width = std::to_string(n.bits + 1);
  const auto text = "(_ bv" + std::to_string(magnitude(n)) + " " + width + ")";
  return int64_t(n.value) < 0 ? "(bvneg " + text + ")" : text;
}
void Script::check(const std::string &fact) {
  out += "(assert " + fact + ")\n";
}
// A new integer unknown of the linear encoding.
std::string Script::unknown(const std::string &low, const std::string &high) {
  const auto result = "u" + std::to_string(unknowns++);
  out += "(declare-const " + result + " Int)\n";
  if (!low.empty())
    check(apply("<=", {low, result}));
  if (!high.empty())
    check(apply("<=", {result, high}));
  return result;
}
void Script::define(Term t) {
  const auto &n = terms[t];
  if (n.op == TermOp::Constant)
    return;
  const bool isLinear = encoding == Encoding::Linear;
  const std::string sort =
      n.sort == Sort::Bool   ? "Bool"
      : isLinear             ? "Int"
      : n.sort == Sort::Word ? "(_ BitVec 32)"
                             : "(_ BitVec " + std::to_string(n.bits + 1) + ")";
  if (n.op == TermOp::Symbol)
    out += "(declare-const " + name(t) + " " + sort + ")\n";
  else {
    const auto value = n.op == TermOp::Function ? call(n)
                       : isLinear               ? linear(t)
                                                : bits(t);
    out += "(define-fun " + name(t) + " () " + sort + " " + value + ")\n";
  }
  // Unknown words have their range as a fact.
  if (n.sort != Sort::Word ||
      (n.op != TermOp::Symbol && n.op != TermOp::Function))
    return;
  if (isLinear)
    check(
        apply("<=", {std::to_string(n.low), name(t), std::to_string(n.high)}));
  else {
    if (n.low)
      check(apply("bvule", {wordBits(n.low), name(t)}));
    if (n.high != Terms::WordMax)
      check(apply("bvule", {name(t), wordBits(n.high)}));
  }
}
std::string Script::call(const TermNode &n) {
  const auto sortName = [&](Sort s) {
    return s == Sort::Bool                ? "Bool"
           : encoding == Encoding::Linear ? "Int"
                                          : "(_ BitVec 32)";
  };
  if (n.operands.empty())
    return n.name;
  if (declared.emplace(n.name, true).second) {
    out += "(declare-fun " + n.name + " (";
    for (auto operand : n.operands)
      out += std::string(sortName(terms[operand].sort)) + " ";
    out += std::string(") ") + sortName(n.sort) + ")\n";
  }
  auto result = "(" + n.name;
  for (auto operand : n.operands)
    result += " " + name(operand);
  return result + ")";
}

// Linear encoding. Words are integers from 0 to 2^32 - 1.
Term Script::factor(Term t) const {
  return terms[t].op == TermOp::Unsigned ? terms[t].operands[0] : t;
}
bool Script::negative(Term t) const {
  return terms[t].sort == Sort::Integer && terms[t].low;
}
// The exact product, linear if one factor is a constant.
std::string Script::product(Term a, Term b) {
  if (terms[b].op == TermOp::Constant || terms[a].op == TermOp::Constant)
    return apply("*", {name(a), name(b)});
  if (negative(a) || negative(b))
    return unknown("", "");
  a = factor(a), b = factor(b);
  if (a > b)
    std::swap(a, b);
  auto &result = known[{a, b}];
  if (result.empty()) {
    result = unknown("0", "");
    const auto x = name(a), y = name(b);
    products.push_back({result, x, y});
    for (const auto &[one, other, id] :
         {std::tuple{x, y, a}, std::tuple{y, x, b}}) {
      check(apply("=>", {apply("=", {one, "0"}), apply("=", {result, "0"})}));
      check(
          apply("=>", {apply(">=", {one, "1"}), apply(">=", {result, other})}));
      if (const auto &n = terms[id];
          n.sort == Sort::Word && n.high < Terms::WordMax)
        check(
            apply("<=", {result, apply("*", {std::to_string(n.high), other})}));
    }
  }
  return result;
}
// x * c and y * c differ by at least c where x and y differ, which is all that
// row-major indices need.
void Script::compareProducts() {
  size_t facts = 0;
  for (size_t i = 0; i < products.size(); ++i)
    for (size_t j = 0; j < i; ++j)
      for (const auto &[x, c, p] :
           {std::tuple{products[i].a, products[i].b, products[i].name},
            std::tuple{products[i].b, products[i].a, products[i].name}})
        for (const auto &[y, d, q] :
             {std::tuple{products[j].a, products[j].b, products[j].name},
              std::tuple{products[j].b, products[j].a, products[j].name}}) {
          if (c != d || ++facts > 5000)
            continue;
          check(apply("=>", {apply("<", {x, y}),
                             apply("<=", {apply("+", {p, c}), q})}));
          check(apply("=>", {apply("<", {y, x}),
                             apply("<=", {apply("+", {q, c}), p})}));
          check(apply("=>", {apply("=", {x, y}), apply("=", {p, q})}));
        }
}
// The quotient of two numbers that are not negative; "r" + it is the remainder.
std::string Script::quotient(Term a, Term b) {
  a = factor(a), b = factor(b);
  auto &q = known[{a, b + Term(terms.size())}];
  if (!q.empty())
    return q;
  const auto x = name(a), y = name(b);
  const auto quotient = unknown("0", x), rest = "r" + quotient,
             multiple = unknown("0", x);
  out += "(declare-const " + rest + " Int)\n";
  check(apply(
      "ite",
      {apply("=", {y, "0"}),
       apply("and", {apply("=", {quotient, "0"}), apply("=", {rest, "0"})}),
       apply("and", {apply("=", {x, apply("+", {multiple, rest})}),
                     apply("<=", {"0", rest}), apply("<", {rest, y})})}));
  check(
      apply("=>", {apply("=", {quotient, "0"}), apply("=", {multiple, "0"})}));
  check(
      apply("=>", {apply(">=", {quotient, "1"}), apply(">=", {multiple, y})}));
  products.push_back({multiple, quotient, y});
  return q = quotient;
}
std::string Script::linear(Term t) {
  const auto &n = terms[t];
  const auto x = [&](size_t i) { return name(n.operands[i]); };
  const auto &a = terms[n.operands[0]];
  const auto &b = terms[n.operands.size() > 1 ? n.operands[1] : n.operands[0]];
  const bool byConstant = b.op == TermOp::Constant && b.value;
  const auto wrapSigned = [&](size_t i) {
    return terms[n.operands[i]].high < Half
               ? x(i)
               : apply("ite", {apply("<", {x(i), HalfText}), x(i),
                               apply("-", {x(i), WordText})});
  };
  switch (n.op) {
  case TermOp::Add: {
    const auto sum = apply("+", {x(0), x(1)});
    return a.high + b.high < Word
               ? sum
               : apply("ite", {apply("<", {sum, WordText}), sum,
                               apply("-", {sum, WordText})});
  }
  case TermOp::Subtract: {
    const auto difference = apply("-", {x(0), x(1)});
    return a.low >= b.high
               ? difference
               : apply("ite", {apply(">=", {x(0), x(1)}), difference,
                               apply("+", {difference, WordText})});
  }
  case TermOp::Multiply: {
    const auto p = product(n.operands[0], n.operands[1]);
    // The solver is faster if the usual case, that nothing wraps, is explicit.
    return a.high * b.high < Word ? p
                                  : apply("ite", {apply("<", {p, WordText}), p,
                                                  apply("mod", {p, WordText})});
  }
  case TermOp::Divide:
    return byConstant ? apply("div", {x(0), x(1)})
                      : quotient(n.operands[0], n.operands[1]);
  case TermOp::Remainder:
    return byConstant ? apply("mod", {x(0), x(1)})
                      : "r" + quotient(n.operands[0], n.operands[1]);
  case TermOp::And: {
    const auto result = unknown("0", x(0));
    check(apply("<=", {result, x(1)}));
    return result;
  }
  case TermOp::Or: {
    const auto result = unknown(x(0), std::to_string(n.high));
    check(apply("<=", {x(1), result, apply("+", {x(0), x(1)})}));
    return result;
  }
  case TermOp::Xor: {
    const auto result = unknown("0", std::to_string(n.high));
    check(apply("<=", {result, apply("+", {x(0), x(1)})}));
    check(apply("=", {apply("=", {result, "0"}), apply("=", {x(0), x(1)})}));
    return result;
  }
  case TermOp::ShiftRight:
    return unknown("0", x(0));
  case TermOp::ShiftLeft:
    return unknown("0", LastText);
  case TermOp::ShiftRightSigned: {
    if (b.op != TermOp::Constant)
      return unknown("0", LastText);
    const auto by = std::to_string(uint64_t(1) << b.value);
    return apply("ite",
                 {apply("<", {x(0), HalfText}), apply("div", {x(0), by}),
                  apply("+", {apply("div", {apply("-", {x(0), WordText}), by}),
                              WordText})});
  }
  case TermOp::Less:
  case TermOp::IntegerLess:
    return apply("<", {x(0), x(1)});
  case TermOp::LessSigned:
    return apply("<", {wrapSigned(0), wrapSigned(1)});
  case TermOp::Equal:
  case TermOp::IntegerEqual:
    return apply("=", {x(0), x(1)});
  case TermOp::Not:
    return apply("not", {x(0)});
  case TermOp::Both:
    return apply("and", {x(0), x(1)});
  case TermOp::If:
    return apply("ite", {x(0), x(1), x(2)});
  case TermOp::Unsigned:
    return x(0);
  case TermOp::Signed:
    return wrapSigned(0);
  case TermOp::IntegerAdd:
    return apply("+", {x(0), x(1)});
  case TermOp::IntegerSubtract:
    return apply("-", {x(0), x(1)});
  case TermOp::IntegerMultiply:
    return product(n.operands[0], n.operands[1]);
  case TermOp::IntegerDivide:
  case TermOp::IntegerRemainder: {
    const bool divide = n.op == TermOp::IntegerDivide;
    if (byConstant && !negative(n.operands[1]) && negative(n.operands[0])) {
      // div and mod round down, and these toward zero.
      const auto *op = divide ? "div" : "mod";
      return apply("ite",
                   {apply("<=", {"0", x(0)}), apply(op, {x(0), x(1)}),
                    apply("-", {apply(op, {apply("-", {x(0)}), x(1)})})});
    }
    if (negative(n.operands[0]) || negative(n.operands[1]))
      return unknown("", "");
    if (byConstant)
      return apply(divide ? "div" : "mod", {x(0), x(1)});
    return (divide ? "" : "r") + quotient(n.operands[0], n.operands[1]);
  }
  default:
    return {};
  }
}

// Bit encoding. An integer of b bits is a two's complement number of b + 1.
std::string Script::extended(Term t, uint32_t width) const {
  const auto own = terms[t].bits + 1;
  return own == width ? name(t)
                      : "((_ sign_extend " + std::to_string(width - own) +
                            ") " + name(t) + ")";
}
std::string Script::bits(Term t) {
  const auto &n = terms[t];
  const auto x = [&](size_t i) { return name(n.operands[i]); };
  const auto binary = [&](const char *op) { return apply(op, {x(0), x(1)}); };
  const auto integers = [&](const char *op, uint32_t width) {
    return apply(
        op, {extended(n.operands[0], width), extended(n.operands[1], width)});
  };
  const auto widest = [&] {
    return std::max(terms[n.operands[0]].bits, terms[n.operands[1]].bits) + 1;
  };
  switch (n.op) {
  case TermOp::Add:
    return binary("bvadd");
  case TermOp::Subtract:
    return binary("bvsub");
  case TermOp::Multiply:
    return binary("bvmul");
  case TermOp::Divide:
  case TermOp::Remainder: {
    const auto result = binary(n.op == TermOp::Divide ? "bvudiv" : "bvurem");
    if (terms[n.operands[1]].op == TermOp::Constant)
      return result;
    return apply("ite", {apply("=", {x(1), wordBits(0)}), wordBits(0), result});
  }
  case TermOp::And:
    return binary("bvand");
  case TermOp::Or:
    return binary("bvor");
  case TermOp::Xor:
    return binary("bvxor");
  case TermOp::ShiftLeft:
    return binary("bvshl");
  case TermOp::ShiftRight:
    return binary("bvlshr");
  case TermOp::ShiftRightSigned:
    return binary("bvashr");
  case TermOp::Less:
    return binary("bvult");
  case TermOp::LessSigned:
    return binary("bvslt");
  case TermOp::Equal:
    return binary("=");
  case TermOp::Not:
    return apply("not", {x(0)});
  case TermOp::Both:
    return binary("and");
  case TermOp::If:
    if (n.sort == Sort::Integer)
      return apply("ite", {x(0), extended(n.operands[1], n.bits + 1),
                           extended(n.operands[2], n.bits + 1)});
    return apply("ite", {x(0), x(1), x(2)});
  case TermOp::Unsigned:
    return n.bits == 32
               ? "((_ zero_extend 1) " + x(0) + ")"
               : "((_ extract " + std::to_string(n.bits) + " 0) " + x(0) + ")";
  case TermOp::Signed:
    return "((_ sign_extend 1) " + x(0) + ")";
  case TermOp::IntegerAdd:
    return integers("bvadd", n.bits + 1);
  case TermOp::IntegerSubtract:
    return integers("bvsub", n.bits + 1);
  case TermOp::IntegerMultiply:
    return integers("bvmul", n.bits + 1);
  case TermOp::IntegerDivide:
  case TermOp::IntegerRemainder: {
    const auto width = widest();
    const auto zero = "(_ bv0 " + std::to_string(width) + ")";
    const auto value = apply(
        "ite",
        {apply("=", {extended(n.operands[1], width), zero}), zero,
         integers(n.op == TermOp::IntegerDivide ? "bvsdiv" : "bvsrem", width)});
    return n.bits + 1 == width
               ? value
               : "((_ extract " + std::to_string(n.bits) + " 0) " + value + ")";
  }
  case TermOp::IntegerLess:
    return integers("bvslt", widest());
  case TermOp::IntegerEqual:
    return integers("=", widest());
  default:
    return {};
  }
}
} // namespace sconeml::kernel::smt
