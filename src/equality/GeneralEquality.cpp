// Proofs for all sizes. One thread runs the kernel with symbols for its
// position, the sizes and the contents of the inputs. In a loop everything that
// the loop assigns is unknown but for the invariants, and one arbitrary
// iteration stands for all.
//
// The program is evaluated for one element with symbols as coordinates. A
// reduction is a function of the coordinates and the number n of its terms:
//
//   partial(at, 0) = the start,  partial(at, n) = partial(at, n - 1) op term
//
// These equations are given to the solver where the function occurs. Operations
// on floating-point numbers are unknown functions, of which only + and * are
// commutative, so that a kernel has to use the same ones as the program.
#include "src/equality/GeneralEquality.h"
#include "src/kernel/KernelArithmetic.h"
#include "src/kernel/KernelConditions.h"
#include "src/kernel/KernelFormulas.h"
#include <algorithm>
#include <functional>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>
namespace sconeml::equality {
namespace {
using namespace kernel;
using namespace kernel::smt;
using tensor::TensorDType;
using tensor::TensorOp;
using tensor::TensorProgram;
using tensor::TensorValue;
using TermList = std::vector<Term>;

// What this proof cannot follow.
struct Open : std::runtime_error {
  explicit Open(const std::string &message, std::vector<Place> places = {})
      : std::runtime_error(message), places(std::move(places)) {}
  std::vector<Place> places;
};
Element elementOf(TensorDType type) {
  return type == TensorDType::I32   ? Element::I32
         : type == TensorDType::F16 ? Element::F16
                                    : Element::F32;
}

// Operations on numbers in one form for the kernel and the program.
class Numbers {
public:
  explicit Numbers(Terms &t) : t(t) {}
  Term apply(Op op, Element from, Element to, TermList x) {
    const auto isFloat = [](Element e) {
      return e == Element::F32 || e == Element::F16;
    };
    if (op == Op::Convert)
      return convert(from, to, x[0]);
    if (!isFloat(from))
      return raw(op, from, to, x);
    // An operation on f16 numbers is that on f32 numbers, rounded once more.
    if (op == Op::FusedMultiplyAdd) {
      // The product of two f16 numbers is exact in f32. The sum of three f16
      // numbers in f32 is not, so that it may round to another f16 number.
      if (from == Element::F32 && widened.contains(x[0]) &&
          widened.contains(x[1]))
        return apply(Op::Add, from, to,
                     {apply(Op::Multiply, from, to, {x[0], x[1]}), x[2]});
      if (from == Element::F16) {
        if (x[0] > x[1])
          std::swap(x[0], x[1]);
        return raw(op, from, to, x);
      }
    }
    if (from == Element::F16 && op != Op::Absolute && op != Op::Negate) {
      for (auto &operand : x)
        operand = convert(Element::F16, Element::F32, operand);
      const auto result =
          apply(op, Element::F32, isFloat(to) ? Element::F32 : to, x);
      return isFloat(to) ? convert(Element::F32, Element::F16, result) : result;
    }
    if (op == Op::NotEqual)
      return t.negate(apply(Op::Equal, from, to, x));
    const bool commutes = op == Op::Add || op == Op::Multiply ||
                          op == Op::Equal || op == Op::FusedMultiplyAdd;
    if (commutes && x[0] > x[1])
      std::swap(x[0], x[1]);
    // A choice between constants, as comparisons in programs give it.
    for (size_t i = 0; i < x.size(); ++i)
      if (const auto n = t[x[i]]; n.op == TermOp::If &&
                                  isKnown(n.operands[1]) &&
                                  isKnown(n.operands[2])) {
        auto a = x, b = x;
        a[i] = n.operands[1], b[i] = n.operands[2];
        if (const auto p = fold(op, from, to, a), q = fold(op, from, to, b);
            p && q)
          return t.choose(n.operands[0], *p, *q);
      }
    if (const auto known = fold(op, from, to, x))
      return *known;
    const auto result = raw(op, from, to, x);
    if (commutes && x[0] != x[1])
      ordered.insert(result);
    return result;
  }
  // The same operation with its first two operands in the other order, if this
  // gives the same. Terms that are different may be equal, so that their order
  // here is not enough.
  std::optional<Term> exchanged(Term x) {
    if (!ordered.contains(x))
      return {};
    auto n = t[x];
    std::swap(n.operands[0], n.operands[1]);
    return t.function(n.name, n.operands, n.sort, n.high);
  }
  Term convert(Element from, Element to, Term x) {
    if (from == to)
      return x;
    if ((from == Element::F16 && to != Element::F32) ||
        (to == Element::F16 && from != Element::F32))
      return convert(Element::F32, to, convert(from, Element::F32, x));
    if (const auto known = fold(Op::Convert, from, to, {x}))
      return *known;
    // f16 numbers survive the way to f32 and back.
    if (from == Element::F32 && to == Element::F16) {
      const auto &n = t[x];
      if (n.op == TermOp::Function && widened.contains(x))
        return n.operands[0];
    }
    const auto result = raw(Op::Convert, from, to, {x});
    if (from == Element::F16)
      widened.insert(result);
    return result;
  }

private:
  Terms &t;
  std::set<Term> widened; // f32 numbers that are converted f16 numbers
  std::set<Term> ordered; // operations that commute
  bool isKnown(Term x) const { return t[x].op == TermOp::Constant; }
  Term raw(Op op, Element from, Element to, const TermList &x) {
    Expression e{op, Type{to}};
    e.operands.assign(x.size(), Expression{Op::Literal, Type{from}});
    return applyOperation(t, e, x);
  }
  // Constants, unless devices differ about the result.
  std::optional<Term> fold(Op op, Element from, Element to, const TermList &x) {
    std::array<uint32_t, 3> bits{};
    const auto isPlain = [](Element e, uint32_t b) {
      const auto magnitude = b & 0x7fffffff;
      return e == Element::F32   ? !magnitude || (magnitude >= 0x00800000 &&
                                                  magnitude <= 0x7f800000)
             : e == Element::F16 ? (b & 0x7fff) <= 0x7c00
                                 : true;
    };
    for (size_t i = 0; i < x.size(); ++i) {
      if (!isKnown(x[i]))
        return {};
      bits[i] = uint32_t(t[x[i]].value);
      if (!isPlain(from, bits[i]))
        return {};
    }
    switch (op) {
    case Op::Exponential:
    case Op::Logarithm:
    case Op::HyperbolicTangent:
      return {};
    default:
      break;
    }
    const auto result =
        arithmetic::apply(op, from, to, bits[0], bits[1], bits[2]);
    if (!isPlain(to, result))
      return {};
    return to == Element::Bool ? t.boolean(result) : t.word(result);
  }
};

// The elements of a program at coordinates that are terms.
class Definition {
public:
  Definition(Terms &t, Numbers &numbers, const TensorProgram &program,
             const std::vector<std::optional<size_t>> &buffers,
             const std::vector<TermList> &arguments, bool exact)
      : t(t), numbers(numbers), program(program), buffers(buffers),
        exact(exact) {
    for (const auto &n : program.values())
      shapes.push_back(shape(n, arguments));
  }
  const TermList &shapeOf(size_t node) const { return shapes[node]; }
  Term element(size_t id, const TermList &at) {
    const auto &n = program.values()[id];
    const auto type = elementOf(n.dtype);
    switch (n.op) {
    case TensorOp::Input:
      if (!buffers[n.input])
        throw Open("an input of the program has no buffer");
      return t.function("in" + std::to_string(*buffers[n.input]) + "_0",
                        {position(id, at)}, Sort::Word, largest(type));
    case TensorOp::Constant:
      return t.word(n.literal);
    case TensorOp::Range:
      return numbers.convert(Element::I32, type, at[0]);
    case TensorOp::Cast:
      return numbers.convert(elementOf(program.values()[n.operands[0]].dtype),
                             type, element(n.operands[0], at));
    case TensorOp::Transpose:
      return element(n.operands[0], transposed(n, at));
    case TensorOp::Matmul:
    case TensorOp::Sum:
    case TensorOp::ReduceMinimum:
    case TensorOp::ReduceMaximum: {
      const auto result = partial(id, at, terms(id));
      return n.dtype == TensorDType::I32
                 ? result
                 : numbers.convert(Element::F32, type, result);
    }
    default:
      return map(n, at);
    }
  }
  // What the only reduction that a result depends on gives after some terms,
  // and the type of this number.
  std::pair<Term, Element> partialOf(size_t result, TermList at, Term count) {
    std::vector<std::pair<size_t, TermList>> found;
    findReductions(result, at, found);
    if (found.size() != 1)
      throw Open(
          "partial needs a result with one reduction, and this one has " +
          std::to_string(found.size()));
    return {partial(found[0].first, found[0].second, count),
            accumulator(found[0].first)};
  }
  // The equations of all reductions and of operations that commute in a
  // formula, and in turn in these equations, so many times.
  Term equations(Term formula, size_t depth) {
    auto facts = t.boolean(true);
    std::set<Term> seen;
    std::vector<Term> open{formula};
    for (size_t level = 0; level < depth; ++level) {
      std::vector<Term> found;
      while (!open.empty()) {
        const auto at = open.back();
        open.pop_back();
        if (!seen.insert(at).second)
          continue;
        const auto &n = t[at];
        open.insert(open.end(), n.operands.begin(), n.operands.end());
        if (n.op != TermOp::Function)
          continue;
        if (n.name.starts_with("partial"))
          found.push_back(at);
        else if (const auto same = numbers.exchanged(at))
          facts = t.both(facts, t.equal(at, *same));
      }
      for (auto f : found) {
        const auto n = t[f]; // a copy, since new terms move it
        const auto id = size_t(std::stoul(n.name.substr(7)));
        auto at = n.operands;
        const auto count = at.back();
        at.pop_back();
        const auto isEmpty = t.equal(count, t.word(0));
        const auto before = previous(count);
        const auto fact = t.both(
            t.either(t.negate(isEmpty), t.equal(f, start(id))),
            t.either(isEmpty, t.equal(f, next(id, partial(id, at, before), at,
                                              before))));
        facts = t.both(facts, fact);
        open.push_back(fact);
      }
    }
    return facts;
  }

private:
  Terms &t;
  Numbers &numbers;
  const TensorProgram &program;
  const std::vector<std::optional<size_t>> &buffers;
  bool exact;
  std::vector<TermList> shapes;

  bool isOne(Term x) const {
    return t[x].op == TermOp::Constant && t[x].value == 1;
  }
  // The extents of two operands, of which one may be a constant 1.
  Term common(Term a, Term b) const {
    if (a != b && !isOne(a) && !isOne(b))
      throw Open("two extents of the program are equal for some sizes only");
    return isOne(a) ? b : a;
  }
  TermList broadcast(const TermList &a, const TermList &b) const {
    auto result = a.size() < b.size() ? b : a;
    const auto &other = a.size() < b.size() ? a : b;
    const auto offset = result.size() - other.size();
    for (size_t i = 0; i < other.size(); ++i)
      result[offset + i] = common(result[offset + i], other[i]);
    return result;
  }
  TermList shape(const TensorValue &n, const std::vector<TermList> &arguments) {
    const auto of = [&](size_t i) { return shapes[n.operands[i]]; };
    switch (n.op) {
    case TensorOp::Input:
      return arguments[n.input];
    case TensorOp::Constant:
      return {};
    case TensorOp::Range:
      return {t.word(uint32_t(n.shape[0]))};
    case TensorOp::Cast:
      return of(0);
    case TensorOp::Transpose: {
      const auto axes = tensor::transposeAxes(n);
      TermList result;
      for (auto axis : axes)
        result.push_back(of(0)[size_t(axis)]);
      return result;
    }
    case TensorOp::Matmul: {
      auto a = of(0), b = of(1);
      if (a[a.size() - 1] != b[b.size() - 2])
        throw Open("two extents of the program are equal for some sizes only");
      const auto rows = a[a.size() - 2], columns = b[b.size() - 1];
      a.resize(a.size() - 2), b.resize(b.size() - 2);
      auto result = broadcast(a, b);
      result.insert(result.end(), {rows, columns});
      return result;
    }
    case TensorOp::Sum:
      if (n.dtype != TensorDType::I32)
        throw Open("a sum of floating-point numbers adds in a tree, which "
                   "proofs for all sizes do not cover");
      [[fallthrough]];
    case TensorOp::ReduceMinimum:
    case TensorOp::ReduceMaximum: {
      if (n.dtype != TensorDType::I32)
        throw Open("proofs for all sizes do not cover least and greatest "
                   "floating-point numbers");
      auto result = of(0);
      if (!n.axis && result.size() != 1)
        throw Open("a reduction over all axes needs a vector");
      result.erase(result.begin() + n.axis.value_or(0));
      return result;
    }
    case TensorOp::Reshape:
    case TensorOp::Broadcast:
    case TensorOp::Slice:
    case TensorOp::Concatenate:
    case TensorOp::Gather:
    case TensorOp::ScatterAdd:
      throw Open("proofs for all sizes do not cover the operation " +
                 std::string(movement(n.op)));
    default: {
      TermList result;
      for (size_t i = 0; i < n.operands.size(); ++i)
        result = broadcast(result, of(i));
      return result;
    }
    }
  }
  static const char *movement(TensorOp op) {
    return op == TensorOp::Reshape       ? "reshape"
           : op == TensorOp::Broadcast   ? "broadcast"
           : op == TensorOp::Slice       ? "slice"
           : op == TensorOp::Concatenate ? "concat"
           : op == TensorOp::Gather      ? "gather"
                                         : "scatter_add";
  }
  Term position(size_t id, const TermList &at) {
    auto result = t.word(0);
    for (size_t axis = 0; axis < at.size(); ++axis)
      result = t.add(t.multiply(result, shapes[id][axis]), at[axis]);
    return result;
  }
  // The coordinates of an operand, whose last axes are those of the result.
  TermList within(size_t operand, const TermList &at) {
    const auto &own = shapes[operand];
    TermList result(at.end() - std::ptrdiff_t(own.size()), at.end());
    for (size_t axis = 0; axis < own.size(); ++axis)
      if (isOne(own[axis]))
        result[axis] = t.word(0);
    return result;
  }
  static TermList transposed(const TensorValue &n, const TermList &at) {
    const auto axes = tensor::transposeAxes(n);
    TermList from(at.size());
    for (size_t axis = 0; axis < at.size(); ++axis)
      from[size_t(axes[axis])] = at[axis];
    return from;
  }
  // As in ProgramValues, input bits are untouched until an operation uses
  // them. Model the normalization in integer terms, on either kind of device.
  Term magnitude(Term x) { return t.bitAnd(x, t.word(0x7fffffff)); }
  Term flush(Term x, bool positive = false) {
    const auto zero = positive ? t.word(0) : t.bitAnd(x, t.word(0x80000000));
    return t.choose(t.less(magnitude(x), t.word(0x00800000)), zero, x);
  }
  Term normalized(Op op, Term x, Term y) {
    x = flush(x);
    y = flush(y);
    const auto r = numbers.apply(op, Element::F32, Element::F32, {x, y});
    if (op != Op::Multiply)
      return flush(r);
    // If rounding gave the least normal magnitude, the low word of the
    // significand product distinguishes tininess before rounding. Subtracting
    // one at magnitude zero still yields the same signed zero in either arm.
    const auto least = t.word(0x00800000);
    const auto significand = [&](Term a) {
      return t.bitOr(t.bitAnd(a, t.word(0x007fffff)), least);
    };
    const auto low = t.multiply(significand(x), significand(y));
    const auto adjusted =
        t.add(magnitude(r), t.shiftRightSigned(low, t.word(31)));
    return t.choose(t.less(adjusted, least), t.bitAnd(r, t.word(0x80000000)),
                    r);
  }
  Term map(const TensorValue &n, const TermList &at) {
    static const std::map<TensorOp, Op> Operations{
        {TensorOp::Add, Op::Add},
        {TensorOp::Subtract, Op::Subtract},
        {TensorOp::Multiply, Op::Multiply},
        {TensorOp::Divide, Op::Divide},
        {TensorOp::Less, Op::Less},
        {TensorOp::Equal, Op::Equal},
        {TensorOp::SquareRoot, Op::SquareRoot},
        {TensorOp::Exponential, Op::Exponential},
        {TensorOp::Logarithm, Op::Logarithm},
        {TensorOp::HyperbolicTangent, Op::HyperbolicTangent},
        {TensorOp::Minimum, Op::Minimum},
        {TensorOp::Maximum, Op::Maximum}};
    const bool isInteger = n.dtype == TensorDType::I32;
    // Programs compute with f32 numbers.
    const auto type = isInteger ? Element::I32 : Element::F32;
    const auto wide = [&](size_t i) {
      return numbers.convert(elementOf(n.dtype), type,
                             element(n.operands[i], within(n.operands[i], at)));
    };
    const auto narrow = [&](Term x) {
      return numbers.convert(type, elementOf(n.dtype), x);
    };
    TermList x;
    for (size_t i = 0; i < n.operands.size(); ++i)
      x.push_back(wide(i));
    if (n.op == TensorOp::Select) {
      const auto isZero =
          numbers.apply(Op::Equal, type, Element::Bool, {x[0], t.word(0)});
      return narrow(t.choose(isZero, x[2], x[1]));
    }
    const auto found = Operations.find(n.op);
    if (found == Operations.end() ||
        (!isInteger &&
         (n.op == TensorOp::Minimum || n.op == TensorOp::Maximum)))
      throw Open("proofs for all sizes do not cover min and max of "
                 "floating-point numbers");
    if (exact && n.dtype == TensorDType::F32)
      return normalized(found->second, x[0], x[1]);
    const bool compares = n.op == TensorOp::Less || n.op == TensorOp::Equal;
    const auto result =
        numbers.apply(found->second, type, compares ? Element::Bool : type, x);
    return compares
               ? isInteger
                     ? t.choose(result, t.word(1), t.word(0))
                     : narrow(t.choose(result, t.word(arithmetic::bits(1.0f)),
                                       t.word(0)))
               : narrow(result);
  }

  // Reductions.
  Element accumulator(size_t id) const {
    return program.values()[id].dtype == TensorDType::I32 ? Element::I32
                                                          : Element::F32;
  }
  size_t axisOf(const TensorValue &n) const {
    return size_t(n.axis.value_or(0));
  }
  Term terms(size_t id) const { // how many
    const auto &n = program.values()[id];
    const auto &from = shapes[n.operands[0]];
    return n.op == TensorOp::Matmul ? from.back() : from[axisOf(n)];
  }
  Term partial(size_t id, TermList at, Term count) {
    at.push_back(count);
    return t.function("partial" + std::to_string(id), at);
  }
  Term start(size_t id) {
    const auto op = program.values()[id].op;
    return t.word(op == TensorOp::ReduceMinimum   ? 0x7fffffff
                  : op == TensorOp::ReduceMaximum ? 0x80000000
                                                  : 0);
  }
  // A sum that starts at +0 is never -0, so that the program's rule about -0
  // changes nothing.
  Term next(size_t id, Term before, const TermList &at, Term k) {
    const auto &n = program.values()[id];
    if (n.op != TensorOp::Matmul) {
      auto from = at;
      from.insert(from.begin() + std::ptrdiff_t(axisOf(n)), k);
      const auto op = n.op == TensorOp::Sum             ? Op::Add
                      : n.op == TensorOp::ReduceMinimum ? Op::Minimum
                                                        : Op::Maximum;
      return numbers.apply(op, Element::I32, Element::I32,
                           {before, element(n.operands[0], from)});
    }
    const auto a = n.operands[0], b = n.operands[1];
    const auto rank = at.size();
    auto left = at, right = at;
    left[rank - 1] = k, right[rank - 2] = k;
    const auto type = accumulator(id);
    const auto factor = [&](size_t operand, const TermList &from) {
      return numbers.convert(elementOf(n.dtype), type,
                             element(operand, within(operand, from)));
    };
    if (exact && n.dtype == TensorDType::F32) {
      const auto product =
          normalized(Op::Multiply, factor(a, left), factor(b, right));
      return flush(numbers.apply(Op::Add, type, type, {before, product}), true);
    }
    const auto product = numbers.apply(Op::Multiply, type, type,
                                       {factor(a, left), factor(b, right)});
    return numbers.apply(Op::Add, type, type, {before, product});
  }
  Term previous(Term count) {
    const auto n = t[count];
    if (n.op == TermOp::Add)
      for (size_t i : {0, 1})
        if (t[n.operands[i]].op == TermOp::Constant)
          return t.add(n.operands[1 - i],
                       t.word(uint32_t(t[n.operands[i]].value - 1)));
    return t.subtract(count, t.word(1));
  }
  void findReductions(size_t id, const TermList &at,
                      std::vector<std::pair<size_t, TermList>> &found) {
    const auto &n = program.values()[id];
    switch (n.op) {
    case TensorOp::Matmul:
    case TensorOp::Sum:
    case TensorOp::ReduceMinimum:
    case TensorOp::ReduceMaximum:
      if (std::find(found.begin(), found.end(), std::pair{id, at}) ==
          found.end())
        found.emplace_back(id, at);
      return;
    case TensorOp::Input:
    case TensorOp::Constant:
    case TensorOp::Range:
      return;
    case TensorOp::Transpose:
      return findReductions(n.operands[0], transposed(n, at), found);
    default:
      for (auto operand : n.operands)
        findReductions(operand, within(operand, at), found);
    }
  }
};

// A sum of products of terms, exact while its coefficients are small.
using Polynomial = std::map<TermList, int64_t>;
constexpr int64_t MaxCoefficient = int64_t(1) << 40;
std::optional<Polynomial> polynomial(const Terms &t, Term x) {
  const auto &n = t[x];
  const auto add = [](Polynomial &to, const TermList &term, int64_t by) {
    auto &c = to[term];
    c += by;
    if (!c)
      to.erase(term);
    return std::abs(by) < MaxCoefficient;
  };
  if (n.op == TermOp::Constant)
    return n.value ? Polynomial{{{}, int64_t(n.value)}} : Polynomial{};
  if (n.op != TermOp::Add && n.op != TermOp::Subtract &&
      n.op != TermOp::Multiply)
    return Polynomial{{{x}, 1}};
  auto a = polynomial(t, n.operands[0]);
  const auto b = polynomial(t, n.operands[1]);
  if (!a || !b)
    return {};
  if (n.op != TermOp::Multiply) {
    for (const auto &[term, c] : *b)
      if (!add(*a, term, n.op == TermOp::Add ? c : -c))
        return {};
    return a;
  }
  if (a->size() * b->size() > 1000)
    return {};
  Polynomial result;
  for (const auto &[p, c] : *a)
    for (const auto &[q, d] : *b) {
      auto term = p;
      term.insert(term.end(), q.begin(), q.end());
      std::sort(term.begin(), term.end());
      if (std::abs(c) >= MaxCoefficient / std::abs(d) ||
          !add(result, term, c * d))
        return {};
    }
  return result;
}
Term termOf(Terms &t, const Polynomial &p) {
  auto result = t.word(0);
  for (const auto &[term, c] : p) {
    auto product = t.word(uint32_t(std::abs(c)));
    for (auto factor : term)
      product = t.multiply(product, factor);
    result = c < 0 ? t.subtract(result, product) : t.add(result, product);
  }
  return result;
}

class Proof {
public:
  Proof(const Kernel &kernel, const GeneralCase &c, uint32_t timeoutMs)
      : kernel(kernel), c(c), timeoutMs(timeoutMs), numbers(t) {}
  GeneralResult run() {
    try {
      checkPrograms();
      declare();
      State state{always, always, std::vector<Value>(kernel.variables.size())};
      for (size_t axis = 0; axis < 3; ++axis) {
        // Below the largest count, so that no position in the grid wraps.
        group[axis] = t.symbol(0, Terms::WordMax / kernel.group[axis] - 1);
        local[axis] = t.symbol(0, kernel.group[axis] - 1);
        state.path = t.both(state.path, t.less(group[axis], groups[axis]));
      }
      execute(kernel.body, state);
      for (size_t r = 0; r < c.results.size(); ++r)
        checkCoverage(r);
      return {true};
    } catch (const Open &e) {
      return {false, e.what(), e.places};
    }
  }

private:
  const Kernel &kernel;
  const GeneralCase &c;
  const uint32_t timeoutMs;
  Terms t;
  Numbers numbers;
  std::optional<Definition> definition;
  const Term always = t.boolean(true);

  // Launches.
  std::map<std::string, Term> sizes; // integers
  std::map<std::string, Term> sizeWords;
  std::map<std::pair<Term, bool>, Term> words; // by their exact values
  Term launched = always;                      // what holds for every launch
  std::array<Term, 3> groups{}, group{}, local{};
  TermList lengths, parameters;
  std::vector<TermList> resultShapes;

  struct State {
    // Path is what holds where the thread is. Facts hold everywhere: that the
    // invariants of a loop hold if the thread gets there.
    Term path, facts;
    std::vector<Value> variables;
  };
  struct Counter {
    Term symbol, first;
  };
  struct Store {
    size_t result;
    Term path, facts;
    TermList at; // coordinates
    std::vector<Counter> counters;
    const Place *place;
  };
  std::vector<Store> stores;
  std::vector<Counter> counters; // of the loops around a statement
  std::vector<Term> unknowns;    // values that loops leave

  void checkPrograms() const {
    const auto &first = c.programs.at(0)->values();
    for (const auto *program : c.programs) {
      const auto &values = program->values();
      bool same = values.size() == first.size() &&
                  program->results() == c.programs[0]->results();
      for (size_t i = 0; same && i < first.size(); ++i) {
        const auto &a = first[i], &b = values[i];
        same = a.op == b.op && a.dtype == b.dtype && a.operands == b.operands &&
               a.axis == b.axis && a.literal == b.literal &&
               a.input == b.input && a.shape.size() == b.shape.size() &&
               (a.op != TensorOp::Range || a.shape == b.shape);
      }
      if (!same)
        throw Open("the operations of the program depend on the sizes");
    }
    if (!c.ignoreTiny &&
        std::any_of(first.begin(), first.end(),
                    [](const auto &n) { return n.dtype == TensorDType::F32; }))
      for (const auto &n : first)
        if (n.dtype != TensorDType::F32 ||
            (n.op != TensorOp::Input && n.op != TensorOp::Constant &&
             n.op != TensorOp::Transpose && n.op != TensorOp::Matmul &&
             n.op != TensorOp::Add && n.op != TensorOp::Subtract &&
             n.op != TensorOp::Multiply))
          throw Open("exact f32 proofs for all sizes support only f32 inputs, "
                     "constants, transpose, +, -, * and matmul");
  }
  // A word with this exact value. Equal ones are the same term. Sizes for which
  // there is none have no launch, or no program.
  Term word(const SizeExpression &e, bool isSigned = false) {
    using Kind = SizeExpression::Kind;
    if (e.kind == Kind::Size)
      return sizeWords.at(e.name);
    if (e.kind == Kind::Number && e.number >= (isSigned ? INT32_MIN : 0) &&
        e.number <= UINT32_MAX)
      return t.word(uint32_t(e.number));
    const auto exact = sizeTerm(t, e, sizes, launched);
    const auto [found, isNew] = words.try_emplace({exact, isSigned});
    if (isNew) {
      found->second = t.symbol();
      launched = t.both(launched,
                        t.equal(t.toInteger(found->second, isSigned), exact));
    }
    return found->second;
  }
  void declare() {
    const auto integer = [&](TermOp o, Term a, Term b) {
      return t.integerOperation(o, a, b);
    };
    const auto atMost = [&](Term a, Term b) {
      launched = t.both(launched, t.negate(integer(TermOp::IntegerLess, b, a)));
    };
    for (const auto &[name, range] : c.launches.sizes) {
      sizeWords[name] = t.symbol(range.low, range.high);
      sizes[name] = t.toInteger(sizeWords[name]);
    }
    LaunchIntegers launch;
    auto threads = t.integer(1);
    for (size_t axis = 0; axis < 3; ++axis) {
      const auto size = t.integer(kernel.group[axis]);
      const auto &extent = c.launches.extent[axis];
      if (c.launches.countsThreads) {
        groups[axis] = t.symbol(1, Terms::WordMax / kernel.group[axis]);
        const auto count = t.toInteger(groups[axis]),
                   given = sizeTerm(t, extent, sizes, launched);
        const auto all = integer(TermOp::IntegerMultiply, count, size);
        atMost(t.integer(1), given);
        atMost(given, all);
        atMost(all, integer(TermOp::IntegerAdd, given,
                            t.integer(int64_t(kernel.group[axis]) - 1)));
      } else {
        groups[axis] = word(extent);
        atMost(t.integer(1), t.toInteger(groups[axis]));
      }
      launch.groups[axis] = t.toInteger(groups[axis]);
      threads =
          integer(TermOp::IntegerMultiply, threads,
                  integer(TermOp::IntegerMultiply, launch.groups[axis], size));
      atMost(threads, t.integer(UINT32_MAX));
    }
    for (size_t i = 0; i < kernel.bufferCount(); ++i) {
      const auto &[elements, bytes] = c.launches.buffers[i];
      if (kernel.arrays[i].type.width > 1 ||
          kernel.arrays[i].type.bytes() != bytes)
        throw Open("proofs for all sizes need the types of the program, and " +
                   kernel.arrays[i].name + " has another one");
      lengths.push_back(word(elements));
      launch.lengths.push_back(t.toInteger(lengths.back()));
    }
    for (size_t i = 0; i < kernel.parameters.size(); ++i) {
      const auto type = kernel.parameters[i].type;
      const bool isSigned = type == Type::I32;
      parameters.push_back(type.isFloat()
                               ? t.word(c.parameters[i])
                               : word(c.launches.parameters[i], isSigned));
      launch.parameters.push_back(t.toInteger(parameters.back(), isSigned));
    }
    for (const auto &r : kernel.requirements)
      launched = t.both(launched, condition(t, r.condition, launch));

    std::vector<TermList> arguments;
    const auto extents = [&](const GeneralCase::Shape &shape) {
      TermList result;
      for (const auto &e : shape)
        result.push_back(word(e));
      return result;
    };
    for (const auto &shape : c.argumentShapes)
      arguments.push_back(extents(shape));
    for (const auto &shape : c.resultShapes)
      resultShapes.push_back(extents(shape));
    const auto &program = *c.programs[0];
    for (size_t i = 0; i < c.arguments.size(); ++i)
      if (c.arguments[i])
        checkType(*c.arguments[i], program.argumentType(i));
    definition.emplace(t, numbers, program, c.arguments, arguments,
                       !c.ignoreTiny);
    for (size_t r = 0; r < c.results.size(); ++r) {
      const auto id = program.results()[r];
      checkType(c.results[r], program.values()[id].dtype);
      if (definition->shapeOf(id) != resultShapes[r])
        throw Open("the shape of " + kernel.arrays[c.results[r]].name +
                   " is right for some sizes only");
    }
  }
  void checkType(size_t buffer, TensorDType type) const {
    const auto &array = kernel.arrays[buffer];
    if (array.type != Type{elementOf(type)})
      throw Open("proofs for all sizes need the types of the program, and " +
                 array.name + " has another one");
  }

  // Whether a goal follows from what holds for all launches and the facts.
  bool follows(Term facts, Term goal) {
    const auto open = t.both(t.both(launched, facts), t.negate(goal));
    if (t[open].op == TermOp::Constant)
      return !t[open].value;
    // Kernels that unroll a loop need several equations of a reduction.
    const auto equations = definition->equations(open, 2);
    if (isImpossible(t, t.both(open, equations), timeoutMs))
      return true;
    const auto more = definition->equations(open, 10);
    return more != equations && isImpossible(t, t.both(open, more), timeoutMs);
  }

  // The thread.
  Value unknown(Type type) {
    Value result;
    for (size_t i = 0; i < type.width; ++i) {
      result.push_back(type.element == Element::Bool
                           ? t.condition()
                           : t.symbol(0, largest(type.element)));
      unknowns.push_back(result.back());
    }
    return result;
  }
  void know(State &state, Term path, Term fact) {
    state.facts = t.both(state.facts, t.either(t.negate(path), fact));
  }
  Term single(const Expression &e, State &state, Term path) {
    return evaluate(e, state, path)[0];
  }
  Value evaluate(const Expression &e, State &state, Term path) {
    const auto axis = e.literal;
    const auto global = [&](size_t a) {
      return t.add(t.multiply(group[a], t.word(kernel.group[a])), local[a]);
    };
    switch (e.op) {
    case Op::Literal:
      return {e.type == Type::Bool ? t.boolean(e.literal) : t.word(e.literal)};
    case Op::Variable:
      return state.variables[e.reference];
    case Op::Parameter:
      return {parameters[e.reference]};
    case Op::Length: {
      const auto count = kernel.arrays[e.reference].count;
      return {count ? t.word(count) : lengths[e.reference]};
    }
    case Op::GlobalId:
      return {global(axis)};
    case Op::LocalId:
      return {local[axis]};
    case Op::GroupId:
      return {group[axis]};
    case Op::GroupCount:
      return {groups[axis]};
    case Op::LocalIndex:
      return {
          t.add(t.multiply(t.add(t.multiply(local[2], t.word(kernel.group[1])),
                                 local[1]),
                           t.word(kernel.group[0])),
                local[0])};
    case Op::Load: {
      const auto &array = kernel.arrays[e.reference];
      const auto index = single(e.operands[0], state, path);
      if (array.space != Space::Input || e.type.width > 1)
        return unknown(e.type);
      // The kernel is proven to have no other indices, but its invariants may
      // name any.
      if (!stating)
        know(state, path, t.less(index, lengths[e.reference]));
      return {t.function("in" + std::to_string(e.reference) + "_0", {index},
                         Sort::Word, largest(e.type.element))};
    }
    case Op::Partial: {
      size_t r = 0;
      while (r < c.results.size() && c.results[r] != e.reference)
        ++r;
      if (r == c.results.size())
        throw Open("partial needs an output of the specification", {*place});
      TermList at;
      for (const auto &operand : e.operands)
        at.push_back(single(operand, state, path));
      const auto count = at.back();
      at.pop_back();
      if (at.size() != resultShapes[r].size())
        throw Open("partial needs " + std::to_string(resultShapes[r].size()) +
                       " coordinates for " + kernel.arrays[e.reference].name,
                   {*place});
      const auto [value, type] = definition->partialOf(
          c.programs[0]->results()[r], std::move(at), count);
      if (e.type != Type{type})
        throw Open(std::string("partial results of this program are ") +
                       (type == Element::I32 ? "i32" : "f32") + " numbers",
                   {*place});
      return {value};
    }
    case Op::Select: {
      if (e.operands[0].type.width > 1)
        break;
      const auto condition = single(e.operands[0], state, path);
      auto a = evaluate(e.operands[1], state, t.both(path, condition));
      const auto b =
          evaluate(e.operands[2], state, t.both(path, t.negate(condition)));
      for (size_t i = 0; i < a.size(); ++i)
        a[i] = t.choose(condition, a[i], b[i]);
      return a;
    }
    case Op::And:
    case Op::Or:
      if (e.type == Type::Bool) { // the second operand only if needed
        const auto a = single(e.operands[0], state, path);
        const bool isAnd = e.op == Op::And;
        const auto b =
            single(e.operands[1], state, t.both(path, isAnd ? a : t.negate(a)));
        return {isAnd ? t.both(a, b) : t.either(a, b)};
      }
      break;
    case Op::Vector: {
      Value result;
      for (const auto &operand : e.operands)
        result.push_back(single(operand, state, path));
      result.resize(e.type.width, result[0]);
      return result;
    }
    case Op::Component:
      return {evaluate(e.operands[0], state, path)[e.literal]};
    case Op::Bits:
      return reinterpret(t, e.operands[0].type, e.type,
                         evaluate(e.operands[0], state, path));
    default:
      break;
    }
    std::vector<Value> x;
    for (const auto &operand : e.operands)
      x.push_back(evaluate(operand, state, path));
    if (e.op >= Op::AtomicAdd && e.op <= Op::AtomicMaximum &&
        std::find(c.results.begin(), c.results.end(), e.reference) !=
            c.results.end())
      throw Open("proofs for all sizes do not cover atomic operations on " +
                     kernel.arrays[e.reference].name,
                 {*place});
    if (e.op >= Op::AtomicAdd || e.op == Op::Lane || e.op == Op::LaneCount ||
        e.op == Op::SubgroupId || e.op == Op::Select)
      return unknown(e.type);
    Value result;
    for (size_t i = 0; i < x[0].size(); ++i) {
      TermList operands;
      for (const auto &value : x) // a vector shifts by one count
        operands.push_back(value[value.size() == 1 ? 0 : i]);
      const auto from = e.operands[0].type.element, to = e.type.element;
      const bool isNumber = e.type.isFloat() && from == Element::Bool;
      if (isNumber) { // the only operation from bool to numbers converts
        result.push_back(t.choose(
            operands[0], t.word(arithmetic::apply(e.op, from, to, 1, 0, 0)),
            t.word(0)));
        continue;
      }
      result.push_back(from == Element::Bool
                           ? applyOperation(t, e, operands)
                           : numbers.apply(e.op, from, to, operands));
    }
    return result;
  }

  // Statements.
  const Place *place = nullptr;
  bool stating = false; // whether an expression belongs to an invariant
  static void assigned(const std::vector<Statement> &list,
                       std::set<size_t> &result) {
    for (const auto &s : list) {
      if (s.kind == Statement::Kind::Set)
        result.insert(s.reference);
      assigned(s.body, result);
      assigned(s.otherwise, result);
    }
  }
  void assume(State &state, Term condition) {
    state.path = t.both(state.path, condition);
  }
  void execute(const std::vector<Statement> &list, State &state) {
    using Kind = Statement::Kind;
    for (const auto &s : list) {
      place = &s.place;
      switch (s.kind) {
      case Kind::Let:
      case Kind::Set: {
        auto value = evaluate(s.values[0], state, state.path);
        state.variables[s.reference] = std::move(value);
        break;
      }
      case Kind::Store:
        store(s, state);
        break;
      case Kind::If: {
        const auto condition = single(s.values[0], state, state.path);
        const auto before = state.path;
        auto other = state;
        assume(state, condition);
        assume(other, t.negate(condition));
        execute(s.body, state);
        execute(s.otherwise, other);
        state.path = before;
        state.facts = t.both(state.facts, other.facts);
        for (size_t v = 0; v < state.variables.size(); ++v) {
          auto &a = state.variables[v];
          const auto &b = other.variables[v];
          for (size_t i = 0; i < std::min(a.size(), b.size()); ++i)
            a[i] = t.choose(condition, a[i], b[i]);
        }
        break;
      }
      case Kind::For:
      case Kind::While:
        loop(s, state);
        break;
      case Kind::Array:
      case Kind::GroupBarrier:
      case Kind::StorageBarrier:
        break;
      }
    }
  }
  // All invariants of a loop, with the counter at `i`.
  Term invariants(const Statement &s, State &state, Term i, Term path) {
    auto result = always;
    stating = true;
    const auto counter = state.variables[s.reference];
    for (const auto &invariant : s.invariants) {
      place = &invariant.place;
      if (s.kind == Statement::Kind::For)
        state.variables[s.reference] = {i};
      result = t.both(result, single(invariant.condition, state, path));
    }
    if (s.kind == Statement::Kind::For)
      state.variables[s.reference] = counter;
    stating = false;
    place = &s.place;
    return result;
  }
  void check(const Statement &s, State &state, Term i, Term path,
             const char *when) {
    for (const auto &invariant : s.invariants) {
      auto one = s;
      one.invariants = {invariant};
      const auto goal = invariants(one, state, i, path);
      if (!follows(t.both(state.facts, path), goal))
        throw Open(std::string("cannot show that this invariant holds ") + when,
                   {invariant.place});
    }
  }
  void loop(const Statement &s, State &state) {
    const bool isFor = s.kind == Statement::Kind::For;
    std::set<size_t> changed;
    assigned(s.body, changed);
    assigned(s.otherwise, changed);
    Term first = 0, last = 0, runs = always;
    if (isFor) {
      first = single(s.values[0], state, state.path);
      last = single(s.values[1], state, state.path);
      runs = t.negate(t.lessSigned(last, first));
    }
    check(s, state, first, t.both(state.path, runs), "when the loop begins");

    const auto forget = [&](State &at) {
      for (auto v : changed)
        at.variables[v] = unknown(kernel.variables[v].type);
    };
    const auto test = [&](State &at, bool more) {
      if (isFor)
        return;
      execute(s.otherwise, at);
      place = &s.place;
      const auto condition = single(s.values[0], at, at.path);
      // The kernel is proven to leave every loop that it gets to.
      if (!more)
        know(at, at.path, t.negate(condition));
      assume(at, more ? condition : t.negate(condition));
    };
    // One iteration.
    auto iteration = state;
    forget(iteration);
    const auto i = isFor ? t.symbol() : Term(0);
    if (isFor) {
      iteration.variables[s.reference] = {i};
      assume(iteration, t.negate(t.lessSigned(i, first)));
      assume(iteration, t.negate(t.lessSigned(last, i)));
    }
    const auto holds = invariants(s, iteration, i, iteration.path);
    know(iteration, iteration.path, holds);
    assume(iteration, holds);
    test(iteration, true);
    if (isFor)
      counters.push_back({i, first});
    execute(s.body, iteration);
    if (isFor)
      counters.pop_back();
    check(s, iteration, isFor ? t.add(i, t.word(1)) : i, iteration.path,
          "after an iteration");
    // Facts about loads in the iteration are about unknowns of it only.
    // After the last one, or without any.
    const auto before = state.variables;
    forget(state);
    const auto after = isFor ? t.add(last, t.word(1)) : i;
    const auto ends = t.both(state.path, runs);
    const auto reached = invariants(s, state, after, ends);
    know(state, ends, reached);
    assume(state, t.either(t.negate(runs), reached));
    if (isFor)
      for (auto v : changed)
        for (size_t k = 0;
             k < std::min(before[v].size(), state.variables[v].size()); ++k)
          state.variables[v][k] =
              t.choose(runs, state.variables[v][k], before[v][k]);
    test(state, false);
  }

  // The coordinates of an element, from the index as a sum of multiples of the
  // strides. Their row-major position is the index again.
  std::optional<TermList> coordinates(Term index, const TermList &shape) {
    auto rest = polynomial(t, index);
    if (!rest)
      return {};
    std::vector<Polynomial> parts(shape.size());
    for (const auto &[term, coefficient] : *rest) {
      bool placed = false;
      for (size_t axis = 0; axis < shape.size() && !placed; ++axis) {
        // The stride is a constant times some of the factors.
        int64_t constant = 1;
        auto left = term;
        bool divides = true;
        for (size_t inner = axis + 1; inner < shape.size(); ++inner) {
          const auto &n = t[shape[inner]];
          if (n.op == TermOp::Constant) {
            constant *= int64_t(n.value);
            divides &= constant != 0 && constant < MaxCoefficient;
          } else if (const auto at =
                         std::find(left.begin(), left.end(), shape[inner]);
                     at != left.end())
            left.erase(at);
          else
            divides = false;
          if (!divides)
            break;
        }
        if (!divides || coefficient % constant)
          continue;
        parts[axis][left] += coefficient / constant;
        placed = true;
      }
      if (!placed)
        return {};
    }
    TermList result;
    for (const auto &part : parts)
      result.push_back(termOf(t, part));
    return result;
  }
  void store(const Statement &s, State &state) {
    const auto index = single(s.values[0], state, state.path);
    const auto value = evaluate(s.values[1], state, state.path);
    const auto found =
        std::find(c.results.begin(), c.results.end(), s.reference);
    if (found == c.results.end())
      return; // shared or private memory, which reads as unknown
    know(state, state.path, t.less(index, lengths[s.reference]));
    const auto r = size_t(found - c.results.begin());
    const auto &shape = resultShapes[r];
    const auto name = kernel.arrays[s.reference].name;
    const auto at = coordinates(index, shape);
    if (!at)
      throw Open("cannot find the coordinates of the element of " + name +
                     " that this writes",
                 {s.place});
    auto inside = always;
    for (size_t axis = 0; axis < shape.size(); ++axis)
      inside = t.both(inside, t.less((*at)[axis], shape[axis]));
    const auto facts = t.both(state.facts, state.path);
    if (!follows(facts, inside))
      throw Open("cannot show that the coordinates of the element of " + name +
                     " that this writes are below its extents",
                 {s.place});
    const auto right = definition->element(c.programs[0]->results()[r], *at);
    if (!follows(facts, t.equal(value[0], right)))
      throw Open("cannot show that this writes the right number to " + name +
                     hint(),
                 {s.place});
    stores.push_back({r, state.path, state.facts, *at, counters, &s.place});
  }
  // The first loop that changes something without a statement about it.
  std::string hint() const {
    const Statement *found = nullptr;
    const std::function<void(const std::vector<Statement> &)> look =
        [&](const auto &list) {
          for (const auto &s : list) {
            std::set<size_t> changed;
            if (s.kind == Statement::Kind::For ||
                s.kind == Statement::Kind::While)
              assigned(s.body, changed);
            if (!found && !changed.empty() && s.invariants.empty())
              found = &s;
            look(s.body);
          }
        };
    look(kernel.body);
    return found ? "; the loop at " + found->place.text() + " has no invariant"
                 : "";
  }

  // Every element of a result has a thread, and iterations of loops, that write
  // it. The stores tell which: their coordinates are inverted. A store in a
  // loop with a condition never counts: when the loop ends, all facts about its
  // variables hold, but not the condition, so that this is not proven.
  void checkCoverage(size_t r) {
    const auto &name = kernel.arrays[c.results[r]].name;
    const auto &shape = resultShapes[r];
    TermList wanted;
    auto facts = always;
    for (auto extent : shape) {
      wanted.push_back(t.symbol());
      facts = t.both(facts, t.less(wanted.back(), extent));
    }
    auto written = t.boolean(false);
    std::map<std::map<Term, Term>, std::map<Term, Term>> writers;
    std::vector<Place> places;
    for (const auto &s : stores) {
      if (s.result != r)
        continue;
      places.push_back(*s.place);
      std::map<Term, Term> chosen;
      for (size_t axis = 0; axis < 3; ++axis)
        chosen[group[axis]] = chosen[local[axis]] = t.word(0);
      for (const auto &counter : s.counters)
        chosen[counter.symbol] = counter.first;
      for (size_t axis = 0; axis < shape.size(); ++axis) {
        std::vector<Term> own;
        for (const auto &[symbol, _] : chosen)
          if (t[symbol].op == TermOp::Symbol && occurs(symbol, s.at[axis]))
            own.push_back(symbol);
        if (own.empty())
          continue;
        // What does not depend on them moves to the other side.
        auto index = s.at[axis], element = wanted[axis];
        if (auto sum = polynomial(t, index)) {
          Polynomial rest;
          std::erase_if(*sum, [&](const auto &part) {
            const auto depends = [&](Term factor) {
              return std::any_of(own.begin(), own.end(), [&](Term symbol) {
                return occurs(symbol, factor);
              });
            };
            if (std::any_of(part.first.begin(), part.first.end(), depends))
              return false;
            rest.insert(part);
            return true;
          });
          index = termOf(t, *sum);
          element = t.subtract(element, termOf(t, rest));
        }
        for (const auto &[symbol, value] :
             invert(t, index, own, own, element, true))
          chosen[symbol] = value;
      }
      // The first value of a counter may depend on the thread.
      for (auto &[_, value] : chosen)
        value = t.replace(value, chosen);
      // Values that loops leave are others for other threads.
      auto [writer, isNew] = writers.try_emplace(chosen);
      if (isNew)
        for (auto x : unknowns) {
          const auto n = t[x];
          writer->second[x] =
              n.sort == Sort::Bool ? t.condition() : t.symbol(n.low, n.high);
        }
      auto all = writer->second;
      all.insert(chosen.begin(), chosen.end());
      // The choice is a guess. Facts and paths are about threads that exist.
      auto exists = always;
      for (const auto &[symbol, value] : chosen)
        if (t[symbol].op == TermOp::Symbol) {
          const auto low = t.word(uint32_t(t[symbol].low)),
                     high = t.word(uint32_t(t[symbol].high));
          exists = t.both(exists, t.both(t.negate(t.less(value, low)),
                                         t.negate(t.less(high, value))));
        }
      facts =
          t.both(facts, t.either(t.negate(exists), t.replace(s.facts, all)));
      auto reached = t.both(exists, t.replace(s.path, all));
      for (size_t axis = 0; axis < shape.size(); ++axis)
        reached =
            t.both(reached, t.equal(t.replace(s.at[axis], all), wanted[axis]));
      written = t.either(written, reached);
    }
    if (places.empty())
      throw Open("nothing is written to " + name);
    if (!follows(facts, written))
      throw Open("cannot show that every element of " + name + " is written",
                 places);
  }
  bool occurs(Term symbol, Term in) const {
    std::vector<Term> open{in};
    std::set<Term> seen;
    while (!open.empty()) {
      const auto at = open.back();
      open.pop_back();
      if (at == symbol)
        return true;
      if (seen.insert(at).second)
        open.insert(open.end(), t[at].operands.begin(), t[at].operands.end());
    }
    return false;
  }
};
} // namespace
GeneralResult verifyGeneralResult(const Kernel &kernel, const GeneralCase &c,
                                  uint32_t timeoutMs) {
  if (c.programs.empty() || c.results.size() != c.resultShapes.size() ||
      c.results.size() != c.programs[0]->results().size() ||
      c.arguments.size() != c.programs[0]->arguments().size() ||
      c.arguments.size() != c.argumentShapes.size() ||
      c.launches.buffers.size() != kernel.bufferCount() ||
      c.launches.parameters.size() != kernel.parameters.size() ||
      c.parameters.size() != kernel.parameters.size())
    throw std::invalid_argument("the launches do not fit the kernel");
  return Proof(kernel, c, timeoutMs).run();
}
} // namespace sconeml::equality
