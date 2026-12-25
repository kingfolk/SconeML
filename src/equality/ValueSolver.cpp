#include "src/equality/ValueSolver.h"
#include "src/kernel/KernelTerms.h"
#include "src/kernel/Solver.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <exception>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
namespace sconeml::equality {
namespace {
using namespace kernel;
using kernel::smt::Term;
constexpr uint32_t Sign = 0x80000000, Magnitude = 0x7fffffff,
                   LeastNormal = 0x00800000, Infinity = 0x7f800000;
constexpr size_t MaxNodes = 1500, MaxQuestions = 256;

// A pair and all that it consists of, in an order that depends only on its
// form. Of inputs and unknown values only the position matters.
struct Question {
  std::vector<ValueNode> nodes; // operands are positions, from 1
  uint32_t a = 0, b = 0;
  Element element;
  std::vector<uint32_t> key() const {
    std::vector<uint32_t> result{a, b, uint32_t(element)};
    for (const auto &n : nodes)
      result.insert(result.end(),
                    {uint32_t(n.op) | uint32_t(n.element) << 8 |
                         uint32_t(n.to) << 16 | uint32_t(n.normal) << 24 |
                         uint32_t(n.positive) << 25,
                     n.literal, n.operands[0], n.operands[1], n.operands[2]});
    return result;
  }
};
// Nothing if it is too large.
std::optional<Question> extract(const Values &values, const ValuePair &pair) {
  Question q;
  q.element = pair.element;
  std::unordered_map<ValueId, uint32_t> position{{0, 0}};
  for (auto root : {pair.a, pair.b}) {
    // Operands come first.
    std::vector<ValueId> open{root};
    while (!open.empty()) {
      const auto v = open.back();
      if (position.contains(v)) {
        open.pop_back();
        continue;
      }
      auto n = values[v];
      bool ready = true;
      for (auto operand : n.operands)
        if (!position.contains(operand)) {
          open.push_back(operand);
          ready = false;
        }
      if (!ready)
        continue;
      open.pop_back();
      for (auto &operand : n.operands)
        operand = position.at(operand);
      if (n.op == ValueOp::Input || n.op == ValueOp::Unknown)
        n.literal = 0;
      q.nodes.push_back(n);
      if (q.nodes.size() > MaxNodes)
        return {};
      position[v] = uint32_t(q.nodes.size());
    }
  }
  q.a = position.at(pair.a), q.b = position.at(pair.b);
  return q;
}

class Formula {
public:
  explicit Formula(const Question &q) : q(q) {
    terms.push_back(t.word(0));
    for (const auto &n : q.nodes)
      terms.push_back(translate(n));
    const auto a = terms[q.a], b = terms[q.b];
    auto equal = t.equal(a, b);
    if (q.element == Element::F32)
      equal = t.either(equal, t.both(isNaN(a), isNaN(b)));
    if (q.element == Element::F16)
      equal = t.either(equal, t.both(isHalfNaN(a), isHalfNaN(b)));
    wrong = t.negate(equal);
  }
  std::string script() {
    const smt::Script script(t, smt::Encoding::Bits, std::array{wrong});
    return script.text() + "(assert " + script.name(wrong) + ")\n(check-sat)\n";
  }

private:
  const Question &q;
  smt::Terms t;
  std::vector<Term> terms;
  Term wrong = 0;
  // Whether the device flushes subnormal f32 numbers.
  std::optional<Term> flushes;

  Term masked(Term x, uint32_t mask) { return t.bitAnd(x, t.word(mask)); }
  Term isNaN(Term x) { return t.less(t.word(Infinity), masked(x, Magnitude)); }
  Term isHalfNaN(Term x) { return t.less(t.word(0x7c00), masked(x, 0x7fff)); }
  Term isTiny(Term x) { // or zero
    return t.less(masked(x, Magnitude), t.word(LeastNormal));
  }
  Term flushed(Term x) { return t.choose(isTiny(x), masked(x, Sign), x); }
  Term boolean(Term condition) {
    return t.choose(condition, t.word(1), t.word(0));
  }
  Term holds(Term x) { return t.negate(t.equal(x, t.word(0))); }
  // An operand or a result of a device operation.
  Term onDevice(Term x, bool normal) {
    if (normal)
      return x;
    if (!flushes)
      flushes = t.condition();
    return t.choose(*flushes, flushed(x), x);
  }
  // Orders numbers that are not NaN as they are, with equal zeros.
  Term order(Term x) {
    const auto size = masked(x, Magnitude), zero = t.word(Sign);
    return t.choose(t.less(x, zero), t.add(zero, size), t.subtract(zero, size));
  }
  // Of a function, what is known about its result.
  Term result(const ValueNode &n, Term x) {
    if (n.op == ValueOp::Convert ? n.to != Element::F32
                                 : n.element != Element::F32)
      return x;
    if (n.normal)
      x = flushed(x);
    if (n.positive)
      x = t.choose(t.equal(x, t.word(Sign)), t.word(0), x);
    return x;
  }
  Term unknown(const ValueNode &n, const char *name) {
    std::vector<Term> operands;
    auto invalid = t.boolean(false);
    const bool isReal = n.element == Element::F32;
    for (auto operand : n.operands)
      if (operand) {
        operands.push_back(terms[operand]);
        if (isReal)
          invalid = t.either(invalid, isNaN(terms[operand]));
      }
    if (n.op == ValueOp::Add || n.op == ValueOp::Multiply ||
        n.op == ValueOp::FlushProduct || n.op == ValueOp::FusedMultiplyAdd)
      if (operands[1] < operands[0])
        std::swap(operands[0], operands[1]);
    const bool half =
        (n.op == ValueOp::Convert ? n.to : n.element) == Element::F16;
    const auto x = result(
        n, t.function(std::string(name) + std::to_string(int(n.element)) +
                          std::to_string(int(n.to)),
                      operands, smt::Sort::Word, half ? 0xffff : 0xffffffff));
    if (n.op == ValueOp::Convert && !isReal)
      return x;
    if (n.op == ValueOp::Convert && n.to != Element::F16)
      return t.choose(invalid, t.word(0), x); // an integer
    return t.choose(invalid, t.word(half ? 0x7e00 : 0x7fc00000), x);
  }
  Term translate(const ValueNode &n) {
    const auto a = terms[n.operands[0]], b = terms[n.operands[1]],
               c = terms[n.operands[2]];
    const bool isReal = n.element == Element::F32,
               isSigned = n.element == Element::I32;
    const auto real = [&](size_t i) {
      const auto operand = n.operands[i];
      return onDevice(terms[operand], q.nodes[operand - 1].normal);
    };
    const auto compare = [&](bool orEqual) {
      const auto x = real(0), y = real(1);
      const auto valid = t.negate(t.either(isNaN(x), isNaN(y)));
      return t.both(valid, orEqual ? t.negate(t.less(order(y), order(x)))
                                   : t.less(order(x), order(y)));
    };
    const auto less = [&](Term x, Term y) {
      return isSigned ? t.lessSigned(x, y) : t.less(x, y);
    };
    switch (n.op) {
    case ValueOp::Constant:
      return t.word(n.literal);
    case ValueOp::Input: {
      const auto x =
          t.symbol(0, n.element == Element::F16 ? 0xffff : 0xffffffff);
      return isReal && n.normal ? flushed(x) : x;
    }
    case ValueOp::Unknown:
      return t.symbol();
    case ValueOp::Add:
      return isReal ? unknown(n, "add") : t.add(a, b);
    case ValueOp::Multiply:
      return isReal ? unknown(n, "mul") : t.multiply(a, b);
    case ValueOp::Divide:
      return isReal     ? unknown(n, "div")
             : isSigned ? t.divideSigned(a, b)
                        : t.divide(a, b);
    case ValueOp::Remainder:
      return isSigned ? t.remainderSigned(a, b) : t.remainder(a, b);
    case ValueOp::Minimum:
    case ValueOp::Maximum: {
      const bool maximum = n.op == ValueOp::Maximum;
      if (!isReal)
        return t.choose(maximum ? less(a, b) : less(b, a), b, a);
      const auto x = real(0), y = real(1);
      const auto first = maximum ? order(x) : order(y),
                 second = maximum ? order(y) : order(x);
      const auto other =
          t.both(t.negate(t.either(isNaN(x), isNaN(y))), t.less(first, second));
      return onDevice(t.choose(other, b, a), false);
    }
    case ValueOp::And:
      return t.bitAnd(a, b);
    case ValueOp::Or:
      return t.bitOr(a, b);
    case ValueOp::Xor:
      return t.bitXor(a, b);
    case ValueOp::ShiftLeft:
      return t.shiftLeft(a, b);
    case ValueOp::ShiftRight:
      return isSigned ? t.shiftRightSigned(a, b) : t.shiftRight(a, b);
    case ValueOp::Less:
      return boolean(isReal ? compare(false) : less(a, b));
    case ValueOp::LessEqual:
      return boolean(compare(true));
    case ValueOp::Equal: {
      if (!isReal)
        return boolean(t.equal(a, b));
      const auto x = real(0), y = real(1);
      return boolean(t.both(t.negate(t.either(isNaN(x), isNaN(y))),
                            t.equal(order(x), order(y))));
    }
    case ValueOp::Select:
      return t.choose(holds(a), b, c);
    case ValueOp::Convert:
      return unknown(n, "convert");
    case ValueOp::FusedMultiplyAdd:
      return unknown(n, "fma");
    case ValueOp::SquareRoot:
      return unknown(n, "sqrt");
    case ValueOp::Exponential:
      return unknown(n, "exp");
    case ValueOp::Logarithm:
      return unknown(n, "log");
    case ValueOp::HyperbolicTangent:
      return unknown(n, "tanh");
    case ValueOp::Floor:
      return unknown(n, "floor");
    case ValueOp::Negate:
      return t.bitXor(real(0), t.word(Sign));
    case ValueOp::Absolute:
      return masked(real(0), Magnitude);
    case ValueOp::Flush:
      return flushed(a);
    case ValueOp::Positive:
      return t.choose(isTiny(a), t.word(0), a);
    case ValueOp::FlushProduct:
      return unknown(n, "product");
    case ValueOp::FlushQuotient:
      return unknown(n, "quotient");
    }
    throw std::logic_error("unknown value");
  }
};
} // namespace
std::vector<bool> proveEqual(const Values &values,
                             std::span<const ValuePair> pairs,
                             uint32_t timeoutMs) {
  std::vector<Question> questions;
  std::map<std::vector<uint32_t>, size_t> known;
  std::vector<std::optional<size_t>> of(pairs.size());
  for (size_t i = 0; i < pairs.size(); ++i)
    if (auto q = extract(values, pairs[i])) {
      const auto [found, isNew] = known.try_emplace(q->key(), questions.size());
      if (isNew && questions.size() == MaxQuestions) {
        known.erase(found);
        continue;
      }
      if (isNew)
        questions.push_back(std::move(*q));
      of[i] = found->second;
    }
  // A failure of the solver, such as its absence, reaches the caller.
  std::vector<uint8_t> proven(questions.size());
  std::vector<std::exception_ptr> errors(questions.size());
  std::atomic<size_t> next = 0;
  const auto work = [&] {
    for (size_t i; (i = next++) < questions.size();)
      try {
        const auto answer =
            smt::solve(Formula(questions[i]).script(), timeoutMs);
        proven[i] = answer.starts_with("unsat");
      } catch (...) {
        errors[i] = std::current_exception();
      }
  };
  std::vector<std::thread> threads;
  for (size_t i = 1; i < std::min<size_t>(questions.size(), 8); ++i)
    threads.emplace_back(work);
  work();
  for (auto &thread : threads)
    thread.join();
  for (const auto &error : errors)
    if (error)
      std::rethrow_exception(error);
  std::vector<bool> result;
  for (const auto &question : of)
    result.push_back(question && proven[*question]);
  return result;
}
} // namespace sconeml::equality
