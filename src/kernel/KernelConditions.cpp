#include "src/kernel/KernelConditions.h"
#include "src/kernel/Solver.h"
#include <algorithm>
#include <stdexcept>
namespace sconeml::kernel::smt {
Term condition(Terms &t, const Expression &e, const LaunchIntegers &launch) {
  switch (e.op) {
  case Op::Literal:
    return e.type == Type::Bool
               ? t.boolean(e.literal)
               : t.toInteger(t.word(e.literal), e.type == Type::I32);
  case Op::Parameter:
    return launch.parameters[e.reference];
  case Op::Length:
    return launch.lengths[e.reference];
  case Op::GroupCount:
    return launch.groups[e.literal];
  default:
    break;
  }
  const auto a = condition(t, e.operands[0], launch);
  const auto b =
      e.operands.size() > 1 ? condition(t, e.operands[1], launch) : a;
  const auto less = [&](Term x, Term y) {
    return t.integerOperation(TermOp::IntegerLess, x, y);
  };
  const auto zero = [&] { return t.integer(0); };
  switch (e.op) {
  case Op::Add:
    return t.integerOperation(TermOp::IntegerAdd, a, b);
  case Op::Subtract:
    return t.integerOperation(TermOp::IntegerSubtract, a, b);
  case Op::Multiply:
    return t.integerOperation(TermOp::IntegerMultiply, a, b);
  case Op::Divide:
    return t.integerOperation(TermOp::IntegerDivide, a, b);
  case Op::Remainder:
    return t.integerOperation(TermOp::IntegerRemainder, a, b);
  case Op::Negate:
    return t.integerOperation(TermOp::IntegerSubtract, zero(), a);
  case Op::Absolute:
    return t.choose(less(a, zero()),
                    t.integerOperation(TermOp::IntegerSubtract, zero(), a), a);
  case Op::Minimum:
  case Op::OrderedMinimum:
    return t.choose(less(b, a), b, a);
  case Op::Maximum:
  case Op::OrderedMaximum:
    return t.choose(less(a, b), b, a);
  case Op::Less:
    return less(a, b);
  case Op::LessEqual:
    return t.negate(less(b, a));
  case Op::Equal:
    return t.equal(a, b);
  case Op::NotEqual:
    return t.negate(t.equal(a, b));
  case Op::And:
    return t.both(a, b);
  case Op::Or:
    return t.either(a, b);
  case Op::Not:
    return t.negate(a);
  default:
    throw std::logic_error("unexpected operation in a requirement");
  }
}

std::vector<std::string> answers(const std::string &output) {
  std::vector<std::string> result;
  for (size_t at = 0; at < output.size();) {
    const auto end = std::min(output.find('\n', at), output.size());
    const auto line = output.substr(at, end - at);
    if (line == "sat" || line == "unsat" || line == "unknown" ||
        line == "timeout")
      result.push_back(line);
    else if (line.starts_with("(error"))
      throw std::runtime_error("kernel verification: the solver reports " +
                               line);
    at = end + 1;
  }
  return result;
}
bool isImpossible(const Terms &t, Term fact, uint32_t timeoutMs) {
  const Script script(t, Encoding::Linear, std::array{fact});
  const auto results = answers(
      solve(script.text() + "(assert " + script.name(fact) + ")\n(check-sat)\n",
            timeoutMs));
  return !results.empty() && results[0] == "unsat";
}
} // namespace sconeml::kernel::smt
