#include "src/kernel/KernelLaunches.h"
#include "src/kernel/KernelConditions.h"
#include "src/kernel/KernelRuntime.h"
#include <algorithm>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
namespace sconeml::kernel {
using Kind = SizeExpression::Kind;
using Sizes = std::map<std::string, int64_t>;

int64_t SizeExpression::value(const Sizes &sizes) const {
  if (kind == Kind::Number)
    return number;
  if (kind == Kind::Size) {
    const auto found = sizes.find(name);
    if (found == sizes.end())
      throw std::invalid_argument("no size " + name);
    return found->second;
  }
  const auto a = operands[0].value(sizes), b = operands[1].value(sizes);
  if (kind == Kind::Divide || kind == Kind::Remainder) {
    if (b <= 0)
      throw std::invalid_argument("division by " + std::to_string(b));
    const auto rest = a % b < 0 ? a % b + b : a % b;
    // The quotient toward zero is one too large if a is negative.
    return kind == Kind::Remainder ? rest : a / b - (a % b < 0);
  }
  int64_t result = 0;
  if (kind == Kind::Add        ? __builtin_add_overflow(a, b, &result)
      : kind == Kind::Subtract ? __builtin_sub_overflow(a, b, &result)
                               : __builtin_mul_overflow(a, b, &result))
    throw std::invalid_argument("too large");
  return result;
}

using namespace smt;
Term smt::sizeTerm(Terms &t, const SizeExpression &e,
                   const std::map<std::string, Term> &sizes, Term &exists) {
  const auto op = [&](TermOp o, Term x, Term y) {
    return t.integerOperation(o, x, y);
  };
  if (e.kind == Kind::Number)
    return t.integer(e.number);
  if (e.kind == Kind::Size)
    return sizes.at(e.name);
  const auto a = sizeTerm(t, e.operands[0], sizes, exists),
             b = sizeTerm(t, e.operands[1], sizes, exists);
  switch (e.kind) {
  case Kind::Add:
    return op(TermOp::IntegerAdd, a, b);
  case Kind::Subtract:
    return op(TermOp::IntegerSubtract, a, b);
  case Kind::Multiply:
    return op(TermOp::IntegerMultiply, a, b);
  default:
    break;
  }
  exists = t.both(exists, op(TermOp::IntegerLess, t.integer(0), b));
  // Terms divide toward zero.
  const auto rest = op(TermOp::IntegerRemainder, a, b);
  const auto below = op(TermOp::IntegerLess, rest, t.integer(0));
  if (e.kind == Kind::Remainder)
    return t.choose(below, op(TermOp::IntegerAdd, rest, b), rest);
  const auto quotient = op(TermOp::IntegerDivide, a, b);
  return t.choose(below, op(TermOp::IntegerSubtract, quotient, t.integer(1)),
                  quotient);
}

namespace {
class Family {
public:
  Family(const Kernel &kernel, const LaunchFamily &family, uint32_t timeoutMs)
      : kernel(kernel), family(family), timeoutMs(timeoutMs) {}
  LaunchVerification run(bool tries) {
    // An error is easier to understand than an open question, and small sizes
    // than large ones.
    const bool isAll = tries && areFew();
    if (const auto failing = isAll   ? searchAll()
                             : tries ? search()
                                     : std::nullopt)
      return refute(*failing);
    LaunchVerification result;
    if (isAll) {
      result.verdict = Verdict::Proven;
      return result;
    }
    declare();
    for (auto fact : partial)
      if (!never(fact)) {
        result.message = "it is open whether all buffers hold whole elements";
        return result;
      }
    for (const auto &r : kernel.requirements)
      if (!holds(r.condition)) {
        result.message = "it is open whether all launches meet this "
                         "requirement";
        result.places = {r.place};
        return result;
      }
    result.verdict = Verdict::Proven;
    return result;
  }

private:
  const Kernel &kernel;
  const LaunchFamily &family;
  const uint32_t timeoutMs;
  Terms t;
  std::map<std::string, Term> sizes;
  LaunchIntegers launch;
  Term exists = 0;           // what holds for the launches that count
  std::vector<Term> partial; // buffers that do not hold whole elements

  Term op(TermOp o, Term a, Term b) { return t.integerOperation(o, a, b); }
  void between(Term x, int64_t low, int64_t high) {
    exists =
        t.both(exists, t.negate(op(TermOp::IntegerLess, x, t.integer(low))));
    exists =
        t.both(exists, t.negate(op(TermOp::IntegerLess, t.integer(high), x)));
  }
  Term term(const SizeExpression &e) { return sizeTerm(t, e, sizes, exists); }
  void declare() {
    exists = t.boolean(true);
    for (const auto &[name, range] : family.sizes)
      sizes[name] = t.toInteger(t.symbol(range.low, range.high));
    auto threads = t.integer(1);
    for (size_t axis = 0; axis < 3; ++axis) {
      const auto group = t.integer(kernel.group[axis]);
      auto groups = term(family.extent[axis]);
      if (family.countsThreads)
        groups = op(TermOp::IntegerDivide,
                    op(TermOp::IntegerAdd, groups,
                       t.integer(int64_t(kernel.group[axis]) - 1)),
                    group);
      between(groups, 1, UINT32_MAX);
      launch.groups[axis] = groups;
      threads = op(TermOp::IntegerMultiply, threads,
                   op(TermOp::IntegerMultiply, groups, group));
      between(threads, 1, UINT32_MAX);
    }
    for (size_t i = 0; i < family.buffers.size(); ++i) {
      const auto &buffer = family.buffers[i];
      auto length = term(buffer.elements);
      between(length, 0, UINT32_MAX);
      if (const auto own = kernel.arrays[i].type.bytes(); own != buffer.bytes) {
        const auto bytes =
            op(TermOp::IntegerMultiply, length, t.integer(buffer.bytes));
        length = op(TermOp::IntegerDivide, bytes, t.integer(int64_t(own)));
        partial.push_back(t.negate(t.equal(
            op(TermOp::IntegerRemainder, bytes, t.integer(int64_t(own))),
            t.integer(0))));
        between(length, 0, UINT32_MAX);
      }
      launch.lengths.push_back(length);
    }
    for (size_t i = 0; i < kernel.parameters.size(); ++i) {
      const auto type = kernel.parameters[i].type;
      launch.parameters.push_back(type.isInteger() ? term(family.parameters[i])
                                                   : t.integer(0));
      if (type.isInteger())
        between(launch.parameters.back(), type == Type::I32 ? INT32_MIN : 0,
                type == Type::I32 ? int64_t(INT32_MAX) : int64_t(UINT32_MAX));
    }
  }
  bool holds(const Expression &e) {
    if (e.op == Op::And)
      return holds(e.operands[0]) && holds(e.operands[1]);
    return never(t.negate(condition(t, e, launch)));
  }
  bool never(Term fact) {
    const auto launched = t.both(exists, fact);
    if (t[launched].op == TermOp::Constant)
      return !t[launched].value;
    return isImpossible(t, launched, timeoutMs);
  }

  // What the kernel says about a launch: nothing if it accepts it or if there
  // is no such launch.
  std::optional<std::string> rejection(const Sizes &at) const {
    KernelLaunchSizes s;
    std::vector<uint32_t> lengths, parameters;
    bool whole = true;
    try {
      const auto number = [&](const SizeExpression &e, int64_t low,
                              int64_t high) {
        const auto value = e.value(at);
        if (value < low || value > high)
          throw std::invalid_argument("");
        return uint32_t(value);
      };
      uint64_t threads = 1;
      for (size_t axis = 0; axis < 3; ++axis) {
        const uint64_t group = kernel.group[axis];
        const uint64_t extent = number(family.extent[axis], 1, UINT32_MAX);
        const auto groups =
            family.countsThreads ? (extent + group - 1) / group : extent;
        if (groups * group > UINT32_MAX / threads)
          return {};
        threads *= groups * group;
        s.groups[axis] = uint32_t(groups);
      }
      for (size_t i = 0; i < family.buffers.size(); ++i) {
        const auto &[elements, size] = family.buffers[i];
        const auto bytes = uint64_t(number(elements, 0, UINT32_MAX)) * size;
        const auto own = kernel.arrays[i].type.bytes();
        if (bytes / own > UINT32_MAX)
          return {};
        whole &= bytes % own == 0;
        lengths.push_back(uint32_t(bytes / own));
      }
      for (size_t i = 0; i < kernel.parameters.size(); ++i) {
        const auto type = kernel.parameters[i].type;
        parameters.push_back(
            !type.isInteger() ? 0
            : type == Type::I32
                ? number(family.parameters[i], INT32_MIN, INT32_MAX)
                : number(family.parameters[i], 0, UINT32_MAX));
      }
    } catch (const std::invalid_argument &) {
      return {};
    }
    if (!whole)
      return "a buffer does not hold whole elements of the kernel";
    s.lengths = lengths, s.parameters = parameters;
    try {
      validateKernelLaunch(kernel, s);
    } catch (const std::invalid_argument &e) {
      return e.what();
    }
    return {};
  }
  static void literals(const Expression &e, std::set<int64_t> &found) {
    if (e.op == Op::Literal && e.type != Type::Bool)
      found.insert(e.type == Type::I32 ? int32_t(e.literal)
                                       : int64_t(e.literal));
    for (const auto &operand : e.operands)
      literals(operand, found);
  }
  static constexpr uint64_t Trials = 20000;
  bool areFew() const {
    uint64_t count = 1;
    for (const auto &[_, range] : family.sizes)
      if ((count *= uint64_t(range.high) - range.low + 1) > Trials)
        return false;
    return true;
  }
  // The first ones that the kernel rejects.
  std::optional<Sizes> searchAll() const {
    Sizes at;
    for (const auto &[name, range] : family.sizes)
      at[name] = range.low;
    while (true) {
      if (rejection(at))
        return at;
      auto next = family.sizes.rbegin();
      for (; next != family.sizes.rend(); ++next) {
        if (at[next->first] < next->second.high) {
          ++at[next->first];
          break;
        }
        at[next->first] = next->second.low;
      }
      if (next == family.sizes.rend())
        return {};
    }
  }
  std::optional<Sizes> search() const {
    std::set<int64_t> known;
    for (const auto &r : kernel.requirements)
      literals(r.condition, known);
    for (int bit = 0; bit < 32; ++bit)
      known.insert(int64_t(1) << bit);
    std::vector<std::vector<int64_t>> choices;
    for (const auto &[_, range] : family.sizes) {
      std::set<int64_t> own{range.low, range.high};
      for (auto x : known)
        for (auto near : {x - 1, x, x + 1})
          if (near >= range.low && near <= range.high)
            own.insert(near);
      choices.emplace_back(own.begin(), own.end());
    }
    std::mt19937 random(1);
    for (size_t trial = 0; trial < Trials; ++trial) {
      Sizes at;
      size_t i = 0, rest = trial;
      for (const auto &[name, range] : family.sizes) {
        const auto &own = choices[i++];
        // First all low and high ones.
        if (trial < 64) {
          at[name] = rest & 1 ? range.high : range.low;
          rest >>= 1;
        } else if (random() % 4)
          at[name] = own[random() % own.size()];
        else
          at[name] = range.low + int64_t((uint64_t(range.high) - range.low) >>
                                         random() % 32);
      }
      if (rejection(at))
        return smaller(at);
    }
    return {};
  }
  // Smaller sizes that the kernel still rejects: the least ones first, then by
  // smaller and smaller steps.
  Sizes smaller(Sizes at) const {
    constexpr int64_t Least = 64;
    const auto reduce = [&](const std::string &name, int64_t low) {
      const auto accept = [&](int64_t value) {
        auto next = at;
        next[name] = value;
        if (value >= at[name] || !rejection(next))
          return false;
        at = std::move(next);
        return true;
      };
      for (int64_t value = low; value < std::min(at[name], low + Least);
           ++value)
        if (accept(value))
          return true;
      for (int64_t step = at[name] - low; step > 0; step /= 2)
        if (accept(at[name] - step))
          return true;
      return false;
    };
    for (bool changed = true; changed;) {
      changed = false;
      for (const auto &[name, range] : family.sizes)
        while (reduce(name, range.low))
          changed = true;
    }
    return at;
  }
  LaunchVerification refute(const Sizes &at) const {
    LaunchVerification result{Verdict::Refuted, *rejection(at), {}, at};
    for (const auto &r : kernel.requirements)
      if (result.message.find(" " + r.place.text() + ": ") !=
          std::string::npos) {
        result.places = {r.place};
        break;
      }
    return result;
  }
};
} // namespace
LaunchVerification verifyKernelLaunches(const Kernel &kernel,
                                        const LaunchFamily &family,
                                        uint32_t timeoutMs, bool tries) {
  if (family.buffers.size() != kernel.bufferCount() ||
      family.parameters.size() != kernel.parameters.size())
    throw std::invalid_argument("a family of launches needs the length of "
                                "each buffer and each parameter");
  return Family(kernel, family, timeoutMs).run(tries);
}
} // namespace sconeml::kernel
