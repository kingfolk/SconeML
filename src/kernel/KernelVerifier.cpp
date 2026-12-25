// Proves that kernels have no data races, no outer indices, no reads of
// undefined shared memory and no endless loops, for all launches.
//
// Races concern two threads, so it suffices to follow two arbitrary ones
// symbolically. The parser guarantees that all threads of a group pass the same
// barriers, which divide an execution into intervals. Three cases cover every
// pair of accesses that no barrier orders:
//
//   Shared   shared arrays, two threads of one group, between any barriers
//   Device   buffers, two threads of one group, between storage barriers
//   Foreign  buffers, two threads of different groups, at any time
//
// Loops are summarized by one arbitrary iteration, in which everything that the
// loop assigns is unknown. If the barriers of the case cut the loop, both
// threads are in the same iteration, or on two sides of a barrier-free way from
// one iteration to a later one. Otherwise their iterations are independent.
//
// A read of shared memory needs an earlier write of the same element, by the
// thread itself or, with a barrier in between, by any thread of the group.
// Which one it was is guessed from the index of the write, whose inverse is
// easy to find if it is linear. The solver checks the guess, so that a wrong
// one proves nothing. A loop ends if some number gets smaller in every
// iteration. The candidates are the distances between what its condition
// compares.
//
// Memory that kernels write holds unknown values. So a proof covers all
// contents, but an error that the solver finds may not exist. It counts only if
// the interpreter reports it on the launch that the solver proposes.
#include "src/kernel/KernelVerifier.h"
#include "src/kernel/KernelRuntime.h"
#include "src/kernel/KernelTerms.h"
#include "src/kernel/Solver.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <functional>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <thread>
namespace sconeml::kernel {
namespace {
using namespace smt;
using Kind = Statement::Kind;
using Value = std::vector<Term>;     // per component; numbers as their bits
using Threads = std::array<Term, 2>; // one term for each of the two threads
enum class Case : uint8_t { Shared, Device, Foreign };
using Property = KernelProperty;
constexpr size_t Properties = 4;
constexpr size_t MaxObligations = 20000;

struct Access {
  enum Kind : uint8_t { Read, Write, Atomic } kind;
  size_t id, array;
  const Place *place;
  Threads path, index; // whether and where the thread accesses the array
};
// A formula that no launch may satisfy.
struct Obligation {
  Term formula;
  Property property;
  size_t group; // obligations that are tried together first
  std::string text;
  std::vector<const Place *> places;
  Term replayable = 0; // what helps the interpreter to follow a launch
  // Of a loop, which needs a proof of only one of its obligations: its number,
  // and launches in which it may stand still, for a refutation.
  size_t loop = 0;
  std::vector<Term> suspects{};
};
// A write of a shared array that may define an element for later reads.
struct Write {
  struct Choice { // a counter of a loop that has ended, for both threads
    Threads symbol;
  };
  size_t array;
  Threads path, index;
  Threads facts;        // what holds for the unknowns in them
  bool visible = false; // to the other threads of the group, after a barrier
  std::vector<Choice> choices{};
};
// What a launch chooses, equal in all cases.
struct Launch {
  std::array<Term, 3> groups;
  std::vector<Term> lengths, parameters;
  Term laneCount;
};

// Whether some expression has a property.
template <class F> bool any(const Expression &e, const F &f) {
  return f(e) || std::any_of(e.operands.begin(), e.operands.end(),
                             [&](const auto &x) { return any(x, f); });
}
template <class F> bool any(const std::vector<Statement> &list, const F &f) {
  return std::any_of(list.begin(), list.end(), [&](const auto &s) {
    return std::any_of(s.values.begin(), s.values.end(),
                       [&](const auto &e) { return any(e, f); }) ||
           any(s.body, f) || any(s.otherwise, f);
  });
}

class Execution {
public:
  Execution(const Kernel &kernel, Terms &terms, const Launch &launch, Case kind,
            std::vector<Obligation> &obligations)
      : kernel(kernel), t(terms), launch(launch), kind(kind),
        usesSubgroups(any(kernel.body,
                          [](const Expression &e) {
                            return e.op == Op::Lane || e.op == Op::LaneCount ||
                                   e.op == Op::SubgroupId;
                          })),
        obligations(obligations) {}
  struct Facts {
    Term threads;    // what holds for two threads of the case, which may be one
    Term distinct;   // whether they are two
    Term replayable; // whether subgroups are as in the interpreter, which also
                     // needs loops to be short
  };
  Facts run() {
    const bool sameGroup = kind != Case::Foreign;
    Term facts = t.boolean(true), distinct = t.boolean(false);
    for (size_t axis = 0; axis < 3; ++axis) {
      const auto count = launch.groups[axis];
      auto &g = group[axis];
      // Below the largest count, so that no position in the grid wraps.
      const auto last = Terms::WordMax / kernel.group[axis] - 1;
      g[0] = t.symbol(0, last);
      g[1] = sameGroup ? g[0] : t.symbol(0, last);
      for (size_t k = 0; k < 2; ++k) {
        facts = t.both(facts, t.less(g[k], count));
        local[axis][k] = t.symbol(0, kernel.group[axis] - 1);
      }
      const auto &id = sameGroup ? local[axis] : g;
      distinct = t.either(distinct, t.negate(t.equal(id[0], id[1])));
    }
    // Devices choose how threads form subgroups, which are full only if their
    // declared size divides that of the group.
    const auto threads = kernel.groupThreads(), size = kernel.subgroup;
    full = size && threads % size == 0;
    replayable = t.boolean(true);
    for (size_t k = 0; k < 2 && usesSubgroups; ++k) {
      lane[k] = t.symbol(0, (size ? size : 128) - 1);
      subgroup[k] = t.symbol(0, full ? threads / size - 1 : threads - 1);
      facts = t.both(facts, t.less(lane[k], launch.laneCount));
      const auto lanes = t.word(size ? size : 32), index = localIndex(k);
      replayable =
          t.both(replayable,
                 t.both(t.equal(launch.laneCount, lanes),
                        t.both(t.equal(lane[k], t.remainder(index, lanes)),
                               t.equal(subgroup[k], t.divide(index, lanes)))));
    }
    if (sameGroup && usesSubgroups)
      distinct =
          t.both(distinct, t.negate(t.both(t.equal(lane[0], lane[1]),
                                           t.equal(subgroup[0], subgroup[1]))));
    State state;
    state.path = state.facts = {t.boolean(true), t.boolean(true)};
    state.variables.resize(kernel.variables.size());
    execute(kernel.body, state, sameGroup);
    return {facts, distinct, replayable};
  }

private:
  struct State {
    Threads path;
    // What holds for the values that loops leave, if the thread gets there. It
    // is part of the path too.
    Threads facts;
    std::vector<std::array<Value, 2>> variables;
    std::vector<Access> pending; // since the last barrier
    std::vector<Write> writes;   // of shared arrays, if they matter
  };
  const Kernel &kernel;
  Terms &t;
  const Launch &launch;
  const Case kind;
  const bool usesSubgroups;
  std::vector<Obligation> &obligations;
  std::array<Threads, 3> group, local;
  Threads lane, subgroup;
  bool full = false; // whether all subgroups have their declared size
  Term replayable = 0;
  size_t accesses = 0, whole = 0; // the first access of the same load
  // Pairs of accesses from here on are known from an earlier iteration.
  size_t repeated = SIZE_MAX;
  bool silent = false; // whether statements run again without obligations
  size_t loops = 0;
  const Place *place = nullptr;
  // The accesses that the current expression makes, for one thread.
  struct Touched {
    Access::Kind kind;
    size_t array;
    Term path, index;
    bool follows = false; // the element before it, in the same load
  };
  std::vector<Touched> touched;

  Value unknown(Type type) {
    Value result;
    for (size_t c = 0; c < type.width; ++c)
      result.push_back(type.element == Element::Bool
                           ? t.condition()
                           : t.symbol(0, largest(type.element)));
    return result;
  }
  static uint64_t largest(Element element) {
    return element == Element::F16 ? 0xffff : Terms::WordMax;
  }
  Term localIndex(size_t k) {
    const auto plane =
        t.add(t.multiply(local[2][k], t.word(kernel.group[1])), local[1][k]);
    return t.add(t.multiply(plane, t.word(kernel.group[0])), local[0][k]);
  }
  Term length(size_t array) {
    const auto count = kernel.arrays[array].count;
    return count ? t.word(count) : launch.lengths[array];
  }

  // Expressions of thread k, evaluated where `path` holds.
  Term single(const Expression &e, size_t k, Term path) {
    return evaluate(e, k, path)[0];
  }
  Value evaluate(const Expression &e, size_t k, Term path) {
    const auto axis = [&](const std::array<Threads, 3> &id) {
      return id[e.literal][k];
    };
    switch (e.op) {
    case Op::Literal:
      return {e.type == Type::Bool ? t.boolean(e.literal) : t.word(e.literal)};
    case Op::Variable:
      return variables->at(e.reference)[k];
    case Op::Parameter:
      return {launch.parameters[e.reference]};
    case Op::Length:
      return {length(e.reference)};
    case Op::GlobalId:
      return {t.add(t.multiply(axis(group), t.word(kernel.group[e.literal])),
                    axis(local))};
    case Op::LocalId:
      return {axis(local)};
    case Op::GroupId:
      return {axis(group)};
    case Op::GroupCount:
      return {launch.groups[e.literal]};
    case Op::LocalIndex:
      return {localIndex(k)};
    case Op::Lane:
      return {lane[k]};
    case Op::LaneCount:
      return {launch.laneCount};
    case Op::SubgroupId:
      return {subgroup[k]};
    case Op::Load:
      return load(e, k, path);
    case Op::Select: {
      if (e.operands[0].type.width > 1) { // evaluates both
        const auto c = evaluate(e.operands[0], k, path),
                   b = evaluate(e.operands[2], k, path);
        auto a = evaluate(e.operands[1], k, path);
        for (size_t i = 0; i < a.size(); ++i)
          a[i] = t.choose(c[i], a[i], b[i]);
        return a;
      }
      const auto c = single(e.operands[0], k, path);
      auto a = evaluate(e.operands[1], k, t.both(path, c));
      const auto b = evaluate(e.operands[2], k, t.both(path, t.negate(c)));
      for (size_t i = 0; i < a.size(); ++i)
        a[i] = t.choose(c, a[i], b[i]);
      return a;
    }
    case Op::And:
    case Op::Or:
      if (e.type == Type::Bool) { // the second operand only if needed
        const auto a = single(e.operands[0], k, path);
        const bool isAnd = e.op == Op::And;
        const auto b =
            single(e.operands[1], k, t.both(path, isAnd ? a : t.negate(a)));
        return {isAnd ? t.both(a, b) : t.either(a, b)};
      }
      break;
    case Op::Vector: {
      Value result;
      for (const auto &operand : e.operands)
        result.push_back(single(operand, k, path));
      result.resize(e.type.width, result[0]);
      return result;
    }
    case Op::Component:
      return {evaluate(e.operands[0], k, path)[e.literal]};
    case Op::Bits:
      return reinterpret(e.operands[0].type, e.type,
                         evaluate(e.operands[0], k, path));
    default:
      break;
    }
    std::vector<Value> x;
    for (const auto &operand : e.operands)
      x.push_back(evaluate(operand, k, path));
    if (e.op >= Op::AtomicAdd) {
      if (e.op <= Op::AtomicMaximum)
        touched.push_back({Access::Atomic, e.reference, path, x[0][0]});
      return unknown(e.type); // depends on other threads
    }
    Value result;
    for (size_t c = 0; c < x[0].size(); ++c) {
      Value operands;
      for (const auto &value : x) // a vector shifts by one count
        operands.push_back(value[value.size() == 1 ? 0 : c]);
      result.push_back(apply(e, operands));
    }
    return result;
  }
  Value load(const Expression &e, size_t k, Term path) {
    const auto first = single(e.operands[0], k, path);
    const auto &array = kernel.arrays[e.reference];
    Value result;
    for (size_t i = 0; i < e.type.width / array.type.width; ++i) {
      const auto index = i ? t.add(first, t.word(i)) : first;
      touched.push_back({Access::Read, e.reference, path, index, i > 0});
      // Inputs have the same arbitrary contents for all threads.
      const auto inside = t.less(index, length(e.reference));
      for (size_t c = 0; c < array.type.width && array.space == Space::Input;
           ++c)
        result.push_back(
            t.choose(inside,
                     t.function("in" + std::to_string(e.reference) + "_" +
                                    std::to_string(c),
                                {index}, Sort::Word, largest(e.type.element)),
                     t.word(0)));
    }
    return array.space == Space::Input ? result : unknown(e.type);
  }
  Value reinterpret(Type from, Type to, const Value &x) {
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
  // One component. Floating-point results are unknown, but equal operands give
  // equal results.
  Term apply(const Expression &e, const Value &x) {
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
      return t.choose(less(x[1], x[0]), x[1], x[0]);
    case Op::Maximum:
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
      return isSigned ? t.shiftRightSigned(x[0], x[1])
                      : t.shiftRight(x[0], x[1]);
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

  // Both threads evaluate an expression and record its accesses.
  const std::vector<std::array<Value, 2>> *variables = nullptr;
  std::array<Value, 2> both(const Expression &e, State &state) {
    std::array<Value, 2> result;
    std::array<std::vector<Touched>, 2> made;
    variables = &state.variables;
    for (size_t k = 0; k < 2; ++k) {
      touched.clear();
      result[k] = evaluate(e, k, state.path[k]);
      made[k] = touched;
    }
    for (size_t i = 0; i < made[0].size(); ++i) {
      const auto &a = made[0][i], &b = made[1][i];
      record({a.kind, 0, a.array, place, {a.path, b.path}, {a.index, b.index}},
             state, a.follows);
    }
    return result;
  }
  Threads scalar(const Expression &e, State &state) {
    const auto value = both(e, state);
    return {value[0][0], value[1][0]};
  }
  void record(Access b, State &state, bool follows = false) {
    if (silent)
      return;
    const auto space = kernel.arrays[b.array].space;
    b.id = accesses++;
    if (!follows)
      whole = b.id;
    const auto inside = t.less(b.index[0], length(b.array));
    if (kind == Case::Foreign)
      add({t.both(b.path[0], t.negate(inside)),
           Property::Bounds,
           whole,
           describe(b, false),
           {b.place}});
    if (space != (kind == Case::Shared ? Space::Shared : Space::Output))
      return;
    if (kind == Case::Shared) {
      if (b.kind != Access::Write && repeated == SIZE_MAX)
        add({undefined(b, state),
             Property::Reads,
             whole,
             describe(b, false),
             {b.place}});
      if (b.kind != Access::Read)
        state.writes.push_back({b.array, b.path, b.index, state.facts});
      if (kernel.groupThreads() == 1)
        return;
    }
    state.pending.push_back(b);
    for (const auto &a : state.pending) {
      if ((a.id >= repeated && b.id >= repeated) || a.array != b.array ||
          (a.kind == b.kind && a.kind != Access::Write))
        continue;
      // By symmetry the first thread makes the earlier access. Only one of the
      // two indices needs to be compared with the length.
      const auto inner = t.less(a.index[0], length(a.array));
      add({t.both(t.both(a.path[0], b.path[1]),
                  t.both(t.equal(a.index[0], b.index[1]), inner)),
           Property::Races,
           a.kind == Access::Read ? b.id : a.id,
           a.id == b.id ? describe(b, true) + " by two threads"
                        : describe(a, true) + " and " + describe(b, true),
           {b.place, a.place}});
    }
  }
  void add(Obligation o) {
    const auto &n = t[o.formula];
    if (n.op == TermOp::Constant && !n.value)
      return;
    if (!stated.insert({o.property, o.formula}).second)
      return;
    if (obligations.size() == MaxObligations)
      throw std::length_error("");
    // Groups of different cases differ.
    o.group = o.group * 4 + size_t(kind);
    obligations.push_back(std::move(o));
  }
  std::set<std::pair<Property, Term>> stated;

  // That thread 1 reads an element which no earlier write defines.
  Term undefined(const Access &read, const State &state) {
    const auto element = read.index[1];
    auto result = t.both(read.path[1], t.less(element, length(read.array)));
    for (const auto &w : state.writes)
      if (w.array == read.array) {
        result = t.both(result, misses(w, 1, element, 0));
        if (w.choices.size())
          result = t.both(result, misses(w, 1, element, 1));
        if (w.visible)
          for (int guess = 0; guess < (usesSubgroups ? 6 : 4); ++guess)
            result = t.both(result, misses(w, 0, element, guess));
      }
    return result;
  }
  // That a write does not reach an element in the thread, or if k = 0 in any
  // thread of the group, and in the iteration that are likely to do so.
  Term misses(const Write &w, size_t k, Term element, int guess) {
    // What can be chosen: the position of the thread, and iterations.
    std::vector<Term> unknowns, own;
    const auto choose = [&](Term symbol, Term otherwise) {
      if (t[symbol].op == TermOp::Symbol) {
        unknowns.push_back(symbol);
        own.push_back(otherwise);
      }
    };
    const bool bySubgroup = guess >= 4;
    for (size_t axis = 0; axis < 3 && k == 0 && !bySubgroup; ++axis)
      choose(local[axis][0], local[axis][1]);
    // Or the position in the subgroups, which leaves the other one open. All
    // exist in full subgroups, and otherwise at least the first.
    std::map<Term, Term> first;
    if (bySubgroup && full) {
      choose(lane[0], lane[1]);
      choose(subgroup[0], subgroup[1]);
    } else if (bySubgroup)
      first = {{lane[0], t.word(0)}, {subgroup[0], t.word(0)}};
    for (const auto &choice : w.choices)
      if (t[choice.symbol[k]].op == TermOp::Symbol) {
        unknowns.push_back(choice.symbol[k]);
        own.push_back(t.word(uint32_t(t[choice.symbol[k]].low)));
      }
    auto chosen = solve(w.index[k], unknowns, own, element, guess & 1);
    if (guess & 2) // an exchange of elements is its own inverse
      chosen = solve(w.index[k], unknowns, own, t.replace(w.index[k], chosen),
                     guess & 1);
    for (const auto &[symbol, value] : first)
      if (t[symbol].op == TermOp::Symbol)
        chosen[symbol] = value;
    auto reaches = t.both(t.replace(w.path[k], chosen),
                          t.equal(t.replace(w.index[k], chosen), element));
    // The ranges of the unknowns are facts for the terms that contain them.
    for (const auto &[symbol, value] : chosen)
      reaches = t.both(
          reaches,
          t.both(t.negate(t.less(value, t.word(uint32_t(t[symbol].low)))),
                 t.negate(t.less(t.word(uint32_t(t[symbol].high)), value))));
    return t.both(t.replace(w.facts[k], chosen), t.negate(reaches));
  }
  // Values of the unknowns for which the index is the element, if it is a sum
  // of their multiples, of which each exceeds all smaller ones together.
  // Unknowns that do not matter take their own value or the lowest one.
  std::map<Term, Term> solve(Term index, const std::vector<Term> &unknowns,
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
      const auto factor = t[step].op == TermOp::Constant
                              ? uint32_t(t[step].value)
                              : uint32_t(0);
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

  // Loops with a condition. Of thread 0 at the start of an iteration, after
  // what the loop does before it tests its condition:
  struct Test {
    Term path;
    std::vector<Term> measures; // that may get smaller in every iteration
    std::vector<Term> values;   // of what the loop changes
  };
  Test test(const Statement &loop, State &state,
            const std::set<size_t> &changed) {
    Test result{state.path[0], {}, {}};
    variables = &state.variables;
    std::vector<std::array<Term, 2>> compared;
    const std::function<void(const Expression &)> compare =
        [&](const Expression &e) {
          if (e.op == Op::Variable) {
            for (const auto &s : loop.otherwise)
              if (s.kind == Kind::Let && s.reference == e.reference)
                compare(s.values[0]);
          } else if (e.type == Type::Bool &&
                     (e.op == Op::And || e.op == Op::Or || e.op == Op::Not)) {
            for (const auto &operand : e.operands)
              compare(operand);
          } else if ((e.op == Op::Less || e.op == Op::LessEqual ||
                      e.op == Op::Equal || e.op == Op::NotEqual) &&
                     e.operands[0].type.isInteger() &&
                     e.operands[0].type.width == 1)
            compared.push_back({single(e.operands[0], 0, state.path[0]),
                                single(e.operands[1], 0, state.path[0])});
        };
    compare(loop.values[0]);
    touched.clear();
    auto sum = t.word(0);
    for (const auto &[a, b] : compared) {
      result.measures.push_back(t.subtract(b, a));
      result.measures.push_back(t.subtract(a, b));
      sum = t.add(sum, t.subtract(b, a));
    }
    if (compared.size() > 1)
      result.measures.push_back(sum);
    for (auto v : changed) {
      const auto &value = state.variables[v][0];
      result.values.insert(result.values.end(), value.begin(), value.end());
      if (kernel.variables[v].type.isInteger() && value.size() == 1) {
        result.measures.push_back(value[0]);
        result.measures.push_back(t.subtract(t.word(Terms::WordMax), value[0]));
      }
    }
    return result;
  }
  // States that a loop ends: by one obligation for each measure, that there are
  // two iterations between which it does not get smaller.
  void ends(const Statement &loop, const Test &first, const Test &next,
            const std::vector<Term> &before) {
    constexpr size_t MaxMeasures = 24;
    const auto twice = t.both(first.path, next.path);
    auto still = twice, entry = twice;
    for (size_t i = 0; i < first.values.size(); ++i)
      still = t.both(still, t.equal(first.values[i], next.values[i]));
    for (size_t i = 0; i < before.size() && i < first.values.size(); ++i)
      entry = t.both(entry, t.equal(first.values[i], before[i]));
    const auto number = ++loops;
    const std::vector<Term> suspects{t.both(entry, still), still, entry};
    const auto state = [&](Term formula) {
      if (obligations.size() == MaxObligations)
        throw std::length_error("");
      obligations.push_back({formula,
                             Property::Loops,
                             obligations.size(),
                             "an endless loop at " + loop.place.text(),
                             {&loop.place},
                             0,
                             number,
                             suspects});
    };
    state(twice);
    for (size_t i = 0; i < std::min(first.measures.size(), MaxMeasures); ++i)
      state(
          t.both(twice, t.negate(t.less(next.measures[i], first.measures[i]))));
  }
  std::string describe(const Access &a, bool race) const {
    static constexpr const char *names[] = {"read", "write", "atomic"};
    return std::string(names[a.kind]) + " of " + kernel.arrays[a.array].name +
           " at " + a.place->text() +
           (race && kind == Case::Foreign ? " in different groups" : "");
  }

  // Statements.
  void assume(State &state, const Threads &condition) {
    for (size_t k = 0; k < 2; ++k)
      state.path[k] = t.both(state.path[k], condition[k]);
  }
  Threads inverse(const Threads &c) { return {t.negate(c[0]), t.negate(c[1])}; }
  // The same for a condition that is known to hold.
  void know(State &state, const Threads &condition) {
    for (size_t k = 0; k < 2; ++k)
      state.facts[k] = t.both(state.facts[k],
                              t.either(t.negate(state.path[k]), condition[k]));
    assume(state, condition);
  }
  bool isBarrier(const Statement &s) const {
    return kind != Case::Foreign &&
           (s.kind == Kind::StorageBarrier ||
            (s.kind == Kind::GroupBarrier && kind == Case::Shared));
  }
  bool hasBarrier(const std::vector<Statement> &list) const {
    return std::any_of(list.begin(), list.end(), [&](const auto &s) {
      return isBarrier(s) || hasBarrier(s.body) || hasBarrier(s.otherwise);
    });
  }
  // Whether every way through the statements passes a barrier.
  bool cuts(const std::vector<Statement> &list) const {
    return std::any_of(list.begin(), list.end(), [&](const auto &s) {
      return isBarrier(s) ||
             (s.kind == Kind::If && cuts(s.body) && cuts(s.otherwise)) ||
             (s.kind == Kind::While && cuts(s.otherwise));
    });
  }
  static void assigned(const std::vector<Statement> &list,
                       std::set<size_t> &result) {
    for (const auto &s : list) {
      if (s.kind == Kind::Set)
        result.insert(s.reference);
      assigned(s.body, result);
      assigned(s.otherwise, result);
    }
  }
  // Forgets variables. In step, threads agree on what the parser found uniform.
  void forget(State &state, const std::set<size_t> &changed, bool inStep) {
    for (auto v : changed) {
      const auto &variable = kernel.variables[v];
      auto &value = state.variables[v];
      value[0] = unknown(variable.type);
      value[1] = inStep && variable.uniform ? value[0] : unknown(variable.type);
    }
  }
  // All values that a variable takes at the start of an iteration, if it starts
  // as a constant and the loop computes it from itself and constants, as the
  // stride of a tree reduction. Empty if they are unknown or too many.
  // If the loop changes the variable once at the end of an iteration at most, a
  // value that ends the loop is the last one.
  std::vector<Term> valuesInLoop(const Statement &loop, size_t v, size_t k,
                                 const State &before) {
    const auto &start = before.variables[v][k];
    if (start.size() != 1 || t[start[0]].op != TermOp::Constant)
      return {};
    std::vector<const Expression *> updates;
    std::function<bool(const std::vector<Statement> &)> collect =
        [&](const auto &list) {
          return std::all_of(list.begin(), list.end(), [&](const auto &s) {
            if (s.kind == Kind::Set && s.reference == v)
              updates.push_back(&s.values[0]);
            return (updates.empty() || isClosed(*updates.back(), v)) &&
                   collect(s.body) && collect(s.otherwise);
          });
        };
    if (!collect(loop.body) || !collect(loop.otherwise))
      return {};
    std::vector<Term> result{start[0]};
    std::vector<std::array<Value, 2>> values(kernel.variables.size());
    variables = &values;
    const bool once =
        loop.kind == Kind::While && updates.size() == 1 && changesOnce(loop, v);
    for (size_t i = 0; i < result.size(); ++i)
      for (const auto *update : updates) {
        values[v][k] = {result[i]};
        if (once && excludes(loop.values[0], v, k))
          continue;
        const auto next = single(*update, k, t.boolean(true));
        if (t[next].op != TermOp::Constant || result.size() > 64)
          return {};
        if (std::find(result.begin(), result.end(), next) == result.end())
          result.push_back(next);
      }
    return result;
  }
  // Whether the only change of a variable is not in an inner loop or before the
  // condition of this one.
  static bool changesOnce(const Statement &loop, size_t v) {
    const std::function<bool(const std::vector<Statement> &)> inner =
        [&](const auto &list) {
          return std::any_of(list.begin(), list.end(), [&](const auto &s) {
            std::set<size_t> changed;
            if (s.kind == Kind::For || s.kind == Kind::While) {
              assigned(s.body, changed);
              assigned(s.otherwise, changed);
              return changed.contains(v);
            }
            return inner(s.body) || inner(s.otherwise);
          });
        };
    std::set<size_t> before;
    assigned(loop.otherwise, before);
    return !before.contains(v) && !inner(loop.body);
  }
  // Whether a condition is false for the current value of the variable alone.
  bool excludes(const Expression &condition, size_t v, size_t k) {
    if (isClosed(condition, v)) {
      const auto &n = t[single(condition, k, t.boolean(true))];
      return n.op == TermOp::Constant && !n.value;
    }
    return condition.op == Op::And && condition.type == Type::Bool &&
           (excludes(condition.operands[0], v, k) ||
            excludes(condition.operands[1], v, k));
  }
  static bool isClosed(const Expression &e, size_t v) {
    if (e.operands.empty())
      return e.op == Op::Literal || (e.op == Op::Variable && e.reference == v);
    return e.op != Op::Load && e.op < Op::AtomicAdd &&
           std::all_of(
               e.operands.begin(), e.operands.end(),
               [&](const auto &x) { return isClosed(x, v); });
  }
  // Keeps what is pending on either of two ways.
  static void join(std::vector<Access> &into, const std::vector<Access> &from) {
    for (const auto &access : from)
      if (std::none_of(into.begin(), into.end(),
                       [&](const auto &a) { return a.id == access.id; }))
        into.push_back(access);
  }
  // inStep: both threads belong to one group and pass each statement in the
  // same iteration of all loops around it, or there is a barrier between them.
  void execute(const std::vector<Statement> &list, State &state, bool inStep) {
    for (const auto &s : list) {
      place = &s.place;
      switch (s.kind) {
      case Kind::Let:
      case Kind::Set:
        state.variables[s.reference] = both(s.values[0], state);
        break;
      case Kind::Array:
        break;
      case Kind::Store: {
        const auto index = scalar(s.values[0], state);
        both(s.values[1], state);
        record({Access::Write, 0, s.reference, &s.place, state.path, index},
               state);
        break;
      }
      case Kind::If:
        branch(s, state, inStep);
        break;
      case Kind::For:
      case Kind::While:
        loop(s, state, inStep);
        break;
      case Kind::GroupBarrier:
      case Kind::StorageBarrier:
        if (isBarrier(s)) {
          state.pending.clear();
          for (auto &w : state.writes)
            w.visible = true;
        }
        break;
      }
    }
  }
  void branch(const Statement &s, State &state, bool inStep) {
    const auto condition = scalar(s.values[0], state);
    const auto before = state.path;
    auto other = state;
    assume(state, condition);
    assume(other, inverse(condition));
    const auto yes = state.path, no = other.path;
    const auto known = state.writes.size();
    execute(s.body, state, inStep);
    execute(s.otherwise, other, inStep);
    for (size_t i = 0; i < known; ++i)
      state.writes[i].visible &= other.writes[i].visible;
    state.writes.insert(state.writes.end(), other.writes.begin() + known,
                        other.writes.end());
    for (size_t k = 0; k < 2; ++k) {
      state.facts[k] = t.both(state.facts[k], other.facts[k]);
      state.path[k] = state.path[k] == yes[k] && other.path[k] == no[k]
                          ? before[k]
                          : t.either(state.path[k], other.path[k]);
      for (size_t v = 0; v < state.variables.size(); ++v) {
        auto &a = state.variables[v][k];
        const auto &b = other.variables[v][k];
        for (size_t c = 0; c < std::min(a.size(), b.size()); ++c)
          a[c] = t.choose(condition[k], a[c], b[c]);
      }
    }
    // An access that a barrier in one branch orders still needs the other one.
    const auto needs = [&](std::vector<Access> &pending, const auto &others,
                           const Threads &way) {
      for (auto &a : pending)
        if (std::none_of(others.begin(), others.end(),
                         [&](const auto &b) { return a.id == b.id; }))
          for (size_t k = 0; k < 2; ++k)
            a.path[k] = t.both(a.path[k], way[k]);
    };
    const auto pending = state.pending;
    needs(state.pending, other.pending, condition);
    needs(other.pending, pending, inverse(condition));
    join(state.pending, other.pending);
  }
  void loop(const Statement &s, State &state, bool inStep) {
    const bool isFor = s.kind == Kind::For;
    const bool cut = inStep && (hasBarrier(s.body) || hasBarrier(s.otherwise));
    std::set<size_t> changed;
    assigned(s.body, changed);
    assigned(s.otherwise, changed);
    const auto first = isFor ? scalar(s.values[0], state) : Threads{};
    const auto last = isFor ? scalar(s.values[1], state) : Threads{};
    for (size_t k = 0; k < 2 && isFor; ++k) {
      const auto count = t.subtract(last[k], first[k]);
      replayable =
          t.both(replayable, t.either(t.negate(state.path[k]),
                                      t.either(t.lessSigned(last[k], first[k]),
                                               t.less(count, t.word(40)))));
    }
    // Starts an iteration, in which the condition of a while loop holds or not.
    const auto start = [&](State &at, bool more) {
      if (isFor)
        return;
      execute(s.otherwise, at, cut);
      place = &s.place;
      const auto condition = scalar(s.values[0], at);
      assume(at, more ? condition : inverse(condition));
    };
    // Facts about the variables at the start of any iteration.
    std::vector<std::tuple<size_t, size_t, std::vector<Term>>> known;
    for (auto v : changed)
      for (size_t k = 0; k < 2; ++k)
        if (auto values = valuesInLoop(s, v, k, state); !values.empty())
          known.emplace_back(v, k, std::move(values));
    const auto forgetAll = [&](State &at, bool together) {
      forget(at, changed, together);
      Threads facts{t.boolean(true), t.boolean(true)};
      for (const auto &[v, k, values] : known) {
        auto any = t.boolean(false);
        for (auto value : values)
          any = t.either(any, t.equal(at.variables[v][k][0], value));
        facts[k] = t.both(facts[k], any);
      }
      know(at, facts);
    };
    const auto counter = [&]() -> Threads {
      if (!isFor)
        return {};
      // The bounds are signed. Between two that are not negative, the range of
      // the counter follows, for products with it. It must not be empty, since
      // it holds without a condition, also if there is no iteration.
      const auto symbol = [&](size_t k) {
        const auto low = t[first[k]].low, high = t[last[k]].high;
        return t[first[k]].high < 0x80000000 && high < 0x80000000 && low <= high
                   ? t.symbol(low, high)
                   : t.symbol();
      };
      const auto i = symbol(0);
      return {i, cut ? i : symbol(1)};
    };
    // An iteration where the counter lies between the bounds.
    const auto within = [&](State &at, const Threads &i) {
      if (!isFor)
        return;
      for (size_t k = 0; k < 2; ++k)
        at.variables[s.reference][k] = {i[k]};
      assume(at, {t.negate(t.lessSigned(i[0], first[0])),
                  t.negate(t.lessSigned(i[1], first[1]))});
      assume(at, {t.negate(t.lessSigned(last[0], i[0])),
                  t.negate(t.lessSigned(last[1], i[1]))});
    };
    auto iteration = state;
    forgetAll(iteration, cut);
    const auto i = counter();
    within(iteration, i);
    start(iteration, true);
    const bool ending = !isFor && kind == Case::Foreign && !silent;
    const auto tested = ending ? test(s, iteration, changed) : Test{};
    execute(s.body, iteration, cut);
    if (ending) {
      auto next = iteration;
      silent = true;
      start(next, true);
      silent = false;
      std::vector<Term> before;
      for (auto v : changed)
        before.insert(before.end(), state.variables[v][0].begin(),
                      state.variables[v][0].end());
      ends(s, tested, test(s, next, changed), before);
    }
    if (cut && !iteration.pending.empty()) {
      // What follows the last barrier meets the beginning of the next
      // iteration, or of any later one if iterations may lack a barrier.
      auto next = iteration;
      if (cuts(s.body) || cuts(s.otherwise)) {
        if (isFor) {
          assume(next, {t.negate(t.equal(i[0], last[0])),
                        t.negate(t.equal(i[1], last[1]))});
          for (size_t k = 0; k < 2; ++k)
            next.variables[s.reference][k] = {t.add(i[k], t.word(1))};
        }
      } else {
        next.path = state.path;
        forgetAll(next, true);
        const auto j = counter();
        within(next, j);
        if (isFor)
          assume(next, {t.lessSigned(i[0], j[0]), t.lessSigned(i[1], j[1])});
      }
      const auto outer = repeated;
      repeated = std::min(repeated, accesses);
      start(next, true);
      execute(s.body, next, cut);
      repeated = outer;
    }
    // The threads leave in step again, whatever the iterations were.
    join(state.pending, iteration.pending);
    // Each iteration between the bounds took place.
    for (size_t w = state.writes.size(); isFor && w < iteration.writes.size();
         ++w) {
      state.writes.push_back(std::move(iteration.writes[w]));
      state.writes.back().choices.push_back({i});
    }
    forgetAll(state, inStep);
    if (!isFor) {
      execute(s.otherwise, state, inStep);
      place = &s.place;
      know(state, inverse(scalar(s.values[0], state)));
    }
  }
};

// The condition of a launch, in exact arithmetic.
class Condition {
public:
  Condition(Terms &t, const Launch &launch) : t(t), launch(launch) {}
  Term term(const Expression &e) {
    const bool isSigned = e.type == Type::I32;
    switch (e.op) {
    case Op::Literal:
      return e.type == Type::Bool ? t.boolean(e.literal)
                                  : t.toInteger(t.word(e.literal), isSigned);
    case Op::Parameter:
      return t.toInteger(launch.parameters[e.reference], isSigned);
    case Op::Length:
      return t.toInteger(launch.lengths[e.reference]);
    case Op::GroupCount:
      return t.toInteger(launch.groups[e.literal]);
    default:
      break;
    }
    const auto a = term(e.operands[0]);
    const auto b = e.operands.size() > 1 ? term(e.operands[1]) : a;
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
                      t.integerOperation(TermOp::IntegerSubtract, zero(), a),
                      a);
    case Op::Minimum:
      return t.choose(less(b, a), b, a);
    case Op::Maximum:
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

private:
  Terms &t;
  const Launch &launch;
};

class Verifier {
public:
  Verifier(const Kernel &kernel, uint32_t timeoutMs)
      : kernel(kernel), timeoutMs(timeoutMs) {}
  KernelVerification run() {
    KernelVerification result;
    declareLaunch();
    if (!kernel.requirements.empty() &&
        isImpossible(t.both(sizes, requirements)))
      throw KernelError(KernelError::Code::Requirement,
                        kernel.requirements[0].place,
                        "no launch meets the requirements");
    try {
      for (auto kind : {Case::Shared, Case::Device, Case::Foreign}) {
        // A group of one thread has no races, but may read undefined memory.
        if (kind != Case::Foreign && kernel.groupThreads() == 1 &&
            (kind == Case::Device || !hasSharedArrays()))
          continue;
        const auto begin = obligations.size();
        Execution execution(kernel, t, launch, kind, obligations);
        const auto [threads, distinct, replayable] = execution.run();
        const auto facts = t.both(requirements, threads);
        for (size_t i = begin; i < obligations.size(); ++i) {
          auto &o = obligations[i];
          o.formula = t.both(o.formula, o.property == Property::Races
                                            ? t.both(facts, distinct)
                                            : facts);
          for (auto &suspect : o.suspects)
            suspect = t.both(suspect, facts);
          o.replayable = replayable;
        }
      }
    } catch (const std::length_error &) {
      result.raceDetail = result.boundsDetail = result.readDetail =
          result.loopDetail = "the kernel has too many pairs of accesses";
      return result;
    }
    const auto open = proveLinear();
    std::array<std::vector<std::vector<size_t>>, Properties> questions;
    std::map<size_t, std::vector<size_t>> loops;
    for (auto o : open)
      if (obligations[o].property == Property::Loops)
        loops[obligations[o].loop].push_back(o);
      else
        questions[size_t(obligations[o].property)].push_back({o});
    // A loop needs only one proof.
    std::map<size_t, size_t> stated;
    for (const auto &o : obligations)
      ++stated[o.loop];
    for (auto &[loop, members] : loops)
      if (members.size() == stated[loop])
        questions[size_t(Property::Loops)].push_back(std::move(members));
    const auto answer = [&](Property p, Verdict &verdict, std::string &detail) {
      decide(questions[size_t(p)], p, verdict, detail, result.findings);
    };
    answer(Property::Races, result.races, result.raceDetail);
    answer(Property::Bounds, result.bounds, result.boundsDetail);
    answer(Property::Reads, result.reads, result.readDetail);
    answer(Property::Loops, result.loops, result.loopDetail);
    return result;
  }

private:
  const Kernel &kernel;
  const uint32_t timeoutMs;
  Terms t;
  Launch launch;
  Term sizes = 0, requirements = 0; // what holds for launches
  std::vector<Obligation> obligations;

  bool hasSharedArrays() const {
    return std::any_of(kernel.arrays.begin(), kernel.arrays.end(),
                       [](const auto &a) { return a.space == Space::Shared; });
  }
  void declareLaunch() {
    sizes = requirements = t.boolean(true);
    // Launches have less than 2^32 threads. Pairs of axes help linear proofs.
    std::array<Term, 3> extents;
    for (size_t axis = 0; axis < 3; ++axis) {
      launch.groups[axis] = t.symbol(1, Terms::WordMax / kernel.group[axis]);
      extents[axis] = t.toInteger(
          t.multiply(launch.groups[axis], t.word(kernel.group[axis])));
    }
    const auto product = [&](Term a, Term b) {
      return t.integerOperation(TermOp::IntegerMultiply, a, b);
    };
    const auto fits = [&](Term x) {
      sizes = t.both(sizes, t.integerOperation(TermOp::IntegerLess, x,
                                               t.integer(int64_t(1) << 32)));
    };
    const auto plane = product(extents[0], extents[1]);
    fits(plane);
    fits(product(extents[0], extents[2]));
    fits(product(extents[1], extents[2]));
    fits(product(plane, extents[2]));
    for (size_t i = 0; i < kernel.bufferCount(); ++i)
      launch.lengths.push_back(t.symbol());
    for (const auto &p : kernel.parameters)
      launch.parameters.push_back(
          t.symbol(0, p.type == Type::F16 ? 0xffff : Terms::WordMax));
    launch.laneCount =
        kernel.subgroup ? t.word(kernel.subgroup) : t.symbol(1, 128);
    for (const auto &r : kernel.requirements)
      requirements =
          t.both(requirements, Condition(t, launch).term(r.condition));
  }

  // Runs f(0) to f(n - 1) on a few threads.
  template <class F> static void parallel(size_t n, F f) {
    std::atomic<size_t> next = 0;
    std::exception_ptr error;
    std::mutex guard;
    const auto work = [&] {
      try {
        for (size_t i; (i = next++) < n;)
          f(i);
      } catch (...) {
        next = n;
        std::lock_guard lock(guard);
        error = std::current_exception();
      }
    };
    std::vector<std::thread> threads;
    const auto count = std::min<size_t>(
        {n, 4, std::max(1u, std::thread::hardware_concurrency() / 2)});
    for (size_t i = 1; i < count; ++i)
      threads.emplace_back(work);
    if (n)
      work();
    for (auto &thread : threads)
      thread.join();
    if (error)
      std::rethrow_exception(error);
  }
  static std::vector<std::string> answers(const std::string &output) {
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
  bool isImpossible(Term fact) {
    const Script script(t, Encoding::Linear, std::array{fact});
    const auto results = answers(solve(
        script.text() + "(assert " + script.name(fact) + ")\n(check-sat)\n",
        timeoutMs));
    return !results.empty() && results[0] == "unsat";
  }
  // Returns the obligations that remain.
  std::vector<size_t> proveLinear() {
    // One query for all accesses that meet the same write, which are many in
    // unrolled loops. Then one for each that fails.
    std::map<std::pair<Property, size_t>, std::vector<size_t>> groups;
    for (size_t i = 0; i < obligations.size(); ++i)
      groups[{obligations[i].property, obligations[i].group}].push_back(i);
    std::vector<std::vector<size_t>> queries;
    for (auto &[_, members] : groups)
      queries.push_back(std::move(members));
    auto failed = queryLinear(queries);
    queries.clear();
    std::vector<size_t> open;
    for (const auto &members : failed)
      if (members.size() == 1)
        open.push_back(members[0]);
      else
        for (auto o : members)
          queries.push_back({o});
    for (const auto &members : queryLinear(queries))
      open.push_back(members[0]);
    std::sort(open.begin(), open.end());
    return open;
  }
  std::vector<std::vector<size_t>>
  queryLinear(const std::vector<std::vector<size_t>> &queries) {
    constexpr size_t Chunk = 16;
    std::vector<uint8_t> proven(queries.size());
    parallel((queries.size() + Chunk - 1) / Chunk, [&](size_t chunk) {
      const auto begin = chunk * Chunk,
                 end = std::min(begin + Chunk, queries.size());
      // Each one has only the facts that it needs, and the solver simplifies
      // them, which it does not between (push) and (pop). Its older solver for
      // linear arithmetic decides these questions several times faster.
      std::string text;
      for (auto q = begin; q < end; ++q) {
        std::vector<Term> roots{sizes};
        for (auto o : queries[q])
          roots.push_back(obligations[o].formula);
        const Script script(t, Encoding::Linear, roots);
        text += "(set-option :smt.arith.solver 2)\n" + script.text() +
                "(assert " + script.name(sizes) + ")\n(assert (or false";
        for (auto o : queries[q])
          text += " " + script.name(obligations[o].formula);
        text += "))\n(check-sat)\n(reset)\n";
      }
      const auto results = answers(solve(text, timeoutMs, end - begin));
      for (size_t i = 0; i < results.size() && begin + i < end; ++i)
        proven[begin + i] = results[i] == "unsat";
    });
    std::vector<std::vector<size_t>> result;
    for (size_t q = 0; q < queries.size(); ++q)
      if (!proven[q])
        result.push_back(queries[q]);
    return result;
  }

  // Each question consists of obligations of which one must be proven.
  void decide(const std::vector<std::vector<size_t>> &open, Property property,
              Verdict &verdict, std::string &detail,
              std::vector<KernelFinding> &findings) {
    // All terms are made here, in one order, so that results are repeatable.
    const auto limits = limitedLaunches();
    struct Question {
      std::vector<Term> all;     // without limits
      std::vector<Term> limited; // which imply the sizes
    };
    std::vector<Question> questionsOf;
    for (const auto &members : open) {
      auto &q = questionsOf.emplace_back();
      const auto &o = obligations[members[0]];
      if (o.property != Property::Loops) {
        q.all.push_back(t.both(o.formula, sizes));
        for (auto limit : limits)
          q.limited.push_back(t.both(t.both(o.formula, o.replayable), limit));
        continue;
      }
      // Loops hardly ever depend on the number of all threads, which is a hard
      // question of its own, or on large launches.
      for (auto i : members)
        q.all.push_back(obligations[i].formula);
      for (size_t i = 0; i < 2; ++i)
        for (auto suspect : o.suspects)
          q.limited.push_back(t.both(t.both(suspect, o.replayable), limits[i]));
    }
    std::vector<uint8_t> proven(open.size());
    std::vector<std::optional<KernelFinding>> refutations(open.size());
    std::atomic<size_t> refuted = open.size(); // the first in the program
    deadline = std::chrono::steady_clock::now() +
               std::chrono::milliseconds(uint64_t(timeoutMs) * 5);
    parallel(open.size(), [&](size_t i) {
      if (i > refuted)
        return;
      proven[i] = decideExactly(questionsOf[i].all, questionsOf[i].limited,
                                property, refutations[i]);
      if (refutations[i])
        for (auto known = refuted.load();
             i < known && !refuted.compare_exchange_weak(known, i);) {
        }
    });
    if (refuted < open.size()) {
      verdict = Verdict::Refuted;
      detail = text(*refutations[refuted]);
      findings.push_back(std::move(*refutations[refuted]));
      return;
    }
    size_t questions = 0;
    for (size_t i = 0; i < open.size(); ++i) {
      if (proven[i])
        continue;
      const auto &o = obligations[open[i][0]];
      if (questions++ < 3)
        detail += (detail.empty() ? "cannot exclude: " : "; ") + o.text;
      auto &finding = findings.emplace_back(property, o.text);
      for (const auto *place : o.places)
        finding.places.push_back(*place);
    }
    if (questions > 3)
      detail += "; and " + std::to_string(questions - 3) + " more";
    verdict = questions ? Verdict::Unproven : Verdict::Proven;
  }
  // Launches that the interpreter can run and that are easy to read come first:
  // small ones, in which the kernel uses every axis with several groups. Then
  // one parameter at a time may be large, as overflow requires.
  std::vector<Term> limitedLaunches() {
    const auto atMost = [&](Term x, uint32_t limit) {
      return t.negate(t.less(t.word(limit), x));
    };
    auto used = t.boolean(true), two = used, lengths = used, large = used;
    for (size_t axis = 0; axis < 3; ++axis) {
      const auto count = launch.groups[axis];
      const bool usesAxis = any(kernel.body, [&](const Expression &e) {
        return e.literal == axis &&
               (e.op == Op::GlobalId || e.op == Op::GroupId ||
                e.op == Op::GroupCount);
      });
      used = t.both(used, atMost(count, usesAxis ? 4 : 1));
      two = t.both(two, atMost(count, 2));
      large = t.both(large, atMost(count, 16));
    }
    for (auto x : launch.lengths) {
      lengths = t.both(lengths, atMost(x, 4096));
      large = t.both(large, atMost(x, 1 << 20));
    }
    std::vector<size_t> integers;
    for (size_t i = 0; i < kernel.parameters.size(); ++i)
      if (kernel.parameters[i].type.isInteger())
        integers.push_back(i);
    const auto parameters = [&](size_t except) {
      auto result = lengths;
      for (auto i : integers)
        if (i != except)
          result = t.both(result, atMost(launch.parameters[i], 64));
      return result;
    };
    std::vector<Term> result{t.both(used, parameters(SIZE_MAX)),
                             t.both(two, parameters(SIZE_MAX))};
    for (size_t i = 0; i < std::min<size_t>(integers.size(), 4); ++i)
      result.push_back(t.both(used, parameters(integers[i])));
    result.push_back(large);
    return result;
  }
  // Returns whether no launch satisfies one of the formulas.
  bool decideExactly(const std::vector<Term> &all,
                     const std::vector<Term> &limited, Property property,
                     std::optional<KernelFinding> &refutation) {
    const auto quick = std::max(timeoutMs / 5, 1u);
    const auto late = [&] {
      return std::chrono::steady_clock::now() > deadline;
    };
    auto undecided = all;
    const auto impossible = [&](uint32_t limitMs) {
      std::vector<Term> left;
      for (auto formula : undecided) {
        if (late())
          return false;
        const auto answer = query(formula, limitMs);
        if (answer.unsat)
          return true;
        if (!answer.sat)
          left.push_back(formula);
      }
      undecided = std::move(left);
      return false;
    };
    const bool isLoop = property == Property::Loops;
    for (size_t i = 0; i < limited.size(); ++i) {
      if (late())
        return false;
      if (const auto answer = query(limited[i], quick); answer.sat) {
        refutation = replay(answer, property);
        if (refutation)
          return false;
      } else if (i == 0 && !isLoop && impossible(quick))
        return true;
    }
    return impossible(timeoutMs);
  }

  struct Answer : KernelCounterexample {
    bool sat = false, unsat = false;
  };
  std::mutex replayGuard;
  std::chrono::steady_clock::time_point deadline;
  Answer query(Term formula, uint32_t limitMs) {
    std::string text;
    std::vector<Term> wanted; // launch symbols, then pairs of index and value
    std::vector<std::array<uint32_t, 2>> places;
    Answer result;
    if (t[formula].op == TermOp::Constant) {
      result.unsat = !t[formula].value;
      if (result.unsat)
        return result;
    }
    std::vector<Term> roots{formula};
    for (const auto *list : {&launch.lengths, &launch.parameters})
      roots.insert(roots.end(), list->begin(), list->end());
    roots.insert(roots.end(), launch.groups.begin(), launch.groups.end());
    const Script script(t, Encoding::Bits, roots);
    wanted.assign(roots.begin() + 1, roots.end());
    for (Term i = 0; i < t.size(); ++i)
      if (script.defines(i) && t[i].op == TermOp::Function &&
          t[i].name.starts_with("in")) {
        const auto &name = t[i].name;
        const auto separator = name.find('_');
        places.push_back({uint32_t(std::stoul(name.substr(2, separator - 2))),
                          uint32_t(std::stoul(name.substr(separator + 1)))});
        wanted.push_back(t[i].operands[0]);
        wanted.push_back(i);
      }
    text =
        script.text() + "(assert " + script.name(formula) + ")\n(check-sat)\n";
    // Each value on a line of its own; constants have no name.
    for (auto w : wanted)
      text +=
          "(eval (bvadd #x00000000 " + script.name(w) + ") :completion true)\n";
    const auto output = solve(text, limitMs);
    const auto end = output.find('\n');
    const auto verdict = output.substr(0, end);
    result.sat = verdict == "sat", result.unsat = verdict == "unsat";
    if (!result.sat) {
      if (!result.unsat && verdict != "unknown" && verdict != "timeout")
        throw std::runtime_error("kernel verification: the solver reports " +
                                 verdict);
      return result;
    }
    std::vector<uint32_t> values;
    for (auto at = output.find("#x"); at != std::string::npos;
         at = output.find("#x", at + 2))
      values.push_back(
          uint32_t(std::stoul(output.substr(at + 2, 8), nullptr, 16)));
    if (values.size() != wanted.size())
      throw std::runtime_error("kernel verification: incomplete solver model");
    size_t next = 0;
    for (size_t i = 0; i < launch.lengths.size(); ++i)
      result.lengths.push_back(values[next++]);
    for (size_t i = 0; i < launch.parameters.size(); ++i)
      result.parameters.push_back(values[next++]);
    for (auto &g : result.groups)
      g = values[next++];
    for (const auto &[array, component] : places) {
      result.contents.push_back(
          {array, values[next], component, values[next + 1]});
      next += 2;
    }
    return result;
  }
  // Runs the proposed launch. Returns what the interpreter reports, or nothing.
  std::optional<KernelFinding> replay(const KernelCounterexample &x,
                                      Property property) {
    std::lock_guard lock(replayGuard);
    std::vector<std::unique_ptr<runtime::DeviceBuffer>> owned;
    std::vector<runtime::DeviceBuffer *> buffers;
    for (size_t i = 0; i < x.lengths.size(); ++i) {
      const auto bytes = kernel.arrays[i].type.bytes();
      owned.push_back(std::make_unique<runtime::DeviceBuffer>(
          size_t(x.lengths[i]) * bytes));
      buffers.push_back(owned.back().get());
    }
    for (const auto &[array, index, component, bits] : x.contents)
      if (index < x.lengths[array]) {
        const auto type = kernel.arrays[array].type;
        owned[array]->write(
            size_t(index) * type.bytes() + component * type.componentBytes(),
            std::as_bytes(std::span(&bits, 1)).first(type.componentBytes()));
      }
    try {
      runKernelCPU(kernel, {buffers, x.parameters, x.groups},
                   {.reportRaces = property == Property::Races,
                    .reportUndefined = property == Property::Reads,
                    .reportEndless = property == Property::Loops,
                    .reportBounds = property == Property::Bounds,
                    .steps = 50000});
    } catch (const KernelLoopLimit &) {
      // Perhaps the launch is only too long.
    } catch (const KernelInactiveLane &) {
      // Another error came first.
    } catch (const KernelFault &fault) {
      const auto &d = fault.details;
      return KernelFinding{property, d.message, d.places,
                           KernelFinding::Refutation{x, d.thread, d.group}};
    } catch (const std::invalid_argument &error) {
      // The solver and the launch check disagree about the requirements.
      throw std::logic_error(std::string("kernel verification: ") +
                             error.what());
    }
    return {};
  }
  // The error and the launch in one line.
  std::string text(const KernelFinding &finding) const {
    const auto numbers = [](const std::array<uint32_t, 3> &p) {
      return "(" + std::to_string(p[0]) + "," + std::to_string(p[1]) + "," +
             std::to_string(p[2]) + ")";
    };
    const auto &[x, thread, group] = *finding.refutation;
    std::string text = "kernel " + kernel.name + " " +
                       finding.places[0].text() + ": thread " +
                       numbers(thread) + " of group " + numbers(group) + ": " +
                       finding.message + "; groups " + numbers(x.groups);
    for (size_t i = 0; i < kernel.parameters.size(); ++i) {
      const auto &p = kernel.parameters[i];
      if (p.type.isInteger())
        text += ", " + p.name + " = " +
                (p.type == Type::I32
                     ? std::to_string(int32_t(x.parameters[i])) + "l"
                     : std::to_string(x.parameters[i]));
    }
    for (size_t i = 0; i < x.lengths.size(); ++i)
      text += ", Array.length " + kernel.arrays[i].name + " = " +
              std::to_string(x.lengths[i]);
    return text;
  }
};
} // namespace
KernelVerification verifyKernel(const Kernel &kernel, uint32_t timeoutMs) {
  return Verifier(kernel, timeoutMs).run();
}
} // namespace sconeml::kernel
