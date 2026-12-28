// The rules by which values of kernels are simplified. Random expressions are
// computed step by step on the host, and once more from the simplified graph.
// Both must agree for all inputs, on devices that flush subnormal f32 numbers
// and on those that do not.
#include "src/kernel/KernelArithmetic.h"
#include "src/kernel/KernelValues.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <mutex>
#include <random>
#include <stdexcept>
#include <thread>
using namespace sconeml::kernel;
using arithmetic::number;
namespace {
void require(bool ok, const std::string &message) {
  if (!ok)
    throw std::runtime_error(message);
}
constexpr uint32_t Sign = 0x80000000, Magnitude = 0x7fffffff,
                   Least = 0x00800000;
bool isTiny(uint32_t bits) {
  return (bits & Magnitude) && (bits & Magnitude) < Least;
}
bool isNaN(Element e, uint32_t bits) {
  return e == Element::F32   ? (bits & Magnitude) > 0x7f800000
         : e == Element::F16 ? (bits & 0x7fff) > 0x7c00
                             : false;
}
// An expression as written, whose operands precede it.
struct Step {
  Op op; // Literal for a constant, Load for an input, Bits
  Element from, to;
  std::array<size_t, 3> operands{};
  uint32_t literal = 0;
};
constexpr uint32_t Inputs = 6; // of each type
class Expressions {
public:
  Expressions(uint32_t seed, Tiny tiny) : random(seed), values(tiny) {
    for (auto e : {Element::U32, Element::I32, Element::F32, Element::F16})
      for (uint32_t i = 0; i < Inputs; ++i)
        push({Op::Load, e, e, {}, uint32_t(e) * Inputs + i},
             values.input(uint32_t(e), i, e));
    for (int i = 0; i < 60; ++i)
      grow();
  }
  void check() {
    std::vector<ValueId> roots = ids;
    const auto canonical = values.canonical(roots);
    roots.insert(roots.end(), canonical.begin(), canonical.end());
    for (int round = 0; round < 24; ++round) {
      std::vector<uint32_t> inputs(5 * Inputs);
      for (auto e : {Element::U32, Element::I32, Element::F32, Element::F16})
        for (uint32_t i = 0; i < Inputs; ++i)
          inputs[uint32_t(e) * Inputs + i] =
              replaced(e, input(e, round), 0x7fc00000);
      const bool flushes = round % 2;
      std::array<Run, 5> runs;
      for (size_t k = 0; k < runs.size(); ++k)
        runs[k] = run(inputs, k, flushes);
      const auto got = values.evaluate(
          roots,
          [&](uint32_t array, uint32_t i) {
            return inputs[array * Inputs + i];
          },
          flushes);
      require(!got.hasUnknown, "an unknown value");
      for (size_t i = 0; i < steps.size(); ++i) {
        const auto e = steps[i].to;
        // Bits of a NaN may differ, and what integers make of them.
        const auto expected = runs[0].bits[i];
        const bool nan = isNaN(e, expected);
        if (std::any_of(runs.begin() + 1, runs.end(), [&](const Run &r) {
              return nan ? !isNaN(e, r.bits[i]) : r.bits[i] != expected;
            }))
          continue;
        if (values.tiny() == Tiny::Never && !runs[0].ordinary[i])
          continue;
        for (auto id : {ids[i], canonical[i]}) {
          ++compared;
          const auto bits = got.bits[id];
          if ((nan ? !isNaN(e, bits) : bits != expected) &&
              !dependsOnNaNs(inputs, flushes, i, expected))
            throw std::runtime_error(
                "step " + std::to_string(i) + " is " + hex(expected) +
                " but its value " + std::to_string(id) + " is " + hex(bits) +
                (flushes ? ", flushing" : "") + "\n" +
                values.text(id, names, 9) + "\n" + text(i, runs[0]));
        }
      }
    }
  }
  size_t compared = 0;

private:
  struct Run {
    std::vector<uint32_t> bits;
    std::vector<uint8_t> ordinary; // no tiny number but zero is involved
  };
  std::mt19937 random;
  Values values;
  std::vector<Step> steps;
  std::vector<ValueId> ids;
  // The few variants may miss this.
  bool dependsOnNaNs(const std::vector<uint32_t> &inputs, bool flushes,
                     size_t step, uint32_t expected) {
    for (size_t variant = 5; variant < 20000; ++variant)
      if (const auto bits = run(inputs, variant, flushes).bits[step];
          isNaN(steps[step].to, expected) ? !isNaN(steps[step].to, bits)
                                          : bits != expected)
        return true;
    return false;
  }
  static std::string names(uint32_t array, uint32_t i) {
    return "x" + std::to_string(array) + "_" + std::to_string(i);
  }
  static std::string hex(uint32_t bits) {
    char text[16];
    std::snprintf(text, sizeof text, "0x%08x", bits);
    return text;
  }
  std::string text(size_t i, const Run &run) const {
    std::vector<uint8_t> used(i + 1);
    used[i] = 1;
    std::string result;
    for (size_t k = i + 1; k-- > 0;) {
      if (!used[k])
        continue;
      const auto &s = steps[k];
      std::string line = std::to_string(k) + ": op " +
                         std::to_string(int(s.op)) + " from " +
                         std::to_string(int(s.from)) + " to " +
                         std::to_string(int(s.to)) + " of";
      if (s.op != Op::Literal && s.op != Op::Load)
        for (size_t j = 0; j < arity(s.op); ++j) {
          line += " " + std::to_string(s.operands[j]);
          used[s.operands[j]] = 1;
        }
      result += line + " = " + hex(run.bits[k]) + "\n";
    }
    return result;
  }
  uint32_t pick(uint32_t n) { return uint32_t(random() % n); }
  static size_t arity(Op op) {
    switch (op) {
    case Op::Select:
    case Op::FusedMultiplyAdd:
      return 3;
    case Op::Convert:
    case Op::Bits:
    case Op::Negate:
    case Op::Not:
    case Op::Absolute:
    case Op::Floor:
    case Op::SquareRoot:
    case Op::Exponential:
    case Op::Logarithm:
    case Op::HyperbolicTangent:
      return 1;
    default:
      return 2;
    }
  }
  size_t push(Step step, ValueId id) {
    steps.push_back(step);
    ids.push_back(id);
    return steps.size() - 1;
  }
  size_t literal(Element e, uint32_t bits) {
    return push({Op::Literal, e, e, {}, bits}, values.constant(bits));
  }
  size_t apply(Op op, Element from, Element to, size_t a, size_t b = 0,
               size_t c = 0) {
    const Step step{op, from, to, {a, b, c}};
    if (op == Op::Bits)
      return push(step, ids[a]);
    if (op == Op::Select)
      return push(step, values.select(ids[a], ids[b], ids[c]));
    const auto n = arity(op);
    return push(step, values.apply(op, from, to, ids[a], n > 1 ? ids[b] : 0,
                                   n > 2 ? ids[c] : 0));
  }
  // An earlier step of a type, rather a late one.
  size_t operand(Element e) {
    std::vector<size_t> found;
    for (size_t i = 0; i < steps.size(); ++i)
      if (steps[i].to == e)
        found.push_back(i);
    if (found.empty() || !pick(6))
      return e == Element::Bool ? literal(e, pick(2)) : literal(e, input(e, 0));
    return pick(2) && found.size() > 6 ? found[found.size() - 1 - pick(6)]
                                       : found[pick(uint32_t(found.size()))];
  }
  uint32_t input(Element e, int round) {
    static constexpr std::array<uint32_t, 34> Floats{
        0,          Sign,       0x3f800000, 0xbf800000, 0x40000000,
        0x3f000000, 0x3f7fffff, 0x3f800001, Least,      Least | Sign,
        Least + 1,  Least - 1,  1,          Sign | 1,   0x00400000,
        0x7f800000, 0xff800000, 0x7fc00000, 0x7f7fffff, 0xff7fffff,
        0x20000000, 0x1fffffff, 0x20000001, 0x9fffffff, 0x5f000000,
        0x5effffff, 0x33800000, 0xb3800001, 0x4b800000, 0xcb7fffff,
        0x477fe000, 0x477ff000, 0x7e800000, 0x00ffffff};
    static constexpr std::array<uint32_t, 16> Words{
        0,    1,        2,         3,          7,   31,    32,   33,
        Sign, Sign - 1, Magnitude, 0xffffffff, 255, Least, 0x7f, Sign + 1};
    static constexpr std::array<uint32_t, 16> Halves{
        0,      0x8000, 0x3c00, 0xbc00, 1,      0x8001, 0x03ff, 0x0400,
        0x7c00, 0xfc00, 0x7e00, 0x7bff, 0xfbff, 0x3bff, 0x3c01, 0x1400};
    const auto any = uint32_t(random());
    // Later rounds avoid tiny numbers.
    const bool special = pick(3) != 0;
    switch (e) {
    case Element::F32:
      if (special && round < 12)
        return Floats[pick(uint32_t(Floats.size()))];
      return round < 12 ? any
                        : (any & 0x83ffffff) + (pick(24) + 52) * 0x01000000;
    case Element::F16:
      return special ? Halves[pick(uint32_t(Halves.size()))] : any & 0xffff;
    case Element::Bool:
      return any & 1;
    default:
      return special ? Words[pick(uint32_t(Words.size()))] : any;
    }
  }
  // How kernels write the rules of tensor programs for tiny numbers.
  size_t word(uint32_t bits) { return literal(Element::U32, bits); }
  size_t words(Op op, size_t a, size_t b) {
    return apply(op, Element::U32, Element::U32, a, b);
  }
  size_t bitsOf(size_t x) {
    return apply(Op::Bits, steps[x].to, Element::U32, x);
  }
  size_t tiny(size_t x) {
    return apply(Op::Less, Element::U32, Element::Bool,
                 words(Op::And, bitsOf(x), word(Magnitude)), word(Least));
  }
  size_t signedZero(size_t x) {
    return apply(Op::Bits, Element::U32, Element::F32,
                 words(Op::And, bitsOf(x), word(Sign)));
  }
  size_t flush(size_t x) {
    return apply(Op::Select, Element::F32, Element::F32, tiny(x), signedZero(x),
                 x);
  }
  size_t positive(size_t x) {
    return apply(Op::Select, Element::F32, Element::F32, tiny(x),
                 literal(Element::F32, 0), x);
  }
  // By which reductions order numbers, with one for NaN.
  size_t orderKey(size_t x, uint32_t nan) {
    const auto y = bitsOf(flush(x));
    const auto less = [&](size_t a, size_t b) {
      return apply(Op::Less, Element::U32, Element::Bool, a, b);
    };
    const auto key =
        apply(Op::Select, Element::U32, Element::U32, less(y, word(Sign)), y,
              words(Op::Xor, y, word(Magnitude)));
    const auto isNaN =
        less(word(0x7f800000), words(Op::And, bitsOf(x), word(Magnitude)));
    return apply(Op::Select, Element::I32, Element::I32, isNaN,
                 literal(Element::I32, nan),
                 apply(Op::Bits, Element::U32, Element::I32, key));
  }
  size_t product(size_t x, size_t y) {
    const auto raw = apply(Op::Multiply, Element::F32, Element::F32, x, y);
    const auto significand = [&](size_t v) {
      return words(Op::Or, words(Op::And, bitsOf(v), word(0x007fffff)),
                   word(Least));
    };
    const auto low = words(Op::Multiply, significand(x), significand(y));
    const auto below = apply(
        Op::Bits, Element::I32, Element::U32,
        apply(Op::ShiftRight, Element::I32, Element::I32,
              apply(Op::Bits, Element::U32, Element::I32, low), word(31)));
    const auto magnitude =
        words(Op::Add, words(Op::And, bitsOf(raw), word(Magnitude)), below);
    return apply(
        Op::Select, Element::F32, Element::F32,
        apply(Op::Less, Element::U32, Element::Bool, magnitude, word(Least)),
        signedZero(raw), raw);
  }
  size_t quotient(size_t x, size_t y) {
    const auto raw = apply(Op::Divide, Element::F32, Element::F32, x, y);
    const auto magnitude = [&](size_t v) {
      return words(Op::And, bitsOf(v), word(Magnitude));
    };
    const auto integer = [&](size_t v) {
      return apply(Op::Bits, Element::U32, Element::I32, v);
    };
    const auto edge = apply(Op::Equal, Element::U32, Element::Bool,
                            magnitude(raw), word(Least));
    const auto lower =
        apply(Op::Less, Element::I32, Element::Bool, integer(magnitude(x)),
              integer(words(Op::Subtract, magnitude(y), word(126u << 23))));
    const auto up = apply(Op::And, Element::Bool, Element::Bool, edge, lower);
    return apply(Op::Select, Element::F32, Element::F32,
                 apply(Op::Or, Element::Bool, Element::Bool, tiny(raw), up),
                 signedZero(raw), raw);
  }
  void grow() {
    static constexpr std::array Integers{
        Op::Add,       Op::Subtract, Op::Multiply,       Op::Divide,
        Op::Remainder, Op::Minimum,  Op::Maximum,        Op::And,
        Op::Or,        Op::Xor,      Op::ShiftLeft,      Op::ShiftRight,
        Op::Not,       Op::Negate,   Op::Less,           Op::LessEqual,
        Op::Equal,     Op::NotEqual, Op::OrderedMinimum, Op::OrderedMaximum};
    static constexpr std::array Numbers{Op::Add,
                                        Op::Add,
                                        Op::Subtract,
                                        Op::Multiply,
                                        Op::Multiply,
                                        Op::Divide,
                                        Op::Minimum,
                                        Op::Maximum,
                                        Op::OrderedMinimum,
                                        Op::OrderedMaximum,
                                        Op::Negate,
                                        Op::Absolute,
                                        Op::Floor,
                                        Op::SquareRoot,
                                        Op::Exponential,
                                        Op::Logarithm,
                                        Op::HyperbolicTangent,
                                        Op::FusedMultiplyAdd,
                                        Op::Less,
                                        Op::LessEqual,
                                        Op::Equal,
                                        Op::NotEqual};
    static constexpr std::array All{Element::U32, Element::I32, Element::F32,
                                    Element::F16};
    const auto compares = [](Op op) {
      return op == Op::Less || op == Op::LessEqual || op == Op::Equal ||
             op == Op::NotEqual;
    };
    const auto f32 = [&] { return operand(Element::F32); };
    switch (pick(12)) {
    case 0:
    case 1:
    case 2: {
      const auto e = pick(2) ? Element::U32 : Element::I32;
      const auto op = Integers[pick(uint32_t(Integers.size()))];
      if (e == Element::U32 && op == Op::Negate)
        return;
      const bool shift = op == Op::ShiftLeft || op == Op::ShiftRight;
      const auto a = operand(e);
      apply(op, e, compares(op) ? Element::Bool : e, a,
            arity(op) == 1 ? 0 : operand(shift ? Element::U32 : e));
      return;
    }
    case 3:
    case 4:
    case 5: {
      const auto e = pick(3) ? Element::F32 : Element::F16;
      const auto op = Numbers[pick(uint32_t(Numbers.size()))];
      const auto n = arity(op);
      const auto a = operand(e), b = n > 1 ? operand(e) : 0,
                 c = n > 2 ? operand(e) : 0;
      apply(op, e, compares(op) ? Element::Bool : e, a, b, c);
      return;
    }
    case 6: {
      const auto from = All[pick(4)], to = All[pick(4)];
      if (from != to)
        apply(Op::Convert, from, to, operand(from));
      return;
    }
    case 7: { // the same bits as another type
      const auto from = All[pick(3)], to = All[pick(3)];
      apply(Op::Bits, from, to, operand(from));
      return;
    }
    case 8: {
      const auto e = All[pick(4)];
      const auto condition = operand(Element::Bool);
      const auto a = operand(e);
      apply(Op::Select, e, e, condition, a, operand(e));
      return;
    }
    case 9: {
      static constexpr std::array Logic{Op::And, Op::Or, Op::Not, Op::Equal};
      const auto op = Logic[pick(4)];
      const auto a = operand(Element::Bool);
      apply(op, Element::Bool, Element::Bool, a,
            arity(op) == 1 ? 0 : operand(Element::Bool));
      return;
    }
    case 10: {
      const auto x = f32();
      if (pick(3) == 0) {
        // Extrema of keys and numbers near those of the infinities.
        static constexpr std::array<uint32_t, 8> Near{
            0x7f800000, 0x7f7fffff, 0x7f800001, 0x7fffffff,
            0x807fffff, 0x80800000, 0x807ffffe, 0x80000000};
        auto key = orderKey(x, Near[pick(8)]);
        for (auto count = pick(3) + 1; count; --count)
          key = apply(pick(2) ? Op::Minimum : Op::Maximum, Element::I32,
                      Element::I32, key,
                      pick(3) ? literal(Element::I32, Near[pick(8)])
                              : orderKey(f32(), Near[pick(8)]));
        return;
      }
      if (pick(2)) {
        flush(x);
        return;
      }
      positive(pick(2) ? x
                       : apply(Op::Add, Element::F32, Element::F32, x, f32()));
      return;
    }
    default: {
      const auto x = pick(8) ? flush(f32()) : f32(),
                 y = pick(8) ? flush(f32()) : f32();
      pick(2) ? product(x, y) : quotient(x, y);
      return;
    }
    }
  }
  static uint32_t replaced(Element e, uint32_t x, uint32_t nan) {
    return !isNaN(e, x) ? x
           : e == Element::F32
               ? nan
               : (nan >> 16 & 0x8000) | 0x7c00 | (nan >> 13 & 0x3ff);
  }
  // As written. In the first variants every operation gives the same NaN, of
  // which some have extreme bits. Two others
  // each give NaNs with opposite bits.
  Run run(const std::vector<uint32_t> &inputs, size_t variant, bool flushes) {
    Run r;
    std::mt19937 any(uint32_t(variant + 1) / 2);
    for (const auto &s : steps) {
      const auto flushed = [&](Element e, uint32_t x) {
        return flushes && e == Element::F32 && isTiny(x) ? x & Sign : x;
      };
      const uint32_t some = uint32_t(any());
      static constexpr std::array<uint32_t, 3> Fixed{0x7fc00000, 0x7fffffff,
                                                     0xff800001};
      const uint32_t nan = variant < Fixed.size()
                               ? Fixed[variant]
                               : 0x7f800000 | (variant % 2 ? some : ~some);
      std::array<uint32_t, 3> x{};
      bool ordinary = true;
      uint32_t bits = s.literal;
      if (s.op == Op::Load)
        bits = replaced(s.to, inputs[s.literal], nan);
      else if (s.op != Op::Literal) {
        for (size_t i = 0; i < arity(s.op); ++i) {
          x[i] = r.bits[s.operands[i]];
          ordinary &= r.ordinary[s.operands[i]];
        }
        if (s.op == Op::Bits)
          bits = x[0];
        else if (s.op == Op::Select)
          bits = x[0] ? x[1] : x[2];
        else {
          for (auto &v : x)
            v = flushed(s.from, v);
          bits = arithmetic::apply(s.op, s.from, s.to, x[0], x[1], x[2]);
          // Signs change, and extrema choose, without looking at the number.
          if (s.op != Op::Negate && s.op != Op::Absolute &&
              s.op != Op::Minimum && s.op != Op::Maximum)
            bits = replaced(s.to, bits, nan);
          if (s.to == Element::F32) {
            ordinary &= !isTiny(bits);
            bits = flushed(s.to, bits);
          }
          if (s.from == Element::F32 && s.op == Op::Multiply) {
            const auto exact = std::fabs(double(number(x[0])) * number(x[1]));
            ordinary &= !(exact != 0 && exact < 0x1p-126);
          }
          if (s.from == Element::F32 && s.op == Op::Divide) {
            const double a = std::fabs(number(x[0])),
                         b = std::fabs(number(x[1]));
            ordinary &= !(a != 0 && std::isfinite(b) && a < b * 0x1p-126);
          }
        }
      }
      if (s.to == Element::F32)
        ordinary &= !isTiny(bits);
      r.bits.push_back(bits);
      r.ordinary.push_back(ordinary);
    }
    return r;
  }
};
template <class F> void parallel(size_t n, F f) {
  std::atomic<size_t> next = 0;
  std::mutex mutex;
  std::string error;
  std::vector<std::thread> threads;
  for (size_t t = 0; t < std::max(1u, std::thread::hardware_concurrency()); ++t)
    threads.emplace_back([&] {
      try {
        for (size_t i; (i = next++) < n;)
          f(i);
      } catch (const std::exception &e) {
        const std::lock_guard lock(mutex);
        error = e.what();
        next = n;
      }
    });
  for (auto &thread : threads)
    thread.join();
  require(error.empty(), error);
}
void rules(size_t count, uint32_t seed) {
  std::atomic<size_t> compared = 0;
  parallel(count, [&](size_t i) {
    const auto own = seed + uint32_t(i);
    for (auto tiny : {Tiny::Exact, Tiny::Never}) {
      Expressions e(own, tiny);
      try {
        e.check();
      } catch (const std::exception &error) {
        throw std::runtime_error(
            "seed " + std::to_string(own) +
            (tiny == Tiny::Never ? " without tiny numbers: " : ": ") +
            error.what());
      }
      compared += e.compared;
    }
  });
  require(compared > count * 1000, "too few values were compared");
  std::cout << compared << " values agree\n";
}
} // namespace
int main(int argc, char **argv) {
  try {
    // [COUNT [SEED]]
    rules(argc > 1 ? std::stoul(argv[1]) : 3000,
          argc > 2 ? uint32_t(std::stoul(argv[2])) : 1);
    std::cout << "Kernel value contracts passed\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << "\n";
    return 1;
  }
}
