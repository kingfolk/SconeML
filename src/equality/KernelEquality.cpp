#include "src/equality/KernelEquality.h"
#include "src/equality/ProgramValues.h"
#include "src/equality/ValueProver.h"
#include "src/kernel/KernelArithmetic.h"
#include "src/kernel/KernelRuntime.h"
#include "src/tensor/TensorProgramAPI.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
namespace sconeml::equality {
namespace {
using namespace kernel;
using tensor::TensorDType;
using Words = std::vector<uint32_t>;
constexpr size_t None = size_t(-1);
// Numbers of values that evaluations may compute, and of trials.
constexpr size_t MaxEvaluated = 100'000'000, MaxTrials = 10'000;

Element element(TensorDType type) {
  return type == TensorDType::I32   ? Element::I32
         : type == TensorDType::F16 ? Element::F16
                                    : Element::F32;
}
bool isNaN(TensorDType type, uint32_t bits) {
  return type == TensorDType::F32   ? (bits & 0x7fffffff) > 0x7f800000
         : type == TensorDType::F16 ? (bits & 0x7fff) > 0x7c00
                                    : false;
}
bool isSame(TensorDType type, uint32_t a, uint32_t b) {
  return a == b || (isNaN(type, a) && isNaN(type, b));
}
std::string show(TensorDType type, uint32_t bits) {
  char text[64];
  if (type == TensorDType::I32)
    std::snprintf(text, sizeof text, "%d", int32_t(bits));
  else
    std::snprintf(text, sizeof text,
                  type == TensorDType::F16 ? "%.5g (0x%04x)" : "%.9g (0x%08x)",
                  double(arithmetic::real(element(type), bits)), bits);
  return text;
}
bool uses(const std::vector<Statement> &body, Op op);
bool uses(const Expression &e, Op op) {
  return e.op == op ||
         std::any_of(e.operands.begin(), e.operands.end(),
                     [&](const Expression &x) { return uses(x, op); });
}
bool uses(const std::vector<Statement> &body, Op op) {
  return std::any_of(body.begin(), body.end(), [&](const Statement &s) {
    return uses(s.body, op) || uses(s.otherwise, op) ||
           std::any_of(s.values.begin(), s.values.end(),
                       [&](const Expression &x) { return uses(x, op); });
  });
}

// What the buffers of a launch hold before it, in elements of the program. For
// results this is what remains where the kernel does not write.
struct Contents {
  std::vector<Words> arguments, results;
};

class Comparison {
public:
  Comparison(const Kernel &kernel, const EqualityCase &c,
             const EqualityOptions &options)
      : kernel(kernel), program(c.program), c(c), options(options) {
    const auto count = kernel.bufferCount();
    if (c.arguments.size() != program.arguments().size() ||
        c.results.size() != program.results().size())
      throw std::invalid_argument("not every value has a buffer");
    std::vector<uint8_t> bound(count);
    const auto bind = [&](size_t buffer, Space space) {
      if (buffer >= count || bound[buffer]++ ||
          kernel.arrays[buffer].space != space)
        throw std::invalid_argument("the buffers do not fit the program");
    };
    findLiterals();
    lengths.resize(count);
    for (size_t i = 0; i < c.arguments.size(); ++i)
      if (const auto buffer = c.arguments[i]) {
        bind(*buffer, Space::Input);
        setLength(*buffer, program.arguments()[i].elementCount,
                  program.argumentType(i));
      }
    for (size_t r = 0; r < c.results.size(); ++r) {
      bind(c.results[r], Space::Output);
      setLength(c.results[r], tensor::tensorProgramElements(result(r).shape),
                result(r).dtype);
    }
    if (std::find(bound.begin(), bound.end(), 0) != bound.end())
      throw std::invalid_argument("a buffer belongs to no value");
  }

  EqualityResult run() {
    EqualityResult r;
    if (!problem.empty()) {
      r.verdict = Verdict::Refuted, r.message = problem;
      return r;
    }
    try {
      validateKernelLaunch(kernel, sizes());
    } catch (const std::invalid_argument &e) {
      r.verdict = Verdict::Refuted;
      r.message =
          std::string("the kernel does not accept this launch: ") + e.what();
      return r;
    }
    Attempt attempt(Tiny::Exact);
    const auto exact = compare(attempt, !options.ignoreTiny);
    if (exact.empty()) {
      r.verdict = Verdict::Proven;
      return r;
    }
    if (isTooLong) {
      r.message = exact, r.places = std::move(places);
      return r;
    }
    // Without tiny numbers, as an answer or as a hint.
    Attempt ordinary(Tiny::Never);
    const auto rest = compare(ordinary, options.ignoreTiny);
    r.equalUnlessTiny = rest.empty();
    if (options.ignoreTiny && r.equalUnlessTiny) {
      r.verdict = Verdict::Proven;
      return r;
    }
    if ((r.difference = search(attempt))) {
      const auto &d = *r.difference;
      const auto type = result(d.result).dtype;
      r.verdict = Verdict::Refuted;
      r.message = name(d.result, d.index) + " is " + show(type, d.actual) +
                  ", but the program gives " + show(type, d.expected);
    } else
      r.message = options.ignoreTiny ? rest : exact;
    if (!r.difference)
      r.places = std::move(places);
    if (r.equalUnlessTiny)
      r.message += "; they are equal if no number is tiny, that is, nonzero "
                   "and below 2^-126";
    return r;
  }

private:
  const Kernel &kernel;
  const tensor::TensorProgram &program;
  const EqualityCase &c;
  const EqualityOptions options;
  std::vector<uint32_t> lengths; // of the buffers in their own elements
  std::string problem;           // with the lengths
  std::vector<Place> places;     // of what is open
  bool isTooLong = false;        // a loop of the kernel
  struct Attempt {
    explicit Attempt(Tiny tiny) : values(tiny) {}
    Values values;
    // By result, as the program defines them and as the kernel computes them,
    // the latter for each lane count that was tried. Empty without an answer.
    std::vector<std::vector<ValueId>> expected;
    std::vector<std::vector<std::vector<ValueId>>> actual;
  };

  const tensor::TensorValue &result(size_t r) const {
    return program.values()[program.results()[r]];
  }
  KernelLaunchSizes sizes() const { return {lengths, c.parameters, c.groups}; }
  // A step of a loop takes time for each thread of a group. A kernel that needs
  // more usually counts to a number that wrapped around.
  size_t steps(size_t ofThreads) const {
    return ofThreads / kernel.group[0] / kernel.group[1] / kernel.group[2];
  }
  void setLength(size_t buffer, size_t elements, TensorDType type) {
    const auto &array = kernel.arrays[buffer];
    const auto bytes = elements * tensor::elementBytes(type);
    if (bytes % array.type.bytes())
      problem = "the buffer " + array.name + " has " + std::to_string(bytes) +
                " bytes, which are not whole elements of the kernel";
    lengths[buffer] = uint32_t(bytes / array.type.bytes());
  }
  std::string name(size_t r, size_t index) const {
    return kernel.arrays[c.results[r]].name + "[" + std::to_string(index) + "]";
  }

  // Between elements of the program and components of a buffer, of which one
  // may be twice as wide as the other. The first number is the lower half.
  static ValueId word(Values &v, Op op, ValueId a, ValueId b) {
    return v.apply(op, Element::U32, Element::U32, a, b);
  }
  static std::vector<ValueId> join(Values &v, std::span<const ValueId> halves) {
    std::vector<ValueId> result;
    for (size_t i = 0; i + 1 < halves.size(); i += 2)
      result.push_back(
          word(v, Op::Or, halves[i],
               word(v, Op::ShiftLeft, halves[i + 1], v.constant(16))));
    return result;
  }
  static std::vector<ValueId> split(Values &v, std::span<const ValueId> words) {
    std::vector<ValueId> result;
    for (auto x : words) {
      result.push_back(word(v, Op::And, x, v.constant(0xffff)));
      result.push_back(word(v, Op::ShiftRight, x, v.constant(16)));
    }
    return result;
  }
  static std::vector<ValueId> resize(Values &v, std::vector<ValueId> x,
                                     size_t from, size_t to) {
    return from == to ? std::move(x) : from < to ? join(v, x) : split(v, x);
  }

  // Empty if the results are equal, and otherwise what stays open.
  std::string compare(Attempt &a, bool askSolver) {
    places.clear();
    auto &v = a.values;
    try {
      std::vector<std::vector<ValueId>> arguments, contents(lengths.size());
      for (size_t i = 0; i < c.arguments.size(); ++i) {
        const auto type = program.argumentType(i);
        auto &x = arguments.emplace_back();
        for (size_t k = 0; k < program.arguments()[i].elementCount; ++k)
          x.push_back(v.input(uint32_t(i), uint32_t(k), element(type)));
        if (const auto buffer = c.arguments[i])
          contents[*buffer] =
              resize(v, x, tensor::elementBytes(type),
                     kernel.arrays[*buffer].type.componentBytes());
      }
      for (size_t r = 0; r < c.results.size(); ++r) {
        const auto buffer = c.results[r];
        const auto type = kernel.arrays[buffer].type;
        for (size_t k = 0; k < size_t(lengths[buffer]) * type.width; ++k)
          contents[buffer].push_back(v.input(uint32_t(c.arguments.size() + r),
                                             uint32_t(k), type.element));
      }
      a.expected = programValues(program, v, arguments);
      const auto attempt = [&](uint32_t lanes) {
        auto buffers = runKernelSymbolic(
            kernel, sizes(), v,
            {.contents = contents, .lanes = lanes, .steps = steps(20'000'000)});
        auto &actual = a.actual.emplace_back();
        for (size_t r = 0; r < c.results.size(); ++r)
          actual.push_back(
              resize(v, std::move(buffers[c.results[r]]),
                     kernel.arrays[c.results[r]].type.componentBytes(),
                     tensor::elementBytes(result(r).dtype)));
      };
      try {
        attempt(0);
      } catch (const KernelDataDependence &) {
        if (kernel.subgroup || !uses(kernel.body, Op::LaneCount))
          throw;
        for (uint32_t lanes = 1; lanes <= 128; lanes *= 2)
          attempt(lanes);
      }
    } catch (const KernelFault &e) { // or an error of another property
      a.actual.clear();
      places = e.details.places;
      isTooLong = dynamic_cast<const KernelLoopLimit *>(&e);
      return std::string("cannot follow the kernel: ") + e.what();
    } catch (const UnsupportedProgram &e) {
      a.expected.clear();
      return std::string("cannot follow the program: ") + e.what();
    } catch (const std::length_error &) {
      a.expected.clear(), a.actual.clear();
      return "the launch is too large for a proof";
    }
    return decide(a, askSolver);
  }
  auto lookup(const Contents &x) const {
    return [this, &x](uint32_t array, uint32_t i) {
      const auto count = c.arguments.size();
      if (array < count)
        return x.arguments[array][i];
      // What a result held before may have other components in the kernel.
      const auto r = array - count;
      const auto size = tensor::elementBytes(result(r).dtype),
                 own = kernel.arrays[c.results[r]].type.componentBytes();
      const auto &words = x.results[r];
      return size == own  ? words[i]
             : size > own ? words[i / 2] >> (i % 2 * 16) & 0xffff
                          : words[2 * i] | words[2 * i + 1] << 16;
    };
  }
  struct Open {
    size_t run, result, index;
  };
  std::string decide(Attempt &a, bool askSolver) {
    auto &v = a.values;
    std::vector<Open> open;
    const auto each = [&](auto f) {
      for (size_t run = 0; run < a.actual.size(); ++run)
        for (size_t r = 0; r < a.expected.size(); ++r)
          for (size_t i = 0; i < a.expected[r].size(); ++i)
            f(Open{run, r, i});
    };
    each([&](Open o) {
      if (a.actual[o.run][o.result][o.index] != a.expected[o.result][o.index])
        open.push_back(o);
    });
    if (open.empty())
      return {};
    // Sums of integers and the like in another order.
    std::vector<ValueId> roots;
    for (const auto &o : open) {
      roots.push_back(a.expected[o.result][o.index]);
      roots.push_back(a.actual[o.run][o.result][o.index]);
    }
    try {
      roots = v.canonical(roots);
    } catch (const std::length_error &) {
      return "the launch is too large for a proof";
    }
    std::vector<ValuePair> pairs;
    std::vector<Open> remaining;
    for (size_t i = 0; i < open.size(); ++i)
      if (roots[2 * i] != roots[2 * i + 1]) {
        remaining.push_back(open[i]);
        pairs.push_back({roots[2 * i], roots[2 * i + 1],
                         element(result(open[i].result).dtype)});
      }
    if (pairs.empty())
      return {};
    // A quick look for a difference saves questions without a proof.
    size_t at = 0;
    OpenPart part{pairs[0].a, pairs[0].b};
    if (askSolver && options.timeoutMs &&
        !differs(a, 4, v.tiny() == Tiny::Never)) {
      std::vector<std::optional<OpenPart>> rest;
      try {
        rest = proveInSteps(v, pairs, trials(v.tiny() == Tiny::Never),
                            options.timeoutMs);
      } catch (const std::length_error &) {
        return "the launch is too large for a proof";
      }
      const auto first = std::find_if(rest.begin(), rest.end(),
                                      [](const auto &x) { return bool(x); });
      if (first == rest.end())
        return {};
      at = size_t(first - rest.begin());
      part = **first;
    }
    const auto element = name(remaining[at].result, remaining[at].index);
    if (part.kind != OpenPart::Kind::Any) {
      const bool greatest = part.kind == OpenPart::Kind::Greatest;
      const auto row = "cannot show that " + element + " is the " +
                       (greatest ? "greatest" : "least") +
                       " number of a row, since ";
      if (part.of.empty())
        return row + "the kernel takes " + v.text(part.b, names(), 5) +
               " where the row has " + v.text(part.a, names(), 5);
      std::string of = v.text(part.of[0], names(), 2);
      if (part.of.size() > 1)
        of += " and " + v.text(part.of[1], names(), 2);
      return row + "it is open whether the kernel gets that of " + of + " by " +
             v.text(part.b, names(), 5) +
             "; NaN is beyond all numbers, and -0 is below 0";
    }
    // Deep enough to show a difference.
    std::array<std::string, 2> text;
    for (size_t depth = 3; depth < 9 && text[0] == text[1]; ++depth) {
      const std::array deeper{v.text(part.a, names(), depth),
                              v.text(part.b, names(), depth)};
      if (depth > 3 && deeper[0].size() + deeper[1].size() > 2000)
        break;
      text = deeper;
    }
    return part.a == pairs[at].a && part.b == pairs[at].b
               ? "cannot show that " + element + " is " + text[0] +
                     ", since the kernel computes " + text[1]
               : "cannot show that " + element +
                     " is right: where the program has " + text[0] +
                     ", the kernel computes " + text[1];
  }
  // With more numbers that programs treat in another way.
  Trials trials(bool ordinary) {
    return [this, ordinary](size_t trial) -> Trial {
      auto x = std::make_shared<Contents>(contents(trial, ordinary));
      for (size_t i = 0; i < c.arguments.size() && trial % 3; ++i)
        if (const auto type = program.argumentType(i); type != TensorDType::I32)
          for (auto &word : x->arguments[i])
            if (const auto any = uint32_t(random()); any % 8 == 0) {
              static constexpr std::array<uint32_t, 5> Special{
                  0x7fc00000, 0x7f800000, 0xff800000, 0, 0x80000000};
              const auto bits = Special[any / 8 % Special.size()];
              word = type == TensorDType::F32
                         ? bits
                         : arithmetic::halfBits(
                               double(arithmetic::real(Element::F32, bits)));
            }
      return [this, x](uint32_t array, uint32_t i) {
        return lookup(*x)(array, i);
      };
    };
  }
  std::function<std::string(uint32_t, uint32_t)> names() const {
    return [this](uint32_t array, uint32_t i) {
      const auto at = "[" + std::to_string(i) + "]";
      const auto count = c.arguments.size();
      return array < count
                 ? program.arguments()[array].name + at
                 : "the old " + kernel.arrays[c.results[array - count]].name +
                       at;
    };
  }

  // Inputs that tell wrong results from right ones.
  std::mt19937 random{1};
  // Numbers in the kernel, which its conditions may compare with inputs.
  std::vector<uint32_t> integers, floats, halves;
  void findLiterals() {
    for (auto element : {Element::I32, Element::U32})
      for (auto x : literalsOf(kernel, element))
        integers.insert(integers.end(), {x, x - 1, x + 1});
    const auto own = [&](Element element) {
      const auto found = literalsOf(kernel, element);
      return std::vector<uint32_t>(found.begin(), found.end());
    };
    floats = own(Element::F32), halves = own(Element::F16);
  }
  uint32_t number(TensorDType type, size_t trial, size_t position,
                  bool ordinary) {
    // Either sign.
    static constexpr std::array<uint32_t, 16> Floats{
        0,          0x3f800000, 0x40400000, 0x3f7fffff, 0x00800000, 0x00800001,
        0x007fffff, 0x00000001, 0x7f800000, 0x7fc00000, 0x7f7fffff, 0x20000000,
        0x1fffffff, 0x33800000, 0x4b800001, 0x4effffff};
    static constexpr std::array<uint32_t, 9> Halves{
        0, 0x3c00, 1, 0x03ff, 0x0400, 0x7c00, 0x7e00, 0x7bff, 0x3bff};
    static constexpr std::array<uint32_t, 10> Integers{
        0,          1,          2,          0xffffffff, 0x7fffffff,
        0x80000000, 0x80000001, 0x01000001, 31,         32};
    const auto any = uint32_t(random());
    const auto of = [&](double x) {
      return type == TensorDType::I32   ? uint32_t(int32_t(x))
             : type == TensorDType::F16 ? arithmetic::halfBits(x)
                                        : arithmetic::bits(float(x));
    };
    switch (trial % (ordinary ? 3 : 5)) {
    case 0: // small numbers, all different if they are few
      return trial ? of(double(int(any % 41)) - 20) : of(double(position + 1));
    case 1: // which round
      return type == TensorDType::I32 ? any
             : type == TensorDType::F16
                 ? 0x3400 + any % 0x1000 + (any >> 16 & 0x8000)
                 : 0x3e000000 + any % 0x03000000 + (any & 0x80000000);
    case 2: // rarely something special, among small numbers or zeros
      if (any % 5)
        return trial % 2 ? 0 : of(double(int(any / 5 % 9)) - 4);
      [[fallthrough]];
    case 3: {
      const auto pick = [&](const auto &list) {
        const auto &own = type == TensorDType::I32   ? integers
                          : type == TensorDType::F16 ? halves
                                                     : floats;
        const auto bits = own.empty() || any >> 30 & 1
                              ? list[(any >> 8) % list.size()]
                              : own[(any >> 8) % own.size()];
        const bool isTiny = type == TensorDType::F32 && bits & 0x7fffffff &&
                            !(bits & 0x7f800000);
        return ordinary && isTiny ? 0u : bits;
      };
      const auto sign = any & 0x80000000;
      return type == TensorDType::I32   ? pick(Integers)
             : type == TensorDType::F16 ? pick(Halves) ^ sign >> 16
                                        : pick(Floats) ^ sign;
    }
    default: // whose products are tiny or huge
      return type == TensorDType::I32 ? any
             : type == TensorDType::F16
                 ? any & 0xffff
                 : (any & 0x80ffffff) |
                       (random() % 3 ? 0x1f000000 + (any >> 7 & 0x01000000)
                                     : 0x5f000000);
    }
  }
  // `ordinary` avoids most tiny numbers.
  Contents contents(size_t trial, bool ordinary) {
    Contents x;
    size_t position = 0;
    for (size_t i = 0; i < c.arguments.size(); ++i) {
      auto &words = x.arguments.emplace_back();
      for (size_t k = 0; k < program.arguments()[i].elementCount; ++k)
        words.push_back(
            number(program.argumentType(i), trial, position++, ordinary));
    }
    for (size_t r = 0; r < c.results.size(); ++r)
      x.results.emplace_back(tensor::tensorProgramElements(result(r).shape),
                             result(r).dtype == TensorDType::F16 ? 0x5a5a
                                                                 : 0x5a5a5a5a);
    return x;
  }
  static std::vector<std::byte> bytes(const Words &words, TensorDType type) {
    const auto size = tensor::elementBytes(type);
    std::vector<std::byte> result(words.size() * size);
    for (size_t i = 0; i < words.size(); ++i)
      std::memcpy(&result[i * size], &words[i], size);
    return result;
  }
  static uint32_t load(std::span<const std::byte> from, size_t size, size_t i) {
    uint32_t bits = 0;
    std::memcpy(&bits, &from[i * size], size);
    return bits;
  }
  // The first element that is different after the interpreter and the CPU
  // backend ran. This alone counts as a refutation.
  std::optional<EqualityResult::Difference> confirm(const Contents &x) {
    std::vector<std::vector<std::byte>> in, out;
    for (size_t i = 0; i < x.arguments.size(); ++i)
      in.push_back(bytes(x.arguments[i], program.argumentType(i)));
    for (size_t r = 0; r < x.results.size(); ++r)
      out.push_back(bytes(x.results[r], result(r).dtype));
    std::vector<std::unique_ptr<runtime::DeviceBuffer>> storage(lengths.size());
    std::vector<runtime::DeviceBuffer *> buffers(lengths.size());
    const auto place = [&](size_t buffer, const std::vector<std::byte> &data) {
      storage[buffer] = std::make_unique<runtime::DeviceBuffer>(data.size());
      storage[buffer]->write(0, data);
      buffers[buffer] = storage[buffer].get();
    };
    for (size_t i = 0; i < in.size(); ++i)
      if (c.arguments[i])
        place(*c.arguments[i], in[i]);
    for (size_t r = 0; r < out.size(); ++r)
      place(c.results[r], out[r]);
    try {
      runKernelCPU(kernel, {buffers, c.parameters, c.groups},
                   {.reportRaces = false,
                    .reportUndefined = false,
                    .steps = steps(20'000'000)});
    } catch (const KernelLoopLimit &) {
      isTooLong = true;
      return {};
    } catch (const KernelFault &) {
      return {}; // of another property
    }
    std::vector<std::span<const std::byte>> from(in.begin(), in.end());
    std::vector<std::span<std::byte>> to(out.begin(), out.end());
    tensor::executeTensorProgramBytes(program, from, to);
    for (size_t r = 0; r < out.size(); ++r) {
      const auto type = result(r).dtype;
      const auto size = tensor::elementBytes(type);
      const auto actual = storage[c.results[r]]->contents();
      for (size_t i = 0; i < x.results[r].size(); ++i) {
        const auto want = load(out[r], size, i), got = load(actual, size, i);
        if (!isSame(type, want, got))
          return EqualityResult::Difference{launch(in, x), r, i, want, got};
      }
    }
    return {};
  }
  KernelCounterexample launch(const std::vector<std::vector<std::byte>> &in,
                              const Contents &x) const {
    KernelCounterexample result{c.groups, lengths, c.parameters, {}};
    const auto add = [&](size_t buffer, std::span<const std::byte> data) {
      const auto type = kernel.arrays[buffer].type;
      const auto size = type.componentBytes();
      for (size_t i = 0; i < data.size() / size; ++i)
        if (const auto bits = load(data, size, i))
          result.contents.push_back({uint32_t(buffer), uint32_t(i / type.width),
                                     uint32_t(i % type.width), bits});
    };
    for (size_t i = 0; i < in.size(); ++i)
      if (c.arguments[i])
        add(*c.arguments[i], in[i]);
    for (size_t r = 0; r < x.results.size(); ++r)
      add(c.results[r], bytes(x.results[r], this->result(r).dtype));
    return result;
  }

  // The same by the values of both, which is faster.
  struct Found {
    Contents contents;
    size_t result, index;
  };
  static bool canEvaluate(const Attempt &a) {
    return !a.expected.empty() && !a.actual.empty();
  }
  std::optional<Found> differs(const Attempt &a, size_t trials, bool ordinary) {
    if (!canEvaluate(a))
      return {};
    const auto &actual = a.actual[0];
    std::vector<ValueId> roots;
    for (size_t r = 0; r < a.expected.size(); ++r)
      for (size_t i = 0; i < a.expected[r].size(); ++i)
        if (a.expected[r][i] != actual[r][i]) {
          roots.push_back(a.expected[r][i]);
          roots.push_back(actual[r][i]);
        }
    trials =
        std::min(trials, std::max<size_t>(4, MaxEvaluated / a.values.size()));
    for (size_t trial = 0; trial < trials; ++trial) {
      auto x = contents(trial, ordinary);
      const auto e = a.values.evaluate(roots, lookup(x));
      if (e.hasUnknown || (ordinary && !e.ordinary))
        continue;
      for (size_t r = 0; r < a.expected.size(); ++r)
        for (size_t i = 0; i < a.expected[r].size(); ++i)
          if (a.expected[r][i] != actual[r][i] &&
              !isSame(result(r).dtype, e.bits[a.expected[r][i]],
                      e.bits[actual[r][i]]))
            return Found{std::move(x), r, i};
    }
    return {};
  }
  // Fewer and simpler numbers with the same element wrong.
  void simplify(const Attempt &a, Found &found) {
    const std::array roots{a.expected[found.result][found.index],
                           a.actual[0][found.result][found.index]};
    size_t evaluations = std::min<size_t>(400, MaxEvaluated / a.values.size());
    const auto isWrong = [&](const Contents &x) {
      if (!evaluations)
        return false;
      --evaluations;
      const auto e = a.values.evaluate(roots, lookup(x));
      return !e.hasUnknown && (!options.ignoreTiny || e.ordinary) &&
             !isSame(result(found.result).dtype, e.bits[roots[0]],
                     e.bits[roots[1]]);
    };
    const auto one = [&](size_t i) {
      const auto type = program.argumentType(i);
      return type == TensorDType::I32   ? 1u
             : type == TensorDType::F16 ? 0x3c00u
                                        : 0x3f800000u;
    };
    // Numbers that do not matter.
    std::vector<std::vector<uint8_t>> matters;
    for (const auto &words : found.contents.arguments)
      matters.emplace_back(words.size());
    const auto look = lookup(found.contents);
    a.values.evaluate(roots, [&](uint32_t array, uint32_t i) {
      if (array < matters.size())
        matters[array][i] = 1;
      return look(array, i);
    });
    for (size_t i = 0; i < matters.size(); ++i)
      for (size_t k = 0; k < matters[i].size(); ++k)
        if (!matters[i][k])
          found.contents.arguments[i][k] = 0;
    // The others together, then in smaller and smaller parts.
    for (size_t part = None; part; part = part == None ? 64 : part / 4)
      for (size_t i = 0; i < c.arguments.size(); ++i) {
        const auto size = found.contents.arguments[i].size();
        for (size_t begin = 0; begin < size && evaluations;
             begin += std::min(part, size)) {
          for (auto simple : {0u, one(i)}) {
            const auto &old = found.contents.arguments[i];
            const auto end = std::min(size, begin + std::min(part, size));
            const auto isDone = [&](uint32_t w) {
              return w == 0 || w == simple;
            };
            if (std::all_of(old.begin() + begin, old.begin() + end, isDone))
              break;
            auto x = found.contents;
            auto &words = x.arguments[i];
            std::fill(words.begin() + begin, words.begin() + end, simple);
            if (isWrong(x)) {
              found.contents = std::move(x);
              break;
            }
          }
        }
      }
  }
  std::optional<EqualityResult::Difference> search(const Attempt &a) {
    if (auto found = differs(a, MaxTrials, options.ignoreTiny)) {
      const auto first = found->contents;
      simplify(a, *found);
      // What the outputs held before rarely matters, except in this element.
      auto cleared = found->contents;
      for (auto &words : cleared.results)
        std::fill(words.begin(), words.end(), 0u);
      cleared.results[found->result][found->index] =
          first.results[found->result][found->index];
      for (const auto &x : {cleared, found->contents, first})
        if (auto difference = confirm(x))
          return difference;
    }
    // Without values, or for results that differ only on devices, a few runs.
    if (canEvaluate(a) && !hasUnknown(a))
      return {};
    for (size_t trial = 0; trial < 10; ++trial) {
      const auto x = contents(trial, options.ignoreTiny);
      if (!options.ignoreTiny || isOrdinary(a, x))
        if (auto difference = confirm(x); difference || isTooLong)
          return difference;
    }
    return {};
  }
  // Whether the program meets no tiny number.
  bool isOrdinary(const Attempt &a, const Contents &x) const {
    std::vector<ValueId> roots;
    for (const auto &r : a.expected)
      roots.insert(roots.end(), r.begin(), r.end());
    return !a.expected.empty() && a.values.evaluate(roots, lookup(x)).ordinary;
  }
  static bool hasUnknown(const Attempt &a) {
    std::vector<ValueId> roots;
    for (const auto &r : a.actual[0])
      roots.insert(roots.end(), r.begin(), r.end());
    return a.values.evaluate(roots, [](uint32_t, uint32_t) { return 0; })
        .hasUnknown;
  }
};
} // namespace
EqualityResult verifyKernelResult(const Kernel &kernel, const EqualityCase &c,
                                  const EqualityOptions &options) {
  return Comparison(kernel, c, options).run();
}
} // namespace sconeml::equality
