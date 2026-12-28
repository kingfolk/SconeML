#include "src/kernel/KernelArithmetic.h"
#include "src/kernel/KernelRuntime.h"
#include "src/kernel/KernelValues.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <stdexcept>
namespace sconeml::kernel {
namespace {
using Integer = __int128; // the parser bounds conditions to 120 bits
struct Requirements {
  const Kernel &kernel;
  const KernelLaunchSizes &launch;
  Integer leaf(const Expression &e) const {
    uint32_t bits = e.literal;
    if (e.op == Op::Parameter)
      bits = launch.parameters[e.reference];
    else if (e.op == Op::Length)
      bits = launch.lengths[e.reference];
    else if (e.op == Op::GroupCount)
      bits = launch.groups[e.literal];
    return e.type == Type::I32 ? Integer(int32_t(bits)) : Integer(bits);
  }
  Integer value(const Expression &e) const {
    if (e.operands.empty())
      return leaf(e);
    const auto a = value(e.operands[0]);
    const auto b = e.operands.size() > 1 ? value(e.operands[1]) : 0;
    switch (e.op) {
    case Op::Add:
      return a + b;
    case Op::Subtract:
      return a - b;
    case Op::Multiply:
      return a * b;
    case Op::Divide:
      return b ? a / b : 0;
    case Op::Remainder:
      return b ? a % b : 0;
    case Op::Negate:
      return -a;
    case Op::Absolute:
      return a < 0 ? -a : a;
    case Op::Minimum:
    case Op::OrderedMinimum:
      return b < a ? b : a;
    case Op::Maximum:
    case Op::OrderedMaximum:
      return a < b ? b : a;
    case Op::Less:
      return a < b;
    case Op::LessEqual:
      return a <= b;
    case Op::Equal:
      return a == b;
    case Op::NotEqual:
      return a != b;
    case Op::And:
      return a && b;
    case Op::Or:
      return a || b;
    case Op::Not:
      return !a;
    default:
      throw std::logic_error("unexpected operation in a requirement");
    }
  }
  static bool isGlobalCount(const Kernel &kernel, const Expression &e) {
    return e.op == Op::Multiply && e.operands[0].op == Op::GroupCount &&
           e.operands[1].op == Op::Literal &&
           e.operands[1].literal == kernel.group[e.operands[0].literal];
  }
  // OCaml syntax, and the values of the names in it.
  std::string text(const Expression &e, std::string &values,
                   bool nested = false) const {
    const bool threads = isGlobalCount(kernel, e);
    if (e.operands.empty() || threads) {
      const auto number = std::to_string(int64_t(value(e)));
      if (e.op == Op::Literal)
        return e.type == Type::Bool ? (e.literal ? "true" : "false")
                                    : number + (e.type == Type::I32 ? "l" : "");
      const auto &axis = threads ? e.operands[0] : e;
      const auto name =
          e.op == Op::Parameter ? kernel.parameters[e.reference].name
          : e.op == Op::Length
              ? "Array.length " + kernel.arrays[e.reference].name
              : std::string(threads ? "global_count." : "group_count.") +
                    "xyz"[axis.literal];
      if (const auto entry = name + " = " + number;
          (", " + values + ",").find(", " + entry + ",") == std::string::npos)
        values += (values.empty() ? "" : ", ") + entry;
      return name;
    }
    static const std::map<Op, const char *> infix{
        {Op::Add, " + "},         {Op::Subtract, " - "},
        {Op::Multiply, " * "},    {Op::Divide, " / "},
        {Op::Remainder, " mod "}, {Op::Less, " < "},
        {Op::LessEqual, " <= "},  {Op::Equal, " = "},
        {Op::NotEqual, " <> "},   {Op::And, " && "},
        {Op::Or, " || "}};
    std::string result;
    if (const auto found = infix.find(e.op); found != infix.end())
      result = text(e.operands[0], values, true) + found->second +
               text(e.operands[1], values, true);
    else {
      result = e.op == Op::Not              ? "not"
               : e.op == Op::Negate         ? "-"
               : e.op == Op::Absolute       ? "abs"
               : e.op == Op::Minimum        ? "min"
               : e.op == Op::Maximum        ? "max"
               : e.op == Op::OrderedMinimum ? "minimum"
                                            : "maximum";
      for (const auto &operand : e.operands)
        result += " " + text(operand, values, true);
    }
    return nested ? "(" + result + ")" : result;
  }
};
} // namespace
static void require(bool ok, const std::string &message) {
  if (!ok)
    throw std::invalid_argument(message);
}
static void requireCount(const Kernel &kernel, size_t given, size_t expected,
                         const char *what) {
  require(given == expected, "kernel " + kernel.name + " expects " +
                                 std::to_string(expected) + " " + what);
}
void validateKernelLaunch(const Kernel &kernel, const KernelLaunch &launch) {
  const auto buffers = kernel.bufferCount();
  requireCount(kernel, launch.buffers.size(), buffers, "buffers");
  std::vector<uint32_t> lengths;
  for (size_t i = 0; i < buffers; ++i) {
    const auto *buffer = launch.buffers[i];
    require(buffer, "kernel buffer is missing");
    const auto bytes = kernel.arrays[i].type.bytes();
    require(buffer->size() % bytes == 0 &&
                buffer->size() / bytes <= std::numeric_limits<uint32_t>::max(),
            "kernel buffer must hold whole elements, at most 2^32 - 1");
    lengths.push_back(uint32_t(buffer->size() / bytes));
    if (kernel.arrays[i].space == Space::Output)
      for (size_t j = 0; j < buffers; ++j)
        require(i == j || launch.buffers[j] != buffer,
                "output " + kernel.arrays[i].name +
                    " must not share a buffer with another binding");
  }
  validateKernelLaunch(
      kernel, KernelLaunchSizes{lengths, launch.parameters, launch.groups});
}
void validateKernelLaunch(const Kernel &kernel,
                          const KernelLaunchSizes &launch) {
  requireCount(kernel, launch.lengths.size(), kernel.bufferCount(), "buffers");
  requireCount(kernel, launch.parameters.size(), kernel.parameters.size(),
               "parameters");
  uint64_t threads = 1;
  for (size_t axis = 0; axis < 3; ++axis)
    if (launch.groups[axis]) {
      const uint64_t extent =
          uint64_t(launch.groups[axis]) * kernel.group[axis];
      require(extent <= std::numeric_limits<uint32_t>::max() / threads,
              "kernel launch exceeds 2^32 - 1 threads");
      threads *= extent;
    }
  if (!launch.groups[0] || !launch.groups[1] || !launch.groups[2])
    return;
  const Requirements requirements{kernel, launch};
  for (const auto &r : kernel.requirements)
    if (!requirements.value(r.condition)) {
      std::string values;
      const auto text = requirements.text(r.condition, values);
      require(false, "kernel " + kernel.name + " " + r.place.text() +
                         ": the launch does not meet the requirement " + text +
                         (values.empty() ? "" : ": " + values));
    }
}
namespace {
using namespace arithmetic;
// A number as its bits or, if `value` is not 0, one that depends on the
// contents of buffers.
struct Symbol {
  uint32_t bits = 0;
  ValueId value = 0;
  Symbol(uint32_t bits = 0) : bits(bits) {}
  Symbol(const Values &values, ValueId v) {
    if (values.isConstant(v))
      bits = values[v].literal;
    else
      value = v;
  }
  bool operator==(const Symbol &) const = default;
};
using Mask = std::vector<uint8_t>;
constexpr uint32_t Nobody = std::numeric_limits<uint32_t>::max();

// Which threads touched a cell. Two accesses are ordered if one thread made
// both, or if both belong to one group and a barrier lies between them.
struct Access {
  // The latest thread.
  uint32_t group = Nobody, epoch = 0, lane = 0;
  // Text offsets of its latest access, of the latest one by another lane, and
  // of the latest one by another group.
  uint32_t latest = 0, otherLane = 0, otherGroup = 0;
  bool severalLanes = false, severalGroups = false;
  bool unordered(uint32_t g, uint32_t e, uint32_t l) const {
    if (group == Nobody)
      return false;
    if (severalGroups || group != g)
      return true;
    return epoch == e && (severalLanes || lane != l);
  }
  // The offset of an access that is unordered with one of this thread.
  uint32_t conflict(uint32_t g, uint32_t e, uint32_t l) const {
    if (group != g || (epoch == e && lane != l))
      return latest;
    return epoch == e && severalLanes ? otherLane : otherGroup;
  }
  void add(uint32_t g, uint32_t e, uint32_t l, uint32_t offset) {
    if (group != g) {
      severalGroups |= group != Nobody;
      otherGroup = latest;
      severalLanes = false;
    } else if (epoch != e)
      severalLanes = false;
    else if (lane != l) {
      severalLanes = true;
      otherLane = latest;
    }
    group = g, epoch = e, lane = l, latest = offset;
  }
};
// The place of the statement at an offset of the text.
const Place *placeAt(const std::vector<Statement> &list, uint32_t offset) {
  for (const auto &s : list) {
    if (s.place.offset == offset)
      return &s.place;
    for (const auto *block : {&s.body, &s.otherwise})
      if (const auto *found = placeAt(*block, offset))
        return found;
  }
  return nullptr;
}
struct Cell {
  Access read, write, atomic;
};
struct Memory {
  std::byte *data = nullptr;
  size_t count = 0;
  std::vector<uint32_t> storage; // shared, or private lane-major
  std::vector<Cell> cells;
  std::vector<uint8_t> defined; // shared
  // For symbols, by component: 0 for the bits in `data`, or Initial for what
  // was there before the launch.
  static constexpr ValueId Initial = std::numeric_limits<ValueId>::max();
  std::vector<ValueId> values;
  std::vector<uint8_t> atomics; // the operation since the last write, or 0
};
// Executes kernels on numbers of the type Word: on uint32_t, their bits, or on
// Symbol. Symbols must not decide which statements run or which elements they
// use, except that a condition of `if` may be one: then both branches run, and
// what they assign and store depends on it.
template <class Word> class Group {
  static constexpr bool Symbolic = std::is_same_v<Word, Symbol>;
  // The numbers of all threads, one component after another.
  using Lanes = std::vector<Word>;

public:
  Group(const Kernel &kernel, const KernelLaunch &launch,
        InterpreterOptions options, Values *values = nullptr,
        const SymbolicOptions *symbols = nullptr)
      : kernel(kernel), launch(launch), options(options), values(values),
        symbols(symbols), threads(kernel.groupThreads()),
        lanes(kernel.subgroup ? kernel.subgroup
              : symbols       ? symbols->lanes
                              : 32),
        guards(threads), memory(kernel.arrays.size()) {
    for (const auto &variable : kernel.variables)
      variables.emplace_back(size_t(threads) * variable.type.width);
    for (size_t i = 0; i < memory.size(); ++i) {
      auto &m = memory[i];
      const auto &array = kernel.arrays[i];
      if (i < launch.buffers.size()) {
        const auto contents = launch.buffers[i]->contents();
        m.data = contents.data();
        m.count = contents.size() / array.type.bytes();
        if (array.space == Space::Output)
          m.cells.resize(m.count);
        if (Symbolic) {
          m.values.assign(m.count * array.type.width, Memory::Initial);
          m.atomics.resize(m.count);
        }
      } else {
        m.count = array.count;
        const size_t copies = array.space == Space::Private ? threads : 1;
        m.storage.resize((copies * m.count * array.type.bytes() + 3) / 4);
        m.data = std::as_writable_bytes(std::span(m.storage)).data();
        if (Symbolic) {
          m.values.resize(copies * m.count * array.type.width);
          m.atomics.resize(m.count);
        }
      }
    }
  }
  void run(std::array<uint32_t, 3> id, uint32_t index) {
    group = id;
    groupIndex = index;
    epoch = storageEpoch = 0;
    for (size_t i = launch.buffers.size(); i < memory.size(); ++i)
      if (kernel.arrays[i].space == Space::Shared) {
        memory[i].cells.assign(memory[i].count, {});
        memory[i].defined.assign(memory[i].count, 0);
        if (Symbolic) {
          std::fill(memory[i].values.begin(), memory[i].values.end(),
                    Memory::Initial);
          std::fill(memory[i].atomics.begin(), memory[i].atomics.end(), 0);
        }
      }
    execute(kernel.body, Mask(threads, 1));
  }
  // The components of a buffer after the launch.
  std::vector<ValueId> contents(size_t array) {
    const auto &m = memory[array];
    const auto width = kernel.arrays[array].type.width;
    std::vector<ValueId> result;
    for (uint32_t i = 0; i < m.count; ++i)
      for (size_t c = 0; c < width; ++c)
        result.push_back(value(read(array, i, 0, c)));
    return result;
  }

private:
  const Kernel &kernel;
  const KernelLaunch &launch;
  const InterpreterOptions options;
  Values *const values; // for symbols
  const SymbolicOptions *const symbols;
  const uint32_t threads, lanes; // for symbols, 0 lanes if not known
  std::vector<Lanes> variables;
  // The symbolic condition under which each thread runs, or 0.
  std::vector<ValueId> guards;
  std::vector<Memory> memory;
  std::array<uint32_t, 3> group{};
  // A group barrier orders shared memory, a storage barrier everything.
  uint32_t groupIndex = 0, epoch = 0, storageEpoch = 0;
  size_t steps = 0, writes = 0;
  const Place *place = nullptr;

  template <class Error>
  [[noreturn]] void fail(uint32_t thread, const std::string &message,
                         const Place *other = nullptr) const {
    const auto local = position(thread);
    auto text = [](const std::array<uint32_t, 3> &p) {
      return "(" + std::to_string(p[0]) + "," + std::to_string(p[1]) + "," +
             std::to_string(p[2]) + ")";
    };
    std::vector<Place> places{*place};
    if (other)
      places.push_back(*other);
    throw Error("kernel " + kernel.name + " " + place->text() + ": thread " +
                    text(local) + " of group " + text(group) + ": " + message,
                {std::move(places), local, group, message});
  }
  // Symbols.
  static bool isKnown(const Word &x) {
    if constexpr (Symbolic)
      return !x.value;
    return true;
  }
  static uint32_t bitsOf(const Word &x) {
    if constexpr (Symbolic)
      return x.bits;
    else
      return x;
  }
  ValueId value(const Word &x) const {
    if constexpr (Symbolic)
      return x.value ? x.value : values->constant(x.bits);
    throw std::logic_error("no symbols");
  }
  Word symbol(ValueId v) const {
    if constexpr (Symbolic)
      return Word(*values, v);
    throw std::logic_error("no symbols");
  }
  Word unknown() const { return symbol(values->unknown()); }
  uint32_t known(const Word &x, uint32_t thread, const char *what) const {
    if (!isKnown(x))
      fail<KernelDataDependence>(
          thread, std::string(what) +
                      " depends on the contents of a buffer or on subgroups");
    return bitsOf(x);
  }
  ValueId both(ValueId a, ValueId b) const {
    return a && b ? values->apply(Op::And, Element::Bool, Element::Bool, a, b)
                  : a + b;
  }
  // One component of an operation.
  Word operate(const Expression &e, const Word &a, const Word &b,
               const Word &c) const {
    const auto from = e.operands[0].type.element, to = e.type.element;
    if constexpr (Symbolic) {
      // The values decide whether an operation on constants has one result.
      const bool isReal = e.operands[0].type.isFloat() && e.op != Op::Component;
      if (isReal || !isKnown(a) || !isKnown(b) || !isKnown(c)) {
        const auto count = e.operands.size();
        return symbol(values->apply(e.op, from, to, value(a),
                                    count > 1 ? value(b) : 0,
                                    count > 2 ? value(c) : 0));
      }
    }
    return apply(e.op, from, to, bitsOf(a), bitsOf(b), bitsOf(c));
  }
  std::array<uint32_t, 3> position(uint32_t thread) const {
    return {thread % kernel.group[0],
            thread / kernel.group[0] % kernel.group[1],
            thread / kernel.group[0] / kernel.group[1]};
  }
  // Records an access and reports a conflicting one. Returns false outside the
  // array.
  enum class Kind { Read, Write, Atomic };
  bool access(size_t array, uint32_t index, uint32_t t, Kind kind) {
    auto &m = memory[array];
    const auto &info = kernel.arrays[array];
    if (index >= m.count) {
      if (options.reportBounds)
        fail<KernelIndexError>(t, "index " + std::to_string(index) +
                                      " is outside " + info.name + " of " +
                                      std::to_string(m.count) + " elements");
      return false;
    }
    if (info.space != Space::Output && info.space != Space::Shared)
      return true;
    auto &cell = m.cells[index];
    const auto now = info.space == Space::Shared ? epoch : storageEpoch;
    const auto conflicts = [&](const Access &other) {
      return other.unordered(groupIndex, now, t);
    };
    if (options.reportRaces) {
      const auto check = [&](const Access &other, const char *what) {
        if (!conflicts(other))
          return;
        const auto *at =
            placeAt(kernel.body, other.conflict(groupIndex, now, t));
        fail<KernelRace>(t,
                         "data race on " + info.name + "[" +
                             std::to_string(index) + "] with the " + what +
                             " at " + at->text(),
                         at);
      };
      check(cell.write, "write");
      if (kind != Kind::Read)
        check(cell.read, "read");
      if (kind != Kind::Atomic)
        check(cell.atomic, "atomic operation");
    }
    if (info.space == Space::Shared) {
      if (options.reportUndefined && kind != Kind::Write && !m.defined[index])
        fail<KernelUndefinedRead>(t, "read of undefined " + info.name + "[" +
                                         std::to_string(index) + "]");
      m.defined[index] = 1;
    }
    (kind == Kind::Read    ? cell.read
     : kind == Kind::Write ? cell.write
                           : cell.atomic)
        .add(groupIndex, now, t, place->offset);
    return true;
  }
  std::byte *address(size_t array, uint32_t index, uint32_t t) {
    auto &m = memory[array];
    const auto &info = kernel.arrays[array];
    const size_t copy = info.space == Space::Private ? t * m.count : 0;
    return m.data + (copy + index) * info.type.bytes();
  }
  // What a component of an array holds before the launch or, if the array is
  // shared, before the group.
  ValueId initial(size_t array, size_t component) const {
    if (array >= launch.buffers.size())
      return values->unknown();
    const auto &given = symbols->contents;
    if (array < given.size() && !given[array].empty())
      return given[array][component];
    return values->input(uint32_t(array), uint32_t(component),
                         kernel.arrays[array].type.element);
  }
  ValueId &valueAt(size_t array, uint32_t index, uint32_t t, size_t component) {
    auto &m = memory[array];
    const auto &info = kernel.arrays[array];
    const size_t copy = info.space == Space::Private ? t * m.count : 0;
    return m.values[(copy + index) * info.type.width + component];
  }
  Word read(size_t array, uint32_t index, uint32_t t, size_t component) {
    const auto type = kernel.arrays[array].type;
    if constexpr (Symbolic)
      if (auto &v = valueAt(array, index, t, component)) {
        if (v == Memory::Initial)
          v = initial(array, index * type.width + component);
        return symbol(v);
      }
    const auto size = type.componentBytes();
    uint32_t value = 0; // little-endian
    std::memcpy(&value, address(array, index, t) + component * size, size);
    return value;
  }
  void write(size_t array, uint32_t index, uint32_t t, size_t component,
             Word next) {
    if constexpr (Symbolic) {
      if (guards[t])
        next = symbol(values->select(guards[t], value(next),
                                     value(read(array, index, t, component))));
      valueAt(array, index, t, component) = next.value;
    }
    const uint32_t value = bitsOf(next);
    const auto size = kernel.arrays[array].type.componentBytes();
    std::memcpy(address(array, index, t) + component * size, &value, size);
    ++writes;
  }
  Lanes evaluate(const Expression &e, const Mask &mask) {
    const size_t width = e.type.width;
    Lanes result(threads * width);
    auto fill = [&](auto f) {
      for (uint32_t t = 0; t < threads; ++t)
        if (mask[t])
          result[t] = f(t);
    };
    // Per component, with the offset of its values.
    auto fillComponents = [&](auto f) {
      for (size_t c = 0; c < width; ++c)
        for (uint32_t t = 0; t < threads; ++t)
          if (mask[t])
            result[c * threads + t] = f(t, c * threads);
    };
    switch (e.op) {
    case Op::Literal:
      fill([&](auto) { return e.literal; });
      return result;
    case Op::Variable:
      return variables[e.reference];
    case Op::Parameter:
      fill([&](auto) {
        const auto bits = launch.parameters[e.reference];
        return e.type == Type::F16 ? uint16_t(bits) : bits;
      });
      return result;
    case Op::Length:
      fill([&](auto) { return uint32_t(memory[e.reference].count); });
      return result;
    case Op::GlobalId:
      fill([&](auto t) {
        return group[e.literal] * kernel.group[e.literal] +
               position(t)[e.literal];
      });
      return result;
    case Op::LocalId:
      fill([&](auto t) { return position(t)[e.literal]; });
      return result;
    case Op::GroupId:
      fill([&](auto) { return group[e.literal]; });
      return result;
    case Op::GroupCount:
      fill([&](auto) { return launch.groups[e.literal]; });
      return result;
    case Op::LocalIndex:
      fill([&](auto t) { return t; });
      return result;
    case Op::Lane:
    case Op::LaneCount:
    case Op::SubgroupId:
      // Devices form subgroups as they like.
      fill([&](auto t) -> Word {
        if (Symbolic && (e.op != Op::LaneCount || !lanes))
          return unknown();
        return e.op == Op::Lane        ? t % lanes
               : e.op == Op::LaneCount ? lanes
                                       : t / lanes;
      });
      return result;
    case Op::And:
    case Op::Or:
      if (e.type != Type::Bool)
        break;
      [[fallthrough]];
    case Op::Select: {
      const auto first = evaluate(e.operands[0], mask);
      if (e.operands[0].type.width > 1) {
        const auto a = evaluate(e.operands[1], mask),
                   b = evaluate(e.operands[2], mask);
        fillComponents([&](auto t, auto at) {
          return choose(first[at + t], a[at + t], b[at + t]);
        });
        return result;
      }
      const auto [yes, no] = split(first, mask);
      if (e.op != Op::Select) {
        // The second operand decides where the first did not.
        const auto &rest = e.op == Op::And ? yes : no;
        const auto second = evaluate(e.operands[1], rest);
        fill([&](auto t) {
          return !rest[t]            ? first[t]
                 : isKnown(first[t]) ? second[t]
                                     : operate(e, first[t], second[t], 0);
        });
        return result;
      }
      const auto a = evaluate(e.operands[1], yes),
                 b = evaluate(e.operands[2], no);
      fillComponents([&](auto t, auto at) {
        return choose(first[t], a[at + t], b[at + t]);
      });
      return result;
    }
    case Op::Vector:
      for (size_t i = 0; i < e.operands.size(); ++i) {
        const auto component = evaluate(e.operands[i], mask);
        for (size_t c = i; c < (e.operands.size() == 1 ? width : i + 1); ++c)
          std::copy(component.begin(), component.end(),
                    result.begin() + c * threads);
      }
      return result;
    case Op::Component: {
      const auto vector = evaluate(e.operands[0], mask);
      std::copy_n(vector.begin() + e.literal * threads, threads,
                  result.begin());
      return result;
    }
    default:
      break;
    }
    std::array<Lanes, 3> x;
    for (size_t i = 0; i < e.operands.size(); ++i)
      x[i] = evaluate(e.operands[i], mask);
    for (size_t i = e.operands.size(); i < 3; ++i)
      x[i].resize(threads * width);
    if (e.op == Op::Load)
      for (uint32_t t = 0; t < threads; ++t) {
        const auto components = kernel.arrays[e.reference].type.width;
        for (size_t c = 0; mask[t] && c < width; c += components)
          if (const auto at = uint32_t(indexOf(x[0][t], t) + c / components);
              access(e.reference, at, t, Kind::Read))
            for (size_t i = 0; i < components; ++i)
              result[(c + i) * threads + t] = read(e.reference, at, t, i);
      }
    else if (e.op >= Op::AtomicAdd && e.op <= Op::AtomicMaximum)
      fill([&](auto t) -> Word {
        const auto at = indexOf(x[0][t], t);
        if (!access(e.reference, at, t, Kind::Atomic))
          return 0u;
        const auto old = read(e.reference, at, t, 0);
        const auto op = e.op == Op::AtomicAdd       ? Op::Add
                        : e.op == Op::AtomicMinimum ? Op::Minimum
                                                    : Op::Maximum;
        const auto element = e.type.element;
        if constexpr (Symbolic) {
          // Atomic operations of one kind give one result in every order. The
          // old numbers and the results of several kinds depend on it.
          auto &last = memory[e.reference].atomics[at];
          write(e.reference, at, t, 0,
                last && last != uint8_t(op)
                    ? unknown()
                    : symbol(values->apply(op, element, element, value(old),
                                           value(x[1][t]))));
          last = uint8_t(op);
          return unknown();
        } else {
          write(e.reference, at, t, 0,
                apply(op, element, element, old, x[1][t], 0));
          return old;
        }
      });
    else if (e.op >= Op::SubgroupSum)
      for (size_t c = 0; c < width; ++c)
        subgroups(e, x, mask, c * threads, result);
    else if (e.op == Op::Bits)
      reinterpret(e, x[0], result);
    else {
      // A vector shifts by one count.
      const bool shift = e.op == Op::ShiftLeft || e.op == Op::ShiftRight;
      fillComponents([&](auto t, auto at) {
        return operate(e, x[0][at + t], x[1][shift ? t : at + t], x[2][at + t]);
      });
    }
    return result;
  }
  // Which threads a condition selects; both if it is a symbol.
  std::pair<Mask, Mask> split(const Lanes &condition, const Mask &mask) const {
    std::pair<Mask, Mask> result{Mask(threads), Mask(threads)};
    for (uint32_t t = 0; t < threads; ++t) {
      const bool isSymbol = !isKnown(condition[t]);
      result.first[t] = mask[t] && (isSymbol || bitsOf(condition[t]));
      result.second[t] = mask[t] && (isSymbol || !bitsOf(condition[t]));
    }
    return result;
  }
  Word choose(const Word &condition, const Word &a, const Word &b) const {
    if (!isKnown(condition))
      return symbol(values->select(value(condition), value(a), value(b)));
    return bitsOf(condition) ? a : b;
  }
  uint32_t indexOf(const Word &x, uint32_t thread) const {
    return known(x, thread, "an index");
  }
  void reinterpret(const Expression &e, const Lanes &value, Lanes &result) {
    const auto from = e.operands[0].type, to = e.type;
    if constexpr (Symbolic) {
      // Halves of words, of which f16 has one and all others have two.
      const auto bitwise = [&](Op op, const Word &a, uint32_t b) {
        return values->apply(op, Element::U32, Element::U32, this->value(a),
                             values->constant(b));
      };
      for (size_t c = 0; c < to.width; ++c)
        for (uint32_t t = 0; t < threads; ++t) {
          auto &out = result[c * threads + t];
          if (from.componentBytes() == to.componentBytes())
            out = value[c * threads + t];
          else if (to.componentBytes() == 2) {
            const auto &word = value[c / 2 * threads + t];
            out = symbol(c % 2 ? bitwise(Op::ShiftRight, word, 16)
                               : bitwise(Op::And, word, 0xffff));
          } else
            out = symbol(values->apply(
                Op::Or, Element::U32, Element::U32,
                this->value(value[2 * c * threads + t]),
                bitwise(Op::ShiftLeft, value[(2 * c + 1) * threads + t], 16)));
        }
      return;
    }
    for (uint32_t t = 0; t < threads; ++t) {
      std::array<std::byte, 16> bytes{};
      for (size_t c = 0; c < from.width; ++c)
        std::memcpy(bytes.data() + c * from.componentBytes(),
                    &value[c * threads + t], from.componentBytes());
      for (size_t c = 0; c < to.width; ++c)
        std::memcpy(&result[c * threads + t],
                    bytes.data() + c * to.componentBytes(),
                    to.componentBytes());
    }
  }
  // Of the component whose values start at `at`.
  void subgroups(const Expression &e, const std::array<Lanes, 3> &x,
                 const Mask &mask, size_t at, Lanes &result) {
    if constexpr (Symbolic) {
      for (uint32_t t = 0; t < threads; ++t)
        if (mask[t])
          result[at + t] = unknown();
    } else
      subgroupBits(e, x, mask, at, result);
  }
  void subgroupBits(const Expression &e, const std::array<Lanes, 3> &x,
                    const Mask &mask, size_t at, Lanes &result) {
    const auto element = e.type.element;
    const auto combine = [&](uint32_t a, uint32_t b) {
      switch (e.op) {
      case Op::SubgroupMinimum:
        return less(element, b, a) ? b : a;
      case Op::SubgroupMaximum:
        return less(element, a, b) ? b : a;
      case Op::SubgroupAny:
        return a | b;
      case Op::SubgroupAll:
        return a & b;
      default:
        return element == Element::F32 ? bits(number(a) + number(b))
               : element == Element::F16
                   ? halfBits(double(real(element, a)) + real(element, b))
                   : a + b;
      }
    };
    for (uint32_t first = 0; first < threads; first += lanes) {
      const auto end = std::min(first + lanes, threads);
      bool any = false;
      uint32_t total = 0;
      for (uint32_t t = first; t < end; ++t)
        if (mask[t]) {
          if (e.op == Op::SubgroupPrefixSum)
            result[at + t] = total; // zero for the first lane
          total = any ? combine(total, x[0][at + t]) : x[0][at + t];
          any = true;
        }
      for (uint32_t t = first; t < end; ++t)
        if (mask[t]) {
          if (e.op == Op::SubgroupBroadcast || e.op == Op::SubgroupShuffle) {
            const auto lane = std::min(x[1][t], lanes - 1);
            if (first + lane >= end || !mask[first + lane])
              fail<KernelInactiveLane>(t, "subgroup value of an inactive lane");
            result[at + t] = x[0][at + first + lane];
          } else if (e.op != Op::SubgroupPrefixSum)
            result[at + t] = total;
        }
    }
  }
  // Whether other groups cannot influence a loop.
  bool staysInGroup(const Expression &e) const {
    return e.op != Op::AtomicAdd && e.op != Op::AtomicMinimum &&
           e.op != Op::AtomicMaximum &&
           (e.op != Op::Load ||
            kernel.arrays[e.reference].space != Space::Output) &&
           std::all_of(e.operands.begin(), e.operands.end(),
                       [&](const auto &x) { return staysInGroup(x); });
  }
  bool staysInGroup(const Statement &s) const {
    const auto here = [&](const auto &x) { return staysInGroup(x); };
    return std::all_of(s.values.begin(), s.values.end(), here) &&
           std::all_of(s.body.begin(), s.body.end(), here) &&
           std::all_of(s.otherwise.begin(), s.otherwise.end(), here);
  }
  static bool any(const Mask &mask) {
    return std::find(mask.begin(), mask.end(), 1) != mask.end();
  }
  void step(const Mask &mask) {
    if (++steps > options.steps)
      fail<KernelLoopLimit>(std::find(mask.begin(), mask.end(), 1) -
                                mask.begin(),
                            "loop limit exceeded");
  }
  void assign(size_t variable, const Lanes &value, const Mask &mask) {
    for (size_t i = 0; i < value.size(); ++i)
      if (mask[i % threads])
        variables[variable][i] = value[i];
  }
  static void collectSet(const std::vector<Statement> &list,
                         std::vector<size_t> &variables) {
    for (const auto &s : list) {
      if (s.kind == Statement::Kind::Set &&
          std::find(variables.begin(), variables.end(), s.reference) ==
              variables.end())
        variables.push_back(s.reference);
      collectSet(s.body, variables);
      collectSet(s.otherwise, variables);
    }
  }
  void execute(const std::vector<Statement> &list, const Mask &mask) {
    for (const auto &s : list)
      execute(s, mask);
  }
  void execute(const Statement &s, const Mask &mask) {
    using Kind = Statement::Kind;
    place = &s.place;
    switch (s.kind) {
    case Kind::Let:
    case Kind::Set:
      assign(s.reference, evaluate(s.values[0], mask), mask);
      break;
    case Kind::Array:
      ++writes;
      for (uint32_t t = 0; t < threads; ++t)
        if (mask[t]) {
          const auto count = memory[s.reference].count;
          const auto type = kernel.arrays[s.reference].type;
          std::fill_n(address(s.reference, 0, t), count * type.bytes(),
                      std::byte{});
          if (Symbolic)
            std::fill_n(&valueAt(s.reference, 0, t, 0), count * type.width, 0);
        }
      break;
    case Kind::Store: {
      const auto index = evaluate(s.values[0], mask),
                 value = evaluate(s.values[1], mask);
      for (uint32_t t = 0; t < threads; ++t)
        if (const auto at = mask[t] ? indexOf(index[t], t) : 0;
            mask[t] && access(s.reference, at, t, Group::Kind::Write)) {
          for (size_t c = 0; c < value.size() / threads; ++c)
            write(s.reference, at, t, c, value[c * threads + t]);
          if (Symbolic)
            memory[s.reference].atomics[at] = 0;
        }
      break;
    }
    case Kind::If: {
      const auto condition = evaluate(s.values[0], mask);
      const auto [yes, no] = split(condition, mask);
      const auto outer = guards;
      const auto guard = [&](bool negated) {
        for (uint32_t t = 0; t < threads; ++t)
          if (!isKnown(condition[t]))
            guards[t] =
                both(outer[t],
                     negated ? values->apply(Op::Not, Element::Bool,
                                             Element::Bool, value(condition[t]))
                             : value(condition[t]));
      };
      // Both branches start from the same variables, and the condition decides
      // which of the new ones remain.
      const bool isSymbolic =
          Symbolic && !std::all_of(condition.begin(), condition.end(), isKnown);
      std::vector<size_t> changed;
      if (isSymbolic)
        collectSet(s.body, changed), collectSet(s.otherwise, changed);
      std::vector<Lanes> old, then;
      for (auto v : changed)
        old.push_back(variables[v]);
      if (any(yes)) {
        guard(false);
        execute(s.body, yes);
      }
      const auto each = [&](auto f) {
        for (size_t k = 0; k < changed.size(); ++k)
          for (size_t i = 0; i < old[k].size(); ++i)
            if (const auto t = i % threads; mask[t] && !isKnown(condition[t]))
              f(variables[changed[k]][i], k, i);
      };
      for (auto v : changed)
        then.push_back(variables[v]);
      each([&](Word &x, size_t k, size_t i) { x = old[k][i]; });
      if (any(no)) {
        guard(true);
        execute(s.otherwise, no);
      }
      each([&](Word &x, size_t k, size_t i) {
        x = choose(condition[i % threads], then[k][i], x);
      });
      guards = outer;
      break;
    }
    case Kind::For: {
      const auto last = evaluate(s.values[1], mask);
      auto i = evaluate(s.values[0], mask);
      auto active = mask;
      const auto bound = [&](const Word &x, uint32_t t) {
        return known(x, t, "a loop bound");
      };
      for (uint32_t t = 0; t < threads; ++t)
        active[t] =
            active[t] && int32_t(bound(i[t], t)) <= int32_t(bound(last[t], t));
      while (any(active)) {
        step(active);
        assign(s.reference, i, active);
        execute(s.body, active);
        for (uint32_t t = 0; t < threads; ++t)
          if (active[t]) {
            active[t] = i[t] != last[t];
            i[t] = bitsOf(i[t]) + 1;
          }
      }
      break;
    }
    case Kind::While: {
      auto active = mask;
      // A loop is endless if its variables return to an earlier state and
      // nothing was written since. The state that later ones are compared with
      // is replaced after 1, 2, 4, ... iterations.
      const bool watched = options.reportEndless && staysInGroup(s);
      std::vector<Lanes> earlier;
      Mask before;
      size_t rounds = 0, written = 0;
      while (true) {
        step(active);
        if (watched) {
          if (rounds && writes == written && before == active &&
              earlier == variables)
            fail<KernelEndlessLoop>(std::find(active.begin(), active.end(), 1) -
                                        active.begin(),
                                    "the loop never ends");
          if ((rounds & (rounds - 1)) == 0)
            earlier = variables, before = active, written = writes;
          ++rounds;
        }
        execute(s.otherwise, active);
        place = &s.place;
        const auto condition = evaluate(s.values[0], active);
        for (uint32_t t = 0; t < threads; ++t)
          active[t] = active[t] && known(condition[t], t,
                                         "the number of iterations of a loop");
        if (!any(active))
          break;
        execute(s.body, active);
      }
      break;
    }
    case Kind::GroupBarrier:
    case Kind::StorageBarrier:
      ++epoch;
      storageEpoch += s.kind == Kind::StorageBarrier;
      break;
    }
  }
};
template <class Word>
void runGroups(Group<Word> &group, const std::array<uint32_t, 3> &count) {
  uint32_t index = 0;
  for (uint32_t z = 0; z < count[2]; ++z)
    for (uint32_t y = 0; y < count[1]; ++y)
      for (uint32_t x = 0; x < count[0]; ++x)
        group.run({x, y, z}, index++);
}
} // namespace
void runKernelCPU(const Kernel &kernel, const KernelLaunch &launch,
                  InterpreterOptions options) {
  validateKernelLaunch(kernel, launch);
  Group<uint32_t> group(kernel, launch, options);
  runGroups(group, launch.groups);
}
std::vector<std::vector<ValueId>>
runKernelSymbolic(const Kernel &kernel, const KernelLaunchSizes &sizes,
                  Values &values, const SymbolicOptions &options) {
  validateKernelLaunch(kernel, sizes);
  for (size_t i = 0; i < options.contents.size(); ++i)
    if (const auto given = options.contents[i].size();
        given &&
        (i >= sizes.lengths.size() ||
         given != sizes.lengths[i] * size_t(kernel.arrays[i].type.width)))
      throw std::invalid_argument("the contents do not fit the buffers");
  std::vector<std::unique_ptr<runtime::DeviceBuffer>> storage;
  std::vector<runtime::DeviceBuffer *> buffers;
  for (size_t i = 0; i < sizes.lengths.size(); ++i) {
    storage.push_back(std::make_unique<runtime::DeviceBuffer>(
        sizes.lengths[i] * kernel.arrays[i].type.bytes()));
    buffers.push_back(storage.back().get());
  }
  const KernelLaunch launch{buffers, sizes.parameters, sizes.groups};
  Group<Symbol> group(
      kernel, launch,
      {.reportRaces = false, .reportUndefined = false, .steps = options.steps},
      &values, &options);
  runGroups(group, launch.groups);
  std::vector<std::vector<ValueId>> result(buffers.size());
  for (size_t i = 0; i < buffers.size(); ++i)
    if (kernel.arrays[i].space == Space::Output)
      result[i] = group.contents(i);
  return result;
}
} // namespace sconeml::kernel
