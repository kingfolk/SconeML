#include "src/kernel/KernelRuntime.h"
#include "src/tensor/ElementaryF32.h"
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
      return b < a ? b : a;
    case Op::Maximum:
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
      result = e.op == Op::Not        ? "not"
               : e.op == Op::Negate   ? "-"
               : e.op == Op::Absolute ? "abs"
               : e.op == Op::Minimum  ? "min"
                                      : "max";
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
// The bits of each thread's value, one component after another.
using Lanes = std::vector<uint32_t>;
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
};
float number(uint32_t bits) { return std::bit_cast<float>(bits); }
uint32_t bits(float value) { return std::bit_cast<uint32_t>(value); }
uint32_t halfBits(double value) {
  return std::bit_cast<uint16_t>(static_cast<_Float16>(value));
}
// An f16 or f32 value, exactly.
float real(Element element, uint32_t bits) {
  return element == Element::F16
             ? float(std::bit_cast<_Float16>(uint16_t(bits)))
             : number(bits);
}
uint32_t elementary(Op op, uint32_t x) {
  using namespace tensor::elementary;
  if ((x & 0x7fffffffu) < 0x00800000u)
    x &= 0x80000000u;
  const float v = number(x);
  switch (op) {
  case Op::SquareRoot:
    return bits(elementary_sqrt(v));
  case Op::Exponential:
    return bits(elementary_exp(v));
  case Op::Logarithm:
    return bits(elementary_log(v));
  default:
    return bits(elementary_tanh(v));
  }
}
uint32_t convert(Element from, Element to, uint32_t x) {
  if (from == to)
    return x;
  if (to == Element::F16) {
    const double value = from == Element::I32   ? double(int32_t(x))
                         : from == Element::F32 ? double(number(x))
                                                : double(x);
    return halfBits(value);
  }
  if (to == Element::F32)
    return from == Element::F16   ? bits(real(from, x))
           : from == Element::I32 ? bits(float(int32_t(x)))
                                  : bits(float(x));
  if (from != Element::F32 && from != Element::F16)
    return x;
  const float v = real(from, x);
  if (to == Element::U32)
    return !(v > 0) ? 0 : v >= 0x1p32f ? 0xffffffffu : uint32_t(v);
  if (v != v)
    return 0;
  return v >= 0x1p31f    ? 0x7fffffffu
         : v <= -0x1p31f ? 0x80000000u
                         : uint32_t(int32_t(v));
}
bool less(Element element, uint32_t a, uint32_t b) {
  switch (element) {
  case Element::F32:
  case Element::F16:
    return real(element, a) < real(element, b);
  case Element::I32:
    return int32_t(a) < int32_t(b);
  default:
    return a < b;
  }
}
// The f32 result of exact operands, or for f16 the f64 result, which rounds to
// f16 as the exact one does.
uint32_t applyFloat(const Expression &e, Element element, uint32_t a,
                    uint32_t b, uint32_t c) {
  const bool half = element == Element::F16;
  const uint32_t sign = half ? 0x8000u : 0x80000000u;
  const float x = real(element, a), y = real(element, b), z = real(element, c);
  const double dx = x, dy = y;
  switch (e.op) {
  case Op::Add:
    return half ? halfBits(dx + dy) : bits(x + y);
  case Op::Subtract:
    return half ? halfBits(dx - dy) : bits(x - y);
  case Op::Multiply:
    return half ? halfBits(dx * dy) : bits(x * y);
  case Op::Divide:
    return half ? halfBits(dx / dy) : bits(x / y);
  case Op::FusedMultiplyAdd:
    return half ? halfBits(std::fma(dx, dy, double(z)))
                : bits(std::fma(x, y, z));
  case Op::Negate:
    return a ^ sign;
  case Op::Absolute:
    return a & (sign - 1);
  case Op::Floor:
    return half ? halfBits(std::floor(x)) : bits(std::floor(x));
  case Op::LessEqual:
    return x <= y;
  case Op::Equal:
    return x == y;
  case Op::NotEqual:
    return x != y;
  case Op::SquareRoot:
  case Op::Exponential:
  case Op::Logarithm:
  case Op::HyperbolicTangent: {
    const auto result = elementary(e.op, bits(x));
    return half ? halfBits(number(result)) : result;
  }
  default:
    throw std::logic_error("unexpected kernel operation");
  }
}
// One component of an operation on the operands' components.
uint32_t apply(const Expression &e, uint32_t a, uint32_t b, uint32_t c) {
  const auto element = e.operands[0].type.element;
  const bool i32 = element == Element::I32;
  switch (e.op) {
  case Op::Minimum:
    return less(element, b, a) ? b : a;
  case Op::Maximum:
    return less(element, a, b) ? b : a;
  case Op::Less:
    return less(element, a, b);
  case Op::Convert:
    return convert(element, e.type.element, a);
  default:
    break;
  }
  if (e.operands[0].type.isFloat())
    return applyFloat(e, element, a, b, c);
  switch (e.op) {
  case Op::Add:
    return a + b;
  case Op::Subtract:
    return a - b;
  case Op::Multiply:
    return a * b;
  case Op::Divide:
    if (!b)
      return 0;
    if (i32)
      return b == 0xffffffffu ? 0u - a : uint32_t(int32_t(a) / int32_t(b));
    return a / b;
  case Op::Remainder:
    if (!b || (i32 && b == 0xffffffffu))
      return 0;
    return i32 ? uint32_t(int32_t(a) % int32_t(b)) : a % b;
  case Op::Negate:
    return 0u - a;
  case Op::Absolute:
    return int32_t(a) < 0 ? 0u - a : a;
  case Op::And:
    return a & b;
  case Op::Or:
    return a | b;
  case Op::Xor:
    return a ^ b;
  case Op::Not:
    return element == Element::Bool ? !a : ~a;
  case Op::ShiftLeft:
    return a << (b & 31);
  case Op::ShiftRight:
    return i32 ? uint32_t(int32_t(a) >> (b & 31)) : a >> (b & 31);
  case Op::LessEqual:
    return !less(element, b, a);
  case Op::Equal:
    return a == b;
  case Op::NotEqual:
    return a != b;
  default:
    throw std::logic_error("unexpected kernel operation");
  }
}

class Group {
public:
  Group(const Kernel &kernel, const KernelLaunch &launch,
        InterpreterOptions options)
      : kernel(kernel), launch(launch), options(options),
        threads(kernel.groupThreads()),
        lanes(kernel.subgroup ? kernel.subgroup : 32),
        memory(kernel.arrays.size()) {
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
      } else {
        m.count = array.count;
        const size_t copies = array.space == Space::Private ? threads : 1;
        m.storage.resize((copies * m.count * array.type.bytes() + 3) / 4);
        m.data = std::as_writable_bytes(std::span(m.storage)).data();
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
      }
    execute(kernel.body, Mask(threads, 1));
  }

private:
  const Kernel &kernel;
  const KernelLaunch &launch;
  const InterpreterOptions options;
  const uint32_t threads, lanes;
  std::vector<Lanes> variables;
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
  uint32_t read(size_t array, uint32_t index, uint32_t t, size_t component) {
    const auto size = kernel.arrays[array].type.componentBytes();
    uint32_t value = 0; // little-endian
    std::memcpy(&value, address(array, index, t) + component * size, size);
    return value;
  }
  void write(size_t array, uint32_t index, uint32_t t, size_t component,
             uint32_t value) {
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
      fill([&](auto t) { return t % lanes; });
      return result;
    case Op::LaneCount:
      fill([&](auto) { return lanes; });
      return result;
    case Op::SubgroupId:
      fill([&](auto t) { return t / lanes; });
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
          return first[at + t] ? a[at + t] : b[at + t];
        });
        return result;
      }
      Mask yes(threads), no(threads);
      for (uint32_t t = 0; t < threads; ++t)
        (first[t] ? yes : no)[t] = mask[t];
      if (e.op != Op::Select) {
        // The second operand decides where the first did not.
        const auto &rest = e.op == Op::And ? yes : no;
        const auto second = evaluate(e.operands[1], rest);
        fill([&](auto t) { return rest[t] ? second[t] : first[t]; });
        return result;
      }
      const auto a = evaluate(e.operands[1], yes),
                 b = evaluate(e.operands[2], no);
      fillComponents(
          [&](auto t, auto at) { return yes[t] ? a[at + t] : b[at + t]; });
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
          if (const auto at = uint32_t(x[0][t] + c / components);
              access(e.reference, at, t, Kind::Read))
            for (size_t i = 0; i < components; ++i)
              result[(c + i) * threads + t] = read(e.reference, at, t, i);
      }
    else if (e.op >= Op::AtomicAdd && e.op <= Op::AtomicMaximum)
      fill([&](auto t) {
        if (!access(e.reference, x[0][t], t, Kind::Atomic))
          return 0u;
        const auto old = read(e.reference, x[0][t], t, 0), v = x[1][t];
        const auto element = e.type.element;
        write(e.reference, x[0][t], t, 0,
              e.op == Op::AtomicAdd       ? old + v
              : e.op == Op::AtomicMinimum ? (less(element, v, old) ? v : old)
                                          : (less(element, old, v) ? v : old));
        return old;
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
        return apply(e, x[0][at + t], x[1][shift ? t : at + t], x[2][at + t]);
      });
    }
    return result;
  }
  void reinterpret(const Expression &e, const Lanes &value, Lanes &result) {
    const auto from = e.operands[0].type, to = e.type;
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
        if (mask[t])
          std::fill_n(address(s.reference, 0, t),
                      memory[s.reference].count *
                          kernel.arrays[s.reference].type.bytes(),
                      std::byte{});
      break;
    case Kind::Store: {
      const auto index = evaluate(s.values[0], mask),
                 value = evaluate(s.values[1], mask);
      for (uint32_t t = 0; t < threads; ++t)
        if (mask[t] && access(s.reference, index[t], t, Group::Kind::Write))
          for (size_t c = 0; c < value.size() / threads; ++c)
            write(s.reference, index[t], t, c, value[c * threads + t]);
      break;
    }
    case Kind::If: {
      const auto condition = evaluate(s.values[0], mask);
      Mask yes(threads), no(threads);
      for (uint32_t t = 0; t < threads; ++t)
        (condition[t] ? yes : no)[t] = mask[t];
      if (any(yes))
        execute(s.body, yes);
      if (any(no))
        execute(s.otherwise, no);
      break;
    }
    case Kind::For: {
      const auto last = evaluate(s.values[1], mask);
      auto i = evaluate(s.values[0], mask);
      auto active = mask;
      for (uint32_t t = 0; t < threads; ++t)
        active[t] = active[t] && int32_t(i[t]) <= int32_t(last[t]);
      while (any(active)) {
        step(active);
        assign(s.reference, i, active);
        execute(s.body, active);
        for (uint32_t t = 0; t < threads; ++t)
          if (active[t]) {
            active[t] = i[t] != last[t];
            ++i[t];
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
          active[t] = active[t] && condition[t];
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
} // namespace
void runKernelCPU(const Kernel &kernel, const KernelLaunch &launch,
                  InterpreterOptions options) {
  validateKernelLaunch(kernel, launch);
  Group group(kernel, launch, options);
  uint32_t index = 0;
  for (uint32_t z = 0; z < launch.groups[2]; ++z)
    for (uint32_t y = 0; y < launch.groups[1]; ++y)
      for (uint32_t x = 0; x < launch.groups[0]; ++x)
        group.run({x, y, z}, index++);
}
} // namespace sconeml::kernel
