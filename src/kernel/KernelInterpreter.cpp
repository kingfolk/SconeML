#include "src/kernel/KernelRuntime.h"
#include "src/tensor/ElementaryF32.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
namespace sconeml::kernel {
void validateKernelLaunch(const Kernel &kernel, const KernelLaunch &launch) {
  auto require = [](bool ok, const std::string &message) {
    if (!ok)
      throw std::invalid_argument(message);
  };
  const auto buffers = kernel.bufferCount();
  require(launch.buffers.size() == buffers,
          "kernel " + kernel.name + " expects " + std::to_string(buffers) +
              " buffers");
  require(launch.parameters.size() == kernel.parameters.size(),
          "kernel " + kernel.name + " expects " +
              std::to_string(kernel.parameters.size()) + " parameters");
  for (size_t i = 0; i < buffers; ++i) {
    const auto *buffer = launch.buffers[i];
    require(buffer, "kernel buffer is missing");
    require(buffer->size() % 4 == 0 &&
                buffer->size() / 4 <= std::numeric_limits<uint32_t>::max(),
            "kernel buffer must hold whole elements, at most 2^32 - 1");
    if (kernel.arrays[i].space == Space::Output)
      for (size_t j = 0; j < buffers; ++j)
        require(i == j || launch.buffers[j] != buffer,
                "output " + kernel.arrays[i].name +
                    " must not share a buffer with another binding");
  }
  uint64_t threads = 1;
  for (size_t axis = 0; axis < 3; ++axis)
    if (launch.groups[axis]) {
      const uint64_t extent =
          uint64_t(launch.groups[axis]) * kernel.group[axis];
      require(extent <= std::numeric_limits<uint32_t>::max() / threads,
              "kernel launch exceeds 2^32 - 1 threads");
      threads *= extent;
    }
}
namespace {
using Lanes = std::vector<uint32_t>;
using Mask = std::vector<uint8_t>;
constexpr uint32_t Nobody = std::numeric_limits<uint32_t>::max();

// Which threads touched a cell. Two accesses are ordered if one thread made
// both, or if both belong to one group and a barrier lies between them.
struct Access {
  uint32_t group = Nobody, epoch = 0, lane = 0;
  bool severalLanes = false, severalGroups = false;
  bool unordered(uint32_t g, uint32_t e, uint32_t l) const {
    if (group == Nobody)
      return false;
    if (severalGroups || group != g)
      return true;
    return epoch == e && (severalLanes || lane != l);
  }
  void add(uint32_t g, uint32_t e, uint32_t l) {
    if (group != g) {
      severalGroups |= group != Nobody;
      group = g, epoch = e, lane = l, severalLanes = false;
    } else if (epoch != e)
      epoch = e, lane = l, severalLanes = false;
    else
      severalLanes |= lane != l;
  }
};
struct Cell {
  Access read, write, atomic;
};
struct Memory {
  uint32_t *data = nullptr;
  size_t count = 0;
  std::vector<uint32_t> storage; // shared, or private lane-major
  std::vector<Cell> cells;
  std::vector<uint8_t> defined; // shared
};
float number(uint32_t bits) { return std::bit_cast<float>(bits); }
uint32_t bits(float value) { return std::bit_cast<uint32_t>(value); }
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
uint32_t convert(Type from, Type to, uint32_t x) {
  if (from == to)
    return x;
  if (from == Type::Bool)
    return to == Type::F32 ? bits(float(x)) : x;
  if (from == Type::U32)
    return to == Type::F32 ? bits(float(x)) : x;
  if (from == Type::I32)
    return to == Type::F32 ? bits(float(int32_t(x))) : x;
  const float v = number(x);
  if (to == Type::U32)
    return !(v > 0) ? 0 : v >= 0x1p32f ? 0xffffffffu : uint32_t(v);
  if (v != v)
    return 0;
  return v >= 0x1p31f    ? 0x7fffffffu
         : v <= -0x1p31f ? 0x80000000u
                         : uint32_t(int32_t(v));
}
template <class T> bool less(Type type, T a, T b) {
  if (type == Type::F32)
    return number(a) < number(b);
  return type == Type::I32 ? int32_t(a) < int32_t(b) : a < b;
}
uint32_t apply(const Expression &e, uint32_t a, uint32_t b, uint32_t c) {
  const auto operand = e.operands[0].type;
  const bool f32 = operand == Type::F32, i32 = operand == Type::I32;
  switch (e.op) {
  case Op::Add:
    return f32 ? bits(number(a) + number(b)) : a + b;
  case Op::Subtract:
    return f32 ? bits(number(a) - number(b)) : a - b;
  case Op::Multiply:
    return f32 ? bits(number(a) * number(b)) : a * b;
  case Op::Divide:
    if (f32)
      return bits(number(a) / number(b));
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
    return f32 ? a ^ 0x80000000u : 0u - a;
  case Op::Minimum:
    return less(operand, b, a) ? b : a;
  case Op::Maximum:
    return less(operand, a, b) ? b : a;
  case Op::And:
    return a & b;
  case Op::Or:
    return a | b;
  case Op::Xor:
    return a ^ b;
  case Op::Not:
    return operand == Type::Bool ? !a : ~a;
  case Op::ShiftLeft:
    return a << (b & 31);
  case Op::ShiftRight:
    return i32 ? uint32_t(int32_t(a) >> (b & 31)) : a >> (b & 31);
  case Op::Less:
    return less(operand, a, b);
  case Op::LessEqual:
    return f32 ? number(a) <= number(b) : !less(operand, b, a);
  case Op::Equal:
    return f32 ? number(a) == number(b) : a == b;
  case Op::NotEqual:
    return f32 ? number(a) != number(b) : a != b;
  case Op::Convert:
    return convert(operand, e.type, a);
  case Op::Bits:
    return a;
  case Op::FusedMultiplyAdd:
    return bits(std::fma(number(a), number(b), number(c)));
  case Op::SquareRoot:
  case Op::Exponential:
  case Op::Logarithm:
  case Op::HyperbolicTangent:
    return elementary(e.op, a);
  case Op::Absolute:
    return f32 ? a & 0x7fffffffu : int32_t(a) < 0 ? 0u - a : a;
  case Op::Floor:
    return bits(std::floor(number(a)));
  default:
    throw std::logic_error("unexpected kernel operation");
  }
}

class Group {
public:
  Group(const Kernel &kernel, const KernelLaunch &launch)
      : kernel(kernel), launch(launch), threads(kernel.groupThreads()),
        lanes(kernel.subgroup ? kernel.subgroup : 32),
        variables(kernel.variables.size(), Lanes(threads)),
        memory(kernel.arrays.size()) {
    for (size_t i = 0; i < memory.size(); ++i) {
      auto &m = memory[i];
      const auto &array = kernel.arrays[i];
      if (i < launch.buffers.size()) {
        const auto contents = launch.buffers[i]->contents();
        m.data = reinterpret_cast<uint32_t *>(contents.data());
        m.count = contents.size() / 4;
        if (array.space == Space::Output)
          m.cells.resize(m.count);
      } else {
        m.count = array.count;
        m.storage.resize(array.space == Space::Private
                             ? size_t(array.count) * threads
                             : array.count);
        m.data = m.storage.data();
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
  const uint32_t threads, lanes;
  std::vector<Lanes> variables;
  std::vector<Memory> memory;
  std::array<uint32_t, 3> group{};
  // A group barrier orders shared memory, a storage barrier everything.
  uint32_t groupIndex = 0, epoch = 0, storageEpoch = 0;
  size_t steps = 0;
  const std::string *location = nullptr;

  [[noreturn]] void fail(uint32_t thread, const std::string &message) const {
    const auto local = position(thread);
    auto text = [](const std::array<uint32_t, 3> &p) {
      return "(" + std::to_string(p[0]) + "," + std::to_string(p[1]) + "," +
             std::to_string(p[2]) + ")";
    };
    throw std::runtime_error("kernel " + kernel.name + " " + *location +
                             ": thread " + text(local) + " of group " +
                             text(group) + ": " + message);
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
    if (index >= m.count)
      return false;
    const auto &info = kernel.arrays[array];
    if (info.space != Space::Output && info.space != Space::Shared)
      return true;
    auto &cell = m.cells[index];
    const auto now = info.space == Space::Shared ? epoch : storageEpoch;
    const auto conflicts = [&](const Access &other) {
      return other.unordered(groupIndex, now, t);
    };
    if ((kind != Kind::Write && conflicts(cell.write)) ||
        (kind != Kind::Read && conflicts(cell.read)) ||
        (kind != Kind::Atomic && conflicts(cell.atomic)) ||
        (kind == Kind::Write && conflicts(cell.write)))
      fail(t, "data race on " + info.name + "[" + std::to_string(index) + "]");
    if (info.space == Space::Shared) {
      if (kind != Kind::Write && !m.defined[index])
        fail(t, "read of undefined " + info.name + "[" + std::to_string(index) +
                    "]");
      m.defined[index] = 1;
    }
    (kind == Kind::Read    ? cell.read
     : kind == Kind::Write ? cell.write
                           : cell.atomic)
        .add(groupIndex, now, t);
    return true;
  }
  uint32_t &cell(size_t array, uint32_t index, uint32_t t) {
    auto &m = memory[array];
    return kernel.arrays[array].space == Space::Private
               ? m.data[size_t(t) * m.count + index]
               : m.data[index];
  }
  Lanes evaluate(const Expression &e, const Mask &mask) {
    Lanes result(threads);
    auto fill = [&](auto f) {
      for (uint32_t t = 0; t < threads; ++t)
        if (mask[t])
          result[t] = f(t);
    };
    switch (e.op) {
    case Op::Literal:
      fill([&](auto) { return e.literal; });
      return result;
    case Op::Variable:
      return variables[e.reference];
    case Op::Parameter:
      fill([&](auto) { return launch.parameters[e.reference]; });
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
      fill([&](auto t) { return yes[t] ? a[t] : b[t]; });
      return result;
    }
    default:
      break;
    }
    std::array<Lanes, 3> x;
    for (size_t i = 0; i < e.operands.size(); ++i)
      x[i] = evaluate(e.operands[i], mask);
    for (size_t i = e.operands.size(); i < 3; ++i)
      x[i].resize(threads);
    if (e.op == Op::Load)
      fill([&](auto t) {
        return access(e.reference, x[0][t], t, Kind::Read)
                   ? cell(e.reference, x[0][t], t)
                   : 0u;
      });
    else if (e.op >= Op::AtomicAdd && e.op <= Op::AtomicMaximum)
      fill([&](auto t) {
        if (!access(e.reference, x[0][t], t, Kind::Atomic))
          return 0u;
        auto &target = cell(e.reference, x[0][t], t);
        const auto old = target, v = x[1][t];
        const auto type = kernel.arrays[e.reference].type;
        target = e.op == Op::AtomicAdd       ? old + v
                 : e.op == Op::AtomicMinimum ? (less(type, v, old) ? v : old)
                                             : (less(type, old, v) ? v : old);
        return old;
      });
    else if (e.op >= Op::SubgroupSum)
      subgroups(e, x, mask, result);
    else
      fill([&](auto t) { return apply(e, x[0][t], x[1][t], x[2][t]); });
    return result;
  }
  void subgroups(const Expression &e, const std::array<Lanes, 3> &x,
                 const Mask &mask, Lanes &result) {
    const auto combine = [&](uint32_t a, uint32_t b) {
      switch (e.op) {
      case Op::SubgroupMinimum:
        return less(e.type, b, a) ? b : a;
      case Op::SubgroupMaximum:
        return less(e.type, a, b) ? b : a;
      case Op::SubgroupAny:
        return a | b;
      case Op::SubgroupAll:
        return a & b;
      default:
        return e.type == Type::F32 ? bits(number(a) + number(b)) : a + b;
      }
    };
    for (uint32_t first = 0; first < threads; first += lanes) {
      const auto end = std::min(first + lanes, threads);
      bool any = false;
      uint32_t total = 0;
      for (uint32_t t = first; t < end; ++t)
        if (mask[t]) {
          if (e.op == Op::SubgroupPrefixSum)
            result[t] = total; // zero for the first lane
          total = any ? combine(total, x[0][t]) : x[0][t];
          any = true;
        }
      for (uint32_t t = first; t < end; ++t)
        if (mask[t]) {
          if (e.op == Op::SubgroupBroadcast || e.op == Op::SubgroupShuffle) {
            const auto lane = std::min(x[1][t], lanes - 1);
            if (first + lane >= end || !mask[first + lane])
              fail(t, "subgroup value of an inactive lane");
            result[t] = x[0][first + lane];
          } else if (e.op != Op::SubgroupPrefixSum)
            result[t] = total;
        }
    }
  }
  static bool any(const Mask &mask) {
    return std::find(mask.begin(), mask.end(), 1) != mask.end();
  }
  void step(const Mask &mask) {
    if (++steps > 10'000'000)
      fail(std::find(mask.begin(), mask.end(), 1) - mask.begin(),
           "loop limit exceeded");
  }
  void assign(size_t variable, const Lanes &value, const Mask &mask) {
    for (uint32_t t = 0; t < threads; ++t)
      if (mask[t])
        variables[variable][t] = value[t];
  }
  void execute(const std::vector<Statement> &list, const Mask &mask) {
    for (const auto &s : list)
      execute(s, mask);
  }
  void execute(const Statement &s, const Mask &mask) {
    using Kind = Statement::Kind;
    location = &s.location;
    switch (s.kind) {
    case Kind::Let:
    case Kind::Set:
      assign(s.reference, evaluate(s.values[0], mask), mask);
      break;
    case Kind::Array:
      for (uint32_t t = 0; t < threads; ++t)
        if (mask[t])
          std::fill_n(&cell(s.reference, 0, t), memory[s.reference].count, 0);
      break;
    case Kind::Store: {
      const auto index = evaluate(s.values[0], mask),
                 value = evaluate(s.values[1], mask);
      for (uint32_t t = 0; t < threads; ++t)
        if (mask[t] && access(s.reference, index[t], t, Group::Kind::Write))
          cell(s.reference, index[t], t) = value[t];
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
      while (true) {
        step(active);
        execute(s.otherwise, active);
        location = &s.location;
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
void runKernelCPU(const Kernel &kernel, const KernelLaunch &launch) {
  validateKernelLaunch(kernel, launch);
  Group group(kernel, launch);
  uint32_t index = 0;
  for (uint32_t z = 0; z < launch.groups[2]; ++z)
    for (uint32_t y = 0; y < launch.groups[1]; ++y)
      for (uint32_t x = 0; x < launch.groups[0]; ++x)
        group.run({x, y, z}, index++);
}
} // namespace sconeml::kernel
