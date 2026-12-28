#ifndef SCONEML_KERNEL_PROGRAM_H
#define SCONEML_KERNEL_PROGRAM_H
#include <array>
#include <cstdint>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
namespace sconeml::kernel {
// A compute kernel over explicit threads, groups and address spaces. Programs
// come only from parseKernel, which checks names, types, scopes and barrier
// placement. docs/kernels.md defines the text form and the semantics.
enum class Element : uint8_t { Bool, I32, U32, F32, F16 };
// Where something is in the text of a kernel.
struct Place {
  uint32_t offset = 0, line = 1, column = 1; // the first line and column are 1
  std::string label{};                       // the latest ;@ label before it
  std::string text() const {
    return label.empty() ? std::to_string(line) + ":" + std::to_string(column)
                         : label;
  }
};
// One value, or a vector of 2 or 4 numbers. Comparisons of vectors give vectors
// of bool.
struct Type {
  Element element;
  uint8_t width = 1;
  bool operator==(const Type &) const = default;
  bool isFloat() const {
    return element == Element::F32 || element == Element::F16;
  }
  bool isInteger() const {
    return element == Element::I32 || element == Element::U32;
  }
  size_t componentBytes() const { return element == Element::F16 ? 2 : 4; }
  size_t bytes() const { return componentBytes() * width; }
  static const Type Bool, I32, U32, F32, F16;
};
inline constexpr Type Type::Bool{Element::Bool}, Type::I32{Element::I32},
    Type::U32{Element::U32}, Type::F32{Element::F32}, Type::F16{Element::F16};
enum class Space : uint8_t {
  Input,  // read-only device buffer
  Output, // read-write device buffer
  Shared, // one array per group, initially undefined
  Private // one array per thread, initially zero
};
struct Array {
  std::string name;
  Type type;
  Space space;
  uint32_t count = 0; // Shared and Private only
};
struct Variable {
  std::string name;
  Type type;
  bool isMutable = false;
  // Equal in all threads of a group wherever it is in scope.
  bool uniform = true;
};
enum class Op : uint8_t {
  Literal,
  Variable,
  Parameter,
  Length,
  Load, // a vector from an array of numbers: neighbours, as if loaded one by
        // one
  // The axis is in `literal`.
  GlobalId,
  LocalId,
  GroupId,
  GroupCount,
  LocalIndex,
  Lane,
  LaneCount,
  SubgroupId,
  Add,
  Subtract,
  Multiply,
  Divide,
  Remainder,
  Negate,
  Minimum,
  Maximum,
  // As in tensor programs: -0 is less than +0, a NaN gives a NaN, and subnormal
  // f32 numbers count as zeros of their sign.
  OrderedMinimum,
  OrderedMaximum,
  And, // on bool, And, Or and Select evaluate only what they need
  Or,
  Xor,
  Not,
  ShiftLeft,
  ShiftRight,
  Less,
  LessEqual,
  Equal,
  NotEqual,
  Select,    // by component if the condition is a vector
  Convert,   // value conversion to the expression type
  Bits,      // reinterpretation as the expression type
  Vector,    // of one operand per component, or of the same one in all
  Component, // number `literal` of a vector
  FusedMultiplyAdd,
  SquareRoot,
  Exponential,
  Logarithm,
  HyperbolicTangent,
  Absolute,
  Floor,
  // Only in invariants: what the reduction in a specification gives for an
  // element of the output `reference` after some of its terms. The operands are
  // the coordinates of the element and the number of terms.
  Partial,
  // Effects: only the whole value of a Let.
  AtomicAdd,
  AtomicMinimum,
  AtomicMaximum,
  SubgroupSum,
  SubgroupMinimum,
  SubgroupMaximum,
  SubgroupPrefixSum, // exclusive
  SubgroupBroadcast,
  SubgroupShuffle,
  SubgroupAny,
  SubgroupAll
};
struct Expression {
  Op op;
  Type type;
  uint32_t literal = 0; // value bits, an axis or a component
  size_t reference = 0; // variable, parameter or array index
  std::vector<Expression> operands{};
};
struct Invariant {
  Expression condition;
  Place place;
};
struct Statement {
  enum class Kind : uint8_t {
    Let,   // reference = value
    Set,   // reference = value
    Array, // zero-fills a private array
    Store, // reference[value 0] = value 1
    If,    // value; body; otherwise
    For,   // reference from value 0 to value 1 inclusive, compared as i32
    While, // `otherwise` runs, then the value decides whether body runs
    GroupBarrier,
    StorageBarrier
  };
  Kind kind;
  size_t reference = 0;
  std::vector<Expression> values{};
  std::vector<Statement> body{}, otherwise{};
  Place place{};
  // Of loops: what their author states about the start of every iteration, also
  // of the one that would follow the last. Nothing but proofs looks at it.
  std::vector<Invariant> invariants{};
  // Computed by the barrier check. All threads reach this statement together.
  bool uniformControl = false;
};
// A condition on parameters, buffer lengths and group counts. Its arithmetic is
// exact: nothing wraps, and differences may be negative.
struct Requirement {
  Expression condition;
  Place place;
};
struct Kernel {
  std::string name;
  std::array<uint32_t, 3> group{1, 1, 1};
  uint32_t subgroup = 0; // required lane count, or 0
  std::vector<Array> arrays;
  std::vector<Variable> parameters;
  std::vector<Variable> variables;
  std::vector<Requirement> requirements; // of every launch
  std::vector<Statement> body;
  uint32_t groupThreads() const { return group[0] * group[1] * group[2]; }
  // Device buffers precede all other arrays, in binding order.
  size_t bufferCount() const;
};
// Metal binds 31 buffers, of which one has the lengths and parameters.
inline constexpr size_t MaxKernelBuffers = 30, MaxKernelParameters = 256,
                        MaxGroupThreads = 1024;
// Why a text is not a kernel. `what` also names the place.
struct KernelError : std::invalid_argument {
  enum class Code : uint8_t {
    Syntax,
    Name, // unknown, defined twice, or of something else
    Type,
    Limit,       // too large
    Barrier,     // not reached by all threads of a group
    Requirement, // not a condition on launches, or never met
  };
  KernelError(Code code, Place place, const std::string &message)
      : std::invalid_argument("kernel " + place.text() + ": " + message),
        code(code), place(std::move(place)), message(message) {}
  Code code;
  Place place;
  std::string message;
};
Kernel parseKernel(std::string_view text);
// The literals of this type in the statements, by their bits.
std::set<uint32_t> literalsOf(const Kernel &, Element);

struct KernelMetalSource {
  std::string source, entrypoint;
};
// An elementwise map that computes the first buffer of another kernel, an
// input, so that nobody stores it. The map is a kernel with one output, its
// last buffer, whose thread i stores element i alone. The inputs of the map
// take the place of the first buffer in the binding order. Its sizes are
// constants, as below, and its elements are at least as many as the launch
// states.
struct ComputedInput {
  const Kernel &map;
  std::span<const uint32_t> constants;
};
// Checked kernels read zero outside an array and ignore stores there.
// Unchecked ones have undefined behavior instead. After the buffers follows one
// block of words: the lengths of all buffers and the bits of the parameters. If
// these words are given, they become constants, which the Metal compiler makes
// use of. Such a kernel has no block and is only for launches with them.
KernelMetalSource
exportKernelMetal(const Kernel &, bool checked = true,
                  const std::optional<ComputedInput> &computed = {},
                  std::span<const uint32_t> constants = {});
} // namespace sconeml::kernel
#endif
