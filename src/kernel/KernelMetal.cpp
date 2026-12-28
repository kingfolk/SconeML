#include "ElementaryF32Source.h"
#include "src/kernel/KernelProgram.h"
#include <algorithm>
#include <iterator>
#include <map>
#include <set>
#include <stdexcept>
namespace sconeml::kernel {
namespace {
// Every operation is total: C++ undefined behavior never reaches the shader.
// Helpers follow those that they use. A shader has only what it needs, which
// saves a good part of its compilation.
struct Helper {
  const char *name, *source;
  bool ofVectors = false; // component by component
};
constexpr Helper Helpers[] = {
    {"k_int", R"(inline int k_int(uint x) { return as_type<int>(x); }
)"},
    {"k_uint", R"(inline uint k_uint(int x) { return as_type<uint>(x); }
)"},
    {"k_flush", R"(inline float k_flush(float x) {
  const uint bits = as_type<uint>(x);
  return as_type<float>((bits & 0x7fffffffu) < 0x00800000u ? bits & 0x80000000u
                                                           : bits);
}
)"},
    {"k_div",
     R"(// The Metal compiler divides before it tests a condition and then assumes that
// the divisor was valid. So the division never gets an invalid one, and masks
// instead of conditions correct its result.
inline uint k_div(uint a, uint b) {
  const uint zero = uint(b == 0u);
  return a / (b | zero) & (zero - 1u);
}
)"},
    {"k_rem",
     R"(inline uint k_rem(uint a, uint b) { return a % (b | uint(b == 0u)); }
)"},
    {"k_divisor", R"(inline int k_divisor(int b) { // 1 in place of 0 and -1
  const uint one = uint(b == 0 || b == -1);
  return k_int(k_uint(b) & (one - 1u) | one);
}
)"},
    {"k_div", R"(inline int k_div(int a, int b) {
  const uint zero = uint(b == 0), minus = uint(b == -1);
  const uint result = k_uint(a / k_divisor(b));
  return k_int(((result ^ (0u - minus)) + minus) & (zero - 1u));
}
)"},
    {"k_rem", R"(inline int k_rem(int a, int b) { return a % k_divisor(b); }
)"},
    {"k_abs",
     R"(inline int k_abs(int a) { return a < 0 ? k_int(0u - k_uint(a)) : a; }
)"},
    {"k_to_half",
     R"(// Values beyond the half range become infinite in the conversion too, but the
// Metal compiler drops a conversion to half and back where an integer parameter
// was converted to float before. The comparison keeps it.
inline half k_to_half(float x) {
  return fabs(x) >= 65520.0f ? half(copysign(INFINITY, x)) : half(x);
}
)"},
    {"k_min",
     R"(template <typename T> inline T k_min(T a, T b) { return b < a ? b : a; }
)"},
    {"k_max",
     R"(template <typename T> inline T k_max(T a, T b) { return a < b ? b : a; }
)"},
    {"k_ordered",
     R"(// Integers compare the bits, so that no order of floats is left to the Metal
// compiler: -0 is less than +0, and a NaN is the result.
inline float k_ordered(float a, float b, bool least) {
  const int x = as_type<int>(k_flush(a)), y = as_type<int>(k_flush(b));
  const int p = x ^ (x >> 31 & 0x7fffffff), q = y ^ (y >> 31 & 0x7fffffff);
  const bool first = least ? p < q : q < p;
  const bool nan = (x & 0x7fffffff) > 0x7f800000;
  const bool other = (y & 0x7fffffff) > 0x7f800000;
  return as_type<float>(nan || (first && !other) ? x : y);
}
)"},
    {"k_minimum",
     R"(inline float k_minimum(float a, float b) { return k_ordered(a, b, true); }
)"},
    {"k_maximum",
     R"(inline float k_maximum(float a, float b) { return k_ordered(a, b, false); }
)"},
    {"k_to_int", R"(inline int k_to_int(float x) {
  return x != x ? 0
         : x >= 2147483648.0f ? 2147483647
         : x <= -2147483648.0f ? k_int(0x80000000u)
                               : int(x);
}
)"},
    {"k_to_uint", R"(inline uint k_to_uint(float x) {
  return !(x > 0.0f) ? 0u : x >= 4294967296.0f ? 0xffffffffu : uint(x);
}
)"},
    {"k_int", R"(template <int N> inline vec<int, N> k_int(vec<uint, N> x) {
  return as_type<vec<int, N>>(x);
}
)",
     true},
    {"k_uint", R"(template <int N> inline vec<uint, N> k_uint(vec<int, N> x) {
  return as_type<vec<uint, N>>(x);
}
)",
     true},
    {"k_div",
     R"(template <typename T, int N> inline vec<T, N> k_div(vec<T, N> a, vec<T, N> b) {
  for (int i = 0; i < N; ++i)
    a[i] = k_div(a[i], b[i]);
  return a;
}
)",
     true},
    {"k_rem",
     R"(template <typename T, int N> inline vec<T, N> k_rem(vec<T, N> a, vec<T, N> b) {
  for (int i = 0; i < N; ++i)
    a[i] = k_rem(a[i], b[i]);
  return a;
}
)",
     true},
    {"k_abs", R"(template <int N> inline vec<int, N> k_abs(vec<int, N> a) {
  return select(a, k_int(0u - k_uint(a)), a < 0);
}
)",
     true},
    {"k_min",
     R"(template <typename T, int N> inline vec<T, N> k_min(vec<T, N> a, vec<T, N> b) {
  return select(a, b, b < a);
}
)",
     true},
    {"k_max",
     R"(template <typename T, int N> inline vec<T, N> k_max(vec<T, N> a, vec<T, N> b) {
  return select(a, b, a < b);
}
)",
     true},
    {"k_minimum",
     R"(template <typename T, int N>
inline vec<T, N> k_minimum(vec<T, N> a, vec<T, N> b) {
  for (int i = 0; i < N; ++i)
    a[i] = k_minimum(a[i], b[i]);
  return a;
}
)",
     true},
    {"k_maximum",
     R"(template <typename T, int N>
inline vec<T, N> k_maximum(vec<T, N> a, vec<T, N> b) {
  for (int i = 0; i < N; ++i)
    a[i] = k_maximum(a[i], b[i]);
  return a;
}
)",
     true},
    {"k_to_half",
     R"(template <int N> inline vec<half, N> k_to_half(vec<float, N> x) {
  return select(vec<half, N>(x), vec<half, N>(copysign(vec<float, N>(INFINITY), x)),
                fabs(x) >= 65520.0f);
}
)",
     true},
    {"k_to_int",
     R"(template <int N> inline vec<int, N> k_to_int(vec<float, N> x) {
  vec<int, N> result;
  for (int i = 0; i < N; ++i)
    result[i] = k_to_int(x[i]);
  return result;
}
)",
     true},
    {"k_to_uint",
     R"(template <int N> inline vec<uint, N> k_to_uint(vec<float, N> x) {
  vec<uint, N> result;
  for (int i = 0; i < N; ++i)
    result[i] = k_to_uint(x[i]);
  return result;
}
)",
     true}};
// Every f16 value but zero is a normal f32 value.
constexpr char Elementary[] = R"(
#define K_ELEMENTARY(name)                                                     \
  inline float k_##name(float x) { return elementary_##name(k_flush(x)); }     \
  inline half k_##name(half x) {                                               \
    return half(elementary_##name(float(x)));                                  \
  }                                                                            \
  template <typename T, int N> inline vec<T, N> k_##name(vec<T, N> x) {        \
    for (int i = 0; i < N; ++i)                                                \
      x[i] = k_##name(x[i]);                                                   \
    return x;                                                                  \
  }
K_ELEMENTARY(sqrt)
K_ELEMENTARY(exp)
K_ELEMENTARY(log)
K_ELEMENTARY(tanh)
)";
constexpr char Checked[] = R"(
template <typename P> inline auto k_load(P p, uint n, uint i)
    -> remove_cv_t<remove_reference_t<decltype(p[0])>> {
  using T = remove_cv_t<remove_reference_t<decltype(p[0])>>;
  return i < n ? T(p[i]) : T(0);
}
template <typename P, typename T>
inline void k_store(P p, uint n, uint i, T value) {
  if (i < n)
    p[i] = value;
}
)";
std::string name(Type type) {
  static constexpr const char *elements[] = {"bool", "int", "uint", "float",
                                             "half"};
  return elements[size_t(type.element)] +
         (type.width > 1 ? std::to_string(type.width) : "");
}
class Exporter {
public:
  Exporter(const Kernel &kernel, bool checked,
           std::optional<ComputedInput> computed,
           std::span<const uint32_t> constants)
      : kernel(kernel), checked(checked), computed(computed),
        constants(constants), bounds(kernel.variables.size(), Unbounded) {}
  KernelMetalSource run() {
    checkConstants();
    std::string function;
    if (computed) {
      if (!kernel.bufferCount() || kernel.arrays[0].space != Space::Input ||
          checked)
        throw std::invalid_argument(
            "only an unchecked kernel can compute its first input");
      Exporter map(computed->map, false, {}, computed->constants);
      function = map.function();
      elementary = map.elementary, vectors = map.vectors;
    }
    statements(kernel.body, 1);
    std::string out = "#include <metal_stdlib>\nusing namespace metal;\n"
                      "#pragma STDC FP_CONTRACT OFF\n";
    std::string library;
    if (checked)
      library += Checked;
    if (elementary)
      library +=
          std::string("inline uint elementary_bits(float x) { return "
                      "as_type<uint>(x); }\ninline float "
                      "elementary_float(uint x) { return as_type<float>(x); "
                      "}\n") +
          tensor::ElementaryF32Source + Elementary;
    library += function;
    out += helpers(library) + library;
    // Buffers, then one block of buffer lengths followed by parameter bits.
    out += "kernel void compute_kernel(\n";
    const auto buffers = kernel.bufferCount();
    size_t slot = 0;
    const auto bind = [&](const std::string &declaration) {
      out += "    " + declaration + " [[buffer(" + std::to_string(slot++) +
             ")]],\n";
    };
    if (computed)
      for (size_t i = 0; i + 1 < computed->map.bufferCount(); ++i)
        bind("device const " + name(computed->map.arrays[i].type) + " *" +
             computedName(i));
    for (size_t i = computed ? 1 : 0; i < buffers; ++i) {
      const auto &array = kernel.arrays[i];
      bind(std::string("device ") +
           (array.space == Space::Input ? "const " : "") + name(array.type) +
           " *" + arrayName(i));
    }
    if (constants.empty())
      bind("constant uint *arguments");
    out += "    uint3 global_id [[thread_position_in_grid]],\n"
           "    uint3 local_id [[thread_position_in_threadgroup]],\n"
           "    uint3 group_id [[threadgroup_position_in_grid]],\n"
           "    uint3 group_count [[threadgroups_per_grid]],\n"
           "    uint local_index [[thread_index_in_threadgroup]]";
    // Requested only when used: the device may lack subgroups.
    if (used.contains(Op::Lane))
      out += ",\n    uint lane [[thread_index_in_simdgroup]]";
    if (used.contains(Op::LaneCount))
      out += ",\n    uint lane_count [[threads_per_simdgroup]]";
    if (used.contains(Op::SubgroupId))
      out += ",\n    uint subgroup_id [[simdgroup_index_in_threadgroup]]";
    out += ") {\n";
    for (size_t i = buffers; i < kernel.arrays.size(); ++i)
      if (kernel.arrays[i].space == Space::Shared)
        out += "  threadgroup " + declaration(i) + ";\n";
    out += code + "}\n";
    return {std::move(out), "compute_kernel"};
  }

private:
  void checkConstants() const {
    if (!constants.empty() &&
        constants.size() != kernel.bufferCount() + kernel.parameters.size())
      throw std::invalid_argument("a kernel needs the length of every buffer "
                                  "and the bits of every parameter");
  }
  // A map as a function of its inputs and of the index of an element. Its body
  // names the thread and then, if there is such an element, computes it.
  std::string function() {
    using Kind = Statement::Kind;
    checkConstants();
    const auto buffers = kernel.bufferCount();
    const auto &body = kernel.body;
    bool ok = !constants.empty() && buffers && buffers == kernel.arrays.size();
    for (size_t i = 0; ok && i < buffers; ++i)
      ok = (kernel.arrays[i].space == Space::Output) == (i + 1 == buffers);
    ok = ok && body.size() == 2 && body[0].kind == Kind::Let &&
         body[0].values[0].op == Op::GlobalId && !body[0].values[0].literal &&
         body[1].kind == Kind::If && body[1].otherwise.empty() &&
         !body[1].body.empty();
    const auto isIndex = [&](const Expression &e) {
      return e.op == Op::Variable && e.reference == body[0].reference;
    };
    if (ok) {
      const auto &condition = body[1].values[0];
      const auto &store = body[1].body.back();
      ok = condition.op == Op::Less && isIndex(condition.operands[0]) &&
           (condition.operands[1].op == Op::Parameter ||
            condition.operands[1].op == Op::Length) &&
           store.kind == Kind::Store && isIndex(store.values[0]);
    }
    for (size_t i = 0; ok && i + 1 < body[1].body.size(); ++i)
      ok = body[1].body[i].kind == Kind::Let;
    if (!ok)
      throw std::invalid_argument("a computed input needs an elementwise map");
    auto text =
        "inline " + name(kernel.arrays[buffers - 1].type) + " k_element(";
    for (size_t i = 0; i + 1 < buffers; ++i)
      text += "device const " + name(kernel.arrays[i].type) + " *" +
              arrayName(i) + ", ";
    text += "uint " + variableName(body[0].reference) + ") {\n";
    const std::span list(body[1].body);
    statements(list.first(list.size() - 1), 1);
    line(1, "return " + value(list.back().values[1]) + ";");
    return text + code + "}\n";
  }
  // The helpers that the statements and `library` call, also through others.
  std::string helpers(const std::string &library) const {
    std::string result;
    for (auto h = std::rbegin(Helpers); h != std::rend(Helpers); ++h) {
      const auto call = std::string(h->name) + "(";
      if ((vectors || !h->ofVectors) &&
          (code.find(call) != std::string::npos ||
           library.find(call) != std::string::npos ||
           result.find(call) != std::string::npos))
        result = h->source + result;
    }
    return result;
  }
  const Kernel &kernel;
  bool checked, elementary = false, vectors = false;
  const std::optional<ComputedInput> computed;
  const std::span<const uint32_t> constants;
  std::string code;
  std::set<Op> used;
  static constexpr uint64_t Unbounded = 0xffffffff;
  std::vector<uint64_t> bounds; // largest values of the variables seen so far

  // An upper bound of a u32 value, which removes checks of array indices.
  uint64_t bound(const Expression &e) const {
    if (e.type != Type::U32)
      return Unbounded;
    const auto operand = [&](size_t i) { return bound(e.operands[i]); };
    const auto literal = [&](size_t i) -> uint64_t {
      return e.operands[i].op == Op::Literal ? e.operands[i].literal : 0;
    };
    uint64_t result = Unbounded;
    switch (e.op) {
    case Op::Literal:
      return e.literal;
    case Op::Variable:
      return bounds[e.reference];
    case Op::Parameter:
      return constants.empty() ? Unbounded
                               : constants[kernel.bufferCount() + e.reference];
    case Op::Length:
      if (const auto count = kernel.arrays[e.reference].count)
        return count;
      return constants.empty() ? Unbounded : constants[e.reference];
    case Op::LocalId:
      return kernel.group[e.literal] - 1;
    case Op::LocalIndex:
    case Op::SubgroupId:
      return kernel.groupThreads() - 1;
    case Op::Lane:
      return (kernel.subgroup ? kernel.subgroup : 128) - 1;
    case Op::Add:
      result = operand(0) + operand(1);
      break;
    case Op::Multiply:
      result = operand(0) * operand(1);
      break;
    case Op::Divide:
      if (literal(1))
        result = operand(0) / literal(1);
      break;
    case Op::Remainder:
      result = operand(0);
      if (literal(1))
        result = std::min(result, literal(1) - 1);
      break;
    case Op::And:
    case Op::Minimum:
    case Op::OrderedMinimum:
      result = std::min(operand(0), operand(1));
      break;
    case Op::Maximum:
    case Op::OrderedMaximum:
      result = std::max(operand(0), operand(1));
      break;
    case Op::Select:
      result = std::max(operand(1), operand(2));
      break;
    case Op::ShiftRight:
      result = operand(0) >> (literal(1) & 31);
      break;
    case Op::Convert:
      if (e.operands[0].type == Type::Bool)
        result = 1;
      else if (e.operands[0].type == Type::U32)
        result = operand(0);
      break;
    default:
      break;
    }
    // A sum or product beyond u32 wraps, so nothing is known about it.
    return std::min(result, Unbounded);
  }
  // Whether an access to elements that begin at an index needs a check.
  bool guarded(size_t array, const Expression &index, int elements = 1) const {
    const auto count = kernel.arrays[array].count;
    return checked && !(count && bound(index) + elements <= count);
  }
  static std::string addressSpace(Space space) {
    return space == Space::Input    ? "device const "
           : space == Space::Output ? "device "
           : space == Space::Shared ? "threadgroup "
                                    : "thread ";
  }

  static std::string arrayName(size_t i) { return "a" + std::to_string(i); }
  static std::string computedName(size_t i) { return "c" + std::to_string(i); }
  static std::string variableName(size_t i) { return "v" + std::to_string(i); }
  std::string declaration(size_t i) const {
    return name(kernel.arrays[i].type) + " " + arrayName(i) + "[" +
           std::to_string(kernel.arrays[i].count) + "]";
  }
  std::string length(size_t array) const {
    const auto count = kernel.arrays[array].count;
    return count ? std::to_string(count) + "u" : argument(array);
  }
  std::string argument(size_t i) const {
    return constants.empty() ? "arguments[" + std::to_string(i) + "]"
                             : std::to_string(constants[i]) + "u";
  }
  // The value of a number with the given bits.
  static std::string cast(Type to, const std::string &bits) {
    if (to == Type::U32)
      return bits;
    return "as_type<" + name(to) + ">(" +
           (to == Type::F16 ? "ushort(" + bits + ")" : bits) + ")";
  }
  // Signed arithmetic wraps, so it is computed on the unsigned bits.
  std::string wrap(const Expression &e, const char *symbol) {
    const auto a = value(e.operands[0]), b = value(e.operands[1]);
    if (e.type.element != Element::I32)
      return "(" + a + symbol + b + ")";
    return "k_int(k_uint(" + a + ")" + symbol + "k_uint(" + b + "))";
  }
  std::string infix(const Expression &e, const char *symbol) {
    return "(" + value(e.operands[0]) + symbol + value(e.operands[1]) + ")";
  }
  std::string call(const char *function, const Expression &e) {
    std::string result = std::string(function) + "(";
    for (size_t i = 0; i < e.operands.size(); ++i)
      result += (i ? ", " : "") + value(e.operands[i]);
    return result + ")";
  }
  std::string extremum(const char *ofFloats, const char *ofIntegers,
                       const Expression &e) {
    if (!e.type.isFloat())
      return call(ofIntegers, e);
    const auto result = call(ofFloats, e);
    return e.type == Type::F16 ? "half(" + result + ")" : result;
  }
  std::string elementaryCall(const char *function, const Expression &e) {
    elementary = true;
    return call(function, e);
  }
  std::string axis(const char *base, uint32_t axis) {
    return std::string(base) + "." + "xyz"[axis];
  }
  std::string value(const Expression &e) {
    vectors |= e.type.width > 1;
    if (e.op == Op::Lane || e.op == Op::LaneCount || e.op == Op::SubgroupId)
      used.insert(e.op);
    switch (e.op) {
    case Op::Partial:
      throw std::logic_error("partial is only for invariants");
    case Op::Literal:
      if (e.type == Type::Bool)
        return e.literal ? "true" : "false";
      return cast(e.type, std::to_string(e.literal) + "u");
    case Op::Variable:
      return variableName(e.reference);
    case Op::Parameter:
      return cast(e.type, argument(kernel.bufferCount() + e.reference));
    case Op::Length:
      return length(e.reference);
    case Op::Load: {
      const auto index = value(e.operands[0]);
      const auto &array = kernel.arrays[e.reference];
      const auto count = e.type.width / array.type.width;
      const bool isComputed = computed && !e.reference,
                 isGuarded = guarded(e.reference, e.operands[0], count);
      const auto load = [&](const std::string &at) {
        if (isComputed) {
          const auto last = computed->map.bufferCount() - 1;
          std::string result = "k_element(";
          for (size_t i = 0; i < last; ++i)
            result += computedName(i) + ", ";
          result += at + ")";
          return computed->map.arrays[last].type == array.type
                     ? result
                     : "as_type<" + name(array.type) + ">(" + result + ")";
        }
        return isGuarded ? "k_load(" + arrayName(e.reference) + ", " +
                               length(e.reference) + ", " + at + ")"
                         : arrayName(e.reference) + "[" + at + "]";
      };
      if (count == 1)
        return load(index);
      auto result = name(e.type) + "(";
      if (!isComputed && !isGuarded)
        return result + "*(" + addressSpace(array.space) + "packed_" +
               name(e.type) + " *)(" + arrayName(e.reference) + " + " + index +
               "))";
      for (int i = 0; i < count; ++i)
        result +=
            i ? ", " + load("(" + index + " + " + std::to_string(i) + "u)")
              : load(index);
      return result + ")";
    }
    case Op::GlobalId:
      return axis("global_id", e.literal);
    case Op::LocalId:
      return axis("local_id", e.literal);
    case Op::GroupId:
      return axis("group_id", e.literal);
    case Op::GroupCount:
      return axis("group_count", e.literal);
    case Op::LocalIndex:
      return "local_index";
    case Op::Lane:
      return "lane";
    case Op::LaneCount:
      return "lane_count";
    case Op::SubgroupId:
      return "subgroup_id";
    case Op::Add:
      return wrap(e, " + ");
    case Op::Subtract:
      return wrap(e, " - ");
    case Op::Multiply:
      return wrap(e, " * ");
    case Op::Divide:
      return e.type.isFloat() ? infix(e, " / ") : call("k_div", e);
    case Op::Remainder:
      return call("k_rem", e);
    case Op::Negate:
      return e.type.isFloat()
                 ? "(-" + value(e.operands[0]) + ")"
                 : "k_int(0u - k_uint(" + value(e.operands[0]) + "))";
    case Op::Minimum:
      return call("k_min", e);
    case Op::Maximum:
      return call("k_max", e);
    case Op::OrderedMinimum:
      return extremum("k_minimum", "k_min", e);
    case Op::OrderedMaximum:
      return extremum("k_maximum", "k_max", e);
    case Op::And:
      return infix(e, e.type == Type::Bool ? " && " : " & ");
    case Op::Or:
      return infix(e, e.type == Type::Bool ? " || " : " | ");
    case Op::Xor:
      return infix(e, e.type == Type::Bool ? " != " : " ^ ");
    case Op::Not:
      return (e.type == Type::Bool ? "(!" : "(~") + value(e.operands[0]) + ")";
    case Op::ShiftLeft: {
      const auto a = value(e.operands[0]),
                 shift = " << (" + value(e.operands[1]) + " & 31u)";
      return e.type.element == Element::I32
                 ? "k_int(k_uint(" + a + ")" + shift + ")"
                 : "(" + a + shift + ")";
    }
    case Op::ShiftRight:
      return "(" + value(e.operands[0]) + " >> (" + value(e.operands[1]) +
             " & 31u))";
    case Op::Less:
      return infix(e, " < ");
    case Op::LessEqual:
      return infix(e, " <= ");
    case Op::Equal:
      return infix(e, " == ");
    case Op::NotEqual:
      return infix(e, " != ");
    case Op::Select:
      if (e.operands[0].type.width > 1)
        return "select(" + value(e.operands[2]) + ", " + value(e.operands[1]) +
               ", " + value(e.operands[0]) + ")";
      return "(" + value(e.operands[0]) + " ? " + value(e.operands[1]) + " : " +
             value(e.operands[2]) + ")";
    case Op::Convert: {
      const auto from = e.operands[0].type;
      const auto a = value(e.operands[0]);
      const bool toI32 = e.type.element == Element::I32;
      if (from == e.type)
        return a;
      if (from.isFloat() && e.type.isInteger())
        return (toI32 ? "k_to_int(" : "k_to_uint(") +
               name({Element::F32, from.width}) + "(" + a + "))";
      if (from.isInteger() && e.type.isInteger())
        return (toI32 ? "k_int(" : "k_uint(") + a + ")";
      if (from.isFloat() && e.type.element == Element::F16)
        return "k_to_half(" + a + ")";
      return name(e.type) + "(" + a + ")";
    }
    case Op::Vector:
      return call(name(e.type).c_str(), e);
    case Op::Component:
      return value(e.operands[0]) + "." + "xyzw"[e.literal];
    case Op::Bits:
      return "as_type<" + name(e.type) + ">(" + value(e.operands[0]) + ")";
    case Op::FusedMultiplyAdd:
      return call("fma", e);
    case Op::SquareRoot:
      return elementaryCall("k_sqrt", e);
    case Op::Exponential:
      return elementaryCall("k_exp", e);
    case Op::Logarithm:
      return elementaryCall("k_log", e);
    case Op::HyperbolicTangent:
      return elementaryCall("k_tanh", e);
    case Op::Absolute:
      return call(e.type.isFloat() ? "fabs" : "k_abs", e);
    case Op::Floor:
      return call("floor", e);
    case Op::SubgroupSum:
      return call("simd_sum", e);
    case Op::SubgroupMinimum:
      return call("simd_min", e);
    case Op::SubgroupMaximum:
      return call("simd_max", e);
    case Op::SubgroupPrefixSum:
      return call("simd_prefix_exclusive_sum", e);
    case Op::SubgroupBroadcast:
      return "simd_broadcast(" + value(e.operands[0]) + ", ushort(" +
             value(e.operands[1]) + "))";
    case Op::SubgroupShuffle:
      used.insert(Op::LaneCount);
      return "simd_shuffle(" + value(e.operands[0]) + ", ushort(min(" +
             value(e.operands[1]) + ", lane_count - 1u)))";
    case Op::SubgroupAny:
      return call("simd_any", e);
    case Op::SubgroupAll:
      return call("simd_all", e);
    case Op::AtomicAdd:
    case Op::AtomicMinimum:
    case Op::AtomicMaximum:
      break;
    }
    throw std::logic_error("effect in a kernel expression");
  }
  void line(int indent, const std::string &text) {
    code += std::string(2 * indent, ' ') + text + "\n";
  }
  void atomic(const std::string &target, const Expression &e, int indent) {
    const auto &array = kernel.arrays[e.reference];
    const char *function = e.op == Op::AtomicAdd ? "atomic_fetch_add_explicit"
                           : e.op == Op::AtomicMinimum
                               ? "atomic_fetch_min_explicit"
                               : "atomic_fetch_max_explicit";
    const std::string index = target + "_index";
    line(indent, "const uint " + index + " = " + value(e.operands[0]) + ";");
    line(indent, name(e.type) + " " + target + " = 0;");
    const auto operation =
        target + " = " + function + "((" +
        (array.space == Space::Shared ? "threadgroup" : "device") + " atomic_" +
        name(e.type) + " *)&" + arrayName(e.reference) + "[" + index + "], " +
        value(e.operands[1]) + ", memory_order_relaxed);";
    line(indent,
         guarded(e.reference, e.operands[0])
             ? "if (" + index + " < " + length(e.reference) + ") " + operation
             : operation);
  }
  void statements(std::span<const Statement> list, int indent) {
    using Kind = Statement::Kind;
    for (const auto &s : list)
      switch (s.kind) {
      case Kind::Let: {
        const auto &variable = kernel.variables[s.reference];
        const auto target = variableName(s.reference);
        const auto op = s.values[0].op;
        if (!variable.isMutable)
          bounds[s.reference] = bound(s.values[0]);
        if (op == Op::AtomicAdd || op == Op::AtomicMinimum ||
            op == Op::AtomicMaximum)
          atomic(target, s.values[0], indent);
        else
          line(indent, (variable.isMutable ? "" : "const ") +
                           name(variable.type) + " " + target + " = " +
                           value(s.values[0]) + ";");
        break;
      }
      case Kind::Set:
        line(indent,
             variableName(s.reference) + " = " + value(s.values[0]) + ";");
        break;
      case Kind::Array:
        line(indent, declaration(s.reference) + " = {};");
        break;
      case Kind::Store: {
        const auto array = arrayName(s.reference);
        const auto index = value(s.values[0]), stored = value(s.values[1]);
        line(indent, guarded(s.reference, s.values[0])
                         ? "k_store(" + array + ", " + length(s.reference) +
                               ", " + index + ", " + stored + ");"
                         : array + "[" + index + "] = " + stored + ";");
        break;
      }
      case Kind::If:
        line(indent, "if (" + value(s.values[0]) + ") {");
        statements(s.body, indent + 1);
        if (!s.otherwise.empty()) {
          line(indent, "} else {");
          statements(s.otherwise, indent + 1);
        }
        line(indent, "}");
        break;
      case Kind::For: {
        constexpr uint64_t Half = 0x80000000;
        const auto i = variableName(s.reference), first = value(s.values[0]);
        const auto &last = s.values[1];
        const auto start = "for (uint " + i + " = " + first;
        // Bounds compare as signed. The usual ones are neither negative nor the
        // greatest number, so that a plain loop does.
        const bool small = bound(s.values[0]) < Half;
        if (const auto &x = last.operands;
            small && last.op == Op::Subtract && x[1].op == Op::Literal &&
            x[1].literal == 1 && bound(x[0]) < Half) {
          bounds[s.reference] = std::max<uint64_t>(bound(x[0]), 1) - 1;
          line(indent, "const uint " + i + "_end = " + value(x[0]) + ";");
          line(indent, start + "; " + i + " < " + i + "_end; ++" + i + ") {");
        } else {
          line(indent, "const uint " + i + "_last = " + value(last) + ";");
          // With a last value below 2^31 a counter that starts at 2^31 or more
          // is negative and runs up through zero.
          if (small && bound(last) < Half)
            bounds[s.reference] = bound(last);
          if (small && bound(last) < Half - 1)
            line(indent,
                 start + "; " + i + " <= " + i + "_last; ++" + i + ") {");
          else // counting to the last value avoids overflow
            line(indent, start + ", more = k_int(" + i + ") <= k_int(" + i +
                             "_last); more; more = " + i + " != " + i +
                             "_last, " + i + " += more) {");
        }
        statements(s.body, indent + 1);
        line(indent, "}");
        break;
      }
      case Kind::While:
        line(indent, "while (true) {");
        statements(s.otherwise, indent + 1);
        line(indent + 1, "if (!" + value(s.values[0]) + ") break;");
        statements(s.body, indent + 1);
        line(indent, "}");
        break;
      case Kind::GroupBarrier:
        line(indent, "threadgroup_barrier(mem_flags::mem_threadgroup);");
        break;
      case Kind::StorageBarrier:
        line(indent, "threadgroup_barrier(mem_flags::mem_device | "
                     "mem_flags::mem_threadgroup);");
        break;
      }
  }
};
} // namespace
KernelMetalSource
exportKernelMetal(const Kernel &kernel, bool checked,
                  const std::optional<ComputedInput> &computed,
                  std::span<const uint32_t> constants) {
  return Exporter(kernel, checked, computed, constants).run();
}
} // namespace sconeml::kernel
