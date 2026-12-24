#include "src/tensor/SumGPU.h"
#include "src/tensor/GPURunner.h"
#include "src/tensor/MetalTiming.h"
#include <algorithm>
#include <bit>
#include <stdexcept>
namespace sconeml::tensor {
namespace {
constexpr size_t LeavesPerChunk = 256, ThreadsPerGroup = 64;
// Fewer outputs than this do not occupy the GPU with one thread each.
constexpr size_t ManyOutputs = 2048;
// Adjacent pairs of the leaves [at, at + size), a power of two. Missing leaves
// are identities and need no operation.
std::string leafTree(size_t at, size_t size, size_t present) {
  if (size == 1)
    return "leaf(k + " + std::to_string(at) + "u)";
  if (at + size / 2 >= present)
    return leafTree(at, size / 2, present);
  return "sum_add(" + leafTree(at, size / 2, present) + ", " +
         leafTree(at + size / 2, size / 2, present) + ")";
}
// All leaves of a row in one thread: blocks of eight, whose results combine
// like the carries of a binary counter.
std::string rowTree(size_t length, bool sum) {
  const auto number = [](size_t n) { return std::to_string(n) + "u"; };
  std::string s;
  if (length <= 8) {
    s = "  const uint k = 0u;\n  Partial x = " + leafTree(0, 8, length) + ";\n";
    // One addition, as for longer rows, gives NaNs their usual form.
    return s + (length == 1 && sum ? "  x = sum_add(x, Partial(0));\n" : "");
  }
  const auto blocks = length / 8, rest = length % 8;
  s = "  Partial x, pending[" + std::to_string(std::bit_width(blocks)) +
      "];\n  for (uint block = 0u; block < " + number(blocks) + R"(; ++block) {
    const uint k = block * 8u;
    x = )" +
      leafTree(0, 8, 8) +
      R"(;
    uint level = 0u;
    for (; block >> level & 1u; ++level)
      x = sum_add(pending[level], x);
    pending[level] = x;
  }
)";
  bool started = rest;
  if (rest)
    s += "  const uint k = " + number(blocks * 8) +
         ";\n  x = " + leafTree(0, 8, rest) + ";\n";
  for (size_t level = 0; blocks >> level; ++level)
    if (blocks >> level & 1) {
      const auto result = "pending[" + std::to_string(level) + "]";
      s += "  x = " + (started ? "sum_add(" + result + ", x)" : result) + ";\n";
      started = true;
    }
  return s;
}
SumMetalProgram exportReduction(const SumPlan &, MetalElementType,
                                MetalLaunchOptions,
                                const MetalElementFunction *map);
} // namespace
SumMetalProgram exportSumMetal(const SumPlan &plan, MetalElementType type,
                               MetalLaunchOptions options) {
  return exportReduction(plan, type, options, nullptr);
}
SumMetalProgram exportMapSumMetal(const SumPlan &plan, MetalElementType type,
                                  const MetalElementFunction &map) {
  auto p = exportReduction(plan, type, {}, &map);
  p.mapInputs = map.inputTypes.size();
  p.laterSource = exportSumMetal(plan, type).source;
  return p;
}
namespace {
SumMetalProgram exportReduction(const SumPlan &plan, MetalElementType type,
                                MetalLaunchOptions options,
                                const MetalElementFunction *map) {
  validateSumPlan(plan);
  if (options.threadsPerThreadgroup &&
      options.threadsPerThreadgroup != LeavesPerChunk)
    throw std::invalid_argument(
        "sum numerical contract requires threadgroup width 256");
  SumMetalProgram p;
  p.plan = plan;
  p.dtype = type;
  p.elementBytes = elementBytes(type);
  const bool half = type == MetalElementType::F16,
             f32 = half || type == MetalElementType::F32;
  const bool sum = plan.reduction == Reduction::Sum;
  if (half)
    p.profile = sum ? "f16-sum-tree256" : "f16-extremum";
  else if (f32)
    p.profile = sum ? "f32-sum-tree256-ftz" : "f32-extremum-ftz";
  if (!plan.outputCount || !plan.length)
    return p;
  // Rows of a leading axis are adjacent and rows of a trailing one contiguous.
  // Only an axis between others needs a division, which is measurable.
  const bool leading = plan.outputCount == plan.inputStride,
             between = !leading && plan.inputStride != 1;
  size_t length = plan.length, base = leading ? 1 : plan.baseStride,
         stride = plan.inputStride;
  do {
    auto parts = length / LeavesPerChunk + (length % LeavesPerChunk != 0);
    p.dispatches.push_back(
        {length, parts, plan.outputCount * parts, base, stride});
    length = parts;
    base = parts;
    stride = 1;
  } while (length > 1);
  // Threads that share a chunk wait for each other, so many short rows take one
  // thread each. Otherwise a thread reduces the leaves it loads together.
  const auto leaves = std::min(std::bit_ceil(plan.length), LeavesPerChunk);
  const auto own =
      plan.outputCount >= ManyOutputs && plan.length <= LeavesPerChunk
          ? leaves
          : std::min<size_t>(leaves, plan.inputStride == 1 ? 4 : 8);
  p.threads = leaves / own;
  p.source =
      metalPrelude(half || (map && map->conversions), map && map->elementary);
  if (map)
    p.source += map->define("map_element");
  if (!sum) {
    const bool maximum = plan.reduction == Reduction::Maximum;
    const std::string identity = maximum ? "int(0x80000000u)" : "0x7fffffff";
    // Integers that order as the elements do. NaNs become the extreme integer.
    p.source += "using Element = uint;\nusing Partial = int;\n";
    p.source += f32 ? R"(inline int sum_normalize(uint bits) {
  const uint magnitude = bits & 0x7fffffffu;
  if (magnitude > 0x7f800000u)
    return )" + std::string(maximum ? "0x7fffffff" : "int(0x80000000u)") +
                          R"(;
  if (magnitude < 0x00800000u)
    bits &= 0x80000000u;
  return int(bits >> 31u ? bits ^ 0x7fffffffu : bits);
}
inline uint sum_element(int key) {
  if (key == )" + (maximum ? "0x7fffffff" : "int(0x80000000u)") +
                          R"()
    return 0x7fc00000u;
  return key < 0 ? uint(key) ^ 0x7fffffffu : uint(key);
}
)"
                    : "inline int sum_normalize(uint v) { return int(v); }\n"
                      "inline uint sum_element(int v) { return uint(v); }\n";
    p.source += "inline int sum_add(int a, int b) { return " +
                std::string(maximum ? "max" : "min") +
                "(a, b); }\nconstant int identity = " + identity + ";\n";
  } else if (f32)
    p.source += R"(using Element = float;
using Partial = float;
inline float sum_normalize(float v) {
  uint bits = as_type<uint>(v);
  return as_type<float>((bits & 0x7fffffffu) < 0x00800000u ? 0u : bits);
}
inline float sum_element(float v) { return v; }
inline float sum_add(float a, float b) { return sum_normalize(a + b); }
constant float identity = 0.0f;
)";
  else
    p.source += R"(using Element = uint;
using Partial = uint;
inline uint sum_normalize(uint v) { return v; }
inline uint sum_element(uint v) { return v; }
inline uint sum_add(uint a, uint b) { return a + b; }
constant uint identity = 0u;
)";
  // F16 elements come in and go out as such; partial results do not.
  const std::string bits = sum ? "" : "as_type<uint>",
                    asFloat = sum ? "" : "as_type<float>";
  // `results` of the dispatch: one for each chunk of 256 leaves of a row.
  const std::string element = half ? "half" : "Element";
  const std::string indent(21, ' ');
  std::string parameters, buffers;
  size_t slot = 0;
  auto parameter = [&](const std::string &declaration) {
    parameters += (slot ? indent : "") + declaration + " [[buffer(" +
                  std::to_string(slot) + ")]],\n";
    ++slot;
  };
  if (map)
    for (const auto &from : map->inputTypes) {
      const auto name = "input" + std::to_string(slot);
      buffers += name + ", ";
      parameter("device const " + from + " *" + name);
    }
  else
    parameter("device const " + element + " *input");
  parameter("device " + element + " *output");
  for (auto name :
       {"length", "parts", "base_stride", "input_stride", "results"})
    parameter(std::string("constant uint &") + name);
  p.source += "kernel void sum_tree(" + parameters;
  // The element at an index, as sum_normalize takes it.
  auto load = [&](const std::string &index, const char *array = "input") {
    auto value = map ? "map_element(" + buffers + index + ")"
                     : array + ("[" + index) + "]";
    if (half)
      value = "float(" + value + ")";
    return half || map ? (f32 ? bits + "(" + value + ")" : value) : value;
  };
  const auto number = [](size_t n) { return std::to_string(n) + "u"; };
  const auto inner = number(plan.inputStride);
  if (p.threads == 1) {
    // Constant lengths let the compiler load whole blocks without tests.
    p.source += R"(                     uint row [[thread_position_in_grid]]) {
  if (row >= results)
    return;
  )";
    // The elements of the row, or the index of its first one.
    p.source += map ? "const uint from = "
                    : "device const " + element + " *from = input + ";
    p.source += leading ? "row"
                : between
                    ? "(row / " + inner + ") * base_stride + row % " + inner
                    : "row * " + number(plan.baseStride);
    p.source +=
        ";\n#define leaf(at) sum_normalize(" +
        load((map ? "from + (at) * " : "(at) * ") + inner, "from") + ")\n" +
        rowTree(plan.length, sum) + "  output[row] = " +
        (half ? "to_half(" + asFloat + "(sum_element(x)))" : "sum_element(x)") +
        ";\n}\n";
    return p;
  }
  const auto threads = number(p.threads);
  p.source +=
      R"(                     uint group [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_threadgroup]]) {
  threadgroup Partial scratch[)" +
      threads + R"(];
  const uint row = group / parts;
  const uint k = (group % parts) * 256u + lane * )" +
      number(own) + ";\n";
  std::string origin = "row * base_stride";
  if (between) {
    p.source += "  const uint base = input_stride == 1u ? row * base_stride\n"
                "      : (row / " +
                inner + ") * base_stride + row % " + inner + ";\n";
    origin = "base";
  }
  // A map is computed by the first dispatch only, which has its own source.
  const auto at = origin + " + (at) * input_stride";
  p.source +=
      "#define leaf(at) ((at) < length ? sum_normalize(" +
      (half && !map ? "first ? " + load(at) +
                          " : ((device const Element *)input)[" + at + "]"
                    : load(at)) +
      ") : identity)\n";
  if (half && !map) // later dispatches read fewer partial results
    p.source += "  const bool first = length == " + number(plan.length) + ";\n";
  p.source += "  scratch[lane] = " + leafTree(0, own, own) + ";\n";
  p.source += R"(  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = 1u; stride < )" +
              threads + R"(; stride *= 2u) {
    if (lane % (2u * stride) == 0u)
      scratch[lane] = sum_add(scratch[lane], scratch[lane + stride]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  )";
  p.source += half ? R"(if (lane == 0u) {
    const Element result = sum_element(scratch[0]);
    if (parts == 1u)
      output[group] = to_half()" +
                         asFloat + R"((result));
    else
      ((device Element *)output)[group] = result;
  }
}
)"
                   : "if (lane == 0u) output[group] = sum_element(scratch[0]);"
                     "\n}\n";
  return p;
}
} // namespace
SumGrid sumGrid(const SumMetalProgram &p, const SumDispatch &d) {
  if (p.threads > 1)
    return {d.groupCount, p.threads};
  return {(d.groupCount + ThreadsPerGroup - 1) / ThreadsPerGroup,
          ThreadsPerGroup};
}
void validateSumMetal(const SumMetalProgram &p, MetalElementType actual,
                      size_t in, size_t out, size_t maxBytes) {
  validateSumPlan(p.plan);
  if (p.dtype != actual ||
      (p.dtype != MetalElementType::I32 && p.dtype != MetalElementType::F32 &&
       p.dtype != MetalElementType::F16))
    throw std::invalid_argument("sum buffer dtype does not match metadata");
  auto canonical = exportSumMetal(p.plan, p.dtype);
  if (p.width != canonical.width || p.threads != canonical.threads ||
      p.elementBytes != canonical.elementBytes ||
      p.profile != canonical.profile || p.source != canonical.source ||
      p.dispatches != canonical.dispatches)
    throw std::invalid_argument(
        "sum Metal metadata/source/dispatch dependencies are not canonical");
  if (in != p.plan.inputCount || out != p.plan.outputCount)
    throw std::invalid_argument("sum buffer lengths do not match metadata");
  auto bytes = [&](size_t n, size_t size) {
    if (n > std::numeric_limits<size_t>::max() / size || n * size > maxBytes)
      throw std::invalid_argument(
          "sum buffer byte size exceeds supported limit");
  };
  bytes(in, p.elementBytes);
  bytes(out, p.elementBytes);
  for (const auto &d : p.dispatches)
    bytes(d.groupCount, d.parts > 1 ? SumPartialBytes : p.elementBytes);
}
ShapedMetalLaunch detail::validateMapSumMetalBytes(
    const ShapedMetalProgram &map, const SumMetalProgram &sum,
    MetalElementType type, std::span<const MetalByteInput> inputs,
    std::span<std::byte> output, size_t maxBytes) {
  if (type == MetalElementType::F16)
    throw std::invalid_argument("map/sum requires i32 or f32");
  if (output.size() % 4)
    throw std::invalid_argument("sum buffer bytes are not whole elements");
  validateSumMetal(sum, type, map.layout.outputElementCount, output.size() / 4,
                   maxBytes);
  if (map.shape != sum.plan.inputShape || map.layout.elementType != type ||
      map.layout.elementByteSize != 4 ||
      map.layout.floatProfile != (type == MetalElementType::F32
                                      ? MetalFloatProfile::SignedFTZ
                                      : MetalFloatProfile::None))
    throw std::invalid_argument("map/sum shape or dtype boundary mismatch");
  if (!output.empty() && !output.data())
    throw std::invalid_argument(
        "sum nonempty buffers require nonnull pointers");
  std::vector<size_t> lengths;
  for (auto input : inputs) {
    if (input.size() % 4)
      throw std::invalid_argument("map input bytes are not whole elements");
    if (!input.empty() && !input.data())
      throw std::invalid_argument(
          "map nonempty input requires nonnull storage");
    lengths.push_back(input.size() / 4);
  }
  auto launch = planShapedMetalLaunch(
      map.layout, lengths, sum.plan.inputCount, sum.plan.inputCount, {},
      std::numeric_limits<uint32_t>::max(), maxBytes);
  if (sum.plan.inputCount && (map.source.empty() || map.entrypoint.empty()))
    throw std::invalid_argument(
        "map Metal source and entrypoint must not be empty");
  return launch;
}
namespace {
template <typename T, typename A>
SumResult<T> run(const std::string &source, std::span<const A> args,
                 std::string *dump, MetalLaunchOptions options,
                 SumGPUStatistics *statistics, SumGPUExecution execution) {
  auto start = detail::MetalClock::now();
  if (statistics)
    *statistics = {};
  if (dump)
    dump->clear();
  if (execution != SumGPUExecution::Resident &&
      execution != SumGPUExecution::HostMaterialized)
    throw std::invalid_argument("unknown sum GPU execution mode");
  constexpr bool f32 = std::is_same_v<T, float>;
  std::vector<ShapedTensorArgumentSpec> specs;
  for (const auto &a : args) {
    if (!a.values.empty() && !a.values.data())
      throw std::invalid_argument(
          "sum nonempty input requires nonnull storage");
    specs.push_back({a.name, a.values.size(), a.shape});
  }
  auto plan = prepareSum(source, specs, f32);
  auto type = f32 ? MetalElementType::F32 : MetalElementType::I32;
  auto program = exportSumMetal(plan, type, options);
  validateSumMetal(program, type, plan.inputCount, plan.outputCount);
  SumResult<T> result{std::vector<T>(plan.outputCount), plan.outputShape};
  if (dump)
    *dump = program.source;
  if (statistics)
    statistics->frontendMs = detail::metalElapsed(start);
  std::vector<T> mapped;
  std::span<const T> values;
  if (plan.inputCount) {
    auto expression = parseSumExpression(source);
    if (args.size() == 1 && expression.map == args.front().name)
      values = args.front().values;
    else {
      auto compileStart = detail::MetalClock::now();
      auto map = prepareShapedMetal(expression.map, specs, f32);
      if (statistics)
        statistics->frontendMs += detail::metalElapsed(compileStart);
      std::vector<detail::MetalByteInput> inputs;
      for (const auto &a : args)
        inputs.push_back(std::as_bytes(a.values));
      if (execution == SumGPUExecution::Resident) {
        detail::runMapSumMetalBytes(
            map, program, type, inputs,
            std::as_writable_bytes(std::span<T>(result.values)),
            statistics ? &statistics->composed : nullptr);
        if (statistics)
          statistics->totalMs = detail::metalElapsed(start);
        return result;
      }
      mapped.resize(plan.inputCount);
      detail::runShapedMetalBytes(
          map.source, map.entrypoint, map.layout, inputs,
          std::as_writable_bytes(std::span<T>(mapped)), plan.inputCount, {},
          statistics ? &statistics->map : nullptr);
      values = mapped;
    }
  }
  validateSumMetal(program, type, values.size(), result.values.size());
  detail::runSumMetalBytes(program, type, std::as_bytes(values),
                           std::as_writable_bytes(std::span<T>(result.values)),
                           statistics ? &statistics->reduction : nullptr);
  if (statistics)
    statistics->totalMs = detail::metalElapsed(start);
  return result;
}
} // namespace
SumI32Result runSumI32GPU(const std::string &s,
                          std::span<const ShapedTensorArgument> a,
                          std::string *msl, MetalLaunchOptions o,
                          SumGPUStatistics *statistics,
                          SumGPUExecution execution) {
  return run<int32_t>(s, a, msl, o, statistics, execution);
}
SumF32Result runSumF32GPU(const std::string &s,
                          std::span<const ShapedTensorF32Argument> a,
                          std::string *msl, MetalLaunchOptions o,
                          SumGPUStatistics *statistics,
                          SumGPUExecution execution) {
  return run<float>(s, a, msl, o, statistics, execution);
}
} // namespace sconeml::tensor
