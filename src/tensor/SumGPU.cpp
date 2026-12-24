#include "src/tensor/SumGPU.h"
#include "src/tensor/GPURunner.h"
#include "src/tensor/MetalTiming.h"
#include <stdexcept>
namespace sconeml::tensor {
SumMetalProgram exportSumMetal(const SumPlan &plan, bool f32,
                               MetalLaunchOptions options) {
  validateSumPlan(plan);
  if (options.threadsPerThreadgroup && options.threadsPerThreadgroup != 256)
    throw std::invalid_argument(
        "sum numerical contract requires threadgroup width 256");
  SumMetalProgram p;
  p.plan = plan;
  p.dtype = f32 ? MetalElementType::F32 : MetalElementType::I32;
  const bool sum = plan.reduction == Reduction::Sum;
  if (f32)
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
    auto parts = length / 256 + (length % 256 != 0);
    p.dispatches.push_back(
        {length, parts, plan.outputCount * parts, base, stride});
    length = parts;
    base = parts;
    stride = 1;
  } while (length > 1);
  p.source = "#include <metal_stdlib>\nusing namespace metal;\n#pragma STDC "
             "FP_CONTRACT OFF\n";
  if (!sum) {
    const bool maximum = plan.reduction == Reduction::Maximum;
    // Integers that order as the elements do. NaNs become the extreme integer.
    p.source += "using Element = uint;\n";
    p.source += f32 ? R"(inline int sum_key(uint bits) {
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
                    : "inline int sum_key(uint v) { return int(v); }\n"
                      "inline uint sum_element(int v) { return uint(v); }\n";
    p.source += "inline int sum_add(int a, int b) { return " +
                std::string(maximum ? "max" : "min") + "(a, b); }\n";
  } else if (f32)
    p.source += R"(using Element = float;
inline float sum_normalize(float v) {
  uint bits = as_type<uint>(v);
  return as_type<float>((bits & 0x7fffffffu) < 0x00800000u ? 0u : bits);
}
inline float sum_add(float a, float b) { return sum_normalize(a + b); }
)";
  else
    p.source +=
        "using Element = uint;\ninline uint sum_normalize(uint v) { return v; "
        "}\ninline uint sum_add(uint a, uint b) { return a + b; }\n";
  p.source += R"(kernel void sum_tree(device const Element *input [[buffer(0)]],
                     device Element *output [[buffer(1)]],
                     constant uint &length [[buffer(2)]],
                     constant uint &parts [[buffer(3)]],
                     constant uint &base_stride [[buffer(4)]],
                     constant uint &input_stride [[buffer(5)]],
                     uint group [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_threadgroup]]) {
)";
  p.source += sum ? "  threadgroup Element scratch[256];\n"
                  : "  threadgroup int scratch[256];\n";
  p.source += R"(  const uint row = group / parts;
  const uint chunk = group % parts;
  const uint k = chunk * 256u + lane;
)";
  std::string origin = "row * base_stride";
  if (between) {
    const auto inner = std::to_string(plan.inputStride) + "u";
    p.source += "  const uint base = input_stride == 1u ? row * base_stride\n"
                "      : (row / " +
                inner + ") * base_stride + row % " + inner + ";\n";
    origin = "base";
  }
  const std::string element = "input[" + origin + " + k * input_stride]";
  p.source += "  scratch[lane] = k < length ? ";
  p.source += sum ? "sum_normalize(" + element + ") : Element(0);\n"
              : plan.reduction == Reduction::Maximum
                  ? "sum_key(" + element + ") : int(0x80000000u);\n"
                  : "sum_key(" + element + ") : 0x7fffffff;\n";
  p.source += R"(  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = 1u; stride < 256u; stride *= 2u) {
    if (lane % (2u * stride) == 0u)
      scratch[lane] = sum_add(scratch[lane], scratch[lane + stride]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
)";
  p.source += sum ? "  if (lane == 0u) output[group] = scratch[0];\n}\n"
                  : "  if (lane == 0u) output[group] = "
                    "sum_element(scratch[0]);\n}\n";
  return p;
}
void validateSumMetal(const SumMetalProgram &p, MetalElementType actual,
                      size_t in, size_t out, size_t maxBytes) {
  validateSumPlan(p.plan);
  if (p.dtype != actual ||
      (p.dtype != MetalElementType::I32 && p.dtype != MetalElementType::F32))
    throw std::invalid_argument("sum buffer dtype does not match metadata");
  auto canonical = exportSumMetal(p.plan, p.dtype == MetalElementType::F32);
  if (p.width != canonical.width || p.elementBytes != canonical.elementBytes ||
      p.profile != canonical.profile || p.source != canonical.source ||
      p.dispatches != canonical.dispatches)
    throw std::invalid_argument(
        "sum Metal metadata/source/dispatch dependencies are not canonical");
  if (in != p.plan.inputCount || out != p.plan.outputCount)
    throw std::invalid_argument("sum buffer lengths do not match metadata");
  auto bytes = [&](size_t n) {
    if (n > std::numeric_limits<size_t>::max() / 4 || n * 4 > maxBytes)
      throw std::invalid_argument(
          "sum buffer byte size exceeds supported limit");
  };
  bytes(in);
  bytes(out);
  for (const auto &d : p.dispatches)
    bytes(d.groupCount);
}
ShapedMetalLaunch detail::validateMapSumMetalBytes(
    const ShapedMetalProgram &map, const SumMetalProgram &sum,
    MetalElementType type, std::span<const MetalByteInput> inputs,
    std::span<std::byte> output, size_t maxBytes) {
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
  auto program = exportSumMetal(plan, f32, options);
  auto type = f32 ? MetalElementType::F32 : MetalElementType::I32;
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
