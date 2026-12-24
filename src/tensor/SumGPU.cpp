#include "src/tensor/SumGPU.h"
#include "src/kernel/KernelRuntime.h"
#include "src/tensor/GPURunner.h"
#include "src/tensor/MetalTiming.h"
#include <algorithm>
#include <bit>
#include <limits>
#include <stdexcept>
namespace sconeml::tensor {
namespace {
constexpr size_t LeavesPerChunk = 256;
// Fewer outputs than this do not occupy the GPU with one thread each.
constexpr size_t ManyOutputs = 2048;
uint32_t number(size_t n) {
  if (n > std::numeric_limits<uint32_t>::max())
    throw std::invalid_argument("sum extent exceeds the u32 range");
  return uint32_t(n);
}
SumMetalProgram exportReduction(const SumPlan &plan, MetalElementType type,
                                MetalLaunchOptions options,
                                const MapElement *map) {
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
             sum = plan.reduction == Reduction::Sum;
  if (half)
    p.profile = sum ? "f16-sum-tree256" : "f16-extremum";
  else if (type == MetalElementType::F32)
    p.profile = sum ? "f32-sum-tree256-ftz" : "f32-extremum-ftz";
  if (!plan.outputCount || !plan.length)
    return p;
  const auto rows = plan.outputCount;
  // Threads that share a chunk wait for each other, so many short rows take one
  // thread each. Otherwise a thread reduces the leaves it loads together.
  const bool alone = rows >= ManyOutputs && plan.length <= LeavesPerChunk;
  const auto leaves = std::min(std::bit_ceil(plan.length), LeavesPerChunk);
  size_t length = plan.length, input = plan.inputCount;
  std::vector<kernel::Kernel> parsed;
  do {
    const bool first = p.dispatches.empty();
    const auto parts = (length - 1) / LeavesPerChunk + 1;
    // Partial results differ from elements for f16 only.
    SumKernelShape shape{type, plan.reduction, !half || first,
                         !half || parts == 1};
    // Rows of a trailing axis are contiguous, as are partial results, and those
    // of a leading one adjacent. Only an axis between others needs a division.
    if (first && plan.inputStride != 1)
      shape.layout =
          rows == plan.inputStride ? SumLayout::Columns : SumLayout::Between;
    shape.leaves =
        std::min<size_t>(leaves, shape.layout == SumLayout::Rows ? 4 : 8);
    shape.threads = alone ? 1 : leaves / shape.leaves;
    SumDispatch d{0, length, parts, rows * parts, rows * parts, shape.threads};
    d.arguments = {number(input), number(d.groupCount), number(rows)};
    if (shape.threads == 1) {
      shape.leaves = 0, shape.length = length;
      d.threads = SumRowsPerGroup;
      d.groups = (rows - 1) / SumRowsPerGroup + 1;
    } else
      d.arguments.insert(d.arguments.end(), {number(length), number(parts)});
    if (shape.layout == SumLayout::Between)
      d.arguments.insert(d.arguments.end(),
                         {number(plan.inputStride), number(plan.baseStride),
                          number(rows / plan.inputStride)});
    d.kernel = map && !first; // only the first dispatch computes the map
    while (d.kernel < p.kernels.size() && p.kernels[d.kernel].shape != shape)
      ++d.kernel;
    if (d.kernel == p.kernels.size()) {
      auto text = sumKernelText(shape);
      parsed.push_back(kernel::parseKernel(text));
      std::string source;
      if (first && map) {
        // The sum reads elements of the map below its count only, which is
        // what the map's own thread for that element meets as well.
        const auto elements = mapKernel(*map, plan.inputCount);
        exportMapMetal(elements); // checks the sizes
        const auto computed = kernel::parseKernel(elements.text);
        source =
            exportKernelMetal(parsed.back(), false,
                              kernel::ComputedInput{computed, elements.sizes})
                .source;
      } else
        source = exportKernelMetal(parsed.back(), false).source;
      p.kernels.push_back({shape, std::move(text), std::move(source)});
    }
    // Tests prove that a launch that meets the requirements of its kernel has
    // no index outside the buffers and no data race.
    const std::span arguments(d.arguments);
    kernel::validateKernelLaunch(
        parsed[d.kernel],
        {arguments.first(2), arguments.subspan(2), {number(d.groups), 1, 1}});
    p.dispatches.push_back(std::move(d));
    input = rows * parts;
    length = parts;
  } while (length > 1);
  return p;
}
} // namespace
SumMetalProgram exportSumMetal(const SumPlan &plan, MetalElementType type,
                               MetalLaunchOptions options) {
  return exportReduction(plan, type, options, nullptr);
}
SumMetalProgram exportMapSumMetal(const SumPlan &plan, MetalElementType type,
                                  const MapElement &map) {
  return exportReduction(plan, type, {}, &map);
}
void validateSumMetal(const SumMetalProgram &p, MetalElementType actual,
                      size_t in, size_t out, size_t maxBytes) {
  validateSumPlan(p.plan);
  if (p.dtype != actual ||
      (p.dtype != MetalElementType::I32 && p.dtype != MetalElementType::F32 &&
       p.dtype != MetalElementType::F16))
    throw std::invalid_argument("sum buffer dtype does not match metadata");
  auto canonical = exportSumMetal(p.plan, p.dtype);
  if (p.width != canonical.width || p.elementBytes != canonical.elementBytes ||
      p.profile != canonical.profile || p.kernels != canonical.kernels ||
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
    *dump = program.source();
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
