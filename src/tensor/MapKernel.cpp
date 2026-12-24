// The elementwise maps in the kernel form (docs/kernels.md).
#include "src/tensor/MapKernel.h"
#include "src/kernel/KernelRuntime.h"
#include <limits>
#include <stdexcept>
namespace sconeml::tensor {
namespace {
std::string word(size_t n) { return "(u32 " + std::to_string(n) + ")"; }
std::string call(const char *operation, const std::string &a,
                 const std::string &b) {
  return "(" + std::string(operation) + " " + a + " " + b + ")";
}
class Writer {
public:
  Writer(std::span<const MapUse> maps, size_t count) : maps(maps) {
    const auto elements = parameter("count", count);
    std::vector<MapInput> inputs;
    std::string loads, results, stores;
    for (size_t k = 0; k < maps.size(); ++k) {
      const auto &[map, buffers] = maps[k];
      // Names are unique among all maps.
      const auto prefix =
          maps.size() == 1 ? "v" : "v" + std::to_string(k) + "_";
      const auto named = [&](const std::string &text) {
        std::string result;
        for (char c : text)
          result += c == '%' ? prefix : std::string(1, c);
        return result;
      };
      if (buffers.size() != map.inputs.size())
        throw std::logic_error("a map needs a buffer for each input");
      for (size_t i = 0; i < buffers.size(); ++i) {
        const auto &input = map.inputs[i];
        if (buffers[i] >= inputs.size())
          inputs.resize(buffers[i] + 1);
        auto &known = inputs[buffers[i]];
        if (known.length &&
            (known.length != input.length || known.type != input.type))
          throw std::logic_error("maps disagree about a buffer");
        known = input;
        const auto buffer = "x" + std::to_string(buffers[i]);
        loads += "(let " + prefix + std::to_string(i) + " (load " + buffer +
                 " " + index(input, buffer, count) + "))\n";
      }
      const auto output = "y" + std::to_string(k);
      outputs += "(output " + output + " " + kernelType(map.type) + ")\n";
      require(call("le", elements, "(length " + output + ")"));
      results += named(map.body);
      stores += "(store " + output + " i " + named(map.result) + ")\n";
    }
    auto &text = kernel.text;
    text = "(kernel map (group 1 1 1)\n";
    for (size_t i = 0; i < inputs.size(); ++i) {
      text += "(input x" + std::to_string(i) + " " +
              kernelType(inputs[i].type) + ")\n";
      size(inputs[i].length);
    }
    for (size_t k = 0; k < maps.size(); ++k)
      size(count);
    text += outputs + parameters +
            "(requires (and (eq (group_count 1) (u32 1)) "
            "(eq (group_count 2) (u32 1))))\n" +
            requirements +
            "(let i (global_id 0))\n"
            "(if (lt i count) (then\n" +
            loads + results + stores + ")))\n";
    kernel.sizes.insert(kernel.sizes.end(), values.begin(), values.end());
  }
  MapKernel kernel;

private:
  std::span<const MapUse> maps;
  std::string outputs, parameters, requirements;
  std::vector<uint32_t> values; // of the parameters
  size_t accesses = 0;

  static uint32_t number(size_t n) {
    if (n > std::numeric_limits<uint32_t>::max())
      throw std::invalid_argument("a map exceeds the u32 range");
    return uint32_t(n);
  }
  void size(size_t n) { kernel.sizes.push_back(number(n)); }
  std::string parameter(const std::string &name, size_t value) {
    parameters += "(parameter " + name + " u32)\n";
    values.push_back(number(value));
    return name;
  }
  void require(const std::string &condition) {
    requirements += "(requires " + condition + ")\n";
  }
  static std::string sum(const std::vector<std::string> &terms) {
    auto result = terms[0];
    for (size_t i = 1; i < terms.size(); ++i)
      result = call("add", result, terms[i]);
    return result;
  }
  // The index of the element that belongs to thread i. What it depends on is
  // the number of terms, whether the first one divides, whether the last one
  // needs a remainder, the first stride of 1 and whether there is an offset.
  // Tests prove all of these combinations.
  std::string index(const MapInput &input, const std::string &buffer,
                    size_t count) {
    const auto length = "(length " + buffer + ")";
    const auto &terms = input.terms;
    if (!input.offset && terms == std::vector<IndexTerm>{{}}) {
      require(call("le", "count", length));
      return "i";
    }
    if (terms.size() > MaxTensorRank)
      throw std::invalid_argument("a map has too many index terms");
    const auto access = std::to_string(accesses++);
    // The greatest index is the sum of (extent - 1) * stride, which must be
    // less than the length.
    std::vector<std::string> indices, spans{word(1)}, strides{length};
    bool unit = false; // whether a stride of 1 was seen
    for (size_t k = 0; k < terms.size(); ++k) {
      const auto &t = terms[k];
      const auto name = access + "_" + std::to_string(k);
      std::string at = "i", extent, reach;
      if (k || t.divisor != 1) {
        const auto divisor = parameter("divisor" + name, t.divisor);
        at = call("div", at, divisor);
        reach = divisor;
      }
      extent = parameter("extent" + name,
                         t.modulus ? t.modulus : (count - 1) / t.divisor + 1);
      require(call("lt", word(0), extent));
      if (k + 1 == terms.size() && !t.modulus)
        require(call("le", "count",
                     reach.empty() ? extent : call("mul", reach, extent)));
      else
        at = call("rem", at, extent);
      if (t.stride == 1 && !unit) {
        unit = true;
        spans.push_back(extent);
        strides.push_back(word(1));
      } else {
        const auto stride = parameter("stride" + name, t.stride);
        at = call("mul", at, stride);
        spans.push_back(call("mul", extent, stride));
        strides.push_back(stride);
      }
      indices.push_back(at);
    }
    if (input.offset || indices.empty()) {
      indices.push_back(
          input.offset ? parameter("offset" + access, input.offset) : word(0));
      spans.push_back(indices.back());
    }
    require(call("le", sum(spans), sum(strides)));
    return sum(indices);
  }
};
} // namespace
const char *kernelType(TensorDType type) {
  return type == TensorDType::F32   ? "f32"
         : type == TensorDType::F16 ? "f16"
                                    : "u32";
}
MapKernel mapKernel(std::span<const MapUse> maps, size_t count) {
  return Writer(maps, count).kernel;
}
MapKernel mapKernel(const MapElement &map, size_t count) {
  MapUse use{map, {}};
  for (size_t i = 0; i < map.inputs.size(); ++i)
    use.buffers.push_back(i);
  return mapKernel({&use, 1}, count);
}
std::string exportMapMetal(const MapKernel &map) {
  const auto parsed = kernel::parseKernel(map.text);
  const std::span sizes(map.sizes);
  const auto buffers = parsed.bufferCount();
  const auto count = sizes[buffers];
  kernel::validateKernelLaunch(
      parsed, {sizes.first(buffers), sizes.subspan(buffers), {count, 1, 1}});
  return exportKernelMetal(parsed, false, {}, sizes).source;
}
} // namespace sconeml::tensor
