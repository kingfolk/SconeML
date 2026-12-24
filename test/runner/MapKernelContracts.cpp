// The elementwise maps and movements of tensor programs as kernels. `launches`
// runs them in the interpreter, which needs no GPU. `proofs` shows with z3 that
// none of them has a data race or an index outside a buffer, whatever the sizes
// of the launch, `family` that these are the proofs of all maps, however many
// a kernel joins, and `refutations` that they fail for wrong ones.
#include "src/kernel/KernelRuntime.h"
#include "src/kernel/KernelVerifier.h"
#include "src/tensor/Half.h"
#include "src/tensor/MovementKernel.h"
#include "src/tensor/SumGPU.h"
#include "test/runner/KernelOutline.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <functional>
#include <iostream>
#include <map>
#include <mutex>
#include <numeric>
#include <random>
#include <regex>
#include <set>
#include <stdexcept>
#include <thread>
using namespace sconeml::tensor;
using sconeml::runtime::DeviceBuffer;
using sconeml::test::KernelOutline;
namespace kernel = sconeml::kernel;
namespace {
constexpr std::array Types{TensorDType::I32, TensorDType::F32,
                           TensorDType::F16};
constexpr size_t MaxOperands = 8; // of a concatenation
void require(bool ok, const std::string &message) {
  if (!ok)
    throw std::runtime_error(message);
}
template <typename Error>
void rejects(const std::string &message, const std::function<void()> &action) {
  try {
    action();
  } catch (const Error &e) {
    require(std::string(e.what()).find(message) != std::string::npos,
            "expected '" + message + "', not: " + e.what());
    return;
  }
  throw std::runtime_error("accepted: " + message);
}

// A map that copies one input has every index that a map can take: this many
// terms, of which the first divides or does not, the last has a remainder or
// not, and one is the first with stride 1, or none is.
MapElement copy(size_t terms, bool divides, bool remainder, size_t unit,
                size_t offset) {
  MapInput input{TensorDType::I32, 1000, {}, offset};
  for (size_t k = 0; k < terms; ++k)
    input.terms.push_back({k || divides ? 2u : 1u,
                           k + 1 < terms || remainder ? 2u : 0u,
                           k == unit ? 1u : 3u});
  return {{input}, TensorDType::I32, "", "%0"};
}
std::vector<MapElement> allMaps() {
  std::vector<MapElement> result;
  for (size_t offset : {0, 1}) {
    result.push_back(copy(0, false, false, 0, offset));
    for (size_t terms = 1; terms <= MaxTensorRank; ++terms)
      for (bool divides : {false, true})
        for (bool remainder : {false, true})
          for (size_t unit = 0; unit <= terms; ++unit)
            result.push_back(copy(terms, divides, remainder, unit, offset));
  }
  return result;
}
// The access outlines of a map kernel. Each access has its own parameters, so
// that its proof needs neither those of the others nor what is required of
// them. Outlines with fewer requirements are as good, and omit their numbers.
std::set<std::string> outlines(const std::string &text) {
  const auto k = kernel::parseKernel(text);
  // Statements of the kernel form that start with `start`.
  const auto expressions = [](const std::string &text,
                              const std::string &start) {
    std::vector<std::string> result;
    for (size_t at = 0; (at = text.find(start, at)) != std::string::npos;) {
      size_t end = at, depth = 0;
      do
        depth += text[end] == '(' ? 1 : text[end] == ')' ? -1 : 0;
      while (++end < text.size() && depth);
      result.push_back(text.substr(at, end - at));
      at = end;
    }
    return result;
  };
  const auto has = [](const std::string &text, const std::string &part) {
    return text.find(part) != std::string::npos;
  };
  static const std::regex Own("(divisor|extent|stride|offset)([0-9]+)");
  const auto numbers = [](const std::string &text) {
    std::set<std::string> result;
    for (std::sregex_iterator i(text.begin(), text.end(), Own), end; i != end;
         ++i)
      result.insert((*i)[2]);
    return result;
  };
  std::set<std::string> result;
  for (size_t array = 0; array < k.arrays.size(); ++array) {
    const auto outline = KernelOutline(k, array, [](const std::string &) {
                           return true;
                         }).kernel();
    require(expressions(outline, "(if ").size() == 1 &&
                outline.find("(if (lt (global_id 0) count) (then") !=
                    std::string::npos,
            "a map without its usual condition");
    const bool isInput = k.arrays[array].space == kernel::Space::Input;
    const auto accesses = expressions(outline, isInput ? "(let x" : "(store x");
    require(!accesses.empty() && (isInput || accesses.size() == 1),
            "a buffer without its accesses");
    // Each part with the numbers of the accesses that it is about.
    std::vector<std::pair<std::string, std::set<std::string>>> parts;
    for (const std::string part : {"(parameter ", "(requires "})
      for (auto &e : expressions(outline, part))
        parts.emplace_back(e, numbers(e));
    for (const auto &access : accesses) {
      const auto own = numbers(access);
      require(own.size() <= 1, "an access uses the parameters of another");
      std::string one =
          "(kernel map (group 1 1 1)\n" +
          std::string(isInput ? "(input x u32)\n" : "(output x u32)\n");
      for (const auto &[e, used] : parts) {
        if (!used.empty() && used != own)
          continue;
        // Elements i and 0 need no parameters. They differ in what they
        // require of the length, and maps may require the same.
        if (used.empty() && has(e, "(length x)") &&
            (!own.empty() || has(e, "count") != has(access, "(global_id 0)") ||
             has(one, e)))
          continue;
        one += e + "\n";
      }
      one +=
          "(if (lt (global_id 0) count) (then\n" +
          std::regex_replace(access, std::regex("^\\(let x[0-9]+"), "(let x0") +
          ")))\n";
      result.insert(std::regex_replace(one, Own, "$1"));
    }
  }
  return result;
}
std::set<std::string> provenOutlines() {
  std::set<std::string> result;
  for (const auto &map : allMaps())
    result.merge(outlines(mapKernel(map, 8).text));
  return result;
}
// Movements read at indices that depend on data, so they have no outlines. But
// there are few of them.
std::vector<std::string> allMovements() {
  std::vector<std::string> result;
  for (auto type : Types) {
    for (auto index : Types) {
      result.push_back(gatherKernel({type, index, 6, 2, 3, 2}, 4).text);
      for (size_t inner = 1; inner <= ScatterWidth + 1; ++inner)
        result.push_back(
            scatterKernel({type, index, 2 * inner, 2, 3, inner}, 3 * inner)
                .text);
    }
    std::vector<size_t> widths{1};
    while (widths.size() < MaxOperands) {
      widths.push_back(2);
      const auto row = std::accumulate(widths.begin(), widths.end(), size_t{0});
      result.push_back(concatenationKernel(type, widths, 3 * row).text);
    }
  }
  return result;
}
// Proves the kernels, several at a time. The time limit for one query leaves
// room for other tests at the same time.
void prove(const std::vector<std::string> &texts) {
  std::atomic<size_t> next = 0;
  std::mutex mutex;
  std::string open;
  std::vector<std::jthread> threads;
  for (size_t t = 0; t < 2; ++t)
    threads.emplace_back([&] {
      for (size_t i; (i = next++) < texts.size();) {
        std::string problem;
        try {
          const auto v =
              kernel::verifyKernel(kernel::parseKernel(texts[i]), 20000);
          if (v.races != kernel::Verdict::Proven ||
              v.bounds != kernel::Verdict::Proven)
            problem = v.raceDetail + " " + v.boundsDetail;
        } catch (const std::exception &e) {
          problem = e.what();
        }
        if (!problem.empty()) {
          const std::lock_guard lock(mutex);
          open += "\n" + problem + "\n" + texts[i];
        }
      }
    });
  threads.clear();
  require(open.empty(), "not proven:" + open);
}
void proofs(size_t part, size_t parts) {
  const auto begin = std::chrono::steady_clock::now();
  const auto maps = provenOutlines();
  auto all = allMovements();
  const auto movements = all.size();
  all.insert(all.end(), maps.begin(), maps.end());
  std::vector<std::string> mine;
  for (size_t i = part; i < all.size(); i += parts)
    mine.push_back(all[i]);
  prove(mine);
  std::cout << maps.size() << " accesses of maps and " << movements
            << " movement kernels; " << mine.size() << " of them proven in "
            << std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                             begin)
                   .count()
            << " s\n";
}

// Maps of the same number of elements and the lengths of the buffers that they
// share. Each input is a view as tensor programs have them: some axes of the
// shape, each repeated or not, in any order, and from an offset.
struct Maps {
  size_t count = 1;
  std::vector<MapInput> buffers; // the terms are those of the first reader
  std::vector<MapElement> elements;
  std::vector<std::vector<size_t>> bufferIds;
  std::vector<MapUse> uses() const {
    std::vector<MapUse> result;
    for (size_t i = 0; i < elements.size(); ++i)
      result.push_back({elements[i], bufferIds[i]});
    return result;
  }
};
Maps randomMaps(std::mt19937 &random, size_t most, uint32_t extents) {
  Maps result;
  std::vector<int64_t> shape(random() % (MaxTensorRank + 1));
  for (auto &extent : shape)
    if (extent = 1 + (random() % 8 ? 1 + random() % (extents - 1) : 0);
        result.count * extent < 1 << 20)
      result.count *= extent;
    else
      extent = 1;
  const auto view = [&] {
    MapInput input;
    std::vector<int64_t> axes(shape), strides(shape.size());
    std::vector<size_t> order(shape.size());
    std::iota(order.begin(), order.end(), size_t{0});
    if (random() % 2)
      std::reverse(order.begin(), order.end()); // dense
    else
      std::shuffle(order.begin(), order.end(), random);
    const bool repeats = random() % 2;
    size_t length = 1;
    for (auto axis : order) {
      if (repeats && random() % 2)
        axes[axis] = 1;
      strides[axis] = int64_t(length);
      length *= axes[axis];
    }
    input.terms = makeIndexTerms(axes, strides, shape);
    input.offset = random() % 4 ? 0 : 1 + random() % 5;
    input.length = input.offset + length;
    return input;
  };
  for (size_t outputs = 1 + random() % most; outputs--;) {
    MapElement map;
    std::vector<size_t> ids;
    for (size_t inputs = random() % 4; inputs--;) {
      auto input = view();
      size_t id = random() % (result.buffers.size() + 1);
      if (id == result.buffers.size())
        result.buffers.push_back(input);
      else if (result.buffers[id].length < input.length)
        id = result.buffers.size(), result.buffers.push_back(input);
      input.length = result.buffers[id].length;
      map.inputs.push_back(input);
      ids.push_back(id);
    }
    // r = 7; r = r * 31 ^ input, for each input
    map.result = "(u32 7)";
    for (size_t i = 0; i < ids.size(); ++i) {
      const auto name = "%" + std::to_string(ids.size() + i);
      map.body += "(let " + name + " (xor (mul " + map.result + " (u32 31)) %" +
                  std::to_string(i) + "))\n";
      map.result = name;
    }
    result.elements.push_back(std::move(map));
    result.bufferIds.push_back(std::move(ids));
  }
  return result;
}
// Buffers that no map reads have no place in a kernel.
bool usesAll(const Maps &maps) {
  std::set<size_t> used;
  for (const auto &ids : maps.bufferIds)
    used.insert(ids.begin(), ids.end());
  return used.size() == maps.buffers.size();
}
void family(size_t count) {
  const auto proven = provenOutlines();
  std::mt19937 random(7);
  std::set<std::string> used;
  std::vector<std::string> whole;
  for (size_t i = 0; i < count; ++i) {
    const auto maps = randomMaps(random, 4, i % 2 ? 3 : 40);
    require(usesAll(maps), "a buffer without a reader");
    const auto text = mapKernel(maps.uses(), maps.count).text;
    for (const auto &outline : outlines(text)) {
      require(proven.contains(outline), "no proof covers " + outline);
      used.insert(outline);
    }
    if (whole.size() < 16 && maps.elements.size() > 1)
      whole.push_back(text);
  }
  require(used.size() > 60, "the maps have few kinds of index");
  // Outlines are not needed where the whole kernels are small.
  prove(whole);
  std::cout << "the accesses of " << count << " random map kernels are "
            << used.size() << " of the " << proven.size() << " proven; "
            << whole.size() << " whole kernels proven\n";
}

std::unique_ptr<DeviceBuffer> buffer(const std::vector<uint32_t> &bits,
                                     TensorDType type) {
  const bool half = type == TensorDType::F16;
  auto result = std::make_unique<DeviceBuffer>(bits.size() * (half ? 2 : 4));
  auto *bytes = result->contents().data();
  for (size_t i = 0; i < bits.size(); ++i)
    if (half)
      reinterpret_cast<uint16_t *>(bytes)[i] = uint16_t(bits[i]);
    else
      reinterpret_cast<uint32_t *>(bytes)[i] = bits[i];
  return result;
}
// The outputs of a launch in the interpreter, which reports data races, outer
// indices, and lengths and requirements that do not hold. All values are bits.
std::vector<std::vector<uint32_t>>
run(const MapKernel &map, const std::vector<std::vector<uint32_t>> &inputs) {
  const auto k = kernel::parseKernel(map.text);
  const std::span sizes(map.sizes);
  std::vector<std::unique_ptr<DeviceBuffer>> owned;
  std::vector<DeviceBuffer *> buffers;
  for (size_t i = 0; i < k.bufferCount(); ++i) {
    const auto type = k.arrays[i].type == kernel::Type::F16 ? TensorDType::F16
                                                            : TensorDType::I32;
    const bool isInput = i < inputs.size();
    if (isInput)
      require(sizes[i] == inputs[i].size(), "a map misstates a length");
    // Results that a launch omits are not zero.
    owned.push_back(buffer(
        isInput ? inputs[i] : std::vector<uint32_t>(sizes[i], 0x5a5a5a5a),
        type));
    buffers.push_back(owned.back().get());
  }
  kernel::InterpreterOptions options;
  options.reportBounds = true;
  runKernelCPU(
      k,
      {buffers, sizes.subspan(k.bufferCount()), {sizes[k.bufferCount()], 1, 1}},
      options);
  exportMapMetal(map); // checks the same launch
  std::vector<std::vector<uint32_t>> results;
  for (size_t i = inputs.size(); i < k.bufferCount(); ++i) {
    const auto *bytes = owned[i]->contents().data();
    std::vector<uint32_t> bits(sizes[i]);
    for (size_t j = 0; j < bits.size(); ++j)
      bits[j] = k.arrays[i].type == kernel::Type::F16
                    ? reinterpret_cast<const uint16_t *>(bytes)[j]
                    : reinterpret_cast<const uint32_t *>(bytes)[j];
    results.push_back(std::move(bits));
  }
  return results;
}
void runMaps(const Maps &maps, std::mt19937 &random) {
  std::vector<std::vector<uint32_t>> inputs;
  for (const auto &b : maps.buffers) {
    inputs.emplace_back(b.length);
    for (auto &x : inputs.back())
      x = random();
  }
  const auto results = run(mapKernel(maps.uses(), maps.count), inputs);
  require(results.size() == maps.elements.size(), "a map without a result");
  for (size_t m = 0; m < results.size(); ++m)
    for (size_t i = 0; i < maps.count; ++i) {
      uint32_t expected = 7;
      for (size_t j = 0; j < maps.bufferIds[m].size(); ++j) {
        const auto &input = maps.elements[m].inputs[j];
        expected = expected * 31 ^
                   inputs[maps.bufferIds[m][j]]
                         [input.offset + applyIndexTerms(input.terms, i)];
      }
      require(results[m][i] == expected, "a map differs from its definition");
    }
}

// Any bits: mostly numbers near one, and some tiny ones, infinities and NaNs.
uint32_t randomBits(TensorDType type, std::mt19937 &random) {
  const uint32_t bits = random();
  if (type == TensorDType::I32)
    return bits;
  if (type == TensorDType::F16)
    return bits % 7 ? (bits & 0x83ff) | 0x3800 : bits & 0xffff;
  return bits % 7 ? (bits & 0x83ffffff) | 0x3c000000 : random();
}
float number(uint32_t bits, TensorDType type) {
  return type == TensorDType::F16 ? widenHalf(uint16_t(bits))
                                  : std::bit_cast<float>(bits);
}
// An index in the type of the indices, and the element that it selects.
std::pair<uint32_t, size_t> randomIndex(TensorDType type, size_t extent,
                                        std::mt19937 &random) {
  const auto last = int64_t(extent) - 1;
  const uint32_t choice = random() % 16;
  if (type == TensorDType::I32) {
    const auto index = choice == 0   ? std::numeric_limits<int32_t>::min()
                       : choice == 1 ? std::numeric_limits<int32_t>::max()
                                     : int32_t(random() % (extent + 4)) - 2;
    return {uint32_t(index), size_t(std::clamp<int64_t>(index, 0, last))};
  }
  const auto infinity = std::numeric_limits<float>::infinity();
  const float x = choice == 0   ? std::numeric_limits<float>::quiet_NaN()
                  : choice == 1 ? infinity
                  : choice == 2 ? -infinity
                                : float(random() % (4 * extent + 16)) / 4 - 2;
  const auto selected = std::isnan(x) || x < 0 ? 0
                        : x > float(last)      ? last
                                               : int64_t(x);
  return {type == TensorDType::F16 ? roundHalf(x) : std::bit_cast<uint32_t>(x),
          size_t(selected)};
}
void runMovement(std::mt19937 &random, bool isScatter) {
  const size_t outer = 1 + random() % 4, extent = 1 + random() % 9,
               indices = 1 + random() % 9,
               inner = random() % 8 ? 1 + random() % 40 : 64 + random() % 40;
  const auto type = Types[random() % 3], indexType = Types[random() % 3];
  const auto from = isScatter ? indices : extent,
             to = isScatter ? extent : indices;
  std::vector<uint32_t> operand(outer * from * inner), selectors(indices);
  for (auto &x : operand)
    x = randomBits(type, random);
  std::vector<size_t> selected(indices);
  for (size_t k = 0; k < indices; ++k)
    std::tie(selectors[k], selected[k]) =
        randomIndex(indexType, extent, random);
  const size_t count = outer * to * inner;
  const IndexedMovement m{type,    indexType, operand.size(),
                          indices, extent,    inner};
  const auto result =
      run(isScatter ? scatterKernel(m, count) : gatherKernel(m, count),
          {operand, selectors})
          .at(0);
  const auto tiny = [](float x) { return std::fabs(x) < 0x1p-126f; };
  for (size_t o = 0; o < outer; ++o)
    for (size_t t = 0; t < to; ++t)
      for (size_t c = 0; c < inner; ++c) {
        const auto actual = result[(o * to + t) * inner + c];
        const auto element = [&](size_t k) {
          return operand[(o * from + k) * inner + c];
        };
        uint32_t expected =
            isScatter ? 0 : element(selected[isScatter ? 0 : t]);
        float sum = 0;
        for (size_t k = 0; isScatter && k < indices; ++k)
          if (selected[k] == t) {
            expected += element(k);
            if (type == TensorDType::I32)
              continue;
            // Numbers that are tiny in F32 count as zero.
            const auto x = number(element(k), type);
            sum += tiny(x) ? 0 : x;
            sum = tiny(sum) ? 0 : sum;
          }
        if (isScatter && type == TensorDType::F32)
          expected =
              std::isnan(sum) ? 0x7fc00000 : std::bit_cast<uint32_t>(sum);
        else if (isScatter && type == TensorDType::F16)
          expected = std::isnan(sum) ? 0x7e00 : roundHalf(sum);
        require(actual == expected, "a movement differs from its definition: " +
                                        std::to_string(actual) + ", not " +
                                        std::to_string(expected));
      }
}
void runConcatenation(std::mt19937 &random) {
  const auto type = random() % 2 ? TensorDType::I32 : TensorDType::F16;
  const size_t outer = 1 + random() % 5;
  std::vector<size_t> widths(2 + random() % (MaxOperands - 1));
  std::vector<std::vector<uint32_t>> operands;
  for (auto &width : widths) {
    width = 1 + random() % 9;
    operands.emplace_back(outer * width);
    for (auto &x : operands.back())
      x = randomBits(type, random);
  }
  std::vector<uint32_t> expected;
  for (size_t o = 0; o < outer; ++o)
    for (size_t k = 0; k < widths.size(); ++k)
      expected.insert(expected.end(), operands[k].begin() + o * widths[k],
                      operands[k].begin() + (o + 1) * widths[k]);
  require(
      run(concatenationKernel(type, widths, expected.size()), operands).at(0) ==
          expected,
      "a concatenation differs from its definition");
}
// The proofs notice a missing requirement and a wrong index.
void refutations() {
  using kernel::Verdict;
  const auto changed = [](std::string text, const std::string &from,
                          const std::string &to) {
    const auto at = text.find(from);
    require(at != std::string::npos, "nothing to change: " + from);
    return kernel::verifyKernel(
        kernel::parseKernel(text.replace(at, from.size(), to)), 20000);
  };
  const auto same = mapKernel(copy(1, false, false, 0, 0), 8).text,
             row = mapKernel(copy(2, true, true, 0, 1), 8).text;
  require(changed(same, "(requires (le count (length x0)))", "").bounds ==
              Verdict::Refuted,
          "no outer index in a short input");
  require(changed(same, "(requires (le count (length y0)))", "").bounds ==
              Verdict::Refuted,
          "no outer index in a short output");
  require(changed(same, "(store y0 i", "(store y0 (div i (u32 2))").races ==
              Verdict::Refuted,
          "no race for an element");
  require(changed(same,
                  "(requires (and (eq (group_count 1) (u32 1)) "
                  "(eq (group_count 2) (u32 1))))",
                  "")
                  .races == Verdict::Refuted,
          "no race between rows of threads");
  require(changed(row, "(add (add (rem", "(add (add (max").bounds ==
              Verdict::Refuted,
          "no outer index without a remainder");
  const auto gather =
      gatherKernel({TensorDType::F32, TensorDType::I32, 6, 2, 3, 2}, 4).text;
  require(changed(gather, "(sub extent (u32 1))", "extent").bounds ==
              Verdict::Refuted,
          "no outer index behind the axis");
  const auto scatter =
      scatterKernel({TensorDType::I32, TensorDType::I32, 16, 2, 3, 8}, 24).text;
  require(
      changed(scatter, "(eq column (u32 0))", "(lt column (u32 2))").races ==
          Verdict::Refuted,
      "no race between lines that overlap");
  // The search for a counterexample does not reach lines of this length.
  auto wide =
      scatterKernel({TensorDType::I32, TensorDType::I32, 80, 2, 3, 40}, 120);
  const std::string lines = "(rem column (u32 32))";
  wide.text.replace(wide.text.find(lines), lines.size(),
                    "(rem column (u32 16))");
  rejects<kernel::KernelRace>(
      "data race", [&] { run(wide, {std::vector<uint32_t>(80, 1), {0, 1}}); });
  const std::array<size_t, 3> widths{2, 3, 4};
  const auto concatenation =
      concatenationKernel(TensorDType::I32, widths, 18).text;
  require(changed(concatenation, "(requires (eq (add width0 width1) end1))", "")
                  .bounds == Verdict::Refuted,
          "no outer index in an operand");
}

// What the exporters reject.
void errors() {
  using Invalid = std::invalid_argument;
  // One element too few for the last thread.
  auto map = copy(2, false, false, 0, 1); // 1 + i % 2 + i / 2 * 3
  map.inputs[0].length = 12;
  exportMapMetal(mapKernel(map, 8));
  map.inputs[0].length = 11;
  const auto requirement = "requirement";
  rejects<Invalid>(requirement, [&] { exportMapMetal(mapKernel(map, 8)); });
  const auto plan = makeSumPlan(std::vector<int64_t>{2, 4}, 1, Reduction::Sum);
  rejects<Invalid>(requirement, [&] {
    exportMapSumMetal(plan, MetalElementType::I32, map);
  });
  map.inputs[0].length = 12;
  const auto fused = exportMapSumMetal(plan, MetalElementType::I32, map);
  require(fused.source().find("k_element(c0, ") != std::string::npos,
          "a reduction that does not compute its elements");
  map.inputs[0].terms.assign(MaxTensorRank + 1, {2, 2, 1});
  rejects<Invalid>("too many index terms", [&] { mapKernel(map, 8); });
  // Only a kernel that stores each element once, from its own thread, can
  // take the place of an input.
  const auto sum = kernel::parseKernel(
      "(kernel copy (group 1 1 1) (input x u32) (output y u32)"
      "(store y (global_id 0) (load x (global_id 0))))");
  const auto exported = [&](const std::string &text,
                            std::vector<uint32_t> sizes, bool checked = false) {
    const auto computed = kernel::parseKernel(text);
    return exportKernelMetal(sum, checked,
                             kernel::ComputedInput{computed, sizes})
        .source;
  };
  const std::string begin = "(kernel map (group 1 1 1) (input a u32)"
                            "(output b u32) ",
                    body = "(let i (global_id 0)) (if (lt i (length b)) (then ",
                    good = "(let v (load a i)) (store b i v)";
  exported(begin + body + good + ")))", {4, 4});
  rejects<Invalid>("only an unchecked kernel", [&] {
    exported(begin + body + good + ")))", {4, 4}, true);
  });
  rejects<Invalid>("the length of every buffer",
                   [&] { exported(begin + body + good + ")))", {4}); });
  const auto isNoMap = [&](const std::string &text,
                           const std::vector<uint32_t> &sizes) {
    rejects<Invalid>("needs an elementwise map",
                     [&] { exported(text, sizes); });
  };
  isNoMap(begin + body + good + ")))", {});
  isNoMap(begin + body + "(store b (u32 0) (load a i)))))", {4, 4});
  isNoMap(begin + body + good + ") (else (store b i (u32 0)))))", {4, 4});
  isNoMap(begin + body + "(store b i (u32 1)) (store b i (load a i)))))",
          {4, 4});
  isNoMap(begin + "(let i (global_id 1)) (if (lt i (length b)) (then " + good +
              ")))",
          {4, 4});
  isNoMap(begin + "(let i (global_id 0)) (if (le i (length b)) (then " + good +
              ")))",
          {4, 4});
  isNoMap(begin + "(let i (global_id 0)) " + good + ")", {4, 4});
  isNoMap("(kernel map (group 1 1 1) (input a u32) (output b u32)"
          "(output c u32) " +
              body + good + ")))",
          {4, 4, 4});
  isNoMap("(kernel map (group 1 1 1) (input a u32) (output b u32)"
          "(shared s u32 1) " +
              body + good + ")))",
          {4, 4});
}
void launches(size_t count) {
  std::mt19937 random(42);
  for (size_t i = 0; i < count; ++i) {
    runMaps(randomMaps(random, 3, i % 2 ? 2 : 3), random);
    runMovement(random, false);
    runMovement(random, true);
    runConcatenation(random);
  }
  errors();
  std::cout << count << " map kernels and " << 3 * count
            << " movements agree with their definitions in the interpreter\n";
}
} // namespace
int main(int argc, char **argv) {
  try {
    const std::string mode = argc > 1 ? argv[1] : "launches";
    const auto number = [&](int i, size_t otherwise) {
      return argc > i ? std::stoul(argv[i]) : otherwise;
    };
    if (mode == "launches")
      launches(number(2, 200));
    else if (mode == "refutations")
      refutations();
    else if (mode == "family")
      family(number(2, 1000));
    else if (mode == "proofs")
      proofs(number(2, 0), number(3, 1));
    else
      throw std::runtime_error(
          "expected launches, family, proofs or refutations");
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
