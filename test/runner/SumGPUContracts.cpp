#include "src/tensor/GPURunner.h"
#include "src/tensor/SumGPU.h"
#include "test/runner/TestSpec.h"
#include <array>
#include <bit>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
using namespace sconeml::tensor;
using namespace sconeml::test;
namespace {
template <typename F> void rejects(const char *message, F action) {
  try {
    action();
  } catch (const std::exception &e) {
    require(std::string(e.what()).find(message) != std::string::npos, e.what());
    return;
  }
  throw std::runtime_error("accepted invalid sum GPU contract");
}
#ifndef SCONEML_EXPECT_METAL_STUB
float normalize(float v) {
  return std::abs(v) < std::numeric_limits<float>::min() ? 0.0f : v;
}
// The documented tree: chunks of 256 padded leaves, adjacent pairs first.
uint32_t treeSum(std::vector<uint32_t> v, bool f32) {
  do {
    v.resize((v.size() + 255) / 256 * 256);
    if (f32)
      for (auto &bits : v)
        bits = std::bit_cast<uint32_t>(normalize(std::bit_cast<float>(bits)));
    for (int level = 0; level < 8; ++level) {
      for (size_t i = 0; i < v.size() / 2; ++i)
        v[i] = f32 ? std::bit_cast<uint32_t>(
                         normalize(std::bit_cast<float>(v[2 * i]) +
                                   std::bit_cast<float>(v[2 * i + 1])))
                   : v[2 * i] + v[2 * i + 1];
      v.resize(v.size() / 2);
    }
  } while (v.size() > 1);
  return v[0];
}
// Few and many rows of every kind of length take different kernels.
void reductionKernels() {
  std::mt19937 random(33);
  size_t programs = 0;
  auto check = [&](size_t length, size_t rows, size_t layout, Reduction kind,
                   bool f32, bool special) {
    const auto n = int64_t(length), r = int64_t(rows);
    // The reduced axis is last, first, or between two others.
    const auto shape = layout == 0   ? std::vector<int64_t>{r, n}
                       : layout == 1 ? std::vector<int64_t>{n, r}
                                     : std::vector<int64_t>{r / 3, n, 3};
    const auto plan = makeSumPlan(shape, layout == 0 ? 1 : layout - 1, kind);
    std::vector<uint32_t> input(plan.inputCount), output(plan.outputCount),
        expected(plan.outputCount);
    for (auto &x : input) {
      const uint32_t bits = random();
      // Magnitudes near one, so that rounding depends on the order.
      x = f32 ? (bits & 0x83ffffffu) | 0x3c000000u : bits;
      if (f32 && special && bits % 61 < 4)
        x = std::array{0x7f800000u, 0xff800000u, 0x7fa00001u,
                       0x80000001u}[bits % 61];
    }
    if (kind == Reduction::Sum) {
      for (size_t row = 0; row < plan.outputCount; ++row) {
        std::vector<uint32_t> leaves(length);
        for (size_t k = 0; k < length; ++k)
          leaves[k] = input[row / plan.inputStride * plan.baseStride +
                            row % plan.inputStride + k * plan.inputStride];
        expected[row] = treeSum(std::move(leaves), f32);
      }
    } else
      reduceExtremumCPU(plan, f32, input, expected);
    const auto program = exportSumMetal(plan, f32);
    detail::runSumMetalBytes(
        program, f32 ? MetalElementType::F32 : MetalElementType::I32,
        std::as_bytes(std::span<const uint32_t>(input)),
        std::as_writable_bytes(std::span(output)));
    for (size_t i = 0; i < output.size(); ++i)
      if (output[i] != expected[i] &&
          !(f32 && std::isnan(std::bit_cast<float>(output[i])) &&
            std::isnan(std::bit_cast<float>(expected[i]))))
        throw std::runtime_error(
            "reduction of " + std::to_string(length) + " elements, " +
            std::to_string(rows) + " rows, layout " + std::to_string(layout) +
            ", kind " + std::to_string(int(kind)) + ", f32 " +
            std::to_string(f32) + ", " + std::to_string(program.threads) +
            " threads differs at " + std::to_string(i));
    ++programs;
  };
  for (const size_t rows : {3, 2049}) {
    for (size_t length : {1,   2,   3,   4,   5,   6,   7,   8,   9,   12,  15,
                          16,  17,  24,  31,  33,  40,  63,  64,  65,  100, 127,
                          128, 129, 136, 200, 247, 248, 255, 256, 257, 300})
      check(length, rows, 0, Reduction::Sum, true, length % 2);
    for (size_t layout = 0; layout < 3; ++layout)
      for (const auto kind :
           {Reduction::Sum, Reduction::Maximum, Reduction::Minimum})
        for (const bool f32 : {false, true})
          for (size_t length : {1, 6, 13, 64, 255})
            check(length, rows, layout, kind, f32, true);
  }
  std::cout << programs << " reductions agree with the documented tree\n";
}
#endif
} // namespace
int main(int argc, char **argv) {
  try {
    require(argc == 3, "sum and composition fixtures required");
    auto test = readCase(argv[1], "rows");
    auto data = test.runs.front().arguments->front().values;
    auto original = data;
    std::array<ShapedTensorArgument, 1> args{{{"a", data, {2, 3}}}};
    auto plan = makeSumPlan(std::array<int64_t, 2>{2, 3}, 1);
    auto program = exportSumMetal(plan, false);
    validateSumMetal(program, MetalElementType::I32, 6, 2);
    auto bad = program;
    bad.width = 128;
    rejects("canonical",
            [&] { validateSumMetal(bad, MetalElementType::I32, 6, 2); });
    bad = program;
    bad.elementBytes = 8;
    rejects("canonical",
            [&] { validateSumMetal(bad, MetalElementType::I32, 6, 2); });
    bad = program;
    bad.source += " ";
    rejects("canonical",
            [&] { validateSumMetal(bad, MetalElementType::I32, 6, 2); });
    bad = program;
    bad.dispatches[0].inputStride = 3;
    rejects("canonical",
            [&] { validateSumMetal(bad, MetalElementType::I32, 6, 2); });
    bad = program;
    bad.profile = "f32";
    rejects("canonical",
            [&] { validateSumMetal(bad, MetalElementType::I32, 6, 2); });
    rejects("dtype",
            [&] { validateSumMetal(program, MetalElementType::F32, 6, 2); });
    rejects("lengths",
            [&] { validateSumMetal(program, MetalElementType::I32, 5, 2); });
    rejects("byte size", [&] {
      validateSumMetal(program, MetalElementType::I32, 6, 2, 23);
    });
    rejects("width 256", [&] { exportSumMetal(plan, false, {4}); });
    auto large =
        exportSumMetal(makeSumPlan(std::array<int64_t, 1>{65537}, {}), false);
    require(large.dispatches.size() == 3 && large.dispatches[0].parts == 257 &&
                large.dispatches[1].parts == 2 &&
                large.dispatches[2].parts == 1,
            "multi-dispatch dependency plan");
    auto broken = large;
    broken.dispatches.pop_back();
    rejects("canonical",
            [&] { validateSumMetal(broken, MetalElementType::I32, 65537, 1); });
    broken = large;
    std::swap(broken.dispatches[0], broken.dispatches[1]);
    rejects("canonical",
            [&] { validateSumMetal(broken, MetalElementType::I32, 65537, 1); });
    broken = large;
    broken.dispatches[0].groupCount += 1;
    rejects("canonical",
            [&] { validateSumMetal(broken, MetalElementType::I32, 65537, 1); });
    std::array<ShapedTensorArgumentSpec, 1> mapSpecs{{{"a", 6, {2, 3}}}};
    auto map = prepareShapedMetal("a * a", mapSpecs, false);
    std::array<detail::MetalByteInput, 1> byteInputs{
        {std::as_bytes(std::span<const int32_t>(data))}};
    std::array<int32_t, 2> byteOutput{};
    auto outBytes = std::as_writable_bytes(std::span(byteOutput));
    detail::validateMapSumMetalBytes(map, program, MetalElementType::I32,
                                     byteInputs, outBytes);
    auto badMap = map;
    badMap.shape = {3, 2};
    rejects("boundary", [&] {
      detail::validateMapSumMetalBytes(badMap, program, MetalElementType::I32,
                                       byteInputs, outBytes);
    });
    badMap = map;
    badMap.layout.elementType = MetalElementType::F32;
    rejects("boundary", [&] {
      detail::validateMapSumMetalBytes(badMap, program, MetalElementType::I32,
                                       byteInputs, outBytes);
    });
    badMap = map;
    badMap.layout.outputElementCount = 5;
    rejects("lengths", [&] {
      detail::validateMapSumMetalBytes(badMap, program, MetalElementType::I32,
                                       byteInputs, outBytes);
    });
    badMap = map;
    badMap.entrypoint.clear();
    rejects("entrypoint", [&] {
      detail::validateMapSumMetalBytes(badMap, program, MetalElementType::I32,
                                       byteInputs, outBytes);
    });
    rejects("whole elements", [&] {
      detail::validateMapSumMetalBytes(map, program, MetalElementType::I32,
                                       byteInputs, outBytes.first(7));
    });
    rejects("byte size", [&] {
      detail::validateMapSumMetalBytes(map, program, MetalElementType::I32,
                                       byteInputs, outBytes, 23);
    });
    rejects("entrypoint", [&] {
      detail::runMapSumMetalBytes(badMap, program, MetalElementType::I32,
                                  byteInputs, outBytes);
    });
    auto shortInputs = byteInputs;
    shortInputs[0] = shortInputs[0].first(20);
    rejects("input length", [&] {
      detail::runMapSumMetalBytes(map, program, MetalElementType::I32,
                                  shortInputs, outBytes);
    });
    auto partialInputs = byteInputs;
    partialInputs[0] = partialInputs[0].first(23);
    rejects("whole elements", [&] {
      detail::runMapSumMetalBytes(map, program, MetalElementType::I32,
                                  partialInputs, outBytes);
    });
    std::array<ShapedTensorArgument, 1> empty{{{"a", {}, {2, 0}}}};
    std::string dump = "stale";
    SumGPUStatistics statistics;
    statistics.map.uploadedBytes = 99;
    rejects("execution mode", [&] {
      runSumI32GPU("sum(a)", empty, &dump, {}, &statistics,
                   static_cast<SumGPUExecution>(99));
    });
    require(
        dump.empty() && statistics.map.uploadedBytes == 0,
        "invalid execution mode resets caller observations before rejection");
    auto zero = runSumI32GPU("sum(a, axis=1)", empty, &dump, {}, &statistics);
    require(statistics.map.uploadedBytes == 0 &&
                statistics.reduction.commandBuffers == 0 &&
                statistics.reduction.readbackBytes == 0,
            "empty sum must reset observations without device work");
    require(zero.values == std::vector<int32_t>({0, 0}) &&
                zero.shape == std::vector<int64_t>({2}) && dump.empty(),
            "empty GPU reduction identity");
#ifdef SCONEML_EXPECT_METAL_STUB
    auto composition = readCase(argv[2], "overlap-i32");
    std::vector<ShapedTensorArgument> composedArgs;
    for (const auto &a : *composition.runs.front().arguments)
      composedArgs.push_back({a.name, a.values, *a.shape});
    rejects("only available on macOS",
            [&] { runSumI32GPU(composition.program, composedArgs); });
    rejects("only available on macOS",
            [&] { runSumI32GPU(test.program, args); });
#else
    try {
      reductionKernels();
      auto result = runSumI32GPU(test.program, args, &dump);
      Number expected;
      for (const auto &a : test.assertions.at("cpu"))
        if (a.kind == "result")
          expected = parseNumber(a.value);
      require(Number{true, result.values} == expected && data == original,
              "GPU sum direct ABI/result");
      data[0] = 99;
      std::string changedDump;
      auto changed = runSumI32GPU(test.program, args, &changedDump);
      require(changed.values != result.values && dump == changedDump,
              "sum shader embedded values or result alias");
      auto composition = readCase(argv[2], "overlap-i32");
      auto shared = composition.runs.front().arguments->front().values;
      const auto unchanged = shared;
      std::array<ShapedTensorArgument, 2> overlap{
          {{"a", shared, {2, 3}},
           {"b", std::span<const int32_t>(shared).subspan(1, 3), {3}}}};
      auto composed =
          runSumI32GPU(composition.program, overlap, nullptr, {}, &statistics);
      require(statistics.composed.uploadedBytes == (6 + 3) * 4 &&
                  statistics.composed.readbackBytes == 2 * 4 &&
                  statistics.composed.commandBuffers == 1 &&
                  statistics.composed.dispatches == 2 &&
                  statistics.map.commandBuffers == 0 &&
                  statistics.reduction.commandBuffers == 0,
              "resident composition copy/dispatch observations");
      SumGPUStatistics baseline;
      auto materialized =
          runSumI32GPU(composition.program, overlap, nullptr, {}, &baseline,
                       SumGPUExecution::HostMaterialized);
      require(materialized.values == composed.values &&
                  baseline.map.readbackBytes == 6 * 4 &&
                  baseline.reduction.uploadedBytes == 6 * 4 &&
                  baseline.map.commandBuffers == 1 &&
                  baseline.reduction.commandBuffers == 1 &&
                  baseline.composed.commandBuffers == 0,
              "materialized comparison remains available");
      Number composedExpected;
      for (const auto &a : composition.assertions.at("cpu"))
        if (a.kind == "result")
          composedExpected = parseNumber(a.value);
      require(Number{true, composed.values} == composedExpected &&
                  shared == unchanged,
              "materialized map/sum overlapping inputs");
      shared.clear();
      require(Number{true, composed.values} == composedExpected,
              "map/sum result lifetime");
      std::vector<int32_t> largeInts(65537);
      std::array<int32_t, 1> intFactor{3};
      uint32_t exactWrapped = 0;
      for (size_t i = 0; i < largeInts.size(); ++i) {
        uint32_t value = static_cast<uint32_t>(i) * 2654435761u;
        largeInts[i] = std::bit_cast<int32_t>(value);
        exactWrapped += value * 3u;
      }
      std::array<ShapedTensorArgument, 2> intLargeArgs{
          {{"a", largeInts, {65537}}, {"b", intFactor, {1}}}};
      auto intLargeResult =
          runSumI32GPU("sum(a * b)", intLargeArgs, nullptr, {}, &statistics);
      auto intMaterialized =
          runSumI32GPU("sum(a * b)", intLargeArgs, nullptr, {}, nullptr,
                       SumGPUExecution::HostMaterialized);
      require(
          intLargeResult.values ==
                  std::vector<int32_t>{std::bit_cast<int32_t>(exactWrapped)} &&
              intMaterialized.values == intLargeResult.values &&
              statistics.composed.dispatches == 4 &&
              statistics.composed.commandBuffers == 1,
          "i32 wrapping map plus three sum dispatches against unsigned "
          "reference");
      std::vector<float> largeValues(65537, 1), factor{2};
      std::array<ShapedTensorF32Argument, 2> largeArgs{
          {{"a", largeValues, {65537}}, {"b", factor, {1}}}};
      auto largeResult =
          runSumF32GPU("sum(a * b)", largeArgs, nullptr, {}, &statistics);
      require(largeResult.values == std::vector<float>{131074} &&
                  largeResult.shape.empty() &&
                  statistics.composed.dispatches == 4 &&
                  statistics.composed.commandBuffers == 1 &&
                  statistics.composed.uploadedBytes == (65537 + 1) * 4 &&
                  statistics.composed.readbackBytes == 4,
              "f32 map plus three sum dispatches/copy counts");
      auto floatMaterialized =
          runSumF32GPU("sum(a * b)", largeArgs, nullptr, {}, nullptr,
                       SumGPUExecution::HostMaterialized);
      require(floatMaterialized.values == largeResult.values,
              "three-pass f32 materialized reference");
      largeValues[0] = 2;
      auto laterResult = runSumF32GPU("sum(a * b)", largeArgs);
      require(laterResult.values == std::vector<float>{131076} &&
                  largeResult.values == std::vector<float>{131074} &&
                  factor[0] == 2,
              "resident buffers must not cache old input values");
      std::vector<float> floatShared{1, 2, 3, 4, 5, 6};
      std::array<ShapedTensorF32Argument, 2> floatOverlap{
          {{"a", floatShared, {2, 3}},
           {"b", std::span<const float>(floatShared).subspan(1, 3), {3}}}};
      auto floatOwned = runSumF32GPU("sum(a * b, axis=1)", floatOverlap);
      require(floatOwned.values == std::vector<float>({20, 47}) &&
                  floatShared == std::vector<float>({1, 2, 3, 4, 5, 6}),
              "resident f32 overlapping borrowed inputs");
      floatShared.clear();
      require(floatOwned.values == std::vector<float>({20, 47}),
              "resident f32 output ownership");
      auto invalidSource = map;
      invalidSource.source = "this is not valid Metal source";
      byteOutput = {99, 99};
      rejects("Metal compilation", [&] {
        detail::runMapSumMetalBytes(invalidSource, program,
                                    MetalElementType::I32, byteInputs,
                                    outBytes);
      });
      require(byteOutput == std::array<int32_t, 2>{99, 99},
              "failed resident compilation must not write output");
      data.clear();
      require(Number{true, result.values} == expected,
              "GPU sum result lifetime");
    } catch (const std::exception &e) {
      if (std::string(e.what()).find("no Metal GPU is available") ==
          std::string::npos)
        throw;
      std::cout << "SKIP direct sum device execution: no Metal GPU\n";
    }
#endif
    std::cout << "Sum GPU canonical metadata, typed bytes, dispatch and "
                 "ownership contracts passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
