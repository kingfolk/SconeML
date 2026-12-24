// Operations that move elements, reductions, rank above 2, batched matmul and
// programs with several results: random graphs against an independent
// coordinate-loop interpreter on every backend, bit preservation, syntax,
// storage sharing, view fusion and rejected graphs.
#include "src/tensor/TensorProgramAPI.h"
#include "src/tensor/TensorProgramSession.h"
#include "test/runner/GraphInterpreter.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <functional>
#include <iostream>
#include <numeric>
#include <random>
using namespace sconeml::tensor;
using namespace sconeml::test;
namespace {
void require(bool ok, const std::string &message) {
  if (!ok)
    throw std::runtime_error(message);
}
template <class F> void rejects(F f, const std::string &message) {
  try {
    f();
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error("accepted: " + message);
}
template <class T>
using Argument =
    std::conditional_t<std::is_same_v<T, float>, ShapedTensorF32Argument,
                       ShapedTensorArgument>;
template <class T>
auto run(const TensorProgram &p, const std::vector<std::vector<T>> &inputs,
         TensorProgramRunOptions options) {
  std::vector<Argument<T>> args;
  for (size_t i = 0; i < inputs.size(); ++i)
    args.push_back({p.arguments()[i].name, inputs[i], p.arguments()[i].shape});
  if constexpr (std::is_same_v<T, float>)
    return executeTensorProgramResultsF32(p, args, options);
  else
    return executeTensorProgramResultsI32(p, args, options);
}
template <class T>
void compare(const TensorProgram &p, const std::vector<std::vector<T>> &inputs,
             std::span<const TensorProgramRunOptions> targets) {
  auto expected = interpret<T>(p, inputs);
  for (const auto &options : targets) {
    auto actual = run<T>(p, inputs, options);
    require(actual.size() == expected.size(), "result count\n" + p.dump());
    for (size_t r = 0; r < expected.size(); ++r) {
      require(actual[r].shape == expected[r].shape &&
                  actual[r].values.size() == expected[r].values.size(),
              "result shape\n" + p.dump());
      for (size_t i = 0; i < expected[r].values.size(); ++i)
        require(actual[r].values[i] == expected[r].values[i],
                "backend " + std::to_string(int(options.backend)) + " kernel " +
                    std::to_string(int(options.kernel)) + " result " +
                    std::to_string(r) + " element " + std::to_string(i) + "\n" +
                    p.dump());
    }
  }
}
// Steps that may run at the same time do not use what another one writes.
void checkWaits(const TensorProgramResidentPlan &plan) {
  const auto &steps = plan.steps();
  const auto &slots = plan.allocationForBuffers();
  require(plan.waits().size() == steps.size(), "one wait per step");
  for (size_t later = 0; later < steps.size(); ++later) {
    if (steps[later].kind == ResidentTensorStep::Kind::Zero)
      require(plan.waits()[later], "a zero step waits");
    for (size_t earlier = later; earlier > 0 && !plan.waits()[earlier];) {
      const auto &a = steps[--earlier], &b = steps[later];
      auto uses = [&](const ResidentTensorStep &step, size_t slot) {
        return slots[step.output] == slot ||
               std::any_of(step.inputs.begin(), step.inputs.end(),
                           [&](auto id) { return slots[id] == slot; });
      };
      require(!uses(a, slots[b.output]) && !uses(b, slots[a.output]),
              "overlapping steps " + std::to_string(earlier) + " and " +
                  std::to_string(later) + "\n" + plan.program().dump());
    }
  }
}
// Small integers keep every f32 result exact, so the interpreter's plain
// arithmetic order does not matter.
template <class T> std::vector<T> numbers(size_t n, std::mt19937 &random) {
  std::vector<T> values(n);
  for (auto &v : values)
    v = T(int(random() % 7) - 3);
  return values;
}
Shape randomShape(std::mt19937 &random) {
  Shape shape(1 + random() % 5);
  for (auto &extent : shape)
    extent = std::array{1, 2, 2, 3, 4, 5}[random() % 6];
  return shape;
}
template <class T>
TensorProgram randomProgram(std::mt19937 &random,
                            std::vector<std::vector<T>> &inputs) {
  constexpr bool f32 = std::is_same_v<T, float>;
  const auto base = randomShape(random);
  auto partner = base; // broadcastable against base
  for (auto &extent : partner)
    if (random() % 3 == 0)
      extent = 1;
  partner.erase(partner.begin(), partner.begin() + random() % base.size());
  std::vector<ShapedTensorArgumentSpec> specs{{"a", count(base), base},
                                              {"b", count(partner), partner},
                                              {"c", count(base), base}};
  inputs.clear();
  for (const auto &s : specs)
    inputs.push_back(numbers<T>(s.elementCount, random));
  TensorProgramBuilder builder(specs,
                               f32 ? TensorDType::F32 : TensorDType::I32);
  std::vector<size_t> values{0, 1, 2};
  size_t last = 0, additions = 0;
  // Unsuitable choices are skipped.
  while (additions < 9) {
    const auto a = random() % 3 ? last : values[random() % values.size()];
    const auto b = values[random() % values.size()];
    const auto shape = builder.shape(a);
    const auto axis = int64_t(random() % std::max<size_t>(shape.size(), 1));
    size_t made;
    try {
      switch (random() % (f32 ? 19 : 18)) {
      case 0:
      case 1: {
        Shape axes(shape.size());
        std::iota(axes.begin(), axes.end(), 0);
        std::shuffle(axes.begin(), axes.end(), random);
        made = builder.transpose(a, axes);
        break;
      }
      case 2: {
        if (shape.empty())
          continue;
        Shape to = shape;
        std::shuffle(to.begin(), to.end(), random);
        if (random() % 2)
          to = {to[0], -1};
        made = builder.reshape(a, to);
        break;
      }
      case 3:
        if (shape.size() < 2 || random() % 2)
          continue;
        made = random() % 2   ? builder.sum(a, axis)
               : random() % 2 ? builder.minimum(a, axis)
                              : builder.maximum(a, axis);
        break;
      case 8:
      case 9: {
        if (shape.empty())
          continue;
        const auto start = int64_t(random() % shape[axis]);
        made = builder.slice(a, axis, start,
                             start + 1 +
                                 int64_t(random() % (shape[axis] - start)));
        break;
      }
      case 10: {
        // Operands of other extents come from slices and earlier values.
        std::vector<size_t> operands{a, b};
        while (random() % 2 && operands.size() < MaxMapInputs)
          operands.push_back(values[random() % values.size()]);
        std::erase_if(operands, [&](size_t id) {
          auto other = builder.shape(id);
          if (other.size() == shape.size() && !shape.empty())
            other[axis] = shape[axis];
          return other != shape;
        });
        made = builder.concatenate(operands, axis);
        if (tensorProgramElements(builder.shape(made)) > 4000)
          continue;
        break;
      }
      case 11: {
        made = builder.gather(a, b, axis);
        if (tensorProgramElements(builder.shape(made)) > 4000)
          continue;
        break;
      }
      case 15: {
        // Indices with the leading extents of the operand, some repeated.
        const auto rank =
            random() % (shape.size() - (shape.empty() ? 0 : axis) + 1);
        const Shape some(shape.begin() + axis, shape.begin() + axis + rank);
        const auto indices = builder.reshape(builder.range(count(some)), some);
        made = builder.scatterAdd(
            a,
            random() % 2 ? indices
                         : builder.binary(TensorOp::Less, indices,
                                          builder.range(1)), // 0 everywhere
            axis, 1 + int64_t(random() % 5));
        break;
      }
      case 12: {
        auto to = shape;
        for (auto &extent : to)
          if (extent == 1)
            extent = 1 + int64_t(random() % 3);
        if (random() % 2)
          to.insert(to.begin(), 2);
        if (tensorProgramElements(to) > 4000)
          continue;
        made = builder.broadcast(a, to);
        break;
      }
      case 16: // through another type that holds these numbers
        made = builder.cast(
            builder.cast(a, f32 ? TensorDType::I32 : TensorDType::F32),
            builder.dtype(a));
        break;
      case 17:
        made = builder.cast(builder.cast(builder.binary(TensorOp::Less, a, b),
                                         TensorDType::F16),
                            builder.dtype(a));
        break;
      case 13:
        if (shape.empty())
          continue;
        made = builder.range(shape.back());
        break;
      case 18: {
        if (shape.size() < 2)
          continue;
        Shape axes(shape.size());
        std::iota(axes.begin(), axes.end(), 0);
        std::swap(axes[axes.size() - 1], axes[axes.size() - 2]);
        // A zero/one factor keeps products small and exact.
        const auto one = builder.constantBits(std::bit_cast<uint32_t>(1.0f));
        made = builder.binary(
            TensorOp::Matmul, a,
            builder.transpose(builder.binary(TensorOp::Less, a, one), axes));
        break;
      }
      default:
        made = builder.binary(std::array{TensorOp::Add, TensorOp::Subtract,
                                         TensorOp::Minimum, TensorOp::Maximum,
                                         TensorOp::Less}[random() % 5],
                              a, b);
      }
    } catch (const std::invalid_argument &) {
      continue; // incompatible broadcast
    }
    values.push_back(made);
    last = made;
    ++additions;
  }
  // Results may repeat, share storage and be inputs.
  std::vector<size_t> results{last};
  while (random() % 2)
    results.push_back(random() % 3
                          ? values[random() % values.size()]
                          : builder.reshape(last, std::array{int64_t(-1)}));
  std::shuffle(results.begin(), results.end(), random);
  return builder.build(results);
}
void batches(std::span<const TensorProgramRunOptions> targets) {
  std::mt19937 random(23);
  const std::vector<std::pair<Shape, Shape>> cases{
      {{3, 5, 7}, {3, 7, 6}},
      {{4, 17, 9}, {9, 33}},
      {{5, 40}, {2, 3, 40, 4}},
      {{2, 1, 6, 5}, {3, 5, 9}},
      {{2, 1, 3, 4, 2}, {5, 1, 2, 7}},
      {{4, 1, 1, 3, 2}, {2, 1, 2, 3}},
      {{1, 2, 3}, {1, 3, 2}},
      {{2, 0, 3}, {3, 4}},
      {{0, 2, 3}, {3, 4}},
      {{3, 2, 0}, {3, 0, 2}},
      {{2, 1, 1}, {2, 1, 1}}};
  for (const auto &[left, right] : cases) {
    std::vector<ShapedTensorArgumentSpec> specs{{"a", count(left), left},
                                                {"b", count(right), right}};
    auto p = prepareTensorProgram("matmul(a,b)", specs);
    std::vector<std::vector<float>> inputs{
        numbers<float>(count(left), random),
        numbers<float>(count(right), random)};
    compare(p, inputs, targets);
  }
  for (auto [left, right] : std::vector<std::pair<Shape, Shape>>{
           {{2, 3, 4}, {3, 4, 5}}, {{2, 3, 4}, {2, 5, 4}}, {{4}, {4, 5}}}) {
    std::vector<ShapedTensorArgumentSpec> specs{{"a", count(left), left},
                                                {"b", count(right), right}};
    rejects([&] { prepareTensorProgram("matmul(a,b)", specs); },
            "matmul shapes");
  }
}
// Every bit pattern survives movement, including NaN payloads and subnormals.
void movement(std::span<const TensorProgramRunOptions> targets) {
  std::mt19937 random(5);
  std::vector<std::vector<float>> inputs(1);
  for (int i = 0; i < 24; ++i)
    inputs[0].push_back(std::bit_cast<float>(
        i < 8 ? std::array{1u, 0x80000001u, 0x7f800001u, 0xffc12345u, 0x7fffffu,
                           0x80000000u, 0x7f800000u, 0x00800000u}[i]
              : uint32_t(random())));
  std::vector<ShapedTensorArgumentSpec> specs{{"a", 24, {2, 3, 4}}};
  for (auto text :
       {"transpose(a)", "transpose(transpose(a),axes=[1,2,0])",
        "transpose(reshape(transpose(a,axes=[2,0,1]),shape=[4,6]))",
        "reshape(a,shape=[4,-1])", "transpose(a,axes=[0,1,2])",
        "slice(a,axis=1,start=1,stop=3)", "slice(a,axis=0,start=1,stop=2)",
        "concat(a,slice(a,axis=2,start=1,stop=3),a,axis=2)",
        "concat(a,a,axis=0)", "gather(a,range(5),axis=2)",
        "gather(a,reshape(3-range(4),shape=[2,2]),axis=1)",
        "broadcast(a,shape=[2,2,3,4])",
        "transpose(broadcast(slice(a,axis=1,start=2,stop=3),"
        "shape=[2,3,4]),axes=[1,2,0])"}) {
    auto p = prepareTensorProgram(text, specs);
    auto expected = interpret<float>(p, inputs)[0];
    for (const auto &options : targets) {
      auto actual = run<float>(p, inputs, options)[0];
      require(actual.shape == expected.shape &&
                  actual.values.size() == expected.values.size(),
              std::string(text) + " shape");
      for (size_t i = 0; i < expected.values.size(); ++i)
        require(std::bit_cast<uint32_t>(actual.values[i]) ==
                    std::bit_cast<uint32_t>(expected.values[i]),
                std::string(text) + " changed bits");
    }
  }
}
float number(uint32_t bits) { return std::bit_cast<float>(bits); }
// Indices of every kind, and extrema of values that arithmetic orders badly.
void elements(std::span<const TensorProgramRunOptions> targets) {
  auto check = [&](const std::string &text,
                   const std::vector<ShapedTensorArgumentSpec> &specs,
                   const std::vector<std::vector<float>> &inputs,
                   const std::vector<uint32_t> &expected) {
    auto p = prepareTensorProgram(text, specs);
    for (const auto &options : targets) {
      auto actual = run<float>(p, inputs, options)[0];
      require(actual.values.size() == expected.size(), text + " count");
      for (size_t i = 0; i < expected.size(); ++i)
        require(std::bit_cast<uint32_t>(actual.values[i]) == expected[i],
                text + " element " + std::to_string(i) + " backend " +
                    std::to_string(int(options.backend)) + " bits " +
                    std::to_string(std::bit_cast<uint32_t>(actual.values[i])));
    }
  };
  const float inf = INFINITY;
  const auto zero = 0u, minus = 0x80000000u, nan = 0x7fc00000u;
  check("gather(a,i,axis=0)", {{"a", 3, {3}}, {"i", 11, {11}}},
        {{10, 11, 12},
         {-5, -0.5f, 0.99f, 1, 1.99f, 2, 3, 5e9f, inf, -inf,
          number(0xffc00001u)}},
        [] {
          std::vector<uint32_t> bits;
          for (int i : {0, 0, 0, 1, 1, 2, 2, 2, 2, 0, 0})
            bits.push_back(std::bit_cast<uint32_t>(10.0f + i));
          return bits;
        }());
  // In ascending order from zero: 2^24 + 1 + 1 stays, 1 + 1 + 2^24 does not.
  // Positions clamp as those of gather. Zeros and subnormals become +0.
  check("scatter_add(a,i,axis=0,size=4)", {{"a", 10, {5, 2}}, {"i", 5, {5}}},
        {{16777216, 1, 1, 1, 1, 16777216, number(0x80000001u), number(minus),
          inf, number(0x7f800001u)},
         {-3, 0.5f, 0, 1, 9}},
        {0x4b800000u, 0x4b800001u, 0u, 0u, 0u, 0u, 0x7f800000u, nan});
  check("scatter_add(slice(a,axis=0,start=1,stop=1),range(0),axis=0,size=3)",
        {{"a", 2, {1, 2}}}, {{1, 2}}, std::vector<uint32_t>(6));
  // More columns than one thread adds up, and a scalar index.
  {
    std::vector<float> wide(100);
    std::iota(wide.begin(), wide.end(), 0.0f);
    std::vector<uint32_t> bits(150);
    for (int i = 0; i < 50; ++i)
      bits[50 + i] = std::bit_cast<uint32_t>(float(2 * i + 50));
    check("scatter_add(a,i,axis=0,size=3)",
          {{"a", 100, {2, 50}}, {"i", 2, {2}}}, {wide, {1, 1}}, bits);
    bits.assign(200, 0);
    for (int i = 0; i < 100; ++i)
      bits[2 * i + 1] = std::bit_cast<uint32_t>(wide[i]);
    check("scatter_add(a,1,axis=2,size=2)", {{"a", 100, {2, 50}}}, {wide},
          bits);
  }
  const std::vector<float> rows{number(minus),
                                0,
                                number(minus),
                                number(minus), // zeros
                                number(1),
                                0,
                                number(0x807fffffu),
                                number(minus), // subnormals
                                -inf,
                                -1,
                                inf,
                                5, // infinities
                                3,
                                2,
                                number(0x7f800001u),
                                inf, // NaN
                                -7,
                                -3.5,
                                number(0xffc12345u),
                                -inf}; // negative NaN
  const std::vector<ShapedTensorArgumentSpec> specs{{"a", 20, {5, 4}}};
  auto bitsOf = [](float v) { return std::bit_cast<uint32_t>(v); };
  check("max(a,axis=1)", specs, {rows}, {zero, zero, bitsOf(inf), nan, nan});
  check("min(a,axis=1)", specs, {rows}, {minus, minus, bitsOf(-inf), nan, nan});
  check("max(a)", specs, {rows}, {nan});
  check("min(slice(a,axis=0,start=0,stop=3),axis=0)", specs, {rows},
        {bitsOf(-inf), bitsOf(-1), minus, minus});
  // More than one pass of 256 lanes, and one element in the last group.
  for (size_t n : {256, 257, 65536, 65537, 70001}) {
    std::vector<float> values(n);
    for (size_t i = 0; i < n; ++i)
      values[i] = float((i * 7919) % 65521) - 30000;
    const auto [least, greatest] =
        std::minmax_element(values.begin(), values.end());
    const std::vector<uint32_t> expected{bitsOf(*least), bitsOf(*greatest)};
    check("concat(reshape(min(a),shape=[1]),reshape(max(a),shape=[1]),axis=0)",
          {{"a", n, {int64_t(n)}}}, {values}, expected);
  }
}
// Results that are inputs, constants, repeated, shared or read by later steps.
void results(std::span<const TensorProgramRunOptions> targets, bool metal) {
  std::mt19937 random(31);
  const std::vector<ShapedTensorArgumentSpec> specs{{"x", 12, {3, 4}},
                                                    {"y", 12, {4, 3}}};
  std::vector<std::vector<float>> inputs{numbers<float>(12, random),
                                         numbers<float>(12, random)};
  for (auto text :
       {"x, y", "x+1, x+1, x", "let a=x+1 in a, a*a, reshape(a,shape=[12]), a",
        "let a=x*x in let b=a+1 in sum(b,axis=0), a, b*2", "range(5), 7, x, x",
        "sum(slice(x,axis=0,start=1,stop=1),axis=0), x-1, 2",
        "sum(slice(x,axis=0,start=1,stop=1),axis=0)",
        "matmul(x,y), transpose(x), slice(y,axis=1,start=0,stop=2)"}) {
    auto p = prepareTensorProgram(text, specs);
    compare(p, inputs, targets);
    if (!metal)
      continue;
    const auto expected = interpret<float>(p, inputs);
    for (auto backend : {TensorProgramBackend::MetalResident,
                         TensorProgramBackend::MetalOptimized}) {
      auto session = compileTensorProgramMetal(p, {backend});
      // Host storage, then device buffers; twice, so that buffers are reused.
      for (int round = 0; round < 2; ++round) {
        std::vector<std::span<const std::byte>> bytes;
        std::vector<std::unique_ptr<sconeml::runtime::DeviceBuffer>> buffers;
        std::vector<sconeml::runtime::DeviceBuffer *> bound, written;
        auto buffer = [&](size_t elements) {
          buffers.push_back(
              std::make_unique<sconeml::runtime::DeviceBuffer>(elements * 4));
          return buffers.back().get();
        };
        for (const auto &input : inputs) {
          bytes.push_back(std::as_bytes(std::span(input)));
          bound.push_back(buffer(input.size()));
          bound.back()->write(0, bytes.back());
        }
        std::vector<std::vector<float>> storage;
        std::vector<std::span<std::byte>> outputs;
        for (const auto &e : expected)
          storage.emplace_back(e.values.size(), -99.0f);
        for (auto &s : storage) {
          outputs.push_back(std::as_writable_bytes(std::span(s)));
          written.push_back(buffer(s.size()));
        }
        session.executeBytes(bytes, outputs);
        session.launch(bound, written);
        for (size_t r = 0; r < expected.size(); ++r) {
          const auto device = written[r]->contents();
          require(storage[r] == expected[r].values &&
                      device.size() == storage[r].size() * 4 &&
                      std::memcmp(device.data(), expected[r].values.data(),
                                  device.size()) == 0,
                  std::string(text) + " session result " + std::to_string(r));
        }
        if (expected.size() > 1) {
          rejects([&] { session.executeBytes(bytes, outputs[0]); },
                  "one of several outputs");
          rejects([&] { session.launch(bound, *written[0]); },
                  "one of several device outputs");
          written[1] = written[0];
          rejects([&] { session.launch(bound, written); }, "repeated output");
        }
        written[0] = bound[0];
        rejects([&] { session.launch(bound, written); }, "input as output");
      }
    }
  }
  std::vector<ShapedTensorF32Argument> args{{"x", inputs[0], {3, 4}},
                                            {"y", inputs[1], {4, 3}}};
  auto p = prepareTensorProgram("x, y", specs);
  rejects([&] { executeTensorProgramF32(p, args); }, "several results as one");
  rejects([&] { p.result(); }, "the only result of several");
}
struct Expected {
  std::string text;
  size_t dispatches, fusedDispatches;
  std::vector<std::string> fusions;
};
void plans(std::span<const TensorProgramRunOptions> targets) {
  std::mt19937 random(9);
  std::vector<ShapedTensorArgumentSpec> specs{
      {"x", 12, {3, 4}}, {"y", 12, {4, 3}}, {"z", 9, {3, 3}}, {"v", 4, {4}}};
  std::vector<std::vector<float>> inputs;
  for (const auto &s : specs)
    inputs.push_back(numbers<float>(s.elementCount, random));
  for (const auto &e : std::vector<Expected>{
           // Views of inputs replace dispatches.
           {"x+transpose(y)", 2, 1, {"p0+transpose(p1)"}},
           {"transpose(x)*(y+transpose(x))",
            4,
            1,
            {"transpose(p0)*(p1+transpose(p0))"}},
           {"transpose(x+transpose(y))", 3, 1, {"transpose(p0)+p1"}},
           {"transpose(x+v)", 2, 1, {"transpose(p0)+transpose(p1)"}},
           {"transpose(transpose(transpose(x)))", 3, 1, {"transpose(p0)"}},
           // Reshapes and order-preserving transposes own no storage.
           {"reshape(x,shape=[2,6])", 0, 0, {}},
           {"reshape(transpose(reshape(x,shape=[1,12])),shape=[12])", 0, 0, {}},
           {"reshape(reshape(x,shape=[12])*2,shape=[2,2,3])", 1, 1, {}},
           {"sum(reshape(x+x,shape=[12]))", 2, 1, {"sum(p0+p0)"}},
           // A computed value read in two orders stays materialized.
           {"let s=z*z in s+transpose(s)", 3, 2, {"p0+transpose(p1)"}},
           {"let s=z*z in s+reshape(s,shape=[3,3])", 2, 2, {}},
           {"let s=z*z in sum(s+1)*sum(reshape(s,shape=[9])*2)",
            6,
            4,
            {"sum(p0+p1)", "sum(p0*p1)"}},
           // Matmul reads transposed operands in place, sum and reshape do not.
           {"matmul(x,transpose(x))", 2, 1, {}},
           {"matmul(transpose(x*2),x)", 3, 2, {}},
           {"let t=transpose(y) in matmul(t,y)+matmul(t,transpose(x))",
            5,
            3,
            {}},
           {"let t=transpose(y) in matmul(t,y)*sum(t)", 4, 4, {}},
           {"let t=transpose(y) in sum(t)+t", 3, 3, {}},
           {"reshape(transpose(x),shape=[12])", 1, 1, {}},
           // Broadcasts are views, but a map infers its shape from its inputs.
           {"broadcast(v,shape=[3,4])+x", 2, 1, {"p0+p1"}},
           {"exp(broadcast(v,shape=[3,4]))*0", 3, 2, {"exp(p0)*p1"}},
           {"transpose(broadcast(v,shape=[3,4]))+y",
            3,
            1,
            {"transpose(p0)+p1"}},
           {"transpose(broadcast(v,shape=[3,4]))", 2, 2, {}},
           // Whole slices and broadcasts to the same count own no storage.
           {"slice(x,axis=1,start=0,stop=4)", 0, 0, {}},
           {"broadcast(v,shape=[1,1,4])", 0, 0, {}},
           // Other movement and extrema read contiguous storage.
           {"concat(x,x+x,axis=0)", 2, 2, {}},
           {"slice(x+x,axis=0,start=1,stop=2)*2", 3, 3, {}},
           {"max(x-1)", 2, 1, {"max(p0-p1)"}},
           // Reductions compute maps, unless storing them moves less.
           {"sum((x+1)*x,axis=1)", 3, 1, {"sum((p0+p1)*p0,axis=1)"}},
           {"let s=x+1 in sum(s,axis=0), sum(s,axis=1), sum(s)",
            4,
            3,
            {"sum(p0+p1,axis=0)", "sum(p0+p1,axis=1)", "sum(p0+p1)"}},
           {"let s=x*reshape(y,shape=[3,4]) in "
            "sum(s,axis=0), sum(s,axis=1), sum(s)",
            4,
            4,
            {}},
           {"let s=x*2 in sum(s), s", 2, 2, {}},
           {"sum(transpose(x))", 2, 2, {}},
           {"let s=sum(x+1,axis=1) in max(s*2)",
            4,
            2,
            {"sum(p0+p1,axis=1)", "max(p0*p1)"}},
           // Maps that read common buffers share a dispatch.
           {"x+1, x*v, exp(x)", 3, 1, {}},
           {"x+1, reshape(x*2,shape=[4,3])", 2, 1, {}},
           {"x+1, y*2", 2, 2, {}},
           {"let s=x+1 in s, sum(s*x,axis=0), s*2",
            4,
            3,
            {"sum(p0*p1,axis=0)"}},
           // Results stay materialized.
           {"let s=x+1 in s*2", 2, 1, {"(p0+p1)*p2"}},
           {"let s=x+1 in s*2, s", 2, 2, {}}}) {
    auto p = prepareTensorProgram(e.text, specs);
    auto plan = planTensorProgramResident(p);
    auto optimized = optimizeTensorProgramResident(plan);
    require(plan.steps().size() == e.dispatches &&
                optimized.steps().size() == e.fusedDispatches,
            e.text + " dispatches " + std::to_string(plan.steps().size()) +
                " " + std::to_string(optimized.steps().size()));
    std::vector<std::string> fusions;
    for (const auto &f : optimized.fusions())
      fusions.push_back(f.expression);
    require(fusions == e.fusions,
            e.text + " fused as " + (fusions.empty() ? "" : fusions[0]));
    compare(p, inputs, targets);
  }
}
void syntax() {
  std::vector<ShapedTensorArgumentSpec> specs{
      {"transpose", 6, {2, 3}}, {"reshape", 6, {6}}, {"s", 1, {}}};
  auto p = prepareTensorProgram(
      "transpose(transpose) + reshape(reshape, shape=[ 3, -1 ])", specs);
  require(p.values()[p.result()].shape == Shape{3, 2} &&
              p.dump().find("transpose : f32[3,2] %0 axes=1,0") !=
                  std::string::npos,
          "transpose and reshape remain usable as input names");
  require(prepareTensorProgram("reshape(s,shape=[])", specs)
                  .values()
                  .back()
                  .shape.empty() &&
              prepareTensorProgram("reshape(s,shape=[1,1,1,1,1,1,1,1])", specs)
                      .values()
                      .back()
                      .shape.size() == 8 &&
              prepareTensorProgram("transpose(s,axes=[])", specs)
                  .values()
                  .back()
                  .shape.empty(),
          "scalar and maximum rank");
  for (auto text : {"transpose(reshape,axes=[1])",
                    "transpose(transpose,axes=[0,0])",
                    "transpose(transpose,axes=[0])",
                    "transpose(transpose,axes=[0,-1])",
                    "transpose(transpose,axes=0)",
                    "transpose(transpose,[1,0])",
                    "reshape(reshape,shape=[4])",
                    "reshape(reshape,shape=[4,-1])",
                    "reshape(reshape,shape=[-1,-1])",
                    "reshape(reshape,shape=[-2,-3])",
                    "reshape(reshape,shape=[0,-1])",
                    "reshape(reshape)",
                    "reshape(reshape,shape=[6,])",
                    "reshape(s,shape=[1,1,1,1,1,1,1,1,1])",
                    "sum(transpose,axis=2)",
                    "sum(s)",
                    "max(s)",
                    "min(transpose,axis=2)",
                    "max(slice(reshape,axis=0,start=1,stop=1))",
                    "slice(reshape,axis=0,start=0,stop=7)",
                    "slice(reshape,axis=0,start=4,stop=3)",
                    "slice(reshape,axis=0,start=-1,stop=3)",
                    "slice(reshape,axis=1,start=0,stop=1)",
                    "slice(s,axis=0,start=0,stop=1)",
                    "slice(reshape,start=0,stop=1)",
                    "concat(reshape,axis=1)",
                    "concat(axis=0)",
                    "concat(s,s,axis=0)",
                    "concat(reshape,transpose,axis=0)",
                    "concat(transpose,transpose,axis=2)",
                    "concat(transpose,transpose(transpose),axis=0)",
                    "concat(s,s,s,s,s,s,s,s,s,axis=0)",
                    "gather(s,s,axis=0)",
                    "gather(reshape,s,axis=1)",
                    "gather(reshape,s)",
                    "gather(slice(reshape,axis=0,start=2,stop=2),s,axis=0)",
                    "scatter_add(reshape,transpose,axis=0,size=2)",
                    "scatter_add(reshape,reshape,axis=0,size=0)",
                    "scatter_add(reshape,reshape,axis=0,size=-1)",
                    "scatter_add(reshape,reshape,axis=1,size=2)",
                    "scatter_add(reshape,reshape,axis=0)",
                    "scatter_add(transpose,reshape,axis=0,size=2)",
                    "range(-1)",
                    "range(16777217)",
                    "range(s)",
                    "range()",
                    "broadcast(reshape,shape=[5])",
                    "broadcast(reshape,shape=[])",
                    "broadcast(transpose,shape=[3])",
                    "broadcast(reshape,shape=[-1])",
                    "s,",
                    ",s",
                    "(s,s)",
                    "let a=(s,s) in a",
                    "s s"})
    rejects([&] { prepareTensorProgram(text, specs); }, text);
  require(prepareTensorProgram("concat(reshape,axis=0)", specs)
                      .values()
                      .back()
                      .shape == Shape{6} &&
              prepareTensorProgram("gather(transpose,transpose,axis=1)", specs)
                      .values()
                      .back()
                      .shape == Shape{2, 2, 3} &&
              prepareTensorProgram(
                  "scatter_add(transpose,transpose,axis=0,size=9)", specs)
                      .values()
                      .back()
                      .shape == Shape{9} &&
              prepareTensorProgram("range(16777216)", specs)
                      .values()
                      .back()
                      .shape == Shape{16777216} &&
              prepareTensorProgram("let a=s in a, a+1", specs).results() ==
                  std::vector<size_t>{2, 4},
          "accepted movement syntax");
  // Imported nodes: permutations are canonical and shapes are checked.
  std::vector<ShapedTensorArgumentSpec> input{{"a", 6, {2, 3}}};
  const TensorValue leaf{TensorOp::Input, TensorDType::F32, {2, 3}, {}, {}};
  auto import = [&](TensorValue node) {
    std::vector<TensorValue> nodes{leaf, std::move(node)};
    buildTensorProgram(input, nodes, 1);
  };
  constexpr auto F = TensorDType::F32;
  import({TensorOp::Transpose, F, {3, 2}, {0}, {}, 0x01});
  import({TensorOp::Reshape, F, {3, 2}, {0}, {}});
  rejects([&] { import({TensorOp::Transpose, F, {2, 3}, {0}, {}, 0x01}); },
          "transpose shape");
  rejects([&] { import({TensorOp::Transpose, F, {3, 2}, {0}, {}, 0x101}); },
          "transpose high bits");
  rejects([&] { import({TensorOp::Transpose, F, {3, 2}, {0}, {}, 0x21}); },
          "transpose axis range");
  rejects([&] { import({TensorOp::Reshape, F, {3, 2}, {0}, {}, 1}); },
          "reshape literal");
  rejects([&] { import({TensorOp::Reshape, F, {3, 3}, {0}, {}}); },
          "reshape count");
  rejects([&] { import({TensorOp::Reshape, F, {-3, -2}, {0}, {}}); },
          "reshape negative extents");
  import({TensorOp::Slice, F, {2, 1}, {0}, 1, 2});
  import({TensorOp::Broadcast, F, {4, 2, 3}, {0}, {}});
  import({TensorOp::Range, F, {3}, {}, {}});
  import({TensorOp::Concatenate, F, {2, 9}, {0, 0, 0}, 1});
  import({TensorOp::Gather, F, {2, 2, 3}, {0, 0}, 1});
  import({TensorOp::ScatterAdd, F, {7}, {0, 0}, 0});
  rejects([&] { import({TensorOp::ScatterAdd, F, {7}, {0, 0}, {}}); },
          "scatter without axis");
  rejects([&] { import({TensorOp::ScatterAdd, F, {7}, {0, 0}, 1}); },
          "scatter axis range");
  rejects([&] { import({TensorOp::ScatterAdd, F, {0}, {0, 0}, 0}); },
          "scatter into nothing");
  rejects([&] { import({TensorOp::ScatterAdd, F, {7, 3}, {0, 0}, 0}); },
          "scatter shape");
  rejects([&] { import({TensorOp::ScatterAdd, F, {7}, {0, 0}, 0, 1}); },
          "scatter literal");
  rejects([&] { import({TensorOp::Slice, F, {2, 1}, {0}, 1, 3}); },
          "slice start");
  rejects([&] { import({TensorOp::Slice, F, {2, 2}, {0}, 1, 0xffffffffu}); },
          "slice start wraps");
  rejects([&] { import({TensorOp::Slice, F, {1, 1}, {0}, 1}); },
          "slice of two axes");
  rejects([&] { import({TensorOp::Slice, F, {2, 1}, {0}, {}}); },
          "slice without axis");
  rejects([&] { import({TensorOp::Slice, F, {2, -1}, {0}, 1}); },
          "slice of negative extent");
  rejects([&] { import({TensorOp::Broadcast, F, {2, 1}, {0}, {}}); },
          "broadcast that shrinks");
  rejects([&] { import({TensorOp::Broadcast, F, {2, 3}, {0}, 0}); },
          "broadcast axis");
  rejects([&] { import({TensorOp::Range, F, {1, 3}, {}, {}}); }, "range rank");
  rejects([&] { import({TensorOp::Range, F, {3}, {0}, {}}); }, "range operand");
  rejects([&] { import({TensorOp::Concatenate, F, {2, 6}, {0, 0, 0}, 1}); },
          "concatenation shape");
  rejects([&] { import({TensorOp::Concatenate, F, {2, 0}, {}, 1}); },
          "concatenation of nothing");
  rejects([&] { import({TensorOp::Gather, F, {2, 2, 3}, {0}, 1}); },
          "gather without indices");
  rejects([&] { buildTensorProgram(input, {{leaf}}, std::span<size_t>{}); },
          "no result");
  input[0].strides = {3, 1};
  rejects([&] { import({TensorOp::Reshape, F, {6}, {0}, {}}); },
          "strided program input");
}
} // namespace
int main(int argc, char **argv) {
  try {
    bool strict = argc >= 2 && std::string_view(argv[1]) == "--require-metal";
    require(argc == 1 || (strict && (argc == 2 || argc == 4)),
            "shape contracts [--require-metal [SEED GRAPHS]]");
    const bool metal = residentTensorMetalIsAvailable();
    require(metal || !strict, "real Metal required");
    std::vector<TensorProgramRunOptions> cpu{{TensorProgramBackend::CPU}},
        all = cpu, kernels = cpu;
    if (metal) {
      for (auto backend : {TensorProgramBackend::MetalMaterialized,
                           TensorProgramBackend::MetalResident,
                           TensorProgramBackend::MetalOptimized})
        all.push_back({backend});
      for (auto kernel : {MatmulKernel::Baseline, MatmulKernel::Tiled16,
                          MatmulKernel::Blocked})
        for (auto backend : {TensorProgramBackend::MetalMaterialized,
                             TensorProgramBackend::MetalResident})
          kernels.push_back({backend, kernel});
    }
    syntax();
    batches(kernels);
    movement(all);
    elements(all);
    results(all, metal);
    plans(all);
    std::mt19937 random(argc == 4 ? std::stoul(argv[2]) : 2301);
    const int graphs = argc == 4 ? std::stoi(argv[3]) : 40;
    const std::span<const TensorProgramRunOptions> targets(all);
    for (int i = 0; i < graphs; ++i) {
      // Compiling the CPU reference dominates; sample it.
      auto chosen = metal && i % 4 ? targets.subspan(1) : targets;
      std::vector<std::vector<float>> floats;
      std::vector<std::vector<int32_t>> ints;
      auto checked = [&]<class T>(const TensorProgram &p,
                                  const std::vector<std::vector<T>> &inputs) {
        try {
          const auto plan = planTensorProgramResident(p);
          checkWaits(plan);
          checkWaits(optimizeTensorProgramResident(plan));
          compare<T>(p, inputs, chosen);
        } catch (const std::logic_error &e) {
          throw std::runtime_error(e.what() + ("\n" + p.dump()));
        }
      };
      checked(randomProgram<float>(random, floats), floats);
      checked(randomProgram<int32_t>(random, ints), ints);
    }
    std::cout << "Shapes: random graphs, batches, bit movement, extrema, "
                 "indices, several results, plans and syntax passed; Metal="
              << metal << '\n';
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
