// Gradients against exact directional derivatives: the reference interpreter
// runs the original graph on dual numbers and the gradient graph on doubles.
// Then the gradient graphs run on every backend.
#include "src/tensor/TensorProgramAPI.h"
#include "test/runner/GraphInterpreter.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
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
// A value and its derivative along one direction.
struct Dual {
  double v = 0, d = 0;
  Dual() = default;
  explicit(false) Dual(double v, double d = 0) : v(v), d(d) {}
  explicit operator int64_t() const { return int64_t(v); }
  Dual &operator+=(Dual b) { return *this = {v + b.v, d + b.d}; }
  Dual &operator++() {
    ++v;
    return *this;
  }
  friend Dual operator+(Dual a, Dual b) { return {a.v + b.v, a.d + b.d}; }
  friend Dual operator-(Dual a, Dual b) { return {a.v - b.v, a.d - b.d}; }
  friend Dual operator*(Dual a, Dual b) {
    return {a.v * b.v, a.d * b.v + a.v * b.d};
  }
  friend Dual operator/(Dual a, Dual b) {
    return {a.v / b.v, (a.d - a.v / b.v * b.d) / b.v};
  }
  friend bool operator<(Dual a, Dual b) { return a.v < b.v; }
  friend bool operator==(Dual a, Dual b) { return a.v == b.v; }
  friend Dual exp(Dual a) { return {std::exp(a.v), a.d * std::exp(a.v)}; }
  friend Dual log(Dual a) { return {std::log(a.v), a.d / a.v}; }
  friend Dual sqrt(Dual a) {
    return {std::sqrt(a.v), a.d / (2 * std::sqrt(a.v))};
  }
  friend Dual tanh(Dual a) {
    const auto t = std::tanh(a.v);
    return {t, a.d * (1 - t * t)};
  }
};
using Values = std::vector<std::vector<double>>;
double uniform(std::mt19937 &random) {
  return double(random()) / 4294967296.0 * 2 - 1;
}
Values randomValues(std::span<const ShapedTensorArgumentSpec> specs,
                    std::mt19937 &random) {
  Values result;
  for (const auto &spec : specs) {
    auto &values = result.emplace_back(count(spec.shape));
    // Exact in binary32, so that the backends see the same numbers.
    for (auto &x : values)
      x = float(uniform(random));
  }
  return result;
}
// The derivative of the graph's only result along a direction of its inputs.
double directional(const TensorProgram &p, const Values &at,
                   const Values &direction) {
  std::vector<std::vector<Dual>> inputs;
  for (size_t i = 0; i < at.size(); ++i) {
    auto &values = inputs.emplace_back();
    for (size_t j = 0; j < at[i].size(); ++j)
      values.push_back({at[i][j], direction[i][j]});
  }
  return interpret<Dual>(p, inputs)[0].values[0].d;
}
void check(const TensorProgramBuilder &builder, size_t scalar,
           std::span<const size_t> gradients,
           std::span<const ShapedTensorArgumentSpec> specs, const Values &at,
           std::mt19937 &random) {
  const auto p = builder.build(scalar);
  const auto results = interpret<double>(builder.build(gradients), at);
  for (int trial = 0; trial < 2; ++trial) {
    const auto direction = randomValues(specs, random);
    double sum = 0, magnitude = 1e-3;
    for (size_t i = 0; i < results.size(); ++i) {
      require(results[i].shape == specs[i].shape, "gradient shape");
      for (size_t j = 0; j < results[i].values.size(); ++j) {
        const auto term = results[i].values[j] * direction[i][j];
        sum += term;
        magnitude += std::abs(term);
      }
    }
    const auto expected = directional(p, at, direction);
    require(std::abs(sum - expected) <= 1e-9 * magnitude,
            "derivative " + std::to_string(sum) + " is not " +
                std::to_string(expected) + "\n" + p.dump());
  }
}
std::vector<TensorProgramRunOptions> backends() {
  std::vector<TensorProgramRunOptions> result{{}};
  if (residentTensorMetalIsAvailable())
    for (auto backend : {TensorProgramBackend::MetalMaterialized,
                         TensorProgramBackend::MetalResident,
                         TensorProgramBackend::MetalOptimized})
      result.push_back({backend, MatmulKernel::Auto});
  return result;
}
// The same bits everywhere, close to the double-precision reference.
void execute(const TensorProgram &p, const Values &at, double tolerance) {
  std::vector<std::vector<float>> inputs;
  for (const auto &values : at)
    inputs.emplace_back(values.begin(), values.end());
  std::vector<ShapedTensorF32Argument> args;
  for (size_t i = 0; i < inputs.size(); ++i)
    args.push_back({p.arguments()[i].name, inputs[i], p.arguments()[i].shape});
  const auto expected = interpret<double>(p, at);
  std::vector<ShapedTensorF32Result> first;
  for (const auto &options : backends()) {
    const auto results = executeTensorProgramResultsF32(p, args, options);
    if (first.empty())
      first = results;
    for (size_t r = 0; r < results.size(); ++r) {
      double scale = 1e-3;
      for (auto x : expected[r].values)
        scale = std::max(scale, std::abs(x));
      for (size_t i = 0; i < results[r].values.size(); ++i) {
        const auto x = results[r].values[i];
        require(std::abs(x - expected[r].values[i]) <= tolerance * scale,
                "backend " + std::to_string(int(options.backend)) +
                    " differs from the reference\n" + p.dump());
        require(std::bit_cast<uint32_t>(x) ==
                    std::bit_cast<uint32_t>(first[r].values[i]),
                "backends differ\n" + p.dump());
      }
    }
  }
}
size_t squared(TensorProgramBuilder &b, size_t x) {
  return b.binary(TensorOp::Multiply, x, x);
}
size_t total(TensorProgramBuilder &b, size_t x) {
  return b.shape(x).empty() ? x : b.sum(x);
}
// Every operation, on operands that broadcast, with functions kept away from
// their singularities. Nodes read several earlier ones, so gradients add up.
void randomGraph(std::mt19937 &random, bool again) {
  Shape shape(1 + random() % 4);
  for (auto &extent : shape)
    extent = std::array{1, 2, 3, 4}[random() % 4];
  Shape part(shape.begin() + random() % shape.size(), shape.end());
  for (auto &extent : part)
    if (random() % 3 == 0)
      extent = 1;
  const std::vector<ShapedTensorArgumentSpec> specs{
      {"a", count(shape), shape}, {"b", count(part), part}, {"c", 1, {}}};
  TensorProgramBuilder b(specs);
  const auto one = b.constantBits(0x3f800000);
  std::vector<size_t> values{0, 1, 2};
  auto positive = [&](size_t x) {
    return b.binary(TensorOp::Add, squared(b, x), one);
  };
  for (int steps = 0; steps < 8;) {
    const auto x = values[random() % values.size()],
               y = values[random() % values.size()];
    const auto from = b.shape(x);
    const auto axis = int64_t(random() % std::max<size_t>(from.size(), 1));
    size_t made;
    try {
      switch (random() % 19) {
      case 0:
        made =
            b.binary(random() % 2 ? TensorOp::Add : TensorOp::Subtract, x, y);
        break;
      case 1:
        made = b.binary(TensorOp::Multiply, x, y);
        break;
      case 2:
        made = b.binary(TensorOp::Divide, x, positive(y));
        break;
      case 3:
        made = b.binary(random() % 2 ? TensorOp::Minimum : TensorOp::Maximum, x,
                        y);
        break;
      case 4:
        made = b.select(b.binary(TensorOp::Less, x, y), x,
                        b.binary(TensorOp::Multiply, y, y));
        break;
      case 5:
        made =
            b.unary(random() % 2 ? TensorOp::SquareRoot : TensorOp::Logarithm,
                    positive(x));
        break;
      case 6:
        made = b.unary(TensorOp::Exponential,
                       b.unary(TensorOp::HyperbolicTangent, x));
        break;
      case 7: {
        // A Gram matrix over the last two axes.
        std::vector<int64_t> axes(from.size());
        std::iota(axes.begin(), axes.end(), 0);
        if (axes.size() < 2)
          continue;
        std::swap(axes[axes.size() - 1], axes[axes.size() - 2]);
        made = b.binary(TensorOp::Matmul, x, b.transpose(x, axes));
        break;
      }
      case 8:
        made = b.binary(TensorOp::Matmul, x, y);
        break;
      case 18: { // the interpreter does not round
        const auto half = b.cast(x, TensorDType::F16);
        made =
            b.cast(b.binary(TensorOp::Multiply, half, half), TensorDType::F32);
        break;
      }
      case 9:
        made = b.sum(x, axis);
        break;
      case 10:
        made = random() % 2 ? b.minimum(x, axis) : b.maximum(x, axis);
        break;
      case 11: {
        std::vector<int64_t> axes(from.size());
        std::iota(axes.begin(), axes.end(), 0);
        std::shuffle(axes.begin(), axes.end(), random);
        made = b.transpose(x, axes);
        break;
      }
      case 12:
        made = b.reshape(x, random() % 2 ? Shape{-1} : Shape{1, -1, 1});
        break;
      case 13: {
        if (from.empty())
          continue;
        const auto start = int64_t(random() % from[axis]);
        made = b.slice(x, axis, start,
                       start + 1 + int64_t(random() % (from[axis] - start)));
        break;
      }
      case 14: {
        const std::vector<size_t> operands{x, y, x};
        made = b.concatenate(operands, axis);
        break;
      }
      case 15: {
        // Repeated, missing and clamped positions.
        if (b.shape(y).size() > 2)
          continue;
        auto scaled = b.binary(TensorOp::Multiply, y,
                               b.constantBits(0x40a00000)); // 5
        made = b.gather(x, scaled, axis);
        break;
      }
      case 17: {
        // Positions of leading axes of x, some of which meet.
        const auto rank = random() % (from.size() - axis + 1);
        const Shape some(from.begin() + axis, from.begin() + axis + rank);
        made = b.scatterAdd(
            x,
            b.binary(TensorOp::Minimum,
                     b.reshape(b.range(tensorProgramElements(some)), some),
                     random() % 2 ? one : b.constantBits(0x40400000)), // 3
            axis, 1 + int64_t(random() % 4));
        break;
      }
      case 16: {
        auto to = from;
        for (auto &extent : to)
          if (extent == 1)
            extent = 1 + int64_t(random() % 3);
        to.insert(to.begin(), 2);
        made = b.broadcast(x, to);
        break;
      }
      }
    } catch (const std::invalid_argument &) {
      continue; // Shapes that do not fit together.
    }
    if (tensorProgramElements(b.shape(made)) > 600)
      continue;
    values.push_back(made);
    ++steps;
  }
  // Bounded, and a function of most values.
  auto scalar = b.constantBits(0);
  for (size_t i = values.size() - 4; i < values.size(); ++i)
    scalar =
        b.binary(TensorOp::Add, scalar,
                 total(b, b.unary(TensorOp::HyperbolicTangent, values[i])));
  const std::vector<size_t> inputs{0, 1, 2};
  const auto at = randomValues(specs, random);
  std::vector<size_t> first;
  try {
    first = b.gradients(scalar, inputs);
  } catch (const std::exception &e) {
    throw std::runtime_error(e.what() + ("\n" + b.build(scalar).dump()));
  }
  check(b, scalar, first, specs, at, random);
  if (!again)
    return;
  // The gradient of a function of the gradient.
  auto second = b.constantBits(0);
  for (auto g : first)
    second =
        b.binary(TensorOp::Add, second,
                 total(b, b.unary(TensorOp::HyperbolicTangent, squared(b, g))));
  check(b, second, b.gradients(second, inputs), specs, at, random);
}
// A classifier with a loss of its probabilities, as used for training.
void layers(std::mt19937 &random) {
  const std::vector<ShapedTensorArgumentSpec> specs{{"x", 24, {2, 3, 4}},
                                                    {"w", 20, {4, 5}},
                                                    {"b", 5, {5}},
                                                    {"v", 30, {6, 5}},
                                                    {"i", 6, {2, 3}}};
  TensorProgramBuilder b(specs);
  auto h =
      b.unary(TensorOp::HyperbolicTangent,
              b.binary(TensorOp::Add, b.binary(TensorOp::Matmul, 0, 1), 2));
  h = b.binary(TensorOp::Multiply, h, b.gather(3, 4, 0));
  auto e = b.unary(TensorOp::Exponential,
                   b.binary(TensorOp::Subtract, h,
                            b.reshape(b.maximum(h, 2), Shape{2, 3, 1})));
  auto p =
      b.binary(TensorOp::Divide, e, b.reshape(b.sum(e, 2), Shape{2, 3, 1}));
  const auto loss =
      b.negate(b.sum(b.unary(TensorOp::Logarithm, b.slice(p, 2, 1, 2))));
  const std::vector<size_t> inputs{0, 1, 2, 3, 4};
  auto at = randomValues(specs, random);
  for (auto &x : at[4])
    x = double(random() % 6);
  const auto gradients = b.gradients(loss, inputs);
  check(b, loss, gradients, specs, at, random);
  // One product serves all rows of the batch, and none adds up embeddings.
  const auto graph = b.build(gradients);
  for (const auto &n : graph.values())
    require(n.op != TensorOp::Matmul || n.shape != Shape{2, 4, 5},
            "one product per row group");
  std::vector<size_t> results{loss};
  results.insert(results.end(), gradients.begin(), gradients.end());
  execute(b.build(results), at, 1e-5);
}
void values(const std::string &message, const TensorProgramBuilder &b,
            std::span<const size_t> results, const Values &inputs,
            const Values &expected) {
  const auto actual = interpret<double>(b.build(results), inputs);
  for (size_t i = 0; i < expected.size(); ++i)
    require(actual.at(i).values == expected[i], message);
}
// Choices between equal elements, unused and repeated requests, and errors.
void cases() {
  const std::vector<ShapedTensorArgumentSpec> specs{
      {"a", 4, {2, 2}}, {"b", 4, {2, 2}}, {"empty", 0, {0, 2}}};
  const Values at{{1, 2, 3, 3}, {1, 5, 2, 3}, {}};
  const std::vector<size_t> both{0, 1};
  TensorProgramBuilder b(specs);
  auto gradients = b.gradients(b.sum(b.binary(TensorOp::Maximum, 0, 1)), both);
  values("equal operands", b, gradients, at, {{1, 0, 1, 1}, {0, 1, 0, 0}});
  gradients = b.gradients(b.sum(b.maximum(0, 1)), both);
  values("equal extrema", b, gradients, at, {{0, 1, 0.5, 0.5}, {0, 0, 0, 0}});
  const auto less = b.sum(b.binary(TensorOp::Less, 0, 1));
  const auto before = b.gradients(less, both);
  values("comparison", b, before, at, {{0, 0, 0, 0}, {0, 0, 0, 0}});
  // An intermediate value, itself, and a value that does not matter.
  const auto square = squared(b, 0), sum = b.sum(square);
  const std::vector<size_t> mixed{square, sum, 0, 0, less, 2};
  values("intermediate values", b, b.gradients(sum, mixed), at,
         {{1, 1, 1, 1}, {1}, {2, 4, 6, 6}, {2, 4, 6, 6}, {0}, {}});
  const std::vector<size_t> none, unknown{0, 1u << 20};
  require(b.gradients(sum, none).empty(), "no gradient requested");
  const auto nothing = b.sum(2);
  values("empty tensor", b, b.gradients(nothing, mixed), at,
         {{0, 0, 0, 0}, {0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0}, {}});
  const auto nodes = b.build(sum).values().size();
  rejects([&] { b.gradients(square, both); }, "gradient of a matrix");
  rejects([&] { b.gradients(1u << 20, both); }, "gradient of nothing");
  rejects([&] { b.gradients(sum, unknown); }, "gradient for nothing");
  require(b.build(sum).values().size() == nodes, "failure added nodes");
  TensorProgramBuilder integers(specs, TensorDType::I32);
  rejects([&] { integers.gradients(integers.sum(0), both); }, "i32 gradient");
  // A failure in the middle leaves no nodes.
  TensorProgramBuilder full(specs);
  auto x = full.sum(0);
  while (full.build(x).values().size() < 200)
    x = full.unary(TensorOp::HyperbolicTangent, x);
  for (size_t i = 200; i + 100 < MaxProgramNodes; ++i)
    full.constantBits(0);
  rejects([&] { full.gradients(x, both); }, "too many nodes");
  require(full.build(x).values().size() == MaxProgramNodes - 100,
          "a failed gradient added nodes");
}
} // namespace
int main(int argc, char **argv) {
  bool strict = argc >= 2 && std::string(argv[1]) == "--require-metal";
  if ((argc == 2 && !strict) || argc == 3 || argc > 4)
    return 2;
  const auto seed = argc == 4 ? unsigned(std::stoul(argv[2])) : 71;
  const auto graphs = argc == 4 ? std::stoul(argv[3]) : 1500;
  try {
    require(!strict || residentTensorMetalIsAvailable(), "real Metal required");
    std::mt19937 random(seed);
    cases();
    layers(random);
    for (size_t i = 0; i < graphs; ++i)
      randomGraph(random, i % 4 == 0);
    std::cout << "Gradients: " << graphs
              << " random graphs, second derivatives, layers, choices and "
                 "backends passed; Metal="
              << residentTensorMetalIsAvailable() << '\n';
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
