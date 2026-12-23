// Transpose, reshape, rank above 2 and batched matmul: random graphs against an
// independent coordinate-loop interpreter on every backend, bit preservation,
// syntax, storage sharing, view fusion and rejected graphs.
#include "src/tensor/TensorProgramAPI.h"
#include "src/tensor/TensorProgramSession.h"
#include <bit>
#include <cmath>
#include <functional>
#include <iostream>
#include <numeric>
#include <random>
using namespace sconeml::tensor;
namespace {
using Shape = std::vector<int64_t>;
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
size_t count(const Shape &s) {
  return std::accumulate(s.begin(), s.end(), size_t{1}, std::multiplies<>());
}
// Reference tensors are addressed only by coordinates.
template <class T> struct Dense {
  Shape shape;
  std::vector<T> values;
  T &at(const Shape &coordinate) {
    size_t index = 0;
    for (size_t i = 0; i < shape.size(); ++i)
      index = index * shape[i] + coordinate[i];
    return values.at(index);
  }
  // Trailing-axis broadcast read.
  T read(const Shape &coordinate) {
    Shape own(coordinate.end() - shape.size(), coordinate.end());
    for (size_t i = 0; i < own.size(); ++i)
      if (shape[i] == 1)
        own[i] = 0;
    return at(own);
  }
};
void each(const Shape &shape, const std::function<void(const Shape &)> &f) {
  Shape coordinate(shape.size(), 0);
  for (size_t i = 0, n = count(shape); i < n; ++i) {
    f(coordinate);
    for (size_t axis = shape.size(); axis-- > 0;) {
      if (++coordinate[axis] < shape[axis])
        break;
      coordinate[axis] = 0;
    }
  }
}
template <class T>
Dense<T> interpret(const TensorProgram &p,
                   const std::vector<std::vector<T>> &inputs) {
  std::vector<Dense<T>> v;
  for (const auto &n : p.values()) {
    Dense<T> r{n.shape, std::vector<T>(count(n.shape))};
    auto arg = [&](size_t i) -> Dense<T> & { return v[n.operands[i]]; };
    switch (n.op) {
    case TensorOp::Input:
      r.values = inputs[n.input];
      break;
    case TensorOp::Constant:
      r.values = {std::bit_cast<T>(n.literal)};
      break;
    case TensorOp::Reshape:
      r.values = arg(0).values;
      break;
    case TensorOp::Transpose: {
      const auto axes = transposeAxes(n);
      each(n.shape, [&](const Shape &c) {
        Shape from(c.size());
        for (size_t i = 0; i < c.size(); ++i)
          from[axes[i]] = c[i];
        r.at(c) = arg(0).at(from);
      });
      break;
    }
    case TensorOp::Sum:
      each(arg(0).shape, [&](const Shape &c) {
        Shape to;
        if (n.axis) {
          to = c;
          to.erase(to.begin() + *n.axis);
        }
        r.at(to) += arg(0).at(c);
      });
      break;
    case TensorOp::Matmul:
      each(n.shape, [&](const Shape &c) {
        const auto inner = arg(0).shape.back();
        for (int64_t k = 0; k < inner; ++k) {
          auto left = c, right = c;
          left.back() = k;
          right[c.size() - 2] = k;
          // Matrix axes match exactly; only batch axes broadcast.
          r.at(c) += arg(0).read(left) * arg(1).read(right);
        }
      });
      break;
    default:
      each(n.shape, [&](const Shape &c) {
        const T a = arg(0).read(c), b = arg(1).read(c);
        r.at(c) = n.op == TensorOp::Add        ? a + b
                  : n.op == TensorOp::Subtract ? a - b
                  : n.op == TensorOp::Multiply ? a * b
                  : n.op == TensorOp::Minimum  ? std::min(a, b)
                  : n.op == TensorOp::Maximum  ? std::max(a, b)
                  : n.op == TensorOp::Less     ? T(a < b)
                  : a != 0                     ? b
                                               : arg(2).read(c);
      });
    }
    v.push_back(std::move(r));
  }
  return v[p.result()];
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
    return executeTensorProgramF32(p, args, options);
  else
    return executeTensorProgramI32(p, args, options);
}
template <class T>
void compare(const TensorProgram &p, const std::vector<std::vector<T>> &inputs,
             std::span<const TensorProgramRunOptions> targets) {
  auto expected = interpret<T>(p, inputs);
  for (const auto &options : targets) {
    auto actual = run<T>(p, inputs, options);
    require(actual.shape == expected.shape, "result shape\n" + p.dump());
    for (size_t i = 0; i < expected.values.size(); ++i)
      require(actual.values[i] == expected.values[i],
              "backend " + std::to_string(int(options.backend)) + " kernel " +
                  std::to_string(int(options.kernel)) + " element " +
                  std::to_string(i) + "\n" + p.dump());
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
  // Shapes are tracked by building a snapshot; unsuitable choices are skipped.
  auto shapeOf = [&](size_t id) {
    return builder.build(id).values()[id].shape;
  };
  while (additions < 9) {
    const auto a = random() % 3 ? last : values[random() % values.size()];
    const auto b = values[random() % values.size()];
    const auto shape = shapeOf(a);
    size_t made;
    try {
      switch (random() % (f32 ? 9 : 8)) {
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
        made = builder.sum(a, int64_t(random() % shape.size()));
        break;
      case 8: {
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
  return builder.build(last);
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
  for (auto text : {"transpose(a)", "transpose(transpose(a),axes=[1,2,0])",
                    "transpose(reshape(transpose(a,axes=[2,0,1]),shape=[4,6]))",
                    "reshape(a,shape=[4,-1])", "transpose(a,axes=[0,1,2])"}) {
    auto p = prepareTensorProgram(text, specs);
    auto expected = interpret<float>(p, inputs);
    for (const auto &options : targets) {
      auto actual = run<float>(p, inputs, options);
      for (size_t i = 0; i < 24; ++i)
        require(std::bit_cast<uint32_t>(actual.values[i]) ==
                    std::bit_cast<uint32_t>(expected.values[i]),
                std::string(text) + " changed bits");
    }
  }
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
           {"sum(reshape(x+x,shape=[12]))", 2, 2, {}},
           // A computed value read in two orders stays materialized.
           {"let s=z*z in s+transpose(s)", 3, 2, {"p0+transpose(p1)"}},
           {"let s=z*z in s+reshape(s,shape=[3,3])", 2, 2, {}},
           // Matmul, sum and reshape read contiguous storage.
           {"matmul(x,transpose(x))", 2, 2, {}},
           {"let t=transpose(y) in sum(t)+t", 3, 3, {}},
           {"reshape(transpose(x),shape=[12])", 1, 1, {}}}) {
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
  for (auto text :
       {"transpose(reshape,axes=[1])", "transpose(transpose,axes=[0,0])",
        "transpose(transpose,axes=[0])", "transpose(transpose,axes=[0,-1])",
        "transpose(transpose,axes=0)", "transpose(transpose,[1,0])",
        "reshape(reshape,shape=[4])", "reshape(reshape,shape=[4,-1])",
        "reshape(reshape,shape=[-1,-1])", "reshape(reshape,shape=[-2,-3])",
        "reshape(reshape,shape=[0,-1])", "reshape(reshape)",
        "reshape(reshape,shape=[6,])", "reshape(s,shape=[1,1,1,1,1,1,1,1,1])",
        "sum(transpose,axis=2)", "sum(s)"})
    rejects([&] { prepareTensorProgram(text, specs); }, text);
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
    plans(all);
    std::mt19937 random(argc == 4 ? std::stoul(argv[2]) : 2301);
    const int graphs = argc == 4 ? std::stoi(argv[3]) : 40;
    const std::span<const TensorProgramRunOptions> targets(all);
    for (int i = 0; i < graphs; ++i) {
      // Compiling the CPU reference dominates; sample it.
      auto chosen = metal && i % 4 ? targets.subspan(1) : targets;
      std::vector<std::vector<float>> floats;
      std::vector<std::vector<int32_t>> ints;
      auto f = randomProgram<float>(random, floats);
      compare<float>(f, floats, chosen);
      auto n = randomProgram<int32_t>(random, ints);
      compare<int32_t>(n, ints, chosen);
    }
    std::cout << "Shapes: random graphs, batches, bit movement, plans and "
                 "syntax passed; Metal="
              << metal << '\n';
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
