// Kernels against tensor programs. `programs` compares the definitions of the
// operations that proofs use with the CPU backend on random programs. `matmuls`
// and `maps` prove that the kernels of tensor programs compute them, at some
// sizes.
#include "src/equality/KernelEquality.h"
#include "src/equality/ProgramValues.h"
#include "src/kernel/KernelRuntime.h"
#include "src/tensor/GPURunner.h"
#include "src/tensor/MatmulGPU.h"
#include "src/tensor/Movement.h"
#include "src/tensor/MovementKernel.h"
#include "src/tensor/SumGPU.h"
#include "src/tensor/TensorProgramAPI.h"
#include "src/tensor/TensorProgramExecutionInternal.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <mutex>
#include <random>
#include <set>
#include <stdexcept>
#include <thread>
using namespace sconeml;
using namespace sconeml::tensor;
using kernel::Element;
using kernel::Tiny;
using kernel::ValueId;
using kernel::Values;
namespace {
void require(bool ok, const std::string &message) {
  if (!ok)
    throw std::runtime_error(message);
}
template <class F> void parallel(size_t n, F f) {
  std::atomic<size_t> next = 0;
  std::mutex mutex;
  std::string error;
  std::vector<std::thread> threads;
  for (size_t t = 0; t < std::max(1u, std::thread::hardware_concurrency()); ++t)
    threads.emplace_back([&] {
      try {
        for (size_t i; (i = next++) < n;)
          f(i);
      } catch (const std::exception &e) {
        const std::lock_guard lock(mutex);
        error = e.what();
        next = n;
      }
    });
  for (auto &thread : threads)
    thread.join();
  require(error.empty(), error);
}
Element element(TensorDType type) {
  return type == TensorDType::I32   ? Element::I32
         : type == TensorDType::F16 ? Element::F16
                                    : Element::F32;
}
bool isNaN(TensorDType type, uint32_t bits) {
  return type == TensorDType::F32   ? (bits & 0x7fffffff) > 0x7f800000
         : type == TensorDType::F16 ? (bits & 0x7fff) > 0x7c00
                                    : false;
}
uint32_t special(TensorDType type, std::mt19937 &random) {
  static constexpr std::array<uint32_t, 24> Floats{
      0,          0x80000000, 0x3f800000, 0xbf800000, 0x40000000, 0x3f7fffff,
      0x00800000, 0x80800000, 0x00800001, 0x007fffff, 1,          0x80000001,
      0x7f800000, 0xff800000, 0x7fc00000, 0x7f7fffff, 0x20000000, 0x1fffffff,
      0x9fffffff, 0x4b800000, 0x477fe000, 0x477ff000, 0x33000000, 0x4f000000};
  static constexpr std::array<uint32_t, 14> Halves{
      0,      0x8000, 0x3c00, 0xbc00, 1,      0x8001, 0x03ff,
      0x0400, 0x7c00, 0xfc00, 0x7e00, 0x7bff, 0xfbff, 0x3bff};
  static constexpr std::array<uint32_t, 8> Words{
      0, 1, 2, 0xffffffff, 0x7fffffff, 0x80000000, 0x01000001, 65520};
  const auto any = uint32_t(random());
  const bool isAny = random() % 3 == 0;
  switch (type) {
  case TensorDType::F32:
    return isAny ? any : Floats[random() % Floats.size()];
  case TensorDType::F16:
    return isAny ? any & 0xffff : Halves[random() % Halves.size()];
  default:
    return isAny ? any : Words[random() % Words.size()];
  }
}

// A random program with all operations and types.
class Programs {
public:
  explicit Programs(uint32_t seed) : random(seed) {
    for (size_t i = 0; i < 3; ++i) {
      const auto shape = anyShape();
      signature.push_back({"x" + std::to_string(i),
                           tensorProgramElements(shape),
                           shape,
                           {},
                           types[pick(3)]});
    }
  }
  TensorProgram build(std::set<TensorOp> &seen) {
    TensorProgramBuilder b(signature);
    std::vector<size_t> nodes;
    for (size_t i = 0; i < signature.size(); ++i)
      nodes.push_back(b.input(i));
    for (int i = 0; i < 9; ++i) {
      try {
        nodes.push_back(grow(b, nodes));
      } catch (const std::logic_error &) { // shapes or types do not fit
      }
    }
    std::vector<size_t> results(nodes.end() - std::min<size_t>(nodes.size(), 5),
                                nodes.end());
    auto program = b.build(results);
    for (const auto &n : program.values())
      seen.insert(n.op);
    return program;
  }

private:
  static constexpr std::array types{TensorDType::F32, TensorDType::F16,
                                    TensorDType::I32};
  std::mt19937 random;
  std::vector<ShapedTensorArgumentSpec> signature;
  size_t pick(size_t n) { return random() % n; }
  std::vector<int64_t> anyShape() {
    std::vector<int64_t> shape(1 + pick(3));
    for (auto &extent : shape)
      extent = pick(12) ? 1 + int64_t(pick(3)) : int64_t(pick(8));
    return shape;
  }
  size_t grow(TensorProgramBuilder &b, const std::vector<size_t> &nodes) {
    static constexpr std::array Binary{TensorOp::Add,      TensorOp::Subtract,
                                       TensorOp::Multiply, TensorOp::Divide,
                                       TensorOp::Minimum,  TensorOp::Maximum,
                                       TensorOp::Less,     TensorOp::Equal};
    static constexpr std::array Unary{
        TensorOp::SquareRoot, TensorOp::Exponential, TensorOp::Logarithm,
        TensorOp::HyperbolicTangent};
    const auto any = [&] {
      return nodes[nodes.size() - 1 - pick(std::min<size_t>(nodes.size(), 6))];
    };
    // Of the same type as another one.
    const auto like = [&](size_t x) {
      const auto y = any();
      return b.dtype(y) == b.dtype(x) ? y : b.cast(y, b.dtype(x));
    };
    const auto x = any();
    const auto shape = b.shape(x); // a copy, since nodes move
    const auto rank = shape.size();
    const auto axis = [&] { return int64_t(pick(std::max<size_t>(rank, 1))); };
    switch (pick(16)) {
    case 0:
    case 1:
    case 2:
      return b.binary(Binary[pick(Binary.size())], x, like(x));
    case 3:
      return b.unary(Unary[pick(Unary.size())], x);
    case 4:
      return b.cast(x, types[pick(3)]);
    case 5:
      return b.select(like(x), x, like(x));
    case 6: {
      const auto type = types[pick(3)];
      auto bits = special(type, random);
      if (type == TensorDType::F32 && (bits & 0x7f800000) == 0)
        bits &= 0x80000000;
      return b.binary(TensorOp::Add, b.cast(x, type),
                      b.constantBits(bits, type));
    }
    case 7: { // operands of matching shapes
      const std::array<int64_t, 2> swapped{1, 0};
      if (rank == 2 && pick(2))
        return b.binary(TensorOp::Matmul, x, b.transpose(x, swapped));
      return b.binary(TensorOp::Matmul, x, like(x));
    }
    case 8:
      return pick(3) ? b.sum(x, axis()) : b.sum(x);
    case 9: {
      const std::optional<int64_t> along =
          pick(3) ? std::optional(axis()) : std::nullopt;
      return pick(2) ? b.minimum(x, along) : b.maximum(x, along);
    }
    case 10:
      if (pick(2))
        return b.transpose(x);
      return b.reshape(x, std::array<int64_t, 1>{-1});
    case 11: {
      const auto a = axis();
      const auto extent = shape.at(size_t(a));
      const auto begin = int64_t(pick(size_t(extent) + 1));
      return b.slice(x, a, begin,
                     begin + int64_t(pick(size_t(extent - begin) + 1)));
    }
    case 12:
      return b.concatenate(std::array{x, like(x), x}, axis());
    case 13:
    case 14: {
      // Indices that the program computes from constants.
      const auto type = types[pick(3)];
      auto indices = b.binary(
          TensorOp::Subtract,
          b.binary(TensorOp::Multiply, b.range(4, type),
                   b.cast(b.constantBits(uint32_t(pick(4)), TensorDType::I32),
                          type)),
          b.cast(b.constantBits(uint32_t(pick(3)), TensorDType::I32), type));
      const auto a = axis();
      if (pick(2))
        return b.gather(x, indices, a);
      const auto extent = shape.at(size_t(a));
      if (extent > 4)
        return b.gather(x, indices, a);
      return b.scatterAdd(x, b.slice(indices, 0, 0, extent), a,
                          1 + int64_t(pick(4)));
    }
    default: {
      auto larger = shape;
      for (auto &extent : larger)
        if (extent == 1)
          extent = 1 + int64_t(pick(3));
      larger.insert(larger.begin(), 1 + int64_t(pick(2)));
      return b.broadcast(x, larger);
    }
    }
  }
};
using Bytes = std::vector<std::byte>;
uint32_t load(const Bytes &bytes, TensorDType type, size_t i) {
  uint32_t bits = 0;
  std::memcpy(&bits, &bytes[i * elementBytes(type)], elementBytes(type));
  return bits;
}
void programs(size_t number, uint32_t seed) {
  std::mutex mutex;
  std::set<TensorOp> seen;
  std::atomic<size_t> compared = 0;
  // Sums of more than one tree, which random shapes do not reach.
  const auto check = [&](const TensorProgram &p, uint32_t own) {
    std::mt19937 random(own);
    const auto fail = [&](const std::string &message) {
      throw std::runtime_error("program " + std::to_string(own) + ": " +
                               message + "\n" + p.dump());
    };
    for (auto tiny : {Tiny::Exact, Tiny::Never}) {
      Values values(tiny);
      std::vector<std::vector<ValueId>> arguments;
      const auto &inputs = p.arguments();
      for (size_t i = 0; i < inputs.size(); ++i) {
        auto &x = arguments.emplace_back();
        for (size_t k = 0; k < inputs[i].elementCount; ++k)
          x.push_back(values.input(uint32_t(i), uint32_t(k),
                                   element(p.argumentType(i))));
      }
      const auto results = equality::programValues(p, values, arguments);
      std::vector<ValueId> roots;
      for (const auto &r : results)
        roots.insert(roots.end(), r.begin(), r.end());
      for (int round = 0; round < 4; ++round) {
        std::vector<Bytes> in, out;
        for (size_t i = 0; i < inputs.size(); ++i) {
          const auto type = p.argumentType(i);
          auto &bytes =
              in.emplace_back(inputs[i].elementCount * elementBytes(type));
          for (size_t k = 0; k < inputs[i].elementCount; ++k) {
            auto bits = special(type, random);
            if (tiny == Tiny::Never || round == 0) // ordinary numbers
              bits = type == TensorDType::F32
                         ? 0x3e000000 + uint32_t(random() % 0x03000000)
                     : type == TensorDType::F16
                         ? 0x3000 + uint32_t(random() % 0x1800)
                         : uint32_t(random() % 100) - 50;
            std::memcpy(&bytes[k * elementBytes(type)], &bits,
                        elementBytes(type));
          }
        }
        std::vector<std::span<const std::byte>> from(in.begin(), in.end());
        for (auto id : p.results())
          out.emplace_back(tensorProgramElements(p.values()[id].shape) *
                           elementBytes(p.values()[id].dtype));
        std::vector<std::span<std::byte>> to(out.begin(), out.end());
        executeTensorProgramBytes(p, from, to);
        const auto evaluated = values.evaluate(
            roots,
            [&](uint32_t array, uint32_t i) {
              return load(in[array], p.argumentType(array), i);
            },
            round % 2);
        if (evaluated.hasUnknown)
          fail("an unknown value");
        if (tiny == Tiny::Never && !evaluated.ordinary)
          continue;
        for (size_t r = 0; r < results.size(); ++r) {
          const auto type = p.values()[p.results()[r]].dtype;
          for (size_t i = 0; i < results[r].size(); ++i) {
            const auto expected = load(out[r], type, i),
                       got = evaluated.bits[results[r][i]];
            ++compared;
            if (got != expected &&
                !(isNaN(type, got) && isNaN(type, expected))) {
              char text[80];
              std::snprintf(text, sizeof text,
                            "result %zu[%zu] is 0x%08x but its value 0x%08x", r,
                            i, expected, got);
              fail(text);
            }
          }
        }
      }
    }
  };
  parallel(number, [&](size_t i) {
    const auto own = seed + uint32_t(i);
    std::set<TensorOp> ops;
    const auto p = Programs(own).build(ops);
    check(p, own);
    const std::lock_guard lock(mutex);
    seen.insert(ops.begin(), ops.end());
  });
  // Every operation occurs.
  for (int op = 0; op <= int(TensorOp::Cast); ++op)
    require(number < 100 || seen.contains(TensorOp(op)),
            std::string("no program with ") + tensorOpName(TensorOp(op)));
  // Sums of several trees.
  for (auto type : {TensorDType::F32, TensorDType::F16, TensorDType::I32})
    for (int64_t length : {255, 256, 257, 600}) {
      const ShapedTensorArgumentSpec x{"x", size_t(2 * length), {2, length}};
      check(prepareTensorProgram("sum(x, axis=1)", {&x, 1}, type), 7);
    }
  std::cout << compared << " elements agree\n";
}

// The kernels of tensor programs.
struct Launch {
  std::string name, text;
  // The lengths of the buffers, then the parameters.
  std::vector<uint32_t> sizes;
  std::array<uint32_t, 3> groups;
};
ShapedTensorArgumentSpec argument(const std::string &name,
                                  std::vector<int64_t> shape,
                                  TensorDType type) {
  const auto count = tensorProgramElements(shape);
  return {name, count, std::move(shape), {}, type};
}
// The kernel has a buffer for each argument, and one for the result behind
// them.
equality::EqualityResult verify(const Launch &launch, const TensorProgram &p,
                                bool ignoreTiny = false) {
  const auto kernel = kernel::parseKernel(launch.text);
  const auto count = p.arguments().size();
  equality::EqualityCase c{p, launch.groups};
  c.parameters.assign(launch.sizes.begin() + count + 1, launch.sizes.end());
  for (size_t i = 0; i < count; ++i)
    c.arguments.push_back(i);
  c.results = {count};
  return equality::verifyKernelResult(kernel, c, {.ignoreTiny = ignoreTiny});
}
void prove(const Launch &launch, const TensorProgram &p,
           bool ignoreTiny = false) {
  const auto start = std::chrono::steady_clock::now();
  const auto result = verify(launch, p, ignoreTiny);
  const std::chrono::duration<double> time =
      std::chrono::steady_clock::now() - start;
  require(result.verdict == kernel::Verdict::Proven,
          launch.name + ": " + result.message + "\n" + p.dump() + launch.text);
  if (time.count() > 2)
    std::cout << launch.name << " took " << time.count() << " s" << std::endl;
}

struct MatmulCase {
  std::vector<int64_t> left, right;
  TensorDType leftType = TensorDType::F32, rightType = TensorDType::F32,
              type = TensorDType::F32;
};
TensorProgram program(const MatmulCase &c) {
  const std::array signature{argument("a", c.left, c.leftType),
                             argument("b", c.right, c.rightType)};
  TensorProgramBuilder b(signature);
  const bool half =
      c.leftType == TensorDType::F16 && c.rightType == TensorDType::F16;
  const auto type = half ? TensorDType::F16 : TensorDType::F32;
  // A cast after the matmul would round a second time.
  require(!half || c.type == type, "no program has this matmul");
  return b.build(b.cast(b.binary(TensorOp::Matmul, b.cast(b.input(0), type),
                                 b.cast(b.input(1), type)),
                        c.type));
}
Launch launch(const MatmulCase &c, const MatmulVariant &variant) {
  auto plan = makeMatmulPlan(c.left, c.right);
  plan.leftType = c.leftType, plan.rightType = c.rightType;
  plan.outputType = c.type;
  const auto program = exportMatmulMetal(plan, variant);
  require(program.shape.has_value(), "a matmul without a kernel form");
  Launch l{"matmul " + std::to_string(int(variant.kernel)) + " of " +
               std::to_string(plan.m) + "x" + std::to_string(plan.k) + "x" +
               std::to_string(plan.n),
           matmulKernelText(*program.shape),
           program.arguments,
           {uint32_t(plan.outputCount), 1, 1}};
  if (const auto grid = planMatmulGrid(program.variant, plan))
    l.groups = {uint32_t(grid->launch.groupsX), uint32_t(grid->launch.groupsY),
                uint32_t(grid->launch.groupsZ)};
  return l;
}
void builtinMatmuls(size_t part, size_t parts) {
  constexpr auto F32 = TensorDType::F32, F16 = TensorDType::F16;
  size_t proofs = 0;
  std::vector<MatmulCase> cases{
      {{1, 1}, {1, 1}},    {{3, 5}, {5, 2}},       {{17, 33}, {33, 9}},
      {{4, 40}, {40, 18}}, {{2, 3, 4}, {2, 4, 5}}, {{2, 1, 3, 4}, {3, 4, 2}}};
  const auto plain = cases;
  for (const auto &c : plain) {
    cases.push_back({c.left, c.right, F16, F16, F16});
    cases.push_back({c.left, c.right, F16, F32, F32});
    cases.push_back({c.left, c.right, F32, F16, F16});
  }
  for (size_t i = part; i < cases.size(); i += parts) {
    const auto &c = cases[i];
    const auto p = program(c);
    for (auto kernel : {MatmulKernel::Baseline, MatmulKernel::Tiled16})
      prove(launch(c, {kernel}), p), ++proofs;
    // This one omits steps where no number can be tiny, but for f16 none are.
    const bool half = c.leftType == F16 && c.rightType == F16;
    prove(launch(c, {MatmulKernel::Blocked}), p, !half), ++proofs;
  }
  std::cout << proofs << " matmuls are proven\n";
}
TensorDType typeOf(MetalElementType type) {
  return type == MetalElementType::F32   ? TensorDType::F32
         : type == MetalElementType::F16 ? TensorDType::F16
                                         : TensorDType::I32;
}
// All dispatches, of which the later ones take partial results.
void proveReduction(const std::vector<int64_t> &shape, int64_t axis,
                    Reduction kind, MetalElementType type) {
  const auto x = argument("x", shape, typeOf(type));
  TensorProgramBuilder b({&x, 1});
  const auto p =
      b.build(kind == Reduction::Sum       ? b.sum(b.input(0), axis)
              : kind == Reduction::Minimum ? b.minimum(b.input(0), axis)
                                           : b.maximum(b.input(0), axis));
  const auto metal = exportSumMetal(makeSumPlan(shape, axis, kind), type);
  const auto name = "reduction " + std::to_string(int(kind)) + " of " +
                    std::to_string(shape[axis]) + " along " +
                    std::to_string(axis);
  if (metal.dispatches.size() == 1) {
    const auto &d = metal.dispatches[0];
    prove({name,
           metal.kernels[d.kernel].text,
           d.arguments,
           {uint32_t(d.groups), 1, 1}},
          p);
    return;
  }
  Values values(Tiny::Exact);
  std::vector<ValueId> elements;
  for (size_t i = 0; i < x.elementCount; ++i)
    elements.push_back(values.input(0, uint32_t(i), element(typeOf(type))));
  const auto expected = equality::programValues(p, values, {{elements}})[0];
  for (const auto &d : metal.dispatches) {
    const auto k = kernel::parseKernel(metal.kernels[d.kernel].text);
    const std::array contents{elements, std::vector<ValueId>()};
    const auto sizes = std::span(d.arguments);
    elements = runKernelSymbolic(
        k, {sizes.first(2), sizes.subspan(2), {uint32_t(d.groups), 1, 1}},
        values, {.contents = contents})[1];
  }
  std::vector<ValueId> both(expected);
  both.insert(both.end(), elements.begin(), elements.end());
  both = values.canonical(both);
  require(std::equal(both.begin(), both.begin() + expected.size(),
                     both.begin() + expected.size(), both.end()),
          name + " is not proven");
}
void builtinReductions() {
  std::vector<std::function<void()>> tasks;
  for (auto type :
       {MetalElementType::F32, MetalElementType::F16, MetalElementType::I32})
    for (auto kind : {Reduction::Sum, Reduction::Minimum, Reduction::Maximum})
      for (int64_t length : {1, 2, 5, 8, 13, 64, 200, 256, 257, 600})
        for (int64_t axis : {0, 1, 2}) {
          // Later dispatches of extrema order partial results anew, and there
          // is no rule that this gives the integers of before.
          if (length > 256 && kind != Reduction::Sum)
            continue;
          std::vector<int64_t> shape{2, 1, 3};
          shape[size_t(axis)] = length;
          tasks.push_back([=] { proveReduction(shape, axis, kind, type); });
        }
  parallel(tasks.size(), [&](size_t i) { tasks[i](); });
  std::cout << tasks.size() << " reductions are proven\n";
}
void builtinMaps() {
  std::vector<std::function<void()>> tasks;
  constexpr std::array Types{TensorDType::F32, TensorDType::F16,
                             TensorDType::I32};
  const auto add = [&](const std::string &name,
                       const std::vector<ShapedTensorArgumentSpec> &signature,
                       auto operation) {
    tasks.push_back([=] {
      TensorProgramBuilder b(signature);
      const auto p = b.build(operation(b));
      const auto &nodes = p.values();
      const auto &n = nodes[p.result()];
      const auto count = tensorProgramElements(n.shape);
      ShapedMetalProgram metal;
      if (elementwiseOperation(n.op)) {
        const bool f32 = p.isHomogeneous(TensorDType::F32);
        const bool plain = f32 || p.isHomogeneous(TensorDType::I32);
        auto specs = signature;
        for (auto &s : specs) {
          s.shape = detail::programMapShape(s.shape);
          if (plain)
            s.dtype = {};
        }
        metal = prepareShapedMetal(detail::programMap(n), specs, f32);
      } else
        metal = detail::exportMovementMetal(nodes, n);
      auto map = metal.element.inputs.empty() ? MapKernel{metal.kernel, {}}
                                              : mapKernel(metal.element, count);
      if (n.op == TensorOp::Concatenate) {
        std::vector<size_t> widths;
        for (const auto &s : signature)
          widths.push_back(tensorProgramElements(s.shape) / size_t(n.shape[0]));
        map = concatenationKernel(n.dtype, widths, count);
      }
      prove({name, map.text, map.sizes, {uint32_t(count), 1, 1}}, p);
    });
  };
  for (auto type : Types) {
    const std::vector two{argument("x", {2, 3}, type),
                          argument("y", {3}, type)};
    for (auto op : {TensorOp::Add, TensorOp::Subtract, TensorOp::Multiply,
                    TensorOp::Divide, TensorOp::Minimum, TensorOp::Maximum,
                    TensorOp::Less, TensorOp::Equal})
      if (op != TensorOp::Divide || type != TensorDType::I32)
        add(tensorOpName(op), two,
            [=](auto &b) { return b.binary(op, b.input(0), b.input(1)); });
    if (type != TensorDType::I32)
      for (auto op : {TensorOp::SquareRoot, TensorOp::Exponential,
                      TensorOp::Logarithm, TensorOp::HyperbolicTangent})
        add(tensorOpName(op), {argument("x", {5}, type)},
            [=](auto &b) { return b.unary(op, b.input(0)); });
    auto three = two;
    three.push_back(argument("z", {2, 1}, type));
    add("select", three,
        [](auto &b) { return b.select(b.input(0), b.input(1), b.input(2)); });
    for (auto to : Types)
      if (to != type)
        add("cast", {argument("x", {4}, type)},
            [=](auto &b) { return b.cast(b.input(0), to); });
    add("slice", {argument("x", {3, 5}, type)},
        [](auto &b) { return b.slice(b.input(0), 1, 1, 4); });
    add("broadcast", {argument("x", {3, 1}, type)}, [](auto &b) {
      return b.broadcast(b.input(0), std::array<int64_t, 3>{2, 3, 4});
    });
    add("concat",
        {argument("x", {2, 3}, type), argument("y", {2, 1}, type),
         argument("z", {2, 4}, type)},
        [](auto &b) {
          return b.concatenate(std::array{b.input(0), b.input(1), b.input(2)},
                               1);
        });
  }
  parallel(tasks.size(), [&](size_t i) { tasks[i](); });
  std::cout << tasks.size() << " maps and movements are proven\n";
}
} // namespace
int main(int argc, char **argv) {
  try {
    const std::string part = argc > 1 ? argv[1] : "";
    const auto number = [&](int i, size_t otherwise) {
      return argc > i ? std::stoul(argv[i]) : otherwise;
    };
    if (part == "programs") // [COUNT [SEED]]
      programs(number(2, 400), uint32_t(number(3, 1)));
    else if (part == "matmuls")
      builtinMatmuls(number(2, 0), number(3, 1)); // [PART PARTS]
    else if (part == "maps") {
      builtinReductions();
      builtinMaps();
    } else
      throw std::invalid_argument("expected programs, matmuls or maps");
    std::cout << "Equality contracts passed: " << part << "\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << "\n";
    return 1;
  }
}
