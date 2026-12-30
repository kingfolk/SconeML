// Kernels against tensor programs. `programs` compares the definitions of the
// operations that proofs use with the CPU backend on random programs. `builtin`
// proves that the kernels of tensor programs compute them, at some sizes.
// `mutations` changes them, and nothing wrong may be proven. `rows` does the
// same with steps to the greatest or least number of a row.
#include "src/equality/KernelEquality.h"
#include "src/equality/ProgramValues.h"
#include "src/equality/ValueProver.h"
#include "src/kernel/KernelArithmetic.h"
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
#include <cstdio>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <stdexcept>
#include <thread>
using namespace sconeml;
using namespace sconeml::tensor;
using kernel::Element;
using kernel::Op;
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

// A launch of a kernel, and the program that it must compute. The kernel has a
// buffer for each argument, and one for the result behind them.
struct Case {
  std::string name, text;
  // The lengths of the buffers, then the parameters.
  std::vector<uint32_t> sizes;
  std::array<uint32_t, 3> groups;
  TensorProgram program;
  bool ignoreTiny = false;
};
ShapedTensorArgumentSpec argument(const std::string &name,
                                  std::vector<int64_t> shape,
                                  TensorDType type) {
  const auto count = tensorProgramElements(shape);
  return {name, count, std::move(shape), {}, type};
}
equality::EqualityCase caseOf(const Case &c) {
  const auto count = c.program.arguments().size();
  equality::EqualityCase result{c.program, c.groups};
  result.parameters.assign(c.sizes.begin() + count + 1, c.sizes.end());
  for (size_t i = 0; i < count; ++i)
    result.arguments.push_back(i);
  result.results = {count};
  return result;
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
Case caseOf(const MatmulCase &c, MatmulKernel kernel) {
  auto plan = makeMatmulPlan(c.left, c.right);
  plan.leftType = c.leftType, plan.rightType = c.rightType;
  plan.outputType = c.type;
  const auto metal = exportMatmulMetal(plan, MatmulVariant{kernel});
  require(metal.shape.has_value(), "a matmul without a kernel form");
  // Blocked omits steps where it finds that no number can be tiny. Without
  // that, only products of two f16 numbers show this.
  const bool half =
      c.leftType == TensorDType::F16 && c.rightType == TensorDType::F16;
  Case result{"matmul " + std::to_string(int(kernel)) + " of " +
                  std::to_string(plan.m) + "x" + std::to_string(plan.k) + "x" +
                  std::to_string(plan.n),
              matmulKernelText(*metal.shape),
              metal.arguments,
              {uint32_t(plan.outputCount), 1, 1},
              program(c),
              kernel == MatmulKernel::Blocked && !half};
  if (const auto grid = planMatmulGrid(metal.variant, plan))
    result.groups = {uint32_t(grid->launch.groupsX),
                     uint32_t(grid->launch.groupsY),
                     uint32_t(grid->launch.groupsZ)};
  return result;
}
std::vector<Case> matmuls(bool small) {
  constexpr auto F32 = TensorDType::F32, F16 = TensorDType::F16;
  std::vector<MatmulCase> shapes{
      {{1, 1}, {1, 1}}, {{3, 5}, {5, 2}}, {{2, 1, 3, 4}, {3, 4, 2}}};
  if (!small)
    shapes.insert(
        shapes.end(),
        {{{17, 33}, {33, 9}}, {{4, 40}, {40, 18}}, {{2, 3, 4}, {2, 4, 5}}});
  std::vector<Case> result;
  for (const auto &[left, right, _1, _2, _3] : shapes)
    for (const auto &types : {std::array{F32, F32, F32},
                              {F16, F16, F16},
                              {F16, F32, F32},
                              {F32, F16, F16}})
      for (auto kernel : {MatmulKernel::Baseline, MatmulKernel::Tiled16,
                          MatmulKernel::Blocked})
        result.push_back(
            caseOf({left, right, types[0], types[1], types[2]}, kernel));
  return result;
}
TensorDType typeOf(MetalElementType type) {
  return type == MetalElementType::F32   ? TensorDType::F32
         : type == MetalElementType::F16 ? TensorDType::F16
                                         : TensorDType::I32;
}
constexpr std::array MetalTypes{MetalElementType::F32, MetalElementType::F16,
                                MetalElementType::I32};
TensorProgram reductionProgram(const std::vector<int64_t> &shape, int64_t axis,
                               Reduction kind, MetalElementType type) {
  const auto x = argument("x", shape, typeOf(type));
  TensorProgramBuilder b({&x, 1});
  return b.build(kind == Reduction::Sum       ? b.sum(b.input(0), axis)
                 : kind == Reduction::Minimum ? b.minimum(b.input(0), axis)
                                              : b.maximum(b.input(0), axis));
}
// Those of one dispatch.
std::vector<Case> reductions(std::initializer_list<int64_t> lengths) {
  std::vector<Case> result;
  for (auto type : MetalTypes)
    for (auto kind : {Reduction::Sum, Reduction::Minimum, Reduction::Maximum})
      for (auto length : lengths)
        for (int64_t axis : {0, 1, 2}) {
          std::vector<int64_t> shape{2, 1, 3};
          shape[size_t(axis)] = length;
          const auto metal =
              exportSumMetal(makeSumPlan(shape, axis, kind), type);
          require(metal.dispatches.size() == 1, "a reduction by parts");
          const auto &d = metal.dispatches[0];
          result.push_back({"reduction " + std::to_string(int(kind)) + " of " +
                                std::to_string(length) + " along " +
                                std::to_string(axis),
                            metal.kernels[d.kernel].text,
                            d.arguments,
                            {uint32_t(d.groups), 1, 1},
                            reductionProgram(shape, axis, kind, type)});
        }
  return result;
}
// Several dispatches, of which the later ones add partial sums.
void proveLongSum(int64_t length, int64_t axis, MetalElementType type) {
  std::vector<int64_t> shape{2, 1, 3};
  shape[size_t(axis)] = length;
  const auto metal =
      exportSumMetal(makeSumPlan(shape, axis, Reduction::Sum), type);
  Values values(Tiny::Exact);
  std::vector<ValueId> elements;
  for (size_t i = 0; i < tensorProgramElements(shape); ++i)
    elements.push_back(values.input(0, uint32_t(i), element(typeOf(type))));
  auto both = equality::programValues(
      reductionProgram(shape, axis, Reduction::Sum, type), values,
      {{elements}})[0];
  const auto count = both.size();
  for (const auto &d : metal.dispatches) {
    const auto k = kernel::parseKernel(metal.kernels[d.kernel].text);
    const std::array contents{elements, std::vector<ValueId>()};
    const auto sizes = std::span(d.arguments);
    elements = runKernelSymbolic(
        k, {sizes.first(2), sizes.subspan(2), {uint32_t(d.groups), 1, 1}},
        values, {.contents = contents})[1];
  }
  both.insert(both.end(), elements.begin(), elements.end());
  both = values.canonical(both);
  require(std::equal(both.begin(), both.begin() + count, both.begin() + count,
                     both.end()),
          "a sum of " + std::to_string(length) + " is not proven");
}
std::vector<Case> maps() {
  std::vector<Case> result;
  constexpr std::array Types{TensorDType::F32, TensorDType::F16,
                             TensorDType::I32};
  const auto add = [&](const std::string &name,
                       const std::vector<ShapedTensorArgumentSpec> &signature,
                       auto operation) {
    TensorProgramBuilder b(signature);
    auto p = b.build(operation(b));
    const auto &n = p.values()[p.result()];
    const auto count = tensorProgramElements(n.shape);
    MapKernel map;
    if (n.op == TensorOp::Concatenate) {
      std::vector<size_t> widths;
      for (const auto &s : signature)
        widths.push_back(tensorProgramElements(s.shape) / size_t(n.shape[0]));
      map = concatenationKernel(n.dtype, widths, count);
    } else if (elementwiseOperation(n.op)) {
      const bool f32 = p.isHomogeneous(TensorDType::F32),
                 plain = f32 || p.isHomogeneous(TensorDType::I32);
      auto specs = signature;
      for (auto &s : specs) {
        s.shape = detail::programMapShape(s.shape);
        if (plain)
          s.dtype = {};
      }
      map = mapKernel(
          prepareShapedMetal(detail::programMap(n), specs, f32).element, count);
    } else
      map =
          mapKernel(detail::exportMovementMetal(p.values(), n).element, count);
    result.push_back(
        {name, map.text, map.sizes, {uint32_t(count), 1, 1}, std::move(p)});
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
  return result;
}
void prove(const std::vector<Case> &cases, const std::string &what) {
  parallel(cases.size(), [&](size_t i) {
    const auto &c = cases[i];
    const auto result = equality::verifyKernelResult(
        kernel::parseKernel(c.text), caseOf(c), {.ignoreTiny = c.ignoreTiny});
    require(result.verdict == kernel::Verdict::Proven,
            c.name + ": " + result.message + "\n" + c.program.dump() + c.text);
  });
  std::cout << cases.size() << " " << what << " are proven" << std::endl;
}

// Wrong kernels.
using Contents = std::vector<Bytes>; // of each buffer
bool sameElement(TensorDType type, uint32_t a, uint32_t b) {
  const auto isNaN = [&](uint32_t x) {
    return type == TensorDType::F32   ? (x & 0x7fffffff) > 0x7f800000
           : type == TensorDType::F16 ? (x & 0x7fff) > 0x7c00
                                      : false;
  };
  return a == b || (isNaN(a) && isNaN(b));
}
// What the kernel and the program leave in the buffer of the result.
std::array<Bytes, 2> runBoth(const kernel::Kernel &k, const Case &c,
                             Contents contents) {
  std::vector<std::unique_ptr<sconeml::runtime::DeviceBuffer>> storage;
  std::vector<sconeml::runtime::DeviceBuffer *> buffers;
  for (const auto &x : contents) {
    storage.push_back(
        std::make_unique<sconeml::runtime::DeviceBuffer>(x.size()));
    storage.back()->write(0, x);
    buffers.push_back(storage.back().get());
  }
  const auto e = caseOf(c);
  runKernelCPU(k, {buffers, e.parameters, c.groups},
               {.reportRaces = false, .reportUndefined = false});
  std::vector<std::span<const std::byte>> inputs(contents.begin(),
                                                 contents.end() - 1);
  const std::array outputs{std::span<std::byte>(contents.back())};
  executeTensorProgramBytes(c.program, inputs, outputs);
  const auto bytes = storage.back()->contents();
  return {std::vector(bytes.begin(), bytes.end()), contents.back()};
}
// The first element that differs on one of many inputs, or -1.
long differs(const kernel::Kernel &k, const Case &c, uint32_t seed) {
  std::mt19937 random(seed);
  const auto &p = c.program;
  const auto type = p.values()[p.result()].dtype;
  for (int round = 0; round < 60; ++round) {
    Contents contents;
    for (size_t i = 0; i < p.arguments().size(); ++i) {
      const auto t = p.argumentType(i);
      auto &x = contents.emplace_back();
      for (size_t n = p.arguments()[i].elementCount; n; --n) {
        const uint32_t bits =
            // Ordinary numbers alone, or any.
            c.ignoreTiny || round % 3
                ? (t == TensorDType::I32 ? uint32_t(int32_t(random() % 19) - 9)
                   : t == TensorDType::F16
                       ? 0x3c00 + random() % 0x800 + (random() & 0x8000)
                       : 0x3f800000 + random() % 0x1000000 +
                             (random() & 0x80000000))
                : special(t, random);
        const auto *b = reinterpret_cast<const std::byte *>(&bits);
        x.insert(x.end(), b, b + elementBytes(t));
      }
    }
    contents.emplace_back(tensorProgramElements(p.values()[p.result()].shape) *
                              elementBytes(type),
                          std::byte{0x35});
    const auto [actual, expected] = runBoth(k, c, contents);
    for (size_t i = 0; i < actual.size() / elementBytes(type); ++i)
      if (!sameElement(type, load(actual, type, i), load(expected, type, i)))
        return long(i);
  }
  return -1;
}
// Runs the launch of a refutation and compares what it says.
void replay(const kernel::Kernel &k, const Case &c,
            const equality::EqualityResult::Difference &d) {
  Contents contents;
  for (size_t i = 0; i < k.bufferCount(); ++i)
    contents.emplace_back(d.launch.lengths[i] * k.arrays[i].type.bytes());
  for (const auto &x : d.launch.contents) {
    const auto type = k.arrays[x.buffer].type;
    std::memcpy(&contents[x.buffer].at(x.index * type.bytes() +
                                       x.component * type.componentBytes()),
                &x.bits, type.componentBytes());
  }
  const auto e = caseOf(c);
  require(d.launch.groups == c.groups && d.launch.parameters == e.parameters,
          "a refutation is about another launch");
  const auto [actual, expected] = runBoth(k, c, contents);
  const auto type = c.program.values()[c.program.result()].dtype;
  require(load(actual, type, d.index) == d.actual &&
              load(expected, type, d.index) == d.expected &&
              !sameElement(type, d.actual, d.expected),
          "a refutation does not show the difference");
}
// One change of the kernel, or nothing if it has no such place.
std::string mutate(std::string text, std::mt19937 &random) {
  static const std::vector<std::pair<std::string, std::string>> Changes{
      {"(add ", "(sub "}, {"(sub ", "(add "}, {"(add ", "(mul "},
      {"(mul ", "(add "}, {"(min ", "(max "}, {"(max ", "(min "},
      {"(lt ", "(le "},   {"(le ", "(lt "},   {"(and ", "(or "},
      {"(or ", "(and "},  {"(shl ", "(shr "}, {"(shr ", "(shl "},
      {"(eq ", "(ne "},   {"(div ", "(mul "}, {"(rem ", "(div "},
      {"(u32 ", ""},      {"(select ", ""},   {"(set ", ""}};
  const auto body = text.rfind("(requires ");
  const auto &[from, to] = Changes[random() % Changes.size()];
  std::vector<size_t> places;
  for (auto at = text.find('\n', body == text.npos ? 0 : body);
       (at = text.find(from, at)) != text.npos; ++at)
    places.push_back(at);
  if (places.empty())
    return {};
  const auto at = places[random() % places.size()];
  if (!to.empty())
    return text.replace(at, from.size(), to);
  const auto end = [&](size_t at) { // of the expression there
    size_t depth = 0;
    do
      depth += text[at] == '(' ? 1 : text[at] == ')' ? -1 : 0;
    while (++at < text.size() &&
           (depth || (text[at] != ' ' && text[at] != ')')));
    return at;
  };
  if (from == "(set ")
    return text.erase(at, end(at) - at);
  if (from == "(u32 ") {
    const auto number = at + from.size(), close = text.find(')', number);
    const auto old = std::stoul(text.substr(number, close - number));
    return text.replace(
        number, close - number,
        std::to_string(random() % 2 || !old ? old + 1 : old - 1));
  }
  // The other choice.
  const auto a = end(at + from.size()) + 1, b = end(a) + 1, last = end(b);
  return text.substr(0, a) + text.substr(b, last - b) + " " +
         text.substr(a, b - 1 - a) + text.substr(last);
}
void mutations(size_t count, uint32_t seed) {
  auto cases = matmuls(true);
  for (auto &list : {reductions({5, 8, 64}), maps()})
    cases.insert(cases.end(), list.begin(), list.end());
  std::atomic<size_t> refuted = 0, rejected = 0, open = 0, equal = 0,
                      missed = 0;
  parallel(count, [&](size_t i) {
    const auto own = seed + uint32_t(i);
    std::mt19937 random(own);
    const auto &c = cases[random() % cases.size()];
    std::string text;
    std::optional<kernel::Kernel> k;
    while (!k) {
      text = mutate(c.text, random);
      try {
        if (!text.empty())
          k = kernel::parseKernel(text);
      } catch (const kernel::KernelError &) {
      }
    }
    const auto result = equality::verifyKernelResult(
        *k, caseOf(c), {.timeoutMs = 500, .ignoreTiny = c.ignoreTiny});
    const auto fail = [&](const std::string &message) {
      throw std::runtime_error("mutation " + std::to_string(own) + " of " +
                               c.name + ": " + message + "\n" +
                               c.program.dump() + text);
    };
    if (result.difference) {
      replay(*k, c, *result.difference);
      ++refuted;
    } else if (result.verdict == kernel::Verdict::Refuted)
      ++rejected;
    else {
      long at = -1;
      try {
        at = differs(*k, c, own);
      } catch (const kernel::KernelFault &) {
        at = -2;
      }
      if (result.verdict == kernel::Verdict::Proven && at != -1)
        fail("proven, but element " + std::to_string(at) + " is wrong");
      ++(result.verdict == kernel::Verdict::Proven ? equal : open);
      missed += at >= 0;
    }
  });
  std::cout << refuted << " wrong kernels are refuted, " << rejected
            << " reject their launch, " << equal << " are still right, and "
            << open << " stay open" << std::endl;
}

// What the solver must and must not find equal.
void pairs() {
  Values v(Tiny::Exact);
  const auto F32 = Element::F32, U32 = Element::U32, I32 = Element::I32;
  const auto x = v.input(0, 0, F32), y = v.input(0, 1, F32),
             n = v.input(1, 0, U32), m = v.input(1, 1, U32);
  const auto op = [&](Op o, Element e, ValueId a, ValueId b = 0) {
    return v.apply(o, e, e, a, b);
  };
  const auto word = [&](uint32_t bits) { return v.constant(bits); };
  struct Pair {
    const char *name;
    ValueId a, b;
    Element element;
    bool equal;
  };
  const auto flushed = v.flush(x), sum = v.add(F32, x, y);
  const auto isNaN =
      v.less(U32, word(0x7f800000), op(Op::And, U32, x, word(0x7fffffff)));
  std::vector<Pair> known{
      {"two inputs", v.apply(Op::Exponential, F32, F32, x),
       v.apply(Op::Exponential, F32, F32, y), F32, false},
      {"two functions", v.apply(Op::Exponential, F32, F32, x),
       v.apply(Op::Logarithm, F32, F32, x), F32, false},
      {"swapped operands", op(Op::Divide, F32, x, y), op(Op::Divide, F32, y, x),
       F32, false},
      {"zeros of either sign", flushed, v.positive(x), F32, false},
      {"zeros that a comparison does not tell apart", v.less(F32, flushed, y),
       v.less(F32, v.positive(x), y), U32, true},
      {"a device that does not flush", v.less(F32, x, word(0)),
       v.less(F32, flushed, word(0)), U32, false},
      {"a device that flushes", v.less(F32, x, word(0)),
       op(Op::And, U32, v.less(U32, word(0x80000000), x),
          v.less(U32, x, word(0xff800001))),
       U32, false},
      {"numbers with a sign", v.less(I32, n, m), v.less(U32, n, m), U32, false},
      {"a sum that no device flushes twice", v.flush(sum),
       v.select(v.less(U32, op(Op::And, U32, sum, word(0x7fffffff)),
                       word(0x00800000)),
                op(Op::And, U32, sum, word(0x80000000)), sum),
       F32, true},
      {"NaNs", v.select(isNaN, word(0xffc00001), word(0)),
       v.select(isNaN, word(0x7fc00000), word(0)), F32, true},
      {"NaNs as integers", v.select(isNaN, word(0xffc00001), word(0)),
       v.select(isNaN, word(0x7fc00000), word(0)), U32, false},
      {"a NaN and a number", v.select(isNaN, word(0x7fc00000), word(0)),
       word(0), F32, false},
      {"distribution", op(Op::Multiply, U32, n, op(Op::Add, U32, m, word(3))),
       op(Op::Add, U32, op(Op::Multiply, U32, n, m),
          op(Op::Multiply, U32, n, word(3))),
       U32, true},
      {"a remainder", op(Op::Remainder, U32, n, word(8)),
       op(Op::And, U32, n, word(7)), U32, true},
      {"a wrong remainder", op(Op::Remainder, I32, n, word(8)),
       op(Op::And, U32, n, word(7)), U32, false},
  };
  // An f16 number as f32, for each kind of number.
  const auto half = v.input(2, 0, Element::F16);
  for (uint32_t bits :
       {0u,      0x8000u, 1u,      2u,      3u,      0x8005u, 0x00ffu, 0x0100u,
        0x01ffu, 0x0200u, 0x03ffu, 0x83ffu, 0x0400u, 0x8401u, 0x3c00u, 0x3555u,
        0xc500u, 0x7bffu, 0xfbffu, 0x7c00u, 0xfc00u, 0x7c01u, 0x7e00u, 0xffffu})
    for (uint32_t change : {0u, 0x2000u}) {
      const auto isThis =
          v.apply(Op::Equal, U32, Element::Bool, half, word(bits));
      const auto wide = v.convert(Element::F16, F32, word(bits));
      const bool isNaN = (bits & 0x7fff) > 0x7c00;
      known.push_back(
          {"an f16 number as f32",
           v.select(isThis, v.convert(Element::F16, F32, half), x),
           v.select(isThis, op(Op::Xor, U32, wide, word(change)), x), F32,
           isNaN || !change});
    }
  std::vector<equality::ValuePair> questions;
  for (const auto &k : known)
    questions.push_back({k.a, k.b, k.element});
  const auto proven = equality::proveEqual(v, questions, 20000);
  for (size_t i = 0; i < known.size(); ++i)
    require(proven[i] == known[i].equal,
            std::string("the solver is wrong about ") + known[i].name);
}
// Rows whose greatest or least number is computed in steps, which are written
// in many ways. What is proven must hold for random numbers, and every right
// way must be proven.
class Rows {
public:
  explicit Rows(uint32_t seed)
      : random(seed), v(seed % 2 ? Tiny::Exact : Tiny::Never),
        type(pick(4) ? Element::F32 : Element::F16), maximum(pick(2)) {}
  // Whether the pair was proven, and whether it should be. The time is for each
  // question about what may be right.
  std::pair<bool, bool> check(uint32_t timeoutMs) {
    const auto size = 1 + pick(pick(2) ? 4 : 40);
    std::vector<ValueId> program, row;
    const bool products = type == Element::F32 && !pick(4);
    for (uint32_t i = 0; i < size; ++i) {
      auto x = v.input(0, i, type);
      if (products)
        x = v.apply(Op::Multiply, type, type, x, v.input(1, i, type));
      program.push_back(x), row.push_back(x);
    }
    ValueId key = 0;
    for (auto x : program) {
      const auto own = equality::orderKey(v, type, x, maximum);
      key = key ? v.apply(maximum ? Op::Maximum : Op::Minimum, Element::I32,
                          Element::I32, key, own)
                : own;
    }
    way = {pick(4), pick(5), pick(3), pick(2), 0, uint32_t(random())};
    if (pick(2)) // one mistake
      way.mistake = 1 + pick(8);
    // Kernels flush what may be subnormal, unless this is their mistake.
    const auto flush = [&](ValueId x) {
      return type == Element::F16 || way.mistake == 7 ? x : v.flush(x);
    };
    for (auto &x : row)
      x = flush(x);
    if (way.mistake == 8 && size > 1)
      row.erase(row.begin() + pick(size));
    ValueId result = row[0];
    if (pick(2)) // from the number that never counts
      result = step(constant(way.mistake == 6 ? 0
                             : maximum        ? Low
                                              : High),
                    result);
    if (pick(3))
      for (size_t i = 1; i < row.size(); ++i)
        result = pick(2) && !way.mistake ? step(row[i], result)
                                         : step(result, row[i]);
    else { // as a tree
      row[0] = result;
      while (row.size() > 1) {
        std::vector<ValueId> next;
        for (size_t i = 0; i < row.size(); i += 2)
          next.push_back(i + 1 < row.size() ? step(row[i], row[i + 1])
                                            : row[i]);
        row = std::move(next);
      }
      result = row[0];
    }
    equality::ValuePair pair{equality::fromOrderKey(v, type, key, maximum),
                             result, type};
    // Something that both do with it.
    const auto use = pick(4);
    const auto both = [&](auto f) { pair.a = f(pair.a), pair.b = f(pair.b); };
    if (use == 1)
      both([&](ValueId x) {
        return v.apply(Op::Add, type, type, x, v.input(1, 50, type));
      });
    else if (use == 2) { // which tells NaNs apart
      both([&](ValueId x) {
        return v.apply(Op::Xor, Element::U32, Element::U32, x, v.constant(5));
      });
      pair.element = Element::U32;
    }
    // Long searches are only for what may be right.
    const bool differs = !isSame(pair, 40);
    const auto open = equality::proveInSteps(v, {pair}, trials(random()),
                                             differs ? 300 : timeoutMs);
    const bool proven = !open[0];
    if (!proven)
      last = *open[0];
    require(!proven || (!differs && isSame(pair, way.mistake ? 4000 : 400)),
            "a proof is wrong for a row of " + std::to_string(size) +
                " with mistake " + std::to_string(way.mistake));
    return {proven, !way.mistake && use != 2};
  }

  // For a failure.
  std::string text() const {
    std::string result = type == Element::F16 ? "f16" : "f32";
    for (auto x : {way.nan, way.order, way.tie, way.joined})
      result += " " + std::to_string(x);
    const auto names = [](uint32_t array, uint32_t i) {
      return (array ? "y" : "x") + std::to_string(i);
    };
    return result + (maximum ? ", greatest: " : ", least: ") +
           v.text(last.a, names) + " and " + v.text(last.b, names, 5);
  }

private:
  static constexpr uint32_t Sign = 0x80000000, High = 0x7f800000,
                            Low = 0xff800000;
  std::mt19937 random;
  Values v;
  const Element type;
  const bool maximum;
  struct Way {
    uint32_t nan, order, tie, joined, mistake, any;
  } way{};
  equality::OpenPart last{};
  uint32_t pick(uint32_t n) { return uint32_t(random() % n); }
  ValueId constant(uint32_t f32) {
    return v.convert(Element::F32, type, v.constant(f32));
  }
  ValueId u32(Op op, ValueId a, ValueId b) {
    return v.apply(op, Element::U32, Element::U32, a, b);
  }
  ValueId is(Op op, Element e, ValueId a, ValueId b) {
    return v.apply(op, e, Element::Bool, a, b);
  }
  ValueId no(ValueId x) {
    return v.apply(Op::Not, Element::Bool, Element::Bool, x);
  }
  ValueId isNaN(ValueId x) {
    const bool half = type == Element::F16;
    // The solver does not know what conversions make of bits.
    const auto wide = v.convert(type, Element::F32, x);
    const auto size = u32(Op::And, wide, v.constant(0x7fffffff));
    switch (way.nan) {
    case 0:
      return is(Op::NotEqual, type, x, x);
    case 1:
      return no(is(Op::Equal, type, x, x));
    case 2:
      return is(Op::Less, Element::U32, v.constant(High), size);
    default:
      return half ? is(Op::NotEqual, type, x, x)
                  : no(is(Op::LessEqual, Element::I32, size, v.constant(High)));
    }
  }
  // Whether y is the better number, and the same for equal ones.
  ValueId better(ValueId x, ValueId y) {
    if (!maximum)
      std::swap(x, y);
    return is(Op::Less, type, x, y);
  }
  ValueId step(ValueId x, ValueId y) {
    auto nan = constant(0x7fc00000);
    const auto choose = [&](ValueId c, ValueId a, ValueId b) {
      return v.select(c, a, b);
    };
    const bool least = maximum != (way.mistake == 1);
    // Of equal numbers, those with different signs are zeros.
    const auto negative = [&](ValueId z) {
      const auto wide = v.convert(type, Element::F32, z);
      return is(Op::Less, Element::I32, wide, v.constant(0));
    };
    auto tie = way.mistake == 2 ? x
               : way.tie ? u32(least ? Op::And : Op::Or, x, y)
                         : choose(negative(x), least ? y : x, least ? x : y);
    ValueId r;
    switch (way.order) {
    case 0:
      r = choose(better(x, y), y, choose(better(y, x), x, tie));
      break;
    case 1:
      r = choose(better(y, x), x, choose(better(x, y), y, tie));
      break;
    case 2:
      r = choose(is(Op::Equal, type, x, y), tie, choose(better(x, y), y, x));
      break;
    case 3:
      r = choose(no(is(Op::Equal, type, x, y)), choose(better(y, x), x, y),
                 tie);
      break;
    default:
      r = choose(is(Op::LessEqual, type, maximum ? y : x, maximum ? x : y),
                 choose(better(y, x), x, tie), y);
      if (!maximum)
        r = choose(better(x, y), y, choose(better(y, x), x, tie));
    }
    if (way.mistake == 3) { // one number does not count
      static constexpr std::array<uint32_t, 5> Lost{0x40400000, 0x3f800000,
                                                    High, 0, Low};
      r = choose(is(Op::Equal, Element::U32, y, constant(Lost[way.any % 5])), x,
                 r);
    }
    if (way.mistake == 4)
      return choose(isNaN(way.any % 2 ? x : y), nan, r);
    if (way.mistake == 5)
      nan = constant(High);
    // A NaN may also be passed on.
    return way.joined ? choose(v.apply(Op::Or, Element::Bool, Element::Bool,
                                       isNaN(x), isNaN(y)),
                               nan, r)
                      : choose(isNaN(x), way.tie == 1 && !way.mistake ? x : nan,
                               choose(isNaN(y), nan, r));
  }
  uint32_t number(std::mt19937 &random) const {
    static constexpr std::array<uint32_t, 15> Special{
        0,          Sign,       High,       Low,        0x7fc00000,
        0xffc00001, 0x7f800001, 0x3f800000, 0xbf800000, 0x40400000,
        0x00800000, 1,          0x807fffff, 0x7f7fffff, 0xff7fffff};
    const auto any = uint32_t(random());
    const auto bits = any % 4 ? Special[any / 4 % Special.size()]
                              : 0x3f000000 + any % 0x02000000 + (any & Sign);
    return type == Element::F32 ? bits
           : any % 4            ? kernel::arithmetic::halfBits(
                                      double(kernel::arithmetic::real(Element::F32, bits)))
                                : any >> 8 & 0xffff;
  }
  // Rarely any NaN, or rows are nothing else.
  equality::Trial trial(uint32_t seed) const {
    auto numbers = std::make_shared<std::vector<uint32_t>>();
    std::mt19937 own(seed);
    const auto few = own() % 3;
    for (int i = 0; i < 128; ++i) {
      auto x = number(own);
      while (few && isNaNBits(x) && own() % 8)
        x = number(own);
      if (few == 2 && own() % 4) // a row with equal numbers
        x = i ? numbers->front() ^ (own() % 2 ? 0 : signOf()) : x;
      numbers->push_back(x);
    }
    return [numbers](uint32_t array, uint32_t i) {
      return numbers->at(array * 64 + i);
    };
  }
  uint32_t signOf() const { return type == Element::F16 ? 0x8000 : Sign; }
  bool isNaNBits(uint32_t x) const {
    return type == Element::F16 ? (x & 0x7fff) > 0x7c00
                                : (x & 0x7fffffff) > High;
  }
  equality::Trials trials(uint32_t seed) const {
    return [this, seed](size_t i) { return trial(seed + uint32_t(i)); };
  }
  bool isSame(const equality::ValuePair &pair, uint32_t count) {
    const std::array roots{pair.a, pair.b};
    for (uint32_t i = 0; i < count; ++i) {
      const auto e = v.evaluate(roots, trial(random()), i % 2);
      if (v.tiny() == Tiny::Never && !e.ordinary)
        continue;
      const auto a = e.bits[pair.a], b = e.bits[pair.b];
      if (a != b &&
          (pair.element == Element::U32 || !isNaNBits(a) || !isNaNBits(b)))
        return false;
    }
    return true;
  }
};
void rows(size_t count, uint32_t seed) {
  std::atomic<size_t> proven = 0, changed = 0;
  std::mutex mutex;
  std::set<uint32_t> missed;
  parallel(count, [&](size_t i) {
    Rows rows(seed + uint32_t(i));
    const auto [is, should] = rows.check(3000);
    proven += is, changed += is && !should;
    if (should && !is) {
      const std::lock_guard lock(mutex);
      missed.insert(seed + uint32_t(i));
    }
  });
  // The limits of z3 are real time, of which many rows at once get little on a
  // busy computer. So a right row fails only if it is not proven by itself.
  for (const auto own : missed) {
    Rows rows(own);
    const bool is = rows.check(60000).first;
    require(is, "a right row is not proven, of seed " + std::to_string(own) +
                    ": " + rows.text());
  }
  std::cout << proven + missed.size() << " of " << count << " rows proven, "
            << changed << " of them in spite of a change, " << missed.size()
            << " only by themselves\n";
}
// Small kernels that differ in one respect.
void known() {
  pairs();
  using kernel::Verdict;
  const auto x = argument("x", {4}, TensorDType::I32);
  const auto check = [&](const std::string &name, Verdict verdict,
                         const std::string &body, auto operation,
                         const std::string &group = "4 1 1") {
    TensorProgramBuilder b({&x, 1});
    const auto p = b.build(operation(b, b.input(0)));
    const Case c{name,
                 "(kernel k (group " + group +
                     ")\n(input x i32) (output y i32) (shared s i32 4)\n" +
                     body + ")",
                 {4, 4},
                 {1, 1, 1},
                 p};
    const auto k = kernel::parseKernel(c.text);
    const auto result = equality::verifyKernelResult(k, caseOf(c));
    require(result.verdict == verdict,
            name + " has another verdict: " + result.message + "\n" + c.text);
    if (result.difference)
      replay(k, c, *result.difference);
  };
  const auto same = [](auto &, size_t x) { return x; };
  const auto total = [](auto &b, size_t x) {
    return b.broadcast(b.sum(x, 0), std::array<int64_t, 1>{4});
  };
  const std::string copy = "(store y (local_index) (load x (local_index)))";
  check("a copy", Verdict::Proven, copy, same);
  // The interpreter has 32 lanes, but devices may have others.
  check("a kernel for less than 32 lanes", Verdict::Refuted,
        "(if (lt (lane_count) (u32 32)) (then " + copy + "))", same);
  check("a kernel for more than one lane", Verdict::Unproven,
        "(if (lt (u32 1) (lane_count)) (then " + copy + "))", same);
  const auto loop = [](const std::string &last) {
    return "(for i (u32 0) " + last + " (store y i (load x i)))";
  };
  check("a loop for all lane counts", Verdict::Proven,
        loop("(sub (mul (div (u32 128) (lane_count)) (lane_count)) (u32 125))"),
        same, "1 1 1");
  check("a loop for less than 64 lanes", Verdict::Unproven,
        loop("(select (lt (lane_count) (u32 64)) (u32 3) (u32 2))"), same,
        "1 1 1");
  // The order of atomic operations is free, but not that of their result.
  const std::string add =
      "(let old (atomic_add s (u32 0) (load x (local_index))))";
  check("an atomic sum", Verdict::Proven,
        "(if (eq (local_index) (u32 0)) (then (store s (u32 0) (i32 0))))"
        "(barrier)" +
            add + "(barrier)(store y (local_index) (load s (u32 0)))",
        total);
  check("the old numbers of an atomic sum", Verdict::Unproven,
        "(if (eq (local_index) (u32 0)) (then (store s (u32 0) (i32 0))))"
        "(barrier)(let old (atomic_add s (u32 0) (i32 1)))"
        "(store y (local_index) old)",
        [](auto &b, size_t x) {
          return b.binary(TensorOp::Add,
                          b.binary(TensorOp::Multiply, x,
                                   b.constantBits(0, TensorDType::I32)),
                          b.range(4, TensorDType::I32));
        });
  check("a second atomic operation after a store", Verdict::Proven,
        "(if (eq (local_index) (u32 0)) (then (store s (u32 0) (i32 0))))"
        "(barrier)" +
            add +
            "(barrier)"
            "(if (eq (local_index) (u32 0)) (then (store s (u32 0) (i32 "
            "-2147483648))))(barrier)"
            "(let last (atomic_max s (u32 0) (load x (local_index))))(barrier)"
            "(store y (local_index) (load s (u32 0)))",
        [](auto &b, size_t x) {
          return b.broadcast(b.maximum(x, 0), std::array<int64_t, 1>{4});
        });
  check("two kinds of atomic operations", Verdict::Unproven,
        "(if (eq (local_index) (u32 0)) (then (store s (u32 0) (i32 0))))"
        "(barrier)(let a (atomic_add s (u32 0) (i32 1)))"
        "(let b (atomic_max s (u32 0) (i32 2)))(barrier)"
        "(store y (local_index) (add (mul (i32 0) (load x (u32 0))) (i32 4)))"
        "(if (eq (load s (u32 0)) (i32 9)) (then (store y (local_index) (i32 "
        "1))))",
        [](auto &b, size_t x) {
          return b.binary(TensorOp::Add,
                          b.binary(TensorOp::Multiply, x,
                                   b.constantBits(0, TensorDType::I32)),
                          b.constantBits(4, TensorDType::I32));
        });
  // A result may not depend on what its buffer held before.
  check("an element that is not written", Verdict::Refuted,
        "(if (lt (u32 0) (local_index)) (then " + copy + "))", same);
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
    else if (part == "known")
      known();
    else if (part == "rows") // [COUNT [SEED]]
      rows(number(2, 120), uint32_t(number(3, 1)));
    else if (part == "builtin") {
      prove(matmuls(false), "matmuls");
      prove(reductions({1, 2, 5, 8, 13, 64, 200, 256}), "reductions");
      prove(maps(), "maps and movements");
      parallel(18, [](size_t i) {
        proveLongSum(i / 9 ? 600 : 257, int64_t(i % 3), MetalTypes[i / 3 % 3]);
      });
    } else if (part == "mutations") // [COUNT [SEED]]
      mutations(number(2, 600), uint32_t(number(3, 1)));
    else
      throw std::invalid_argument(
          "expected known, rows, programs, builtin or mutations");
    std::cout << "Equality contracts passed: " << part << "\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << "\n";
    return 1;
  }
}
