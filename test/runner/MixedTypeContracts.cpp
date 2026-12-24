// Programs of several element types: random graphs against an interpreter that
// computes in double precision and rounds every node once, casts of all f16
// values and of f32 values around every rounding boundary, moved bits, indices
// of every type, gradients, device tensors and rejected graphs.
#include "src/tensor/ElementaryF32.h"
#include "src/tensor/Half.h"
#include "src/tensor/TensorProgramAPI.h"
#include "src/tensor/TensorProgramSession.h"
#include "test/runner/GraphInterpreter.h"
#include <bit>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
using namespace sconeml::tensor;
using namespace sconeml::test;
namespace {
constexpr auto I32 = TensorDType::I32, F32 = TensorDType::F32,
               F16 = TensorDType::F16;
using Bytes = std::vector<std::byte>;
using Values = std::vector<std::vector<double>>;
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
std::vector<TensorProgramRunOptions> targets() {
  std::vector<TensorProgramRunOptions> result{{}};
  if (residentTensorMetalIsAvailable()) {
    for (auto backend : {TensorProgramBackend::MetalMaterialized,
                         TensorProgramBackend::MetalResident,
                         TensorProgramBackend::MetalOptimized})
      result.push_back({backend});
    for (auto kernel : {MatmulKernel::Baseline, MatmulKernel::Tiled16})
      result.push_back({TensorProgramBackend::MetalOptimized, kernel});
  }
  return result;
}
// The element types as numbers. Every one of them fits in a double.
double rounded(double x, TensorDType type) {
  if (type == F16)
    return double(static_cast<_Float16>(x));
  if (type == F32)
    return float(x);
  return x != x ? 0 : std::trunc(std::clamp(x, -0x1p31, 0x1p31 - 1));
}
Bytes encode(std::span<const double> values, TensorDType type) {
  Bytes bytes(values.size() * elementBytes(type));
  for (size_t i = 0; i < values.size(); ++i) {
    const auto x = values[i];
    if (type == F16) {
      const auto half = static_cast<_Float16>(x);
      std::memcpy(&bytes[2 * i], &half, 2);
    } else if (type == F32) {
      const auto single = float(x);
      std::memcpy(&bytes[4 * i], &single, 4);
    } else {
      const auto integer = int32_t(x);
      std::memcpy(&bytes[4 * i], &integer, 4);
    }
  }
  return bytes;
}
std::vector<double> decode(const Bytes &bytes, TensorDType type) {
  std::vector<double> values(bytes.size() / elementBytes(type));
  for (size_t i = 0; i < values.size(); ++i)
    if (type == F16) {
      _Float16 half;
      std::memcpy(&half, &bytes[2 * i], 2);
      values[i] = half;
    } else if (type == F32) {
      float single;
      std::memcpy(&single, &bytes[4 * i], 4);
      values[i] = single;
    } else {
      int32_t integer;
      std::memcpy(&integer, &bytes[4 * i], 4);
      values[i] = integer;
    }
  return values;
}
std::vector<Bytes> run(const TensorProgram &p, const std::vector<Bytes> &inputs,
                       TensorProgramRunOptions options) {
  std::vector<std::span<const std::byte>> in(inputs.begin(), inputs.end());
  std::vector<Bytes> results;
  for (auto id : p.results()) {
    const auto &n = p.values()[id];
    results.emplace_back(count(n.shape) * elementBytes(n.dtype));
  }
  std::vector<std::span<std::byte>> out(results.begin(), results.end());
  executeTensorProgramBytes(p, in, out, options);
  return results;
}
// A sum as defined: chunks of 256 elements, each a tree of neighboring pairs.
double treeSum(std::vector<float> x) {
  do {
    std::vector<float> parts;
    for (size_t begin = 0; begin < x.size(); begin += 256) {
      std::vector<float> tree(256);
      for (size_t i = begin; i < std::min(begin + 256, x.size()); ++i)
        tree[i - begin] = x[i];
      for (; tree.size() > 1; tree.resize(tree.size() / 2))
        for (size_t i = 0; i < tree.size() / 2; ++i)
          tree[i] = tree[2 * i] + tree[2 * i + 1];
      parts.push_back(tree[0]);
    }
    x = parts;
  } while (x.size() > 1);
  return x[0];
}
// Rounds each node once. Sums, products and functions follow their definition
// in f32 before that, because the order and the approximation matter.
void finish(const TensorValue &n, std::vector<Dense<double> *> &operands,
            Dense<double> &r) {
  if (n.op == TensorOp::Input)
    return;
  const bool integer = n.dtype == I32;
  if (n.op == TensorOp::Multiply && integer)
    each(n.shape, [&](const Shape &c) {
      r.at(c) = int32_t(uint32_t(int32_t(operands[0]->read(c))) *
                        uint32_t(int32_t(operands[1]->read(c))));
    });
  if (n.op == TensorOp::Sum && !integer) {
    Dense<std::vector<float>> rows{
        n.shape, std::vector<std::vector<float>>(count(n.shape))};
    each(operands[0]->shape, [&](const Shape &from) {
      auto to = from;
      if (n.axis)
        to.erase(to.begin() + *n.axis);
      rows.at(n.axis ? to : Shape{}).push_back(float(operands[0]->at(from)));
    });
    for (size_t i = 0; i < r.values.size(); ++i)
      r.values[i] = rows.values[i].empty() ? 0 : treeSum(rows.values[i]);
  }
  if (n.op == TensorOp::Matmul)
    each(n.shape, [&](const Shape &c) {
      float total = 0;
      for (int64_t k = 0; k < operands[0]->shape.back(); ++k) {
        auto left = c, right = c;
        left.back() = k;
        right[c.size() - 2] = k;
        const float product =
            float(operands[0]->read(left)) * float(operands[1]->read(right));
        total = total + product;
      }
      r.at(c) = total;
    });
  if (n.op == TensorOp::ScatterAdd && !integer) {
    std::fill(r.values.begin(), r.values.end(), 0.0);
    const auto rank = operands[1]->shape.size();
    each(operands[0]->shape, [&](const Shape &c) {
      const auto begin = c.begin() + *n.axis;
      Shape to(c.begin(), begin);
      to.push_back(
          std::clamp<int64_t>(int64_t(operands[1]->at({begin, begin + rank})),
                              0, n.shape[*n.axis] - 1));
      to.insert(to.end(), begin + rank, c.end());
      r.at(to) = float(float(r.at(to)) + float(operands[0]->at(c)));
    });
  }
  auto function = [&](float (*f)(float)) {
    for (size_t i = 0; i < r.values.size(); ++i)
      r.values[i] = f(float(operands[0]->values[i]));
  };
  if (n.op == TensorOp::Exponential)
    function(elementary::elementary_exp);
  if (n.op == TensorOp::Logarithm)
    function(elementary::elementary_log);
  if (n.op == TensorOp::HyperbolicTangent)
    function(elementary::elementary_tanh);
  for (auto &x : r.values)
    x = integer && n.op != TensorOp::Cast ? double(int32_t(int64_t(x)))
                                          : rounded(x, n.dtype);
}
// Compares numbers, so zeros of either sign are equal.
void compare(const TensorProgram &p, const Values &inputs,
             std::span<const TensorProgramRunOptions> chosen) {
  const auto expected = interpret<double>(p, inputs, finish);
  std::vector<Bytes> bytes;
  for (size_t i = 0; i < inputs.size(); ++i)
    bytes.push_back(encode(inputs[i], p.argumentType(i)));
  for (const auto &options : chosen) {
    const auto results = run(p, bytes, options);
    for (size_t r = 0; r < results.size(); ++r) {
      const auto actual = decode(results[r], p.values()[p.results()[r]].dtype);
      for (size_t i = 0; i < actual.size(); ++i)
        require(actual[i] == expected[r].values[i],
                "backend " + std::to_string(int(options.backend)) + " kernel " +
                    std::to_string(int(options.kernel)) + " result " +
                    std::to_string(r) + " element " + std::to_string(i) + ": " +
                    std::to_string(actual[i]) + " is not " +
                    std::to_string(expected[r].values[i]) + "\n" + p.dump());
    }
  }
}
std::vector<double> numbers(size_t n, TensorDType type, std::mt19937 &random) {
  std::vector<double> values(n);
  for (auto &x : values) {
    x = double(random()) / 0x1p30 - 2;
    if (type == I32)
      x = std::trunc(x * 4);
    else if (random() % 8 == 0)
      x *= type == F16 ? 0x1p-20 : 0x1p-40; // f16 subnormals
    x = rounded(x, type);
  }
  return values;
}
struct Graph {
  TensorProgram program;
  Values inputs;
};
// Empty if a value of the graph is not finite.
std::optional<Graph> randomGraph(std::mt19937 &random) {
  const std::array types{I32, F32, F16};
  Shape shape(1 + random() % 4);
  for (auto &extent : shape)
    extent = std::array{1, 2, 3, 4, 5}[random() % 5];
  Shape part(shape.begin() + random() % shape.size(), shape.end());
  for (auto &extent : part)
    if (random() % 3 == 0)
      extent = 1;
  std::vector<ShapedTensorArgumentSpec> specs;
  Values inputs;
  for (const auto &s : {shape, part, shape, part}) {
    const auto type = specs.empty() ? F16 : types[random() % 3];
    specs.push_back(
        {std::string(1, char('a' + specs.size())), count(s), s, {}, type});
    inputs.push_back(numbers(count(s), type, random));
  }
  TensorProgramBuilder b(specs, types[random() % 3]);
  std::vector<size_t> values{0, 1, 2, 3};
  auto like = [&](size_t x) { // a value with the type of x
    return b.cast(values[random() % values.size()], b.dtype(x));
  };
  for (int steps = 0; steps < 12;) {
    const auto x =
        random() % 2 ? values.back() : values[random() % values.size()];
    const auto y = like(x);
    const auto type = b.dtype(x);
    const auto from = b.shape(x);
    const auto axis = int64_t(random() % std::max<size_t>(from.size(), 1));
    const auto one = b.constantBits(type == I32   ? 1u
                                    : type == F32 ? 0x3f800000u
                                                  : 0x3c00u,
                                    type);
    auto swapped = [&](size_t value) {
      Shape axes(b.shape(value).size());
      std::iota(axes.begin(), axes.end(), 0);
      if (axes.size() > 1)
        std::swap(axes[axes.size() - 1], axes[axes.size() - 2]);
      return b.transpose(value, axes);
    };
    size_t made;
    try {
      switch (random() % 17) {
      case 0:
      case 1:
      case 2:
        made = b.cast(x, types[random() % 3]);
        break;
      case 3:
      case 4:
        made = b.binary(std::array{TensorOp::Add, TensorOp::Subtract,
                                   TensorOp::Multiply, TensorOp::Minimum,
                                   TensorOp::Maximum}[random() % 5],
                        x, y);
        break;
      case 5:
        made = b.binary(
            TensorOp::Divide, x,
            b.binary(TensorOp::Add, one, b.binary(TensorOp::Multiply, y, y)));
        break;
      case 6:
        made = b.select(
            b.binary(random() % 2 ? TensorOp::Less : TensorOp::Equal, x, y), x,
            like(x));
        break;
      case 7:
        made =
            b.unary(TensorOp::SquareRoot, b.binary(TensorOp::Multiply, x, x));
        break;
      case 8:
        made = b.unary(TensorOp::Exponential,
                       b.unary(TensorOp::HyperbolicTangent, x));
        break;
      case 9:
        made = random() % 3   ? b.sum(x, axis)
               : random() % 2 ? b.minimum(x, axis)
                              : b.maximum(x, axis);
        break;
      case 10: {
        Shape axes(from.size());
        std::iota(axes.begin(), axes.end(), 0);
        std::shuffle(axes.begin(), axes.end(), random);
        made = b.transpose(x, axes);
        break;
      }
      case 11:
        made = b.reshape(x, Shape{-1});
        break;
      case 12: {
        if (from.empty())
          continue;
        const auto start = int64_t(random() % from[axis]);
        made = b.slice(x, axis, start,
                       start + 1 + int64_t(random() % (from[axis] - start)));
        break;
      }
      case 13:
        made = b.concatenate(std::array{x, y, x}, axis);
        break;
      case 14: // indices of any type
        made = b.gather(x, values[random() % values.size()], axis);
        break;
      case 15: {
        const auto rank = random() % (from.size() - axis + 1);
        const Shape some(from.begin() + axis, from.begin() + axis + rank);
        made = b.scatterAdd(
            x,
            b.reshape(b.range(int64_t(count(some)), types[random() % 3]), some),
            axis, 1 + int64_t(random() % 4));
        break;
      }
      case 16: {
        // Also of operands that are cast, which matmul reads in place.
        const auto left = b.cast(x, random() % 2 ? F32 : F16);
        made = b.binary(TensorOp::Matmul, left,
                        swapped(b.cast(random() % 2 ? x : y, b.dtype(left))));
        break;
      }
      }
    } catch (const std::invalid_argument &) {
      continue; // shapes or types that do not fit
    }
    if (count(b.shape(made)) > 2000)
      continue;
    values.push_back(made);
    ++steps;
  }
  std::vector<size_t> results{values.back()};
  while (random() % 3)
    results.push_back(values[random() % values.size()]);
  bool finite = true;
  auto p = b.build(results);
  interpret<double>(p, inputs, [&](auto &n, auto &operands, auto &r) {
    finish(n, operands, r);
    for (auto x : r.values)
      finite &= std::isfinite(x) && std::abs(x) < 1e9;
  });
  if (!finite)
    return std::nullopt;
  return Graph{std::move(p), std::move(inputs)};
}
template <class T> Bytes bytesOf(const std::vector<T> &values) {
  Bytes bytes(values.size() * sizeof(T));
  std::memcpy(bytes.data(), values.data(), bytes.size());
  return bytes;
}
template <class T> std::vector<T> valuesOf(const Bytes &bytes) {
  std::vector<T> values(bytes.size() / sizeof(T));
  std::memcpy(values.data(), bytes.data(), bytes.size());
  return values;
}
// All conversions that start or end at f16, and i32 around its limits.
void casts(std::span<const TensorProgramRunOptions> all) {
  std::vector<uint16_t> halves(65536);
  std::iota(halves.begin(), halves.end(), 0);
  std::vector<uint32_t> singles;
  for (uint32_t h = 0; h < 0x7c00; ++h) {
    // Each number, the middle to the next one, and the neighbors of both.
    const double a = std::bit_cast<_Float16>(uint16_t(h)),
                 next = h == 0x7bff ? 65536.0
                                    : std::bit_cast<_Float16>(uint16_t(h + 1));
    for (float x : {float(a), float((a + next) / 2)})
      for (int offset : {-1, 0, 1}) {
        const auto bits = std::bit_cast<uint32_t>(x) + uint32_t(offset);
        if (bits < 0x7f800000u) {
          singles.push_back(bits);
          singles.push_back(bits | 0x80000000u);
        }
      }
  }
  for (uint32_t bits : {0x7f800000u, 0xff800000u, 0x7fc00000u, 0xffc12345u,
                        0x7f800001u, 0x4effffffu, 0x4f000000u, 0xcf000000u,
                        0xcf000001u, 0x7f7fffffu, 0x00800000u, 0x00000001u})
    singles.push_back(bits);
  std::vector<int32_t> integers{
      INT32_MIN, INT32_MIN + 1, INT32_MAX, 16777217, -16777217,
      65519,     65520,         65521,     -65520,   2049,
      2051,      33554434,      33554435,  0,        -1};
  std::mt19937 random(9);
  for (int i = 0; i < 60000; ++i)
    integers.push_back(int32_t(random()) >> random() % 31);
  auto isNaN = [](float x) { return x != x; };
  auto toInteger = [](double x) { return int32_t(rounded(x, I32)); };
  auto program = [](size_t n, TensorDType from, const std::string &text) {
    const std::vector<ShapedTensorArgumentSpec> specs{
        {"a", n, {int64_t(n)}, {}, from}};
    return prepareTensorProgram(text, specs);
  };
  for (const auto &options : all) {
    const auto where = " on backend " + std::to_string(int(options.backend));
    auto p =
        program(65536, F16, "cast(a,f32), cast(a,i32), cast(cast(a,f32),f16)");
    auto r = run(p, {bytesOf(halves)}, options);
    const auto f = valuesOf<float>(r[0]);
    const auto i = valuesOf<int32_t>(r[1]);
    const auto h = valuesOf<uint16_t>(r[2]);
    for (uint32_t k = 0; k < 65536; ++k) {
      const float x = std::bit_cast<_Float16>(uint16_t(k));
      require(isNaN(x)
                  ? isNaN(f[k])
                  : std::bit_cast<uint32_t>(f[k]) == std::bit_cast<uint32_t>(x),
              "f16 to f32 of " + std::to_string(k) + where);
      require(i[k] == toInteger(x), "f16 to i32" + where);
      require(isNaN(x) ? isNaN(std::bit_cast<_Float16>(h[k])) : h[k] == k,
              "f16 to f32 and back" + where);
    }
    p = program(singles.size(), F32, "cast(a,f16), cast(a,i32)");
    r = run(p, {bytesOf(singles)}, options);
    const auto h2 = valuesOf<uint16_t>(r[0]);
    const auto i2 = valuesOf<int32_t>(r[1]);
    for (size_t k = 0; k < singles.size(); ++k) {
      const auto x = std::bit_cast<float>(singles[k]);
      const auto expected =
          std::bit_cast<uint16_t>(static_cast<_Float16>(double(x)));
      require(isNaN(x) ? isNaN(std::bit_cast<_Float16>(h2[k]))
                       : h2[k] == expected,
              "f32 to f16 of " + std::to_string(singles[k]) + where);
      require(i2[k] == toInteger(x),
              "f32 to i32 of " + std::to_string(singles[k]) + where);
    }
    // The second result goes through f16 between two f32 values.
    p = program(integers.size(), I32,
                "cast(a,f16), cast(cast(a,f16),f32), cast(a,f32)");
    r = run(p, {bytesOf(integers)}, options);
    const auto h3 = valuesOf<uint16_t>(r[0]);
    const auto f3 = valuesOf<float>(r[1]), f4 = valuesOf<float>(r[2]);
    for (size_t k = 0; k < integers.size(); ++k) {
      const auto half = static_cast<_Float16>(double(integers[k]));
      require(h3[k] == std::bit_cast<uint16_t>(half) && f3[k] == float(half) &&
                  f4[k] == float(integers[k]),
              "i32 to floats of " + std::to_string(integers[k]) + where);
    }
  }
}
// Correct rounding of every operation on f16 values, with infinities and NaNs.
void arithmetic(std::span<const TensorProgramRunOptions> all) {
  std::mt19937 random(4);
  std::vector<uint16_t> a(40000), b(a.size());
  for (size_t i = 0; i < a.size(); ++i) {
    a[i] = uint16_t(random());
    // Half of the pairs have similar magnitudes.
    b[i] = i % 2 ? uint16_t(random()) : uint16_t(a[i] ^ (random() & 0x83ffu));
  }
  const auto n = a.size();
  const std::vector<ShapedTensorArgumentSpec> specs{{"a", n, {int64_t(n)}},
                                                    {"b", n, {int64_t(n)}}};
  const auto p = prepareTensorProgram(
      "a+b, a-b, a*b, a/b, sqrt(a), min(a,b), max(a,b), a<b, a=b, "
      "if a then b else 1.5",
      specs, F16);
  for (const auto &options : all) {
    const auto r = run(p, {bytesOf(a), bytesOf(b)}, options);
    for (size_t i = 0; i < n; ++i) {
      const double x = std::bit_cast<_Float16>(a[i]),
                   y = std::bit_cast<_Float16>(b[i]);
      const bool nan = x != x || y != y;
      const double low = x == y ? (std::signbit(x) ? x : y) : std::min(x, y),
                   high = x == y ? (std::signbit(x) ? y : x) : std::max(x, y);
      const double expected[] = {x + y,
                                 x - y,
                                 x * y,
                                 x / y,
                                 x < 0 ? NAN : std::sqrt(x),
                                 nan ? NAN : low,
                                 nan ? NAN : high,
                                 double(x < y),
                                 double(x == y),
                                 x != 0 ? y : 1.5};
      for (size_t k = 0; k < std::size(expected); ++k) {
        uint16_t bits;
        std::memcpy(&bits, &r[k][2 * i], 2);
        const auto want = static_cast<_Float16>(expected[k]);
        require(want != want ? std::bit_cast<_Float16>(bits) !=
                                   std::bit_cast<_Float16>(bits)
                             : bits == std::bit_cast<uint16_t>(want),
                "f16 operation " + std::to_string(k) + " of " +
                    std::to_string(a[i]) + " and " + std::to_string(b[i]) +
                    " on backend " + std::to_string(int(options.backend)));
      }
    }
  }
}
// Movement keeps every bit, with odd element counts and all index types.
void movement(std::span<const TensorProgramRunOptions> all) {
  std::vector<uint16_t> a(105);
  std::mt19937 random(6);
  for (size_t i = 0; i < a.size(); ++i)
    a[i] = i < 6 ? std::array<uint16_t, 6>{0x7c01, 0xfdff, 1,
                                           0x8000, 0x7fff, 0xfc00}[i]
                 : uint16_t(random());
  const std::vector<ShapedTensorArgumentSpec> specs{
      {"a", 105, {3, 5, 7}, {}, F16},
      {"i", 3, {3}, {}, I32},
      {"h", 3, {3}, {}, F16},
      {"f", 3, {3}, {}, F32}};
  const std::vector<int32_t> i{-2, 2, 900};
  const std::vector<_Float16> h{-2, 2.5, 900};
  const std::vector<float> f{NAN, 2.9f, 1e30f};
  const std::vector<Bytes> inputs{bytesOf(a), bytesOf(i), bytesOf(h),
                                  bytesOf(f)};
  const auto p = prepareTensorProgram(
      "a, transpose(a,axes=[2,0,1]), slice(a,axis=1,start=1,stop=4), "
      "concat(a,a,axis=2), gather(a,i,axis=2), gather(a,h,axis=2), "
      "gather(a,f,axis=2), broadcast(slice(a,axis=0,start=2,stop=3),"
      "shape=[3,5,7]), gather(i,h,axis=0), "
      "transpose(transpose(broadcast(a,shape=[1,3,5,7])))",
      specs);
  auto at = [&](size_t x, size_t y, size_t z) {
    return a[(x * 5 + y) * 7 + z];
  };
  for (const auto &options : all) {
    const auto r = run(p, inputs, options);
    auto expect = [&](size_t result, Shape shape, auto element) {
      size_t index = 0;
      each(shape, [&](const Shape &c) {
        uint16_t bits;
        std::memcpy(&bits, &r[result][2 * index++], 2);
        require(bits == element(c),
                "moved f16 bits of result " + std::to_string(result) +
                    " on backend " + std::to_string(int(options.backend)));
      });
    };
    expect(0, {3, 5, 7}, [&](auto &c) { return at(c[0], c[1], c[2]); });
    expect(1, {7, 3, 5}, [&](auto &c) { return at(c[1], c[2], c[0]); });
    expect(2, {3, 3, 7}, [&](auto &c) { return at(c[0], c[1] + 1, c[2]); });
    expect(3, {3, 5, 14}, [&](auto &c) { return at(c[0], c[1], c[2] % 7); });
    for (size_t k : {4, 5, 6})
      expect(k, {3, 5, 3},
             [&](auto &c) { return at(c[0], c[1], c[2] * 3 - (c[2] == 1)); });
    expect(7, {3, 5, 7}, [&](auto &c) { return at(2, c[1], c[2]); });
    require(valuesOf<int32_t>(r[8]) == std::vector<int32_t>{-2, 900, 900},
            "i32 elements by f16 indices");
    expect(9, {1, 3, 5, 7}, [&](auto &c) { return at(c[1], c[2], c[3]); });
  }
}
// Long f16 sums keep f32 partial results over several dispatches.
void reductions(std::span<const TensorProgramRunOptions> all) {
  std::mt19937 random(8);
  for (const Shape &shape : {Shape{70001}, Shape{3, 700, 2}, Shape{5000, 9},
                             Shape{257, 1}, Shape{0, 3}, Shape{1}}) {
    const std::vector<ShapedTensorArgumentSpec> specs{
        {"a", count(shape), shape, {}, F16}};
    TensorProgramBuilder b(specs);
    std::vector<size_t> results;
    for (size_t axis = 0; axis < shape.size(); ++axis) {
      results.push_back(b.sum(0, int64_t(axis)));
      if (shape[axis])
        results.push_back(b.maximum(0, int64_t(axis)));
    }
    results.push_back(b.sum(0));
    // Maps that the reductions compute themselves, also of other types.
    const auto two = b.constantBits(0x4000, F16),
               three = b.constantBits(3, I32);
    const auto single = b.cast(0, F32),
               integer = b.cast(b.binary(TensorOp::Multiply, 0, two), I32);
    for (size_t axis = 0; axis < shape.size(); ++axis) {
      results.push_back(
          b.sum(b.binary(TensorOp::Multiply, 0, two), int64_t(axis)));
      results.push_back(
          b.sum(b.binary(TensorOp::Multiply, single, single), int64_t(axis)));
      results.push_back(
          b.sum(b.binary(TensorOp::Multiply, integer, three), int64_t(axis)));
      if (shape[axis]) {
        results.push_back(
            b.minimum(b.binary(TensorOp::Subtract, 0, two), int64_t(axis)));
        results.push_back(
            b.maximum(b.binary(TensorOp::Subtract, single, b.cast(two, F32)),
                      int64_t(axis)));
      }
    }
    results.push_back(b.sum(b.unary(TensorOp::HyperbolicTangent, single)));
    if (count(shape)) {
      results.push_back(b.minimum(0));
      results.push_back(b.sum(b.cast(0, F32)));
    }
    compare(b.build(results), {numbers(count(shape), F16, random)}, all);
  }
  // The partial sums exceed f16, the total does not.
  const std::vector<ShapedTensorArgumentSpec> specs{{"a", 600, {600}, {}, F16}};
  std::vector<double> large(600);
  for (size_t i = 0; i < 600; ++i)
    large[i] = i < 300 ? 60000 : -60000;
  compare(prepareTensorProgram("sum(a)", specs), {large}, all);
}
// Every kernel with every combination of operand types, and `Fast` within its
// error bound.
void products(std::span<const TensorProgramRunOptions> all) {
  std::mt19937 random(10);
  auto targets = std::vector(all.begin(), all.end());
  if (residentTensorMetalIsAvailable())
    targets.push_back(
        {TensorProgramBackend::MetalResident, MatmulKernel::Blocked});
  for (const auto &[m, k, n] : {std::array{1, 7, 5},
                                {9, 33, 17},
                                {40, 24, 8},
                                {35, 70, 66},
                                {8, 1, 8},
                                {3, 0, 2}}) {
    const std::vector<ShapedTensorArgumentSpec> specs{
        {"a", size_t(m * k), {m, k}, {}, F16},
        {"b", size_t(n * k), {n, k}, {}, F16},
        {"c", size_t(m * k), {m, k}, {}, F32},
        {"d", size_t(k * n), {k, n}, {}, F32}};
    const Values inputs{
        numbers(m * k, F16, random), numbers(n * k, F16, random),
        numbers(m * k, F32, random), numbers(k * n, F32, random)};
    const auto p = prepareTensorProgram(
        "matmul(a,transpose(b)), matmul(cast(a,f32),d), "
        "matmul(c,cast(transpose(b),f32)), matmul(c,transpose(cast(b,f32))), "
        "matmul(cast(a,f32),transpose(cast(b,f32)))",
        specs);
    compare(p, inputs, targets);
    if (!residentTensorMetalIsAvailable())
      continue;
    std::vector<Bytes> bytes;
    for (size_t i = 0; i < 4; ++i)
      bytes.push_back(encode(inputs[i], p.argumentType(i)));
    auto absolute = inputs;
    for (auto &values : absolute)
      for (auto &x : values)
        x = std::abs(x);
    const auto exact = interpret<double>(p, inputs),
               bound = interpret<double>(p, absolute);
    const auto results = run(
        p, bytes, {TensorProgramBackend::MetalOptimized, MatmulKernel::Fast});
    for (size_t r = 0; r < results.size(); ++r) {
      const auto type = p.values()[p.results()[r]].dtype;
      const auto actual = decode(results[r], type);
      for (size_t i = 0; i < actual.size(); ++i) {
        const auto x = exact[r].values[i];
        const auto half =
            type == F16 ? std::max(std::abs(x) * 0x1p-11, 0x1p-25) : 0;
        require(std::abs(actual[i] - x) <=
                    (k + 1) * 0x1p-24 * bound[r].values[i] * 1.01 + half,
                "fast matmul error of result " + std::to_string(r));
      }
    }
  }
}
// The memory and the kernels that optimized plans use.
void plans() {
  const std::vector<ShapedTensorArgumentSpec> specs{{"x", 6, {2, 3}, {}, F32},
                                                    {"w", 12, {3, 4}, {}, F16}};
  auto plan = [&](const std::string &text) {
    return optimizeTensorProgramResident(
        planTensorProgramResident(prepareTensorProgram(text, specs)));
  };
  const auto product = plan("matmul(x,cast(w,f32))");
  require(product.steps().size() == 1 &&
              product.requestedBytes() == 24 + 24 + 32,
          "matmul reads f16 operands in place");
  const auto map = plan("cast(cast(w,f32)*2+1,f16)");
  require(map.steps().size() == 1 && map.requestedBytes() == 24 + 4 + 4 + 24 &&
              map.fusions()[0].expression == "f16(f32(p0)*p1+p2)",
          "casts fuse with other maps: " + map.fusions()[0].expression);
}
void gradients(std::span<const TensorProgramRunOptions> all) {
  const std::vector<ShapedTensorArgumentSpec> specs{{"w", 4, {2, 2}, {}, F16},
                                                    {"i", 3, {3}, {}, I32},
                                                    {"x", 2, {2}, {}, F32}};
  TensorProgramBuilder b(specs);
  // sum((w[i] x)^2), with a step function that has no gradient.
  const auto rows = b.gather(0, 1, 0);
  const auto y = b.binary(TensorOp::Multiply, b.cast(rows, F32), 2);
  const auto step = b.cast(b.cast(y, I32), F32);
  const auto loss =
      b.sum(b.binary(TensorOp::Add, b.binary(TensorOp::Multiply, y, y), step));
  const auto g = b.gradients(loss, std::array<size_t, 2>{0, 2});
  require(b.dtype(g[0]) == F16 && b.dtype(g[1]) == F32, "types of gradients");
  const auto p = b.build(g);
  const Values inputs{{1, 2, 3, 4}, {0, 1, 1}, {2, 3}};
  const auto expected = interpret<double>(p, inputs, finish);
  // dw = 2 x^2 w per use of a row; dx = 2 x sum(w^2).
  require(expected[0].values == std::vector<double>{8, 36, 48, 144} &&
              expected[1].values == std::vector<double>{76, 216},
          "values of gradients");
  compare(p, inputs, all);
  rejects([&] { b.gradients(loss, std::array<size_t, 1>{1}); },
          "gradient by integers");
  rejects([&] { b.gradients(b.sum(1), std::array<size_t, 1>{0}); },
          "gradient of an integer");
}
void deviceTensors() {
  if (!residentTensorMetalIsAvailable())
    return;
  const std::vector<ShapedTensorArgumentSpec> specs{{"a", 5, {5}, {}, F16},
                                                    {"i", 3, {3}, {}, I32},
                                                    {"e", 0, {0, 3}, {}, F16}};
  const auto p = prepareTensorProgram(
      "gather(a+1h,i,axis=0), cast(a,i32), sum(e,axis=0), a, range(3,f16)",
      specs);
  const auto session = compileTensorProgramMetal(p);
  const std::vector<_Float16> a{1, 2, 3, 4, 5};
  const std::vector<int32_t> i{4, 0, 1};
  using sconeml::runtime::DeviceBuffer;
  DeviceBuffer in0(10), in1(12), in2(0), out0(6), out1(20), out2(6), out3(10),
      out4(6), wrong(12);
  in0.write(0, bytesOf(a));
  in1.write(0, bytesOf(i));
  // Old contents must not survive, also after the last whole word.
  out2.write(0, Bytes(6, std::byte{0xff}));
  DeviceBuffer *inputs[] = {&in0, &in1, &in2},
               *outputs[] = {&out0, &out1, &out2, &out3, &out4},
               *bad[] = {&wrong, &out1, &out2, &out3, &out4};
  session.launch(inputs, outputs);
  auto read = [](DeviceBuffer &b) {
    Bytes bytes(b.size());
    b.read(0, bytes);
    return bytes;
  };
  require(decode(read(out0), F16) == std::vector<double>{6, 2, 3} &&
              decode(read(out1), I32) == std::vector<double>{1, 2, 3, 4, 5} &&
              decode(read(out2), F16) == std::vector<double>{0, 0, 0} &&
              decode(read(out3), F16) == std::vector<double>{1, 2, 3, 4, 5} &&
              decode(read(out4), F16) == std::vector<double>{0, 1, 2},
          "device tensors of several types");
  rejects([&] { session.launch(inputs, bad); }, "f16 result size");
}
void syntax() {
  const std::vector<ShapedTensorArgumentSpec> specs{
      {"cast", 2, {2}, {}, F16}, {"i", 2, {2}, {}, I32}, {"x", 2, {2}}};
  const auto p = prepareTensorProgram("cast + cast(i , f16) * 1.5h", specs);
  require(p.values().back().dtype == F16 &&
              p.dump().find("constant : f16[] bits=15872") !=
                  std::string::npos &&
              p.dump().find("cast : f16[2] %1") != std::string::npos,
          "cast is still a name, and literals have types");
  require(prepareTensorProgram("cast(x,f32)", specs).result() == 2,
          "a cast to the same type is its operand");
  for (auto text :
       {"cast + x", "i + x", "i / i", "sqrt(i)", "x + 1l", "x + 1h", "cast(x)",
        "cast(x,f64)", "cast(x,f16) + 65520h", "matmul(cast,x)",
        "if i then x else x", "i + 1.5l", "concat(cast,x,axis=0)",
        "range(2049,f16)", "range(3,i64)", "x + 1hh"})
    rejects([&] { prepareTensorProgram(text, specs); }, text);
  require(
      tensorProgramElements(
          prepareTensorProgram("range(2048,f16)", specs).values()[3].shape) ==
          2048,
      "largest f16 range");
  // Imported nodes.
  auto import = [&](TensorValue node) {
    const std::vector<TensorValue> nodes{
        {TensorOp::Input, F16, {2}, {}, {}},
        {TensorOp::Input, I32, {2}, {}, {}, 0, 1},
        {TensorOp::Input, F32, {2}, {}, {}, 0, 2},
        std::move(node)};
    buildTensorProgram(specs, nodes, 3);
  };
  import({TensorOp::Cast, I32, {2}, {0}, {}});
  import({TensorOp::Constant, F16, {}, {}, {}, 1});
  import({TensorOp::Gather, F16, {2}, {0, 1}, 0});
  rejects([&] { import({TensorOp::Cast, F16, {2}, {0}, {}}); }, "useless cast");
  rejects([&] { import({TensorOp::Cast, I32, {2}, {0}, {}, 1}); },
          "cast literal");
  rejects([&] { import({TensorOp::Cast, I32, {3}, {0}, {}}); }, "cast shape");
  rejects([&] { import({TensorOp::Cast, I32, {2}, {0, 1}, {}}); },
          "cast arity");
  rejects([&] { import({TensorOp::Cast, TensorDType(3), {2}, {0}, {}}); },
          "unknown dtype");
  rejects([&] { import({TensorOp::Add, F32, {2}, {0, 0}, {}}); },
          "dtype of a sum");
  rejects([&] { import({TensorOp::Gather, I32, {2}, {0, 1}, 0}); },
          "dtype of indices");
  rejects([&] { import({TensorOp::Constant, F16, {}, {}, {}, 0x7c00}); },
          "infinite f16 constant");
  rejects([&] { import({TensorOp::Constant, F16, {}, {}, {}, 0x10000}); },
          "wide f16 constant");
  // Functions for one type reject other programs.
  const std::vector<ShapedTensorArgumentSpec> one{{"a", 1, {1}, {}, F16}};
  const std::vector<float> value{1};
  const std::vector<ShapedTensorF32Argument> args{{"a", value, {1}}};
  rejects(
      [&] { executeTensorProgramF32(prepareTensorProgram("a", one), args); },
      "f16 input of an f32 call");
  const auto cast = prepareTensorProgram(
      "cast(a,i32)", std::vector<ShapedTensorArgumentSpec>{{"a", 1, {1}}});
  rejects([&] { executeTensorProgramF32(cast, args); }, "i32 result");
}
} // namespace
int main(int argc, char **argv) {
  try {
    const bool strict =
        argc >= 2 && std::string_view(argv[1]) == "--require-metal";
    require(argc == 1 || (strict && (argc == 2 || argc == 4)),
            "mixed type contracts [--require-metal [SEED GRAPHS]]");
    const bool metal = residentTensorMetalIsAvailable();
    require(metal || !strict, "real Metal required");
    const auto all = targets();
    const std::span<const TensorProgramRunOptions> every(all);
    syntax();
    casts(every.first(metal ? 4 : 1));
    arithmetic(every.first(metal ? 4 : 1));
    movement(every.first(metal ? 4 : 1));
    reductions(every.first(metal ? 4 : 1));
    products(every);
    plans();
    gradients(every);
    deviceTensors();
    std::mt19937 random(argc == 4 ? std::stoul(argv[2]) : 34);
    const int graphs = argc == 4 ? std::stoi(argv[3]) : 60;
    for (int i = 0; i < graphs;)
      if (const auto graph = randomGraph(random)) {
        // Compiling the CPU stages dominates; sample it.
        compare(graph->program, graph->inputs,
                metal && i % 4 ? every.subspan(1) : every);
        ++i;
      }
    std::cout << "Mixed types: random graphs, casts, arithmetic, movement, "
                 "reductions, products, gradients and syntax passed; Metal="
              << metal << '\n';
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
