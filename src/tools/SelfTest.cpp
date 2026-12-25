#include "src/tools/SelfTest.h"
#include "src/kernel/KernelRuntime.h"
#include "src/tensor/Half.h"
#include "src/tensor/MatmulTuning.h"
#include "src/tensor/TensorProgramResidentMetal.h"
#include "src/tensor/TensorProgramSession.h"
#include "llvm/Support/Format.h"
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#ifdef __APPLE__
#include <sys/sysctl.h>
#else
#include <sys/utsname.h>
#endif
using namespace sconeml::tensor;
using sconeml::runtime::DeviceBuffer;
namespace sconeml::tools {
namespace {
constexpr auto F32 = TensorDType::F32, F16 = TensorDType::F16,
               I32 = TensorDType::I32;
using Bytes = std::vector<std::byte>;
using Shape = std::vector<int64_t>;

// The data are the same on every machine, so nothing here may depend on the
// standard library, such as its distributions.
class Random {
  uint64_t state;

public:
  explicit Random(const std::string &seed) : state(0x5c0e1e57) {
    for (unsigned char c : seed)
      state = (state ^ c) * 0x100000001b3;
  }
  uint32_t operator()() { // splitmix64
    uint64_t z = state += 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) * 0x94d049bb133111eb;
    return uint32_t((z ^ (z >> 31)) >> 32);
  }
  // Of either sign, with a magnitude from 2^low to 2^high.
  uint32_t f32(int low, int high) {
    const uint32_t sign = (*this)() & 0x80000000u,
                   mantissa = (*this)() & 0x7fffffu,
                   exponent = 127 + low + (*this)() % uint32_t(high - low);
    return sign | exponent << 23 | mantissa;
  }
};
enum class Data {
  Any,        // all bit patterns
  Usual,      // magnitudes from 1/16 to 16
  Wide,       // magnitudes from 2^-12 to 2^7, for elementary functions
  Tiny,       // products of these are near the smallest f32
  TinyRows,   // rows of 40 with few nonzero numbers, every fifth row tiny
  Left,       // with Right, all pairs of special values
  Right,      //
  Count,      // 0, 1, 2 and so on, as bits
  Boundaries, // f32 around each point where rounding to f16 changes
  Index       // -2 to 9
};
const std::array<uint32_t, 40> &specialF32() {
  static const std::array<uint32_t, 40> values = [] {
    // Zero, subnormal numbers, the smallest normal ones, numbers whose product
    // is about as small, numbers around 1, large ones, infinity and NaN.
    constexpr std::array<uint32_t, 20> positive{
        0x00000000, 0x00000001, 0x007fffff, 0x00800000, 0x00800001,
        0x00ffffff, 0x1f800000, 0x1fffffff, 0x20000000, 0x3dcccccd,
        0x3f7fffff, 0x3f800000, 0x3f800001, 0x40000000, 0x40400000,
        0x4b7fffff, 0x5f800000, 0x7f7fffff, 0x7f800000, 0x7fc00000};
    std::array<uint32_t, 40> both;
    for (size_t i = 0; i < 20; ++i) {
      both[2 * i] = positive[i];
      both[2 * i + 1] = positive[i] | 0x80000000u;
    }
    return both;
  }();
  return values;
}
constexpr int64_t Pairs = 40 * 40;
uint32_t element(Data data, TensorDType type, size_t i, Random &random) {
  uint32_t bits = 0;
  switch (data) {
  case Data::Any:
    return random();
  case Data::Count:
    return uint32_t(i);
  case Data::Index:
    return uint32_t(int32_t(random() % 12) - 2);
  case Data::Boundaries:
    return std::bit_cast<uint32_t>(widenHalf(uint16_t(i / 3))) + 0xfff +
           uint32_t(i % 3);
  case Data::Usual:
    bits = random.f32(-4, 4);
    break;
  case Data::Wide:
    bits = random.f32(-12, 7);
    break;
  case Data::Tiny:
    bits = random.f32(-72, -54);
    break;
  case Data::TinyRows:
    // Sums of so few products are often tiny themselves.
    bits = i / 40 % 5 == 3 ? random.f32(-126, -123) : random.f32(-1, 1);
    if (random() % 12)
      bits = 0;
    break;
  case Data::Left:
    bits = specialF32()[i / 40 % 40];
    break;
  case Data::Right:
    bits = specialF32()[i % 40];
    break;
  }
  return type == F16 ? roundHalf(std::bit_cast<float>(bits)) : bits;
}
Bytes fill(Data data, TensorDType type, size_t count, const std::string &seed) {
  Random random(seed);
  const size_t size = elementBytes(type);
  Bytes bytes(count * size);
  for (size_t i = 0; i < count; ++i) {
    const uint32_t bits = element(data, type, i, random);
    std::memcpy(&bytes[i * size], &bits, size);
  }
  return bytes;
}

struct Input {
  const char *name;
  TensorDType type;
  Shape shape;
  Data data;
};
struct Program {
  const char *name, *source;
  TensorDType type;
  std::vector<Input> inputs;
  uint64_t digest; // of the results
};

// The sign and payload of NaNs are not defined, so all become one.
void joinNaNs(std::span<std::byte> bytes, TensorDType type) {
  if (type == I32)
    return;
  const size_t size = elementBytes(type);
  const uint32_t infinity = type == F16 ? 0x7c00 : 0x7f800000,
                 magnitude = type == F16 ? 0x7fff : 0x7fffffff,
                 nan = type == F16 ? 0x7e00 : 0x7fc00000;
  for (size_t i = 0; i < bytes.size(); i += size) {
    uint32_t bits = 0;
    std::memcpy(&bits, &bytes[i], size);
    if ((bits & magnitude) > infinity)
      std::memcpy(&bytes[i], &nan, size);
  }
}
uint64_t digest(const std::vector<Bytes> &results) { // FNV-1a
  uint64_t hash = 0xcbf29ce484222325;
  for (const auto &bytes : results)
    for (auto byte : bytes)
      hash = (hash ^ uint64_t(byte)) * 0x100000001b3;
  return hash;
}
std::string hex(uint64_t value, int digits) {
  std::string text = "0x" + std::string(digits, '0');
  for (int i = 0; i < digits; ++i)
    text[digits + 1 - i] = "0123456789abcdef"[value >> (4 * i) & 15];
  return text;
}
std::string number(const std::byte *at, TensorDType type) {
  uint32_t bits = 0;
  std::memcpy(&bits, at, elementBytes(type));
  if (type == I32)
    return std::to_string(int32_t(bits));
  const double value =
      type == F16 ? widenHalf(uint16_t(bits)) : std::bit_cast<float>(bits);
  std::array<char, 40> text;
  std::snprintf(text.data(), text.size(), "%.9g", value);
  return hex(bits, type == F16 ? 4 : 8) + " (" + text.data() + ")";
}

class SelfTest {
  llvm::raw_ostream &out;
  const SelfTestObserver &observer;
  std::vector<std::string> problems; // of the current group
  size_t failed = 0;

public:
  const bool metal = residentTensorMetalIsAvailable();
  size_t programs = 0;

  SelfTest(llvm::raw_ostream &out, const SelfTestObserver &observer)
      : out(out), observer(observer) {}
  bool passed() const { return failed == 0; }
  void problem(const std::string &text) { problems.push_back(text); }
  // Runs something that must not fail.
  void attempt(const std::string &where, const std::function<void()> &run) {
    try {
      run();
    } catch (const std::exception &error) {
      problem(where + ": " + error.what());
    }
  }
  void observe(const std::string &program, const std::string &target,
               std::vector<Bytes> &results) const {
    if (observer)
      for (auto &bytes : results)
        observer(program, target, bytes);
  }
  // One line, and below it what is wrong. `run` returns a remark.
  void group(const char *name, const std::function<std::string()> &run) {
    out << llvm::left_justify(name, 26);
    out.flush();
    std::string remark;
    attempt("stopped", [&] { remark = run(); });
    out << (problems.empty() ? "ok" : "WRONG")
        << (remark.empty() ? "" : "  " + remark) << '\n';
    constexpr size_t Shown = 8;
    for (size_t i = 0; i < std::min(problems.size(), Shown); ++i)
      out << "  " << problems[i] << '\n';
    if (problems.size() > Shown)
      out << "  and " << problems.size() - Shown << " more\n";
    out.flush();
    failed += !problems.empty();
    problems.clear();
  }

  using Run = std::function<std::vector<Bytes>()>;
  struct Target {
    std::string name;
    Run run;
  };
  // Compares the reference with its digest and the targets with the reference.
  void compare(const std::string &name, uint64_t expected, const Run &reference,
               const std::string &referenceName,
               const std::vector<TensorDType> &types,
               const std::vector<Target> &targets) {
    ++programs;
    auto results = [&](const std::string &target, const Run &run) {
      auto all = run();
      observe(name, target, all);
      for (size_t r = 0; r < all.size(); ++r)
        joinNaNs(all[r], types[r]);
      return all;
    };
    std::vector<Bytes> right;
    attempt(name + " on the " + referenceName,
            [&] { right = results(referenceName, reference); });
    const bool known = digest(right) == expected;
    if (!known && !right.empty())
      problem(name + " on the " + referenceName + ": the digest is " +
              hex(digest(right), 16) + ", expected " + hex(expected, 16));
    for (const auto &target : targets)
      attempt(name + " with " + target.name, [&] {
        const auto actual = results(target.name, target.run);
        const auto where = name + " with " + target.name;
        if (known)
          differences(where, actual, right, types);
        else if (digest(actual) != expected)
          problem(where + ": the digest is " + hex(digest(actual), 16));
      });
  }
  void differences(const std::string &where, const std::vector<Bytes> &actual,
                   const std::vector<Bytes> &right,
                   const std::vector<TensorDType> &types) {
    for (size_t r = 0; r < right.size(); ++r) {
      const size_t size = elementBytes(types[r]),
                   count = right[r].size() / size;
      size_t wrong = 0, first = 0;
      for (size_t i = count; i-- > 0;)
        if (std::memcmp(&actual[r][i * size], &right[r][i * size], size)) {
          ++wrong;
          first = i;
        }
      if (wrong)
        problem(where + ": result " + std::to_string(r) + " has " +
                std::to_string(wrong) + " wrong of " + std::to_string(count) +
                " numbers, first [" + std::to_string(first) +
                "] = " + number(&actual[r][first * size], types[r]) +
                ", expected " + number(&right[r][first * size], types[r]));
    }
  }
};

// Tensor programs, on all backends.
struct Prepared {
  TensorProgram program;
  std::vector<Bytes> data;
  std::vector<std::span<const std::byte>> inputs;
  std::vector<TensorDType> types; // of the results
};
Prepared prepare(const Program &p) {
  std::vector<ShapedTensorArgumentSpec> signature;
  for (const auto &input : p.inputs)
    signature.push_back({input.name,
                         tensorProgramElements(input.shape),
                         input.shape,
                         {},
                         input.type});
  Prepared result{
      prepareTensorProgram(p.source, signature, p.type), {}, {}, {}};
  for (size_t i = 0; i < p.inputs.size(); ++i)
    result.data.push_back(fill(p.inputs[i].data, p.inputs[i].type,
                               signature[i].elementCount,
                               std::string(p.name) + p.inputs[i].name));
  result.inputs.assign(result.data.begin(), result.data.end());
  for (auto id : result.program.results())
    result.types.push_back(result.program.values()[id].dtype);
  return result;
}
std::vector<Bytes> storage(const TensorProgram &p) {
  std::vector<Bytes> results;
  for (auto id : p.results()) {
    const auto &n = p.values()[id];
    results.emplace_back(tensorProgramElements(n.shape) *
                         elementBytes(n.dtype));
  }
  return results;
}
SelfTest::Run on(const Prepared &p, TensorProgramRunOptions options) {
  return [&p, options] {
    auto results = storage(p.program);
    const std::vector<std::span<std::byte>> outputs(results.begin(),
                                                    results.end());
    executeTensorProgramBytes(p.program, p.inputs, outputs, options);
    return results;
  };
}
// With this implementation of every matmul.
SelfTest::Run onVariant(const Prepared &p, MatmulVariant variant) {
  return [&p, variant] {
    auto plan = planTensorProgramResident(p.program);
    detail::selectMatmulVariants(plan,
                                 [&](const MatmulPlan &) { return variant; });
    auto results = storage(p.program);
    const std::vector<std::span<std::byte>> outputs(results.begin(),
                                                    results.end());
    const std::vector<detail::MetalByteInput> inputs(p.inputs.begin(),
                                                     p.inputs.end());
    detail::executeResidentTensorMetal(plan, inputs, outputs, nullptr);
    return results;
  };
}
void check(SelfTest &test, const Program &p, bool variants = false) {
  test.attempt(p.name, [&] {
    const auto prepared = prepare(p);
    std::vector<SelfTest::Target> targets;
    if (test.metal) {
      using enum TensorProgramBackend;
      targets = {{"backend metal", on(prepared, {MetalMaterialized})},
                 {"backend resident", on(prepared, {MetalResident})},
                 {"backend optimized", on(prepared, {MetalOptimized})}};
      if (variants) {
        targets.push_back(
            {"kernel baseline", onVariant(prepared, {MatmulKernel::Baseline})});
        for (const auto &c : detail::matmulCandidates())
          targets.push_back({std::string("kernel ") + c.name,
                             onVariant(prepared, c.variant)});
      }
    }
    test.compare(p.name, p.digest, on(prepared, {}), "CPU", prepared.types,
                 targets);
  });
}

const std::vector<Program> &elementwise() {
  static const std::vector<Program> programs{
      {"f32 arithmetic of special values",
       "x+y, x-y, x*y, x/y, min(x,y), max(x,y), -x",
       F32,
       {{"x", F32, {Pairs}, Data::Left}, {"y", F32, {Pairs}, Data::Right}},
       0x952047c68e28ed15},
      {"f32 comparison of special values",
       "x<y, x<=y, x=y, x<>y, if x then x else y, if x<y then y else x",
       F32,
       {{"x", F32, {Pairs}, Data::Left}, {"y", F32, {Pairs}, Data::Right}},
       0x55102c54aeeaacad},
      {"f32 arithmetic of any numbers",
       "x+y, x-y, x*y, x/y, min(x,y), max(x,y), x<y",
       F32,
       {{"x", F32, {131072}, Data::Any}, {"y", F32, {131072}, Data::Any}},
       0x2e3de4660e9e428d},
      {"f32 arithmetic of similar numbers",
       "x+y, x-y, x*y, x/y, x*y+x, (x+y)*(x-y)",
       F32,
       {{"x", F32, {131072}, Data::Usual}, {"y", F32, {131072}, Data::Usual}},
       0x2d2f9c900d4fe70e},
      {"f32 products of tiny numbers",
       "x*y, x*y+y, x*y-x*x, x/(1/y)",
       F32,
       {{"x", F32, {131072}, Data::Tiny}, {"y", F32, {131072}, Data::Tiny}},
       0xdb45cb591f87cf4f},
      {"f16 arithmetic",
       "x+y, x-y, x*y, x/y, min(x,y), max(x,y), x<y, if x=y then x else y",
       F16,
       {{"x", F16, {65536}, Data::Any}, {"y", F16, {65536}, Data::Any}},
       0x5b3778c7643dd723},
      {"i32 arithmetic",
       "x+y, x-y, x*y, min(x,y), max(x,y), x<y, x=y, if x<y then x else y",
       I32,
       {{"x", I32, {65536}, Data::Any}, {"y", I32, {65536}, Data::Any}},
       0x9d1f8cc3a29050fe},
      {"casts of f16",
       "cast(x,f32), cast(x,i32)",
       F16,
       {{"x", F16, {65536}, Data::Count}},
       0xd83f60929d37aba9},
      {"casts of f32",
       "cast(x,f16), cast(x,i32), cast(y,f16), cast(y,i32)",
       F32,
       {{"x", F32, {3 * 65536}, Data::Boundaries},
        {"y", F32, {65536}, Data::Any}},
       0x240b7e4db8d3c3e2},
      {"casts of i32",
       "cast(x,f32), cast(x,f16)",
       I32,
       {{"x", I32, {65536}, Data::Any}},
       0x3ea0e4359c5584e0},
      {"broadcast and fused maps",
       "let a = x*y + transpose(z,axes=[1,0,2]) in "
       "let b = if a<y then a-x else min(a,y) in "
       "b/(a*a+1), a*b, sum(b*a,axis=2)",
       F32,
       {{"x", F32, {17, 1, 33}, Data::Usual},
        {"y", F32, {5, 1}, Data::Usual},
        {"z", F32, {5, 17, 33}, Data::Usual}},
       0x9f69a594abd0b715}};
  return programs;
}
const std::vector<Program> &elementary() {
  static const std::vector<Program> programs{
      {"f32 functions of usual numbers",
       "sqrt(x), exp(x), log(x), tanh(x), sqrt(x*x), log(x*x)",
       F32,
       {{"x", F32, {131072}, Data::Wide}},
       0x9eb35049e01f02d5},
      {"f32 functions of any numbers",
       "sqrt(x), exp(x), log(x), tanh(x)",
       F32,
       {{"x", F32, {131072}, Data::Any}},
       0x132b37b4f1a62353},
      {"f32 functions of special values",
       "sqrt(x), exp(x), log(x), tanh(x)",
       F32,
       {{"x", F32, {40}, Data::Right}},
       0xf0084e6db8e95959},
      {"f16 functions of all numbers",
       "sqrt(x), exp(x), log(x), tanh(x)",
       F16,
       {{"x", F16, {65536}, Data::Count}},
       0xd32484974cf19e68}};
  return programs;
}
const std::vector<Program> &reductions() {
  static const std::vector<Program> programs{
      {"f32 reductions of long rows",
       "sum(x,axis=1), min(x,axis=1), max(x,axis=1), sum(x), sum(x*x,axis=1)",
       F32,
       {{"x", F32, {5, 30011}, Data::Usual}},
       0xbf36f0803adbc92c},
      {"f32 reductions of columns",
       "sum(x,axis=0), min(x,axis=0), max(x,axis=0), sum(x,axis=1)",
       F32,
       {{"x", F32, {1037, 129}, Data::Usual}},
       0xd3fa89184ec90d22},
      {"f32 reductions of many short rows",
       "sum(x,axis=1), min(x,axis=1), max(x,axis=1), sum(x*y,axis=1)",
       F32,
       {{"x", F32, {4096, 37}, Data::Usual}, {"y", F32, {37}, Data::Usual}},
       0x11f4ea9cdc5d910c},
      {"f32 reductions of tiny numbers",
       "sum(x*y,axis=1), sum(x*y), max(x*y,axis=0)",
       F32,
       {{"x", F32, {300, 301}, Data::Tiny}, {"y", F32, {300, 301}, Data::Tiny}},
       0xcc1adf164eac5f7f},
      {"f32 reductions of special values",
       "sum(x,axis=1), min(x,axis=1), max(x,axis=1), sum(x*y,axis=0)",
       F32,
       {{"x", F32, {800, 2}, Data::Right}, {"y", F32, {800, 2}, Data::Left}},
       0x7b9d7347f7d4bc95},
      {"f16 reductions",
       "sum(x,axis=1), min(x,axis=0), max(x,axis=1), sum(x), sum(x,axis=0)",
       F16,
       {{"x", F16, {33, 2053}, Data::Usual}},
       0x14f6fa6a7a13edcd},
      {"i32 reductions",
       "sum(x,axis=1), min(x,axis=2), max(x,axis=0), sum(x), max(x)",
       I32,
       {{"x", I32, {13, 257, 31}, Data::Any}},
       0xcdf5a3f4323b83b6}};
  return programs;
}
const std::vector<Program> &movements() {
  static const std::vector<Program> programs{
      {"f32 movements",
       "transpose(x,axes=[2,0,1]), slice(x,axis=1,start=3,stop=9), "
       "concat(x,y,axis=1), broadcast(slice(y,axis=1,start=0,stop=1),"
       "shape=[2,12,7,21]), reshape(transpose(y),shape=[-1,6])",
       F32,
       {{"x", F32, {12, 10, 21}, Data::Any},
        {"y", F32, {12, 7, 21}, Data::Any}},
       0x19a7d3343cfe92ef},
      {"movements by index",
       "gather(x,i,axis=1), scatter_add(y,i,axis=1,size=9), "
       "gather(h,i,axis=0), scatter_add(j,i,axis=0,size=8), range(1000)",
       F32,
       {{"x", F32, {12, 8, 21}, Data::Any},
        {"y", F32, {12, 300, 21}, Data::Usual},
        {"h", F16, {7, 5}, Data::Any},
        {"j", I32, {300, 3}, Data::Any},
        {"i", I32, {300}, Data::Index}},
       0x2fbf87688c7bf40e}};
  return programs;
}
const std::vector<Program> &matmuls() {
  static const std::vector<Program> programs{
      {"f32 1x1x1",
       "matmul(a,b)",
       F32,
       {{"a", F32, {1, 1}, Data::Usual}, {"b", F32, {1, 1}, Data::Usual}},
       0x2757c43c98d1e69e},
      {"f32 5x3x7",
       "matmul(a,b)",
       F32,
       {{"a", F32, {5, 3}, Data::Usual}, {"b", F32, {3, 7}, Data::Usual}},
       0x587253c8886bc697},
      {"f32 33x65x31",
       "matmul(a,b)",
       F32,
       {{"a", F32, {33, 65}, Data::Usual}, {"b", F32, {65, 31}, Data::Usual}},
       0xad705a4320b54d6b},
      {"f32 1x700x515",
       "matmul(a,b)",
       F32,
       {{"a", F32, {1, 700}, Data::Usual}, {"b", F32, {700, 515}, Data::Usual}},
       0x05b87beb523ba8be},
      {"f32 259x300x261",
       "matmul(a,b)",
       F32,
       {{"a", F32, {259, 300}, Data::Usual},
        {"b", F32, {300, 261}, Data::Usual}},
       0xac856d5f3a7ac2e8},
      {"f32 tiny 70x90x81",
       "matmul(a,b)",
       F32,
       {{"a", F32, {70, 90}, Data::Tiny}, {"b", F32, {90, 81}, Data::Tiny}},
       0xcf9985de06c0775f},
      {"f32 tiny rows 90x40x81",
       "matmul(a,b), matmul(transpose(b),transpose(a))",
       F32,
       {{"a", F32, {90, 40}, Data::TinyRows},
        {"b", F32, {40, 81}, Data::Usual}},
       0x33119bd59b18588d},
      {"f32 special 40x40x40",
       "matmul(a,b)",
       F32,
       {{"a", F32, {40, 40}, Data::Left}, {"b", F32, {40, 40}, Data::Right}},
       0xcff631ee5d972d0d},
      {"f32 transposed 45x130x67",
       "matmul(transpose(a),transpose(b))",
       F32,
       {{"a", F32, {130, 45}, Data::Usual}, {"b", F32, {67, 130}, Data::Usual}},
       0xa79f95ec558ffe9a},
      {"f32 batches 4x3x20x35x22",
       "matmul(a,b)",
       F32,
       {{"a", F32, {4, 1, 20, 35}, Data::Usual},
        {"b", F32, {3, 35, 22}, Data::Usual}},
       0x42c5f010a920c682},
      {"f32 by f16 130x257x96",
       "matmul(a,cast(b,f32))",
       F32,
       {{"a", F32, {130, 257}, Data::Usual}, {"b", F16, {257, 96}, Data::Any}},
       0x1d1c20195b658125},
      {"f16 66x129x127",
       "matmul(a,b)",
       F16,
       {{"a", F16, {66, 129}, Data::Usual},
        {"b", F16, {129, 127}, Data::Usual}},
       0xf493f709e7942763}};
  return programs;
}
const std::vector<Program> &composed() {
  static const std::vector<Program> programs{
      {"attention",
       "let q = matmul(x,wq) in let k = matmul(x,wk) in "
       "let scores = matmul(q,transpose(k,axes=[0,2,1]))/4 in "
       "let earlier = range(48) <= reshape(range(48),shape=[48,1]) in "
       "let masked = if earlier then scores else -1000000000 in "
       "let e = exp(masked - reshape(max(masked,axis=2),shape=[3,48,1])) in "
       "let weights = e / reshape(sum(e,axis=2),shape=[3,48,1]) in "
       "matmul(weights,matmul(x,wv)), sum(weights,axis=1)",
       F32,
       {{"x", F32, {3, 48, 32}, Data::Usual},
        {"wq", F32, {32, 16}, Data::Usual},
        {"wk", F32, {32, 16}, Data::Usual},
        {"wv", F32, {32, 24}, Data::Usual}},
       0x5c015ec1ee13d8b3},
      {"token lookup",
       "let rows = cast(gather(table,tokens,axis=0),f32) in "
       "let y = tanh(matmul(rows,w)/100) in "
       "y, sum(y*y), tokens+1l, cast(y,f16)",
       F32,
       {{"tokens", I32, {200}, Data::Index},
        {"table", F16, {8, 64}, Data::Usual},
        {"w", F32, {64, 50}, Data::Usual}},
       0x35fe83eb5754c435}};
  return programs;
}
std::string checkAll(SelfTest &test, const std::vector<Program> &programs,
                     bool variants = false) {
  for (const auto &p : programs)
    check(test, p, variants);
  return "";
}

// Updates of a small network, each of which reads the weights of the one
// before. On the device nothing waits for them.
constexpr size_t Updates = 150;
constexpr uint64_t TrainingDigest = 0x6bb71d9beb081790;
TensorProgram trainingStep() {
  const std::vector<ShapedTensorArgumentSpec> signature{
      {"x", 256, {128, 2}}, {"y", 128, {128, 1}}, {"w1", 48, {2, 24}},
      {"b1", 24, {24}},     {"w2", 24, {24, 1}},  {"b2", 1, {1}}};
  TensorProgramBuilder b(signature);
  auto constant = [&](float value) {
    return b.constantBits(std::bit_cast<uint32_t>(value));
  };
  using enum TensorOp;
  const auto hidden = b.unary(
      HyperbolicTangent,
      b.binary(Add, b.binary(Matmul, b.input(0), b.input(2)), b.input(3)));
  const auto error = b.binary(
      Subtract, b.binary(Add, b.binary(Matmul, hidden, b.input(4)), b.input(5)),
      b.input(1));
  const auto loss = b.binary(Multiply, b.sum(b.binary(Multiply, error, error)),
                             constant(1.0f / 128));
  const std::array<size_t, 4> weights{b.input(2), b.input(3), b.input(4),
                                      b.input(5)};
  const auto slopes = b.gradients(loss, weights);
  std::vector<size_t> results;
  for (size_t i = 0; i < weights.size(); ++i)
    results.push_back(b.binary(Subtract, weights[i],
                               b.binary(Multiply, slopes[i], constant(0.01f))));
  results.push_back(loss);
  return b.build(results);
}
std::string training(SelfTest &test) {
  const auto program = trainingStep();
  std::vector<Bytes> data;
  for (const auto &input : program.arguments())
    data.push_back(
        fill(Data::Usual, F32, input.elementCount, "training " + input.name));
  // Weights near zero.
  for (size_t i = 2; i < data.size(); ++i)
    for (size_t at = 0; at < data[i].size(); at += 4) {
      float value;
      std::memcpy(&value, &data[i][at], 4);
      value *= 0x1p-6f;
      std::memcpy(&data[i][at], &value, 4);
    }
  const auto host = [&] {
    auto state = data;
    auto results = storage(program);
    for (size_t step = 0; step < Updates; ++step) {
      const std::vector<std::span<const std::byte>> inputs(state.begin(),
                                                           state.end());
      const std::vector<std::span<std::byte>> outputs(results.begin(),
                                                      results.end());
      executeTensorProgramBytes(program, inputs, outputs);
      std::copy_n(results.begin(), 4, state.begin() + 2);
    }
    return results;
  };
  const auto device = [&](TensorProgramBackend backend) {
    return [&, backend] {
      const auto session = compileTensorProgramMetal(program, {backend});
      std::vector<std::shared_ptr<DeviceBuffer>> state, results;
      for (const auto &bytes : data) {
        state.push_back(std::make_shared<DeviceBuffer>(bytes.size()));
        state.back()->write(0, bytes);
      }
      const auto pointers = [](const auto &buffers) {
        std::vector<DeviceBuffer *> list;
        for (const auto &buffer : buffers)
          list.push_back(buffer.get());
        return list;
      };
      for (size_t step = 0; step < Updates; ++step) {
        results.clear();
        for (const auto &bytes : storage(program))
          results.push_back(std::make_shared<DeviceBuffer>(bytes.size()));
        const auto inputs = pointers(state), outputs = pointers(results);
        session.launch(inputs, std::span<DeviceBuffer *const>(outputs));
        std::copy_n(results.begin(), 4, state.begin() + 2);
      }
      auto read = storage(program);
      for (size_t i = 0; i < read.size(); ++i)
        results[i]->read(0, read[i]);
      return read;
    };
  };
  std::vector<SelfTest::Target> targets;
  if (test.metal)
    targets = {
        {"backend resident", device(TensorProgramBackend::MetalResident)},
        {"backend optimized", device(TensorProgramBackend::MetalOptimized)}};
  test.compare("training", TrainingDigest, host, "CPU",
               std::vector<TensorDType>(program.results().size(), F32),
               targets);
  return "";
}

// Compute kernels, against the interpreter.
struct KernelCheck {
  const char *name, *text;
  std::vector<std::pair<size_t, Data>> buffers; // words
  std::vector<uint32_t> parameters;
  std::array<uint32_t, 3> groups;
  TensorDType result; // the type of the last buffer
  uint64_t digest;
};
const std::vector<KernelCheck> &kernels() {
  static const std::vector<KernelCheck> all{
      {"shared memory and barriers",
       R"((kernel tree (group 256 1 1) (input x u32) (output y u32)
 (shared cells u32 256)
 (requires (le (global_count 0) (length x)))
 (store cells (local_index) (load x (global_id 0)))
 (var stride (u32 1))
 (barrier)
 (while (test (lt stride (u32 256)))
  (if (eq (rem (local_index) (mul stride (u32 2))) (u32 0)) (then
   (store cells (local_index) (add (mul (load cells (local_index)) (u32 31))
     (load cells (add (local_index) stride))))))
  (barrier)
  (set stride (mul stride (u32 2))))
 (if (eq (local_index) (u32 0)) (then
  (store y (group_id 0) (load cells (u32 0)))))))",
       {{65536, Data::Any}, {256, Data::Count}},
       {},
       {256, 1, 1},
       I32,
       0xcc910f829ca51926},
      {"atomic operations",
       R"((kernel atomics (group 64 1 1) (input x u32) (output y u32)
 (let v (load x (global_id 0)))
 (let a (atomic_add y (rem v (u32 61)) (u32 1)))
 (let b (atomic_max y (add (rem v (u32 7)) (u32 61)) (shr v (u32 3))))
 (let c (atomic_min y (add (rem v (u32 5)) (u32 68)) v))))",
       {{65536, Data::Any}, {73, Data::Count}},
       {},
       {1024, 1, 1},
       I32,
       0xb9d6e2523e3c1c4e},
      {"SIMD groups",
       R"((kernel lanes (group 128 1 1) (input x u32) (output y u32)
 (let v (load x (global_id 0)))
 (let n (mul (global_id 0) (u32 6)))
 (let sum (subgroup_sum v)) (let before (subgroup_prefix_sum v))
 (let most (subgroup_max v)) (let first (subgroup_broadcast v (u32 0)))
 (let other (subgroup_shuffle v (xor (lane) (u32 1))))
 (let any (subgroup_any (eq (rem v (u32 97)) (u32 0))))
 (store y n sum) (store y (add n (u32 1)) before)
 (store y (add n (u32 2)) most) (store y (add n (u32 3)) first)
 (store y (add n (u32 4)) other) (store y (add n (u32 5)) (convert u32 any))))",
       {{4096, Data::Any}, {6 * 4096, Data::Count}},
       {},
       {32, 1, 1},
       I32,
       0xed1ab9a94134df41},
      {"integers and conversions",
       R"((kernel integers (group 32 1 1) (input x i32) (input z i32) (output y i32)
 (let i (global_id 0)) (let n (mul i (u32 10)))
 (let a (load x i)) (let b (load z i))
 (let c (rem (bits u32 b) (u32 3)))
 (let small (sub (rem b (i32 9)) (i32 4)))
 (let f (mul (convert f32 a) (f32 0x3fc00000)))
 (store y n (div a small)) (store y (add n (u32 1)) (rem a small))
 (store y (add n (u32 2)) (shl a (bits u32 b)))
 (store y (add n (u32 3)) (shr a (bits u32 b)))
 (store y (add n (u32 4)) (bits i32 f))
 (store y (add n (u32 5)) (convert i32 f))
 (store y (add n (u32 6)) (bits i32 (convert u32 f)))
 (store y (add n (u32 7)) (div (i32 -2147483648) (sub small (i32 1))))
 (store y (add n (u32 8)) (bits i32 (rem (bits u32 a) c)))
 (store y (add n (u32 9)) (bits i32 (div (bits u32 a) c)))))",
       {{4096, Data::Any}, {4096, Data::Any}, {10 * 4096, Data::Count}},
       {},
       {128, 1, 1},
       I32,
       0x28a33bf4c2d27f39},
      {"f32 operations",
       // The device may flush subnormal numbers, so x and z have none.
       R"((kernel floats (group 32 1 1) (input x u32) (input z u32)
 (input u f32) (input v f32) (output y f32)
 (let i (global_id 0)) (let n (mul i (u32 10)))
 (let p (load x i)) (let q (load z i)) (let a (load u i)) (let b (load v i))
 (let c (bits f32 (select (lt (and p (u32 2147483647)) (u32 8388608)) (u32 0) p)))
 (let d (bits f32 (select (eq (rem i (u32 3)) (u32 0)) (bits u32 (neg c))
   (select (lt (and q (u32 2147483647)) (u32 8388608)) (u32 2147483648) q))))
 (store y n (min c d)) (store y (add n (u32 1)) (max c d))
 (store y (add n (u32 2)) (convert f32 (lt c d)))
 (store y (add n (u32 3)) (convert f32 p))
 (store y (add n (u32 4)) (fma a b (neg (mul a b))))
 (store y (add n (u32 5)) (add (mul a b) a))
 (store y (add n (u32 6)) (div a b))
 (store y (add n (u32 7)) (sqrt (abs a)))
 (store y (add n (u32 8)) (floor a))
 (store y (add n (u32 9)) (exp (tanh (log (abs b)))))))",
       {{4096, Data::Any},
        {4096, Data::Any},
        {4096, Data::Usual},
        {4096, Data::Usual},
        {10 * 4096, Data::Count}},
       {},
       {128, 1, 1},
       F32,
       0x1c032c1ad50a0d43},
      {"vectors, f16 and loops",
       R"((kernel vectors (group 8 4 1) (input x f16) (output y f16x4)
 (parameter rows u32)
 (array t f16x4 5)
 (let i (add (mul (global_id 1) (mul (group_count 0) (u32 8))) (global_id 0)))
 (for j (u32 0) (u32 4)
  (store t j (load x (add (mul i (u32 4)) (mul j rows)) 4)))
 (var total (vector f16x4 (f16 0x0)))
 (for j (u32 0) (u32 4)
  (set total (add (mul total (vector f16x4 (f16 0x3800))) (load t j))))
 (store y i (select (lt total (load t (u32 0))) total (load t (u32 2))))))",
       {{8216, Data::Any}, {8192, Data::Count}},
       {12},
       {16, 8, 1},
       F16,
       0x9312183e9eacc041}};
  return all;
}
std::string kernelChecks(SelfTest &test) {
  for (const auto &c : kernels())
    test.attempt(c.name, [&] {
      auto kernel = kernel::parseKernel(c.text);
      const auto launch =
          [&](const std::function<void(const kernel::KernelLaunch &)> &run) {
            std::vector<std::unique_ptr<DeviceBuffer>> owned;
            std::vector<DeviceBuffer *> buffers;
            for (size_t i = 0; i < c.buffers.size(); ++i) {
              const auto [words, data] = c.buffers[i];
              auto bytes = fill(data, data == Data::Usual ? F32 : I32, words,
                                c.name + std::to_string(i));
              owned.push_back(std::make_unique<DeviceBuffer>(bytes.size()));
              owned.back()->write(0, bytes);
              buffers.push_back(owned.back().get());
            }
            run({buffers, c.parameters, c.groups});
            std::vector<Bytes> result{Bytes(owned.back()->size())};
            owned.back()->read(0, result[0]);
            return result;
          };
      std::vector<SelfTest::Target> targets;
      if (test.metal)
        for (bool checked : {true, false})
          targets.push_back(
              {checked ? "Metal" : "Metal without index checks", [&, checked] {
                 const kernel::KernelMetal metal(kernel, checked);
                 if (metal.laneCount() != 32)
                   throw std::runtime_error("SIMD groups have " +
                                            std::to_string(metal.laneCount()) +
                                            " threads, not 32");
                 return launch(
                     [&](const auto &arguments) { metal.launch(arguments); });
               }});
      test.compare(
          c.name, c.digest,
          [&] {
            return launch([&](const auto &arguments) {
              // Kernels without index checks must need none.
              kernel::runKernelCPU(kernel, arguments, {.reportBounds = true});
            });
          },
          "interpreter", {c.result}, targets);
    });
  return "";
}

// Its rounding depends on the device, but not beyond a bound.
std::string fastMatmul(SelfTest &test) {
  if (!metalHasMatrixInstructions())
    return "not on this GPU, which computes exactly instead";
  constexpr size_t M = 200, K = 300, N = 264;
  const Program p{
      "f32 200x300x264",
      "matmul(a,b)",
      F32,
      {{"a", F32, {M, K}, Data::Usual}, {"b", F32, {K, N}, Data::Usual}},
      0};
  const auto prepared = prepare(p);
  const auto operand = [&](size_t i) {
    std::vector<float> values(prepared.data[i].size() / 4);
    std::memcpy(values.data(), prepared.data[i].data(),
                prepared.data[i].size());
    return values;
  };
  const auto a = operand(0), b = operand(1);
  ++test.programs;
  auto results =
      on(prepared, {TensorProgramBackend::MetalResident, MatmulKernel::Fast})();
  test.observe(p.name, "kernel fast", results);
  double worst = 0; // error as a part of the bound
  for (size_t i = 0; i < M; ++i)
    for (size_t j = 0; j < N; ++j) {
      double sum = 0, size = 0;
      for (size_t k = 0; k < K; ++k) {
        const double term = double(a[i * K + k]) * b[k * N + j];
        sum += term;
        size += std::fabs(term);
      }
      float value;
      std::memcpy(&value, &results[0][(i * N + j) * 4], 4);
      const double part = std::fabs(value - sum) / ((K + 1) * 0x1p-24 * size);
      worst = std::isnan(part) ? INFINITY : std::max(worst, part);
    }
  if (!(worst <= 1))
    test.problem("errors exceed the bound");
  std::array<char, 80> text;
  std::snprintf(text.data(), text.size(), "largest error: %.3f of the bound",
                worst);
  return text.data();
}
std::string stepTimes(SelfTest &test) {
  const auto prepared = prepare(composed()[0]);
  const auto session = compileTensorProgramMetal(
      prepared.program, {TensorProgramBackend::MetalOptimized});
  std::vector<std::unique_ptr<DeviceBuffer>> owned;
  const auto buffer = [&](size_t bytes) {
    return owned.emplace_back(std::make_unique<DeviceBuffer>(bytes)).get();
  };
  std::vector<DeviceBuffer *> inputs, outputs;
  for (const auto &bytes : prepared.data) {
    inputs.push_back(buffer(bytes.size()));
    inputs.back()->write(0, bytes);
  }
  for (const auto &bytes : storage(prepared.program))
    outputs.push_back(buffer(bytes.size()));
  const auto profile = session.profile(inputs, outputs);
  double sum = 0;
  bool valid = profile.runMs > 0 && std::isfinite(profile.runMs);
  for (const auto &step : profile.steps) {
    valid &= step.gpuMs >= 0 && std::isfinite(step.gpuMs);
    sum += step.gpuMs;
  }
  if (!valid)
    test.problem("the device gave no valid times");
  std::array<char, 80> text;
  std::snprintf(text.data(), text.size(),
                "%zu steps: %.3f ms, one by one %.3f ms", profile.steps.size(),
                profile.runMs, sum);
  return text.data();
}

std::string systemName() {
#ifdef __APPLE__
  std::array<char, 64> version{};
  size_t size = version.size() - 1;
  if (sysctlbyname("kern.osproductversion", version.data(), &size, nullptr, 0))
    return "macOS";
  return std::string("macOS ") + version.data();
#else
  utsname name{};
  if (uname(&name))
    return "unknown system";
  return std::string(name.sysname) + " " + name.release + ", " + name.machine;
#endif
}
} // namespace

bool selfTest(llvm::raw_ostream &out, const SelfTestObserver &observer) {
  const auto start = std::chrono::steady_clock::now();
  SelfTest test(out, observer);
  out << "SconeML " << TensorProgramVersion << ", " << systemName() << ", "
      << (test.metal ? runtime::deviceName() : "no GPU that SconeML can use")
      << "\n\n";
  test.group("elementwise operations",
             [&] { return checkAll(test, elementwise()); });
  test.group("elementary functions",
             [&] { return checkAll(test, elementary()); });
  test.group("sums and extrema", [&] { return checkAll(test, reductions()); });
  test.group("movements", [&] { return checkAll(test, movements()); });
  test.group("products of matrices",
             [&] { return checkAll(test, matmuls(), true); });
  test.group("larger programs", [&] { return checkAll(test, composed()); });
  test.group("training", [&] { return training(test); });
  test.group("compute kernels", [&] { return kernelChecks(test); });
  if (test.metal) {
    test.group("fast matmul", [&] { return fastMatmul(test); });
    test.group("step times", [&] { return stepTimes(test); });
  }
  const std::chrono::duration<double> time =
      std::chrono::steady_clock::now() - start;
  out << '\n';
  if (test.passed())
    out << "All " << test.programs << " programs gave the right results on the "
        << (test.metal ? "CPU and the GPU, in " : "CPU, in ")
        << llvm::format("%.1f", time.count()) << " s."
        << (test.metal ? "" : " Nothing ran on a GPU.") << '\n';
  else
    out << "SconeML does not work correctly on this machine. Please report "
           "this with all of the output:\n"
           "https://github.com/kingfolk/SconeML/issues\n";
  return test.passed();
}
} // namespace sconeml::tools
