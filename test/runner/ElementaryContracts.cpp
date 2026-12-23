// Elementary functions: error against binary64 libm, special values, identical
// bits on every backend, fusion and rejected graphs. --exhaustive covers all
// 2^32 arguments.
#include "src/tensor/ElementaryF32.h"
#include "src/tensor/TensorProgramAPI.h"
#include "src/tensor/TensorProgramSession.h"
#include "llvm/ADT/StringExtras.h"
#include <algorithm>
#include <atomic>
#include <bit>
#include <iostream>
#include <limits>
#include <mutex>
#include <thread>
using namespace sconeml::tensor;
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
struct Function {
  const char *name;
  TensorOp op;
  float (*implementation)(float);
  double (*reference)(double);
  double bound; // documented maximum error in ulp
};
const Function functions[] = {
    {"sqrt", TensorOp::SquareRoot, elementary::elementary_sqrt, std::sqrt, 0.5},
    {"exp", TensorOp::Exponential, elementary::elementary_exp, std::exp, 0.70},
    {"log", TensorOp::Logarithm, elementary::elementary_log, std::log, 0.82},
    {"tanh", TensorOp::HyperbolicTangent, elementary::elementary_tanh,
     std::tanh, 1.47}};
float flush(float x) {
  return std::fabs(x) < std::numeric_limits<float>::min()
             ? std::copysign(0.0f, x)
             : x;
}
uint32_t bits(float x) { return std::bit_cast<uint32_t>(x); }
// Error in ulp of the exact result; infinity for a wrong special value.
double error(double exact, float actual) {
  constexpr double wrong = std::numeric_limits<double>::infinity();
  if (std::isnan(exact) || std::isnan(actual))
    return std::isnan(exact) && std::isnan(actual) ? 0 : wrong;
  const double magnitude = std::fabs(exact);
  if (magnitude < 0x1p-126)
    return actual == 0 && std::signbit(actual) == std::signbit(exact) ? 0
                                                                      : wrong;
  if (std::isinf(actual) || std::isinf(exact))
    return std::isinf(actual) && magnitude >= 0x1.ffffffp127 &&
                   (actual > 0) == (exact > 0)
               ? 0
               : wrong;
  int exponent;
  std::frexp(magnitude, &exponent);
  return std::fabs(double(actual) - exact) / std::ldexp(1.0, exponent - 24);
}
// Splits [0, count) over the host threads and rethrows the first failure.
template <class F> void parallel(size_t count, F f) {
  const size_t workers = std::max(1u, std::thread::hardware_concurrency());
  std::vector<std::thread> threads;
  std::mutex mutex;
  std::exception_ptr failure;
  for (size_t w = 0; w < workers; ++w)
    threads.emplace_back([&, w] {
      try {
        f(count * w / workers, count * (w + 1) / workers);
      } catch (...) {
        std::lock_guard lock(mutex);
        failure = std::current_exception();
      }
    });
  for (auto &t : threads)
    t.join();
  if (failure)
    std::rethrow_exception(failure);
}
struct Worst {
  double error = 0;
  float at = 0;
};
Worst measure(const Function &f, std::span<const float> x) {
  Worst worst;
  std::mutex mutex;
  parallel(x.size(), [&](size_t begin, size_t end) {
    Worst local;
    for (size_t i = begin; i < end; ++i) {
      const float v = flush(x[i]);
      const double e = error(f.reference(v), f.implementation(v));
      if (e > local.error)
        local = {e, v};
    }
    std::lock_guard lock(mutex);
    if (local.error > worst.error)
      worst = local;
  });
  return worst;
}
void compare(const Function &f, std::span<const float> x,
             std::span<const float> actual, const char *backend) {
  parallel(x.size(), [&](size_t begin, size_t end) {
    for (size_t i = begin; i < end; ++i) {
      const float expected = f.implementation(flush(x[i]));
      if (bits(expected) != bits(actual[i]) &&
          !(std::isnan(expected) && std::isnan(actual[i])))
        throw std::runtime_error(
            std::string(f.name) + " differs on " + backend + " at 0x" +
            llvm::utohexstr(bits(x[i])) + ": 0x" +
            llvm::utohexstr(bits(actual[i])) + " instead of 0x" +
            llvm::utohexstr(bits(expected)));
    }
  });
}
std::vector<float> samples() {
  std::vector<float> x;
  for (uint64_t b = 0; b < 1ull << 32; b += 4093)
    x.push_back(std::bit_cast<float>(uint32_t(b)));
  // Neighborhoods of branches, thresholds, signs and binade edges.
  std::vector<float> centers{0.0f,     0x1p-126f, 0.55f,      9.02f,
                             87.5f,    87.33654f, 88.72284f,  0x1.fffffep127f,
                             INFINITY, 0.34657f,  0.70710677f};
  for (int e = -126; e < 128; ++e)
    for (float c : {1.0f, 1.4142135f})
      centers.push_back(std::ldexp(c, e));
  for (int n = -127; n < 129; ++n)
    centers.push_back(float((n + 0.5) * 0.6931471805599453));
  for (float c : centers)
    for (int i = -16; i <= 16; ++i)
      for (uint32_t sign : {0u, 0x80000000u})
        x.push_back(std::bit_cast<float>((bits(c) + i) ^ sign));
  return x;
}
TensorProgram program(const std::string &source, size_t count) {
  std::vector<ShapedTensorArgumentSpec> specs{{"x", count, {int64_t(count)}}};
  return prepareTensorProgram(source, specs);
}
std::vector<float> run(const TensorProgram &p, std::span<const float> x,
                       TensorProgramBackend backend) {
  std::vector<ShapedTensorF32Argument> args{{"x", x, {int64_t(x.size())}}};
  return executeTensorProgramF32(p, args, {backend}).values;
}
void sampled(bool metal) {
  const auto x = samples();
  for (const auto &f : functions) {
    const auto worst = measure(f, x);
    require(worst.error <= f.bound, std::string(f.name) + " error " +
                                        std::to_string(worst.error) + " at " +
                                        std::to_string(worst.at));
    auto p = program(std::string(f.name) + "(x)", x.size());
    compare(f, x, run(p, x, TensorProgramBackend::CPU), "CPU");
    if (metal)
      compare(f, x, run(p, x, TensorProgramBackend::MetalOptimized), "Metal");
  }
}
void exhaustive(bool metal) {
  constexpr size_t chunk = size_t{1} << 24;
  std::vector<float> x(chunk);
  for (const auto &f : functions) {
    std::optional<TensorProgramMetalSession> session;
    if (metal)
      session.emplace(
          compileTensorProgramMetal(program(std::string(f.name) + "(x)", chunk),
                                    {TensorProgramBackend::MetalOptimized}));
    Worst worst;
    for (uint64_t base = 0; base < 1ull << 32; base += chunk) {
      for (size_t i = 0; i < chunk; ++i)
        x[i] = std::bit_cast<float>(uint32_t(base + i));
      const auto local = measure(f, x);
      if (local.error > worst.error)
        worst = local;
      if (session) {
        std::vector<ShapedTensorF32Argument> args{{"x", x, {int64_t(chunk)}}};
        compare(f, x, session->executeF32(args).values, "Metal");
      }
    }
    std::cout << f.name << ": all 2^32 arguments, maximum error " << worst.error
              << " ulp at " << worst.at << '\n';
    require(worst.error <= f.bound, "documented bound exceeded");
  }
}
void special() {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const std::vector<float> x{0.0f,      -0.0f, 1.0f,      -1.0f,     INFINITY,
                             -INFINITY, nan,   0x1p-130f, -0x1p-130f};
  const std::vector<std::vector<float>> expected{
      {0, -0.0f, 1, nan, INFINITY, nan, nan, 0, -0.0f},
      {1, 1, 0x1.5bf0a8p1f, 0x1.78b564p-2f, INFINITY, 0, nan, 1, 1},
      {-INFINITY, -INFINITY, 0, nan, INFINITY, nan, nan, -INFINITY, -INFINITY},
      {0, -0.0f, 0x1.85efacp-1f, -0x1.85efacp-1f, 1, -1, nan, 0, -0.0f}};
  for (size_t f = 0; f < expected.size(); ++f) {
    auto p = program(std::string(functions[f].name) + "(x)", x.size());
    auto actual = run(p, x, TensorProgramBackend::CPU);
    for (size_t i = 0; i < x.size(); ++i)
      require(std::isnan(expected[f][i])
                  ? std::isnan(actual[i])
                  : bits(expected[f][i]) == bits(actual[i]),
              std::string(functions[f].name) + " special value " +
                  std::to_string(i));
  }
}
void composed(bool metal) {
  std::vector<float> x;
  for (int i = -400; i < 400; ++i)
    x.push_back(i * 0.0371f);
  const std::string source = "let e=exp(x) in log(e+1)*tanh(x)-sqrt(e/(e+1))";
  auto p = program(source, x.size());
  auto plan = optimizeTensorProgramResident(planTensorProgramResident(p));
  require(plan.steps().size() == 1 &&
              plan.fusions()[0].expression ==
                  "let t0=exp(p0) in log(t0+p1)*tanh(p0)-sqrt(t0/(t0+p2))",
          "fusion: " + plan.fusions()[0].expression);
  std::vector<float> expected;
  for (float v : x) {
    using namespace elementary;
    const float e = elementary_exp(v), e1 = e + 1.0f;
    const float left = elementary_log(e1) * elementary_tanh(v);
    expected.push_back(left - elementary_sqrt(e / e1));
  }
  for (auto backend :
       {TensorProgramBackend::CPU, TensorProgramBackend::MetalMaterialized,
        TensorProgramBackend::MetalResident,
        TensorProgramBackend::MetalOptimized}) {
    if (backend != TensorProgramBackend::CPU && !metal)
      continue;
    auto actual = run(p, x, backend);
    for (size_t i = 0; i < x.size(); ++i)
      require(bits(actual[i]) == bits(expected[i]),
              "composed element " + std::to_string(i) + " on backend " +
                  std::to_string(int(backend)));
  }
}
void graphs() {
  std::vector<ShapedTensorArgumentSpec> specs{{"exp", 2, {2}}, {"s", 1, {}}};
  auto p = prepareTensorProgram("exp(exp)+tanh(s)", specs);
  require(p.values()[p.result()].shape == std::vector<int64_t>{2},
          "exp remains usable as an input name");
  for (auto text : {"exp()", "exp(exp,s)", "tanh s", "sqrt(exp"})
    rejects([&] { prepareTensorProgram(text, specs); }, text);
  for (auto text : {"exp(exp)", "log(exp)", "sqrt(exp)", "tanh(exp)"})
    rejects([&] { prepareTensorProgram(text, specs, TensorDType::I32); }, text);
  TensorProgramBuilder b(specs);
  rejects([&] { b.unary(TensorOp::Sum, 0); }, "unary sum");
  rejects([&] { b.unary(TensorOp::Add, 0); }, "unary add");
  rejects([&] { b.binary(TensorOp::Exponential, 0, 1); }, "binary exp");
  rejects([&] { b.unary(TensorOp::Exponential, 9); }, "unknown operand");
}
} // namespace
int main(int argc, char **argv) {
  try {
    bool strict = false, all = false;
    for (int i = 1; i < argc; ++i) {
      const std::string_view option(argv[i]);
      strict |= option == "--require-metal";
      all |= option == "--exhaustive";
      require(option == "--require-metal" || option == "--exhaustive",
              "elementary contracts [--require-metal] [--exhaustive]");
    }
    const bool metal = residentTensorMetalIsAvailable();
    require(metal || !strict, "real Metal required");
    graphs();
    special();
    composed(metal);
    sampled(metal);
    if (all)
      exhaustive(metal);
    std::cout << "Elementary functions: error bounds, special values, fusion "
                 "and identical bits passed; Metal="
              << metal << '\n';
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
