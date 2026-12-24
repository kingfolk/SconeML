// Elementwise operations against an independent host oracle on every backend,
// source syntax, fusion structure and rejection of altered scalar IR.
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "src/tensor/TensorProgramAPI.h"
#include <bit>
#include <cmath>
#include <iostream>
#include <random>
using namespace sconeml::tensor;
namespace {
void require(bool ok, const std::string &message) {
  if (!ok)
    throw std::runtime_error(message);
}
template <class F> void rejects(F f, const char *message) {
  try {
    f();
  } catch (const std::exception &) {
    return;
  }
  throw std::runtime_error(std::string("accepted: ") + message);
}
template <class T> uint32_t bits(T v) { return std::bit_cast<uint32_t>(v); }
float flush(float v) {
  return std::fpclassify(v) == FP_SUBNORMAL ? std::copysign(0.0f, v) : v;
}
bool negative(float v) { return bits(v) >> 31; }
float oracle(TensorOp op, float a, float b, float c) {
  a = flush(a), b = flush(b), c = flush(c);
  const bool nan = std::isnan(a) || std::isnan(b);
  switch (op) {
  case TensorOp::Divide:
    // Doubles separate a quotient just below 2^-126 from 2^-126 itself.
    return std::fabs(double(a) / double(b)) < 0x1p-126
               ? std::copysign(0.0f, a / b)
               : a / b;
  case TensorOp::Minimum:
    return nan ? NAN : a == b ? (negative(a) ? a : b) : (a < b ? a : b);
  case TensorOp::Maximum:
    return nan ? NAN : a == b ? (negative(a) ? b : a) : (a > b ? a : b);
  case TensorOp::Less:
    return a < b;
  case TensorOp::Equal:
    return a == b;
  default:
    return a == 0 ? c : b;
  }
}
int32_t oracle(TensorOp op, int32_t a, int32_t b, int32_t c) {
  switch (op) {
  case TensorOp::Minimum:
    return std::min(a, b);
  case TensorOp::Maximum:
    return std::max(a, b);
  case TensorOp::Less:
    return a < b;
  case TensorOp::Equal:
    return a == b;
  default:
    return a ? b : c;
  }
}
template <class T> bool same(T a, T b) {
  if constexpr (std::is_same_v<T, float>)
    if (std::isnan(a) && std::isnan(b))
      return true;
  return bits(a) == bits(b);
}
constexpr TensorDType F = TensorDType::F32, I = TensorDType::I32;
template <class T>
using Argument =
    std::conditional_t<std::is_same_v<T, float>, ShapedTensorF32Argument,
                       ShapedTensorArgument>;
template <class T>
std::vector<T> run(const TensorProgram &p, std::span<const Argument<T>> args,
                   TensorProgramRunOptions options,
                   TensorProgramRunStatistics *stats = nullptr) {
  if constexpr (std::is_same_v<T, float>)
    return executeTensorProgramF32(p, args, options, stats).values;
  else
    return executeTensorProgramI32(p, args, options, stats).values;
}
template <class T>
size_t operations(std::span<const TensorProgramBackend> backends) {
  constexpr bool f32 = std::is_same_v<T, float>;
  const std::vector<uint32_t> special =
      f32 ? std::vector<uint32_t>{0,          1,          0x7fffff,
                                  0x800000,   0x800001,   0x3f7fffff,
                                  0x3f800000, 0x3f800001, 0x40400000,
                                  0x7e800000, 0x7f7fffff, 0x7f800000,
                                  0x7f800001, 0x7fc00000}
          : std::vector<uint32_t>{0, 1, 2, 0x7ffffffe, 0x7fffffff};
  std::vector<T> a, b, c;
  std::mt19937 random(22);
  for (auto x : special)
    for (auto y : special)
      for (uint32_t signs = 0; signs < 4; ++signs) {
        a.push_back(std::bit_cast<T>(x ^ (signs & 1) << 31));
        b.push_back(std::bit_cast<T>(y ^ (signs & 2) << 30));
        c.push_back(std::bit_cast<T>(uint32_t(random())));
      }
  if (f32) // Quotients within a few units of 2^-126.
    for (int i = 0; i < 1500; ++i) {
      uint32_t r = random(), fraction = random() & 0x7fffff;
      uint32_t exponent = 126 + (r >> 8) % 128;
      b.push_back(std::bit_cast<T>((r & 1) << 31 | exponent << 23 | fraction));
      a.push_back(std::bit_cast<T>(std::max(
          0x800000u, ((exponent - 126) << 23 | fraction) + (r >> 1) % 7 - 3)));
      c.push_back(T{});
    }
  while (a.size() < 4096)
    for (auto *v : {&a, &b, &c})
      v->push_back(std::bit_cast<T>(uint32_t(random())));
  const int64_t n = a.size();
  std::array<ShapedTensorArgumentSpec, 3> specs{
      {{"a", a.size(), {n}}, {"b", a.size(), {n}}, {"c", a.size(), {n}}}};
  std::array<Argument<T>, 3> args{
      {{"a", a, {n}}, {"b", b, {n}}, {"c", c, {n}}}};
  size_t checked = 0;
  for (auto op : {TensorOp::Divide, TensorOp::Minimum, TensorOp::Maximum,
                  TensorOp::Less, TensorOp::Equal, TensorOp::Select}) {
    TensorProgramBuilder builder(specs, f32 ? F : I);
    if (!f32 && op == TensorOp::Divide) {
      rejects([&] { builder.binary(op, 0, 1); }, "i32 division");
      continue;
    }
    auto p = builder.build(op == TensorOp::Select ? builder.select(0, 1, 2)
                                                  : builder.binary(op, 0, 1));
    for (auto backend : backends) {
      auto result = run<T>(p, args, {backend});
      for (size_t i = 0; i < result.size(); ++i)
        require(same<T>(result[i], oracle(op, a[i], b[i], c[i])),
                p.dump() + "backend " + std::to_string(int(backend)) +
                    " operands " + std::to_string(bits(a[i])) + " " +
                    std::to_string(bits(b[i])));
      checked += result.size();
    }
  }
  return checked;
}
template <class T>
void source(const std::string &text, std::vector<T> expected,
            std::span<const TensorProgramBackend> backends) {
  std::vector<T> a{-2, 0, 3}, b{1, 0, -4}, c{5};
  std::array<ShapedTensorArgumentSpec, 3> specs{
      {{"a", 3, {3}}, {"b", 3, {3}}, {"c", 1, {1}}}};
  std::array<Argument<T>, 3> args{
      {{"a", a, {3}}, {"b", b, {3}}, {"c", c, {1}}}};
  auto p = prepareTensorProgram(text, specs, std::is_same_v<T, float> ? F : I);
  for (auto backend : backends) {
    auto result = run<T>(p, args, {backend});
    for (size_t i = 0; i < expected.size(); ++i)
      require(result.size() == expected.size() && same(result[i], expected[i]),
              text + " on backend " + std::to_string(int(backend)));
  }
}
template <class Op> void alteredIR(ScalarOp op, void (*change)(Op)) {
  mlir::MLIRContext context;
  context
      .loadDialect<mlir::arith::ArithDialect, mlir::func::FuncDialect,
                   mlir::linalg::LinalgDialect, mlir::memref::MemRefDialect>();
  auto module = mlir::OwningOpRef<mlir::ModuleOp>(
      mlir::ModuleOp::create(mlir::UnknownLoc::get(&context)));
  std::array<ShapedTensorArgumentSpec, 2> specs{{{"a", 4, {4}}, {"b", 4, {4}}}};
  translateShapedTensorMap(
      *module,
      {{{ScalarOp::Input, {}, 0}, {ScalarOp::Input, {}, 1}, {op, {0, 1}}}},
      specs, true);
  Op target;
  module->walk([&](Op found) { target = found; });
  require(bool(target), "altered operation present");
  change(target);
  rejects([&] { validateShapedTensorExpression(*module); }, "altered f32 IR");
}
void fusion(bool metal) {
  std::vector<ShapedTensorArgumentSpec> specs;
  std::vector<std::vector<float>> storage;
  std::vector<ShapedTensorF32Argument> args;
  for (int i = 0; i < 9; ++i) {
    specs.push_back({"x" + std::to_string(i), 6, {2, 3}});
    storage.push_back({1.f + i, -2.f, 3.f, 0.5f * i, 7.f, -1.f});
  }
  for (int i = 0; i < 9; ++i)
    args.push_back({specs[i].name, storage[i], {2, 3}});
  auto check = [&](const std::string &text, size_t steps,
                   std::vector<std::string> expressions) {
    auto p = prepareTensorProgram(text, specs);
    auto plan = optimizeTensorProgramResident(planTensorProgramResident(p));
    require(plan.steps().size() == steps,
            text + " step count " + std::to_string(plan.steps().size()));
    require(plan.fusions().size() == expressions.size(), text + " regions");
    for (size_t i = 0; i < expressions.size(); ++i)
      require(plan.fusions()[i].expression == expressions[i],
              text + " fused as " + plan.fusions()[i].expression);
    if (!metal)
      return;
    auto expected = run<float>(p, args, {});
    for (auto backend : {TensorProgramBackend::MetalResident,
                         TensorProgramBackend::MetalOptimized}) {
      auto result = run<float>(p, args, {backend});
      for (size_t i = 0; i < expected.size(); ++i)
        require(same(result[i], expected[i]), text + " fused result");
    }
  };
  check("(x0+x1)*(x0-x1)*(x0+0.5)", 1, {"(p0+p1)*(p0-p1)*(p0+p2)"});
  check("x0-(x1-x2)/(x0*x1)", 1, {"p0-(p1-p2)/(p0*p1)"});
  check("let y=x0*x1 in y*y+y", 1, {"let t0=p0*p1 in t0*t0+t0"});
  check("if x0<x1 then x2 else min(x3,x4)", 1, {"select(p0<p1,p2,min(p3,p4))"});
  check("x0+x1+x2+x3+x4+x5+x6+x7", 1, {"p0+p1+p2+p3+p4+p5+p6+p7"});
  // Nine buffers exceed one kernel; a producer read twice stays materialized
  // when its readers are different kernels.
  check("x0+x1+x2+x3+x4+x5+x6+x7+x8", 2, {"p0+p1+p2+p3+p4+p5+p6+p7"});
  check("let y=x0*x1 in sum(y)+y", 3, {});
  // The producer is not adjacent to its only reader.
  check("let y=x0+x1 in let s=sum(x2) in y*s", 2, {"(p0+p1)*p2"});
}
} // namespace
int main(int argc, char **argv) {
  try {
    bool strict = argc == 2 && std::string_view(argv[1]) == "--require-metal";
    require(argc == 1 || strict, "elementwise contracts [--require-metal]");
    const bool metal = residentTensorMetalIsAvailable();
    require(metal || !strict, "real Metal required");
    std::vector<TensorProgramBackend> backends{TensorProgramBackend::CPU};
    if (metal)
      backends.insert(backends.end(), {TensorProgramBackend::MetalMaterialized,
                                       TensorProgramBackend::MetalOptimized});
    size_t checked =
        operations<float>(backends) + operations<int32_t>(backends);
    source<float>("a/b", {-2, NAN, -0.75}, backends);
    source<float>("-a", {2, -0.0f, -3}, backends);
    source<float>("max(a,-a)", {2, 0, 3}, backends);
    source<float>("if a<b then a else b*2", {-2, 0, -8}, backends);
    source<float>("(a<=b)+2*(a>=b)+4*(a<>b)+8*(a=b)+16*(a>b)", {5, 11, 22},
                  backends);
    source<float>("(a/a<=c)+2*(a/a<>c)", {3, 2, 3}, backends);
    source<float>("min(a,b)/c - a", {1.6f, 0, -3.8f}, backends);
    source<int32_t>("if a then min(a,c) else -c", {-2, -5, 3}, backends);
    source<int32_t>("(a<=b)+2*(a>=b)+4*(a<>b)", {5, 3, 6}, backends);
    std::array<ShapedTensorArgumentSpec, 2> names{
        {{"min", 1, {1}}, {"max", 1, {1}}}};
    require(prepareTensorProgram("min(min,max)+max", names).values().size() ==
                4,
            "min and max remain usable as input names");
    for (auto text : {"min(min,)", "if min then max", "min<max<min", "min//max",
                      "-", "min<", "if min max else min"})
      rejects([&] { prepareTensorProgram(text, names); }, text);
    rejects([&] { prepareTensorProgram("min/max", names, I); }, "i32 division");
    TensorProgramBuilder builder(names);
    rejects([&] { builder.binary(TensorOp::Select, 0, 1); }, "binary select");
    rejects([&] { builder.select(0, 1, 2); }, "select operand");
    rejects([&] { builder.negate(9); }, "negate operand");
    using namespace mlir::arith;
    alteredIR<CmpFOp>(
        ScalarOp::Less,
        +[](CmpFOp op) { op.setPredicate(CmpFPredicate::ULT); });
    alteredIR<SelectOp>(
        ScalarOp::Minimum, +[](SelectOp op) {
          op->setOperands(
              {op.getCondition(), op.getFalseValue(), op.getTrueValue()});
        });
    alteredIR<DivFOp>(
        ScalarOp::Divide,
        +[](DivFOp op) { op.setFastmath(FastMathFlags::arcp); });
    fusion(metal);
    std::cout << "Elementwise: " << checked
              << " oracle results, syntax, fusion and altered IR passed; Metal="
              << metal << '\n';
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
