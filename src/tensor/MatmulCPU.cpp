#include "mlir/Conversion/AffineToStandard/AffineToStandard.h"
#include "mlir/Conversion/Passes.h"
#include "mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/ExecutionEngine/CRunnerUtils.h"
#include "mlir/ExecutionEngine/ExecutionEngine.h"
#include "mlir/ExecutionEngine/OptUtils.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Dialect/Builtin/BuiltinToLLVMIRTranslation.h"
#include "mlir/Target/LLVMIR/Dialect/LLVMIR/LLVMToLLVMIRTranslation.h"
#include "src/tensor/CPUInitialization.h"
#include "src/tensor/CPUKernelCache.h"
#include "src/tensor/CPURunner.h"
#include "src/tensor/F32Support.h"
#include "src/tensor/Matmul.h"
#include <array>
#include <cfenv>
#include <stdexcept>

namespace sconeml::tensor {
namespace {
mlir::Value normalize(mlir::OpBuilder &b, mlir::Location loc, mlir::Value v) {
  // Matmul accumulators canonicalize tiny values/zero to +0; inputs/products
  // use signed FTZ.
  auto bits = mlir::arith::BitcastOp::create(b, loc, b.getI32Type(), v);
  auto mask = mlir::arith::ConstantIntOp::create(b, loc, 0x7fffffff, 32);
  auto magnitude = mlir::arith::AndIOp::create(b, loc, bits, mask);
  auto minimum = mlir::arith::ConstantIntOp::create(b, loc, 0x00800000, 32);
  auto tiny = mlir::arith::CmpIOp::create(
      b, loc, mlir::arith::CmpIPredicate::ult, magnitude, minimum);
  auto zero = mlir::arith::ConstantIntOp::create(b, loc, 0, 32);
  auto selected = mlir::arith::SelectOp::create(b, loc, tiny, zero, bits);
  return mlir::arith::BitcastOp::create(b, loc, b.getF32Type(), selected);
}
} // namespace
void buildMatmulCPU(mlir::ModuleOp m, const MatmulPlan &p) {
  validateMatmulPlan(p);
  if (p.leftType != TensorDType::F32 || p.rightType != TensorDType::F32 ||
      p.outputType != TensorDType::F32)
    throw std::invalid_argument("CPU matmul requires f32 elements");
  if (!p.leftStrides.empty() || !p.rightStrides.empty())
    throw std::invalid_argument("CPU matmul requires row-major operands");
  if (!m.getBody()->empty())
    throw std::invalid_argument(
        "matmul builder requires an empty module; raw IR is unsupported");
  auto *ctx = m.getContext();
  ctx->getOrLoadDialect<mlir::linalg::LinalgDialect>();
  ctx->getOrLoadDialect<mlir::scf::SCFDialect>();
  ctx->getOrLoadDialect<mlir::memref::MemRefDialect>();
  ctx->getOrLoadDialect<mlir::func::FuncDialect>();
  ctx->getOrLoadDialect<mlir::arith::ArithDialect>();
  mlir::OpBuilder b(ctx);
  auto loc = b.getUnknownLoc();
  b.setInsertionPointToStart(m.getBody());
  auto flat = [&](size_t count) {
    return mlir::MemRefType::get({static_cast<int64_t>(count)}, b.getF32Type());
  };
  auto fn = mlir::func::FuncOp::create(
      b, loc, "matmul_korder",
      b.getFunctionType(
          {flat(p.leftCount), flat(p.rightCount), flat(p.outputCount)}, {}));
  fn->setAttr("llvm.emit_c_interface", b.getUnitAttr());
  fn->setAttr("sconeml.float_profile", b.getStringAttr(MatmulF32Profile));
  auto *entry = fn.addEntryBlock();
  b.setInsertionPointToStart(entry);
  auto zero = mlir::arith::ConstantOp::create(b, loc, b.getF32FloatAttr(0));
  mlir::linalg::FillOp::create(b, loc, mlir::ValueRange{zero},
                               mlir::ValueRange{entry->getArgument(2)});
  if (p.outputCount && p.k) {
    auto view = [&](unsigned arg, size_t rows, size_t cols) {
      std::vector<int64_t> shape{static_cast<int64_t>(rows),
                                 static_cast<int64_t>(cols)},
          strides{static_cast<int64_t>(cols), 1};
      auto type = mlir::MemRefType::get(
          shape, b.getF32Type(), mlir::StridedLayoutAttr::get(ctx, 0, strides));
      return mlir::memref::ReinterpretCastOp::create(
                 b, loc, type, entry->getArgument(arg), 0, shape, strides)
          .getResult();
    };
    auto a = view(0, p.m, p.k), d = view(1, p.k, p.n), out = view(2, p.m, p.n);
    auto i = b.getAffineDimExpr(0), j = b.getAffineDimExpr(1),
         k = b.getAffineDimExpr(2);
    mlir::linalg::GenericOp::create(
        b, loc, mlir::ValueRange{a, d}, mlir::ValueRange{out},
        llvm::ArrayRef<mlir::AffineMap>{
            mlir::AffineMap::get(3, 0, {i, k}, ctx),
            mlir::AffineMap::get(3, 0, {k, j}, ctx),
            mlir::AffineMap::get(3, 0, {i, j}, ctx)},
        llvm::ArrayRef<mlir::utils::IteratorType>{
            mlir::utils::IteratorType::parallel,
            mlir::utils::IteratorType::parallel,
            mlir::utils::IteratorType::reduction},
        [&](mlir::OpBuilder &body, mlir::Location l, mlir::ValueRange v) {
          auto left = flushF32(body, l, v[0]), right = flushF32(body, l, v[1]);
          auto raw = mlir::arith::MulFOp::create(body, l, left, right);
          auto product =
              flushF32(body, l, flushF32Product(body, l, raw, left, right));
          auto sum = mlir::arith::AddFOp::create(body, l, v[2], product);
          mlir::linalg::YieldOp::create(body, l, normalize(body, l, sum));
        });
  }
  mlir::func::ReturnOp::create(b, loc);
  if (mlir::failed(mlir::verify(m)))
    throw std::runtime_error("matmul CPU IR verification failed");
}
struct CompiledMatmulF32CPU::Impl {
  detail::MatmulSignature signature;
  std::string ir;
  std::unique_ptr<mlir::ExecutionEngine> engine;
  using Function = void (*)(StridedMemRefType<float, 1> *,
                            StridedMemRefType<float, 1> *,
                            StridedMemRefType<float, 1> *);
  Function function = nullptr;
};
CompiledMatmulF32CPU::CompiledMatmulF32CPU(std::unique_ptr<Impl> state)
    : impl(std::move(state)) {}
CompiledMatmulF32CPU::~CompiledMatmulF32CPU() = default;
CompiledMatmulF32CPU::CompiledMatmulF32CPU(CompiledMatmulF32CPU &&) noexcept =
    default;
CompiledMatmulF32CPU &
CompiledMatmulF32CPU::operator=(CompiledMatmulF32CPU &&) noexcept = default;
const std::string &CompiledMatmulF32CPU::llvmIR() const {
  if (!impl)
    throw std::logic_error("moved-from compiled matmul CPU object");
  return impl->ir;
}
CompiledMatmulF32CPU
compileMatmulF32CPU(const std::string &source,
                    std::span<const ShapedTensorArgumentSpec> args) {
  if (std::fegetround() != FE_TONEAREST)
    throw std::invalid_argument(
        "matmul requires round-to-nearest host environment");
  auto state = std::make_unique<CompiledMatmulF32CPU::Impl>();
  state->signature = detail::compileMatmulSignature(source, args);
  const auto &plan = state->signature.prepared.plan;
  if (!plan.outputCount || !plan.k)
    return CompiledMatmulF32CPU(std::move(state));
  detail::initializeTensorCPU();
  mlir::DialectRegistry registry;
  mlir::registerBuiltinDialectTranslation(registry);
  mlir::registerLLVMDialectTranslation(registry);
  mlir::MLIRContext context(registry);
  auto module = mlir::OwningOpRef<mlir::ModuleOp>(
      mlir::ModuleOp::create(mlir::UnknownLoc::get(&context)));
  // Batches repeat one compiled matrix product.
  const auto m = static_cast<int64_t>(plan.m), k = static_cast<int64_t>(plan.k),
             n = static_cast<int64_t>(plan.n);
  buildMatmulCPU(*module, makeMatmulPlan(std::array{m, k}, std::array{k, n}));
  mlir::PassManager pm(&context);
  pm.addNestedPass<mlir::func::FuncOp>(mlir::createConvertLinalgToLoopsPass());
  pm.addPass(mlir::createLowerAffinePass());
  pm.addPass(mlir::createSCFToControlFlowPass());
  pm.addPass(mlir::createConvertControlFlowToLLVMPass());
  pm.addPass(mlir::createArithToLLVMConversionPass());
  pm.addPass(mlir::createFinalizeMemRefToLLVMConversionPass());
  pm.addPass(mlir::createConvertFuncToLLVMPass());
  pm.addPass(mlir::createReconcileUnrealizedCastsPass());
  if (mlir::failed(pm.run(*module)))
    throw std::runtime_error("matmul CPU LLVM lowering failed");
  {
    llvm::raw_string_ostream os(state->ir);
    module->print(os);
  }
  bool llvmOnly = true;
  module->walk([&](mlir::Operation *op) {
    if (op != module->getOperation() &&
        op->getDialect()->getNamespace() != "llvm")
      llvmOnly = false;
  });
  if (!llvmOnly)
    throw std::runtime_error("matmul lowering left non-LLVM operations");
  mlir::ExecutionEngineOptions options;
  auto transform = mlir::makeOptimizingTransformer(2, 0, nullptr);
  options.transformer = transform;
  auto engine = mlir::ExecutionEngine::create(*module, options);
  if (!engine)
    throw std::runtime_error(llvm::toString(engine.takeError()));
  auto function = (*engine)->lookup("_mlir_ciface_matmul_korder");
  if (!function)
    throw std::runtime_error(llvm::toString(function.takeError()));
  state->function =
      reinterpret_cast<CompiledMatmulF32CPU::Impl::Function>(*function);
  state->engine = std::move(*engine);
  return CompiledMatmulF32CPU(std::move(state));
}
ShapedTensorF32Result CompiledMatmulF32CPU::execute(
    std::span<const ShapedTensorF32Argument> args) const {
  if (!impl)
    throw std::logic_error("moved-from compiled matmul CPU object");
  if (std::fegetround() != FE_TONEAREST)
    throw std::invalid_argument(
        "matmul requires round-to-nearest host environment");
  auto prepared = detail::validateMatmulSignature(impl->signature, args);
  const auto &plan = prepared.plan;
  ShapedTensorF32Result result{std::vector<float>(plan.outputCount),
                               plan.outputShape()};
  if (!plan.outputCount || !plan.k)
    return result;
  auto descriptor = [](const float *data, size_t count) {
    auto p = const_cast<float *>(data);
    return StridedMemRefType<float, 1>{
        p, p, 0, {static_cast<int64_t>(count)}, {1}};
  };
  const auto leftBatch = plan.leftBatch(), rightBatch = plan.rightBatch();
  const size_t left = plan.m * plan.k, right = plan.k * plan.n,
               output = plan.m * plan.n;
  for (size_t batch = 0; batch < plan.batch; ++batch) {
    auto a = descriptor(args[prepared.left].values.data() +
                            applyIndexTerms(leftBatch, batch) * left,
                        left),
         b = descriptor(args[prepared.right].values.data() +
                            applyIndexTerms(rightBatch, batch) * right,
                        right),
         out = descriptor(result.values.data() + batch * output, output);
    impl->function(&a, &b, &out);
  }
  return result;
}
ShapedTensorF32Result
runMatmulF32CPU(const std::string &source,
                std::span<const ShapedTensorF32Argument> args,
                std::string *dump) {
  if (dump)
    dump->clear();
  // Preserve one-shot input validation before compilation/allocation.
  validateMatmulArguments(source, args);
  std::vector<ShapedTensorArgumentSpec> specs;
  for (const auto &arg : args)
    specs.push_back({arg.name, arg.values.size(), arg.shape});
  if (dump) {
    auto compiled = compileMatmulF32CPU(source, specs);
    *dump = compiled.llvmIR();
    return compiled.execute(args);
  }
  std::string key;
  detail::appendKey(key, source);
  detail::appendKey(key, std::span<const ShapedTensorArgumentSpec>(specs));
  return detail::cachedCPU<CompiledMatmulF32CPU>(
             key, [&] { return compileMatmulF32CPU(source, specs); })
      ->execute(args);
}
} // namespace sconeml::tensor
