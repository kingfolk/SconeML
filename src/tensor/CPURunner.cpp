#include "src/tensor/CPURunner.h"
#include "src/dialect/LetAlgDialect.h"
#include "src/tensor/ElementaryF32.h"
#include "src/tensor/F32Support.h"
#include "src/tensor/TensorFrontend.h"

#include "src/conversion/ClosureConversion.h"
#include "src/conversion/LowerTensorToSCF.h"
#include "src/conversion/LowerToLLVM.h"
#include "src/conversion/UnwrapLet.h"

#include "mlir/Conversion/AffineToStandard/AffineToStandard.h"
#include "mlir/Conversion/ArithToLLVM/ArithToLLVM.h"
#include "mlir/Conversion/Passes.h"
#include "mlir/Conversion/ReconcileUnrealizedCasts/ReconcileUnrealizedCasts.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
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
#include "llvm/Support/Error.h"
#include "llvm/Support/raw_ostream.h"

#include <array>
#include <cfenv>
#include <cstdlib>
#include <memory>
#include <stdexcept>

namespace sconeml::tensor {
namespace {

// Translation has already checked the product.
size_t tensorElementCount(std::span<const int64_t> shape) {
  size_t count = 1;
  for (auto extent : shape)
    count *= static_cast<size_t>(extent);
  return count;
}

[[noreturn]] void throwLLVMError(llvm::Error error,
                                 const std::string &message) {
  throw std::runtime_error(message + ": " + llvm::toString(std::move(error)));
}

// The host build of the functions that Metal kernels call.
constexpr std::pair<const char *, float (*)(float)> ElementaryFunctions[] = {
    {"elementary_sqrt", elementary::elementary_sqrt},
    {"elementary_exp", elementary::elementary_exp},
    {"elementary_log", elementary::elementary_log},
    {"elementary_tanh", elementary::elementary_tanh}};
void callElementaryFunctions(mlir::ModuleOp module) {
  llvm::SmallVector<mlir::Operation *> operations;
  module.walk([&](mlir::Operation *op) {
    if (!elementaryF32Function(op).empty())
      operations.push_back(op);
  });
  mlir::OpBuilder b(module.getContext());
  for (auto *op : operations) {
    auto name = elementaryF32Function(op);
    if (!module.lookupSymbol(name)) {
      b.setInsertionPointToEnd(module.getBody());
      mlir::func::FuncOp::create(
          b, op->getLoc(), name,
          b.getFunctionType(b.getF32Type(), b.getF32Type()))
          .setPrivate();
    }
    b.setInsertionPoint(op);
    auto call = mlir::func::CallOp::create(b, op->getLoc(), name,
                                           b.getF32Type(), op->getOperands());
    op->replaceAllUsesWith(call);
    op->erase();
  }
}

void lowerToLLVM(mlir::ModuleOp module, bool shaped) {
  if (shaped) {
    validateShapedTensorExpression(module);
    callElementaryFunctions(module);
  }
  mlir::PassManager passes(module.getContext());
  module.walk([](mlir::Operation *op) {
    if (isMixedConversion(op))
      throw std::invalid_argument("CPU maps have one element type");
  });
  if (shaped) {
    passes.addNestedPass<mlir::func::FuncOp>(mlir::createConvertLinalgToLoopsPass());
    passes.addPass(mlir::createLowerAffinePass());
  }
  passes.addPass(sconeml::createUnwrapLetPass());
  passes.addPass(sconeml::createClosureConversionPass());
  passes.addPass(sconeml::createLowerTensorToSCFPass());
  passes.addPass(sconeml::createLowerToLLVMPass());
  passes.addPass(mlir::createSCFToControlFlowPass());
  passes.addPass(mlir::createConvertControlFlowToLLVMPass());
  passes.addPass(mlir::createArithToLLVMConversionPass());
  passes.addPass(mlir::createFinalizeMemRefToLLVMConversionPass());
  passes.addPass(mlir::createConvertFuncToLLVMPass());
  passes.addPass(mlir::createReconcileUnrealizedCastsPass());
  if (mlir::failed(passes.run(module)))
    throw std::runtime_error("tensor CPU lowering to LLVM failed");
  if (mlir::failed(mlir::verify(module)))
    throw std::runtime_error("lowered tensor LLVM module failed verification");
}

std::unique_ptr<mlir::MLIRContext> makeCPUContext() {
  detail::initializeTensorCPU();

  mlir::DialectRegistry registry;
  mlir::registerBuiltinDialectTranslation(registry);
  mlir::registerLLVMDialectTranslation(registry);
  auto context = std::make_unique<mlir::MLIRContext>(registry);
  context->getOrLoadDialect<sconeml::letalg::LetAlgDialect>();
  context->getOrLoadDialect<mlir::arith::ArithDialect>();
  context->getOrLoadDialect<mlir::linalg::LinalgDialect>();
  context->getOrLoadDialect<mlir::cf::ControlFlowDialect>();
  context->getOrLoadDialect<mlir::func::FuncDialect>();
  context->getOrLoadDialect<mlir::LLVM::LLVMDialect>();
  context->getOrLoadDialect<mlir::memref::MemRefDialect>();
  context->getOrLoadDialect<mlir::scf::SCFDialect>();

  return context;
}

std::unique_ptr<mlir::ExecutionEngine> compileCPU(mlir::ModuleOp module,
                                                std::string *loweredLLVMIR,
                                                bool shaped = false) {
  lowerToLLVM(module, shaped);
  module.walk([&](mlir::Operation *op) {
    if (op != module.getOperation() &&
        op->getDialect()->getNamespace() != "llvm")
      throw std::runtime_error("CPU lowering left non-LLVM operations");
  });
  if (loweredLLVMIR) {
    llvm::raw_string_ostream stream(*loweredLLVMIR);
    module.print(stream);
  }
  mlir::ExecutionEngineOptions options;
  // ExecutionEngineOptions holds a non-owning function_ref.
  auto transformer = mlir::makeOptimizingTransformer(2, 0, nullptr);
  options.transformer = transformer;
  auto engine = mlir::ExecutionEngine::create(module, options);
  if (!engine)
    throwLLVMError(engine.takeError(), "could not create CPU JIT");
  (*engine)->registerSymbols([](llvm::orc::MangleAndInterner interner) {
    llvm::orc::SymbolMap symbols;
    for (auto [name, function] : ElementaryFunctions)
      symbols[interner(name)] = {llvm::orc::ExecutorAddr::fromPtr(function),
                                 llvm::JITSymbolFlags::Exported};
    return symbols;
  });
  return std::move(*engine);
}

template <typename T, typename Argument>
void invokeFlatBuffers(void *function, std::span<const Argument> arguments,
                       std::vector<T> &output) {
  // MLIR's descriptor ABI uses mutable pointers even for read-only inputs.
  // The verified map reads input and writes only the independent output.
  using Descriptor = StridedMemRefType<T, 1>;
  std::array<Descriptor, 3> inputs;
  for (size_t i = 0; i < arguments.size(); ++i) {
    auto *data = const_cast<T *>(arguments[i].values.data());
    inputs[i] = {data, data, 0, {static_cast<int64_t>(arguments[i].values.size())}, {1}};
  }
  Descriptor out{output.data(), output.data(), 0,
                 {static_cast<int64_t>(output.size())}, {1}};
  // Match the generated C-interface signature exactly for each supported arity.
  switch (arguments.size()) {
  case 1:
    reinterpret_cast<void (*)(Descriptor *, Descriptor *)>(function)(&inputs[0], &out);
    break;
  case 2:
    reinterpret_cast<void (*)(Descriptor *, Descriptor *, Descriptor *)>(function)(
        &inputs[0], &inputs[1], &out);
    break;
  case 3:
    reinterpret_cast<void (*)(Descriptor *, Descriptor *, Descriptor *, Descriptor *)>(function)(
        &inputs[0], &inputs[1], &inputs[2], &out);
    break;
  }
}

} // namespace

std::vector<int32_t> runTensorLiteralCPU(const std::string &source,
                                         std::string *loweredLLVMIR) {
  auto context = makeCPUContext();
  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::ModuleOp::create(mlir::UnknownLoc::get(context.get()));
  translateTensorSource(*module, source);

  auto engine = compileCPU(*module, loweredLLVMIR);

  auto maybeFunction = engine->lookup("_mlir_ciface_tensor_literal");
  if (!maybeFunction)
    throwLLVMError(maybeFunction.takeError(), "CPU JIT lookup failed");
  using TensorFunction = void (*)(StridedMemRefType<int32_t, 1> *);
  auto functionPointer = reinterpret_cast<TensorFunction>(*maybeFunction);
  StridedMemRefType<int32_t, 1> descriptor{};
  functionPointer(&descriptor);

  std::vector<int32_t> output;
  output.reserve(descriptor.sizes[0]);
  for (int64_t i = 0; i < descriptor.sizes[0]; ++i)
    output.push_back(
        descriptor.data[descriptor.offset + i * descriptor.strides[0]]);
  std::free(descriptor.basePtr);
  return output;
}

std::vector<int32_t> runTensorCPU(const std::string &expression,
                                 std::span<const TensorArgument> arguments,
                                 std::string *loweredLLVMIR) {
  if (loweredLLVMIR)
    loweredLLVMIR->clear();
  std::vector<TensorArgumentSpec> specs;
  for (const auto &argument : arguments)
    specs.push_back({argument.name, argument.values.size()});
  auto context = makeCPUContext();
  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::ModuleOp::create(mlir::UnknownLoc::get(context.get()));
  translateTensorExpression(*module, expression, specs);

  const auto input = arguments.front().values;
  if (input.size() > std::vector<int32_t>().max_size())
    throw std::invalid_argument("tensor element count exceeds host buffer range");
  // Validate even empty expressions before returning, without creating a JIT.
  if (input.empty())
    return {};
  std::vector<int32_t> output(input.size());
  auto engine = compileCPU(*module, loweredLLVMIR);
  auto function = engine->lookup("_mlir_ciface_tensor_expression");
  if (!function)
    throwLLVMError(function.takeError(), "CPU JIT lookup failed");
  invokeFlatBuffers(*function, arguments, output);
  return output;
}

namespace {
// Checks the arguments and compiles their map, or finds it compiled. A request
// for the lowered IR always compiles.
template <class Translate>
std::shared_ptr<const detail::CPUKernel>
shapedKernel(std::string key, std::span<const ShapedTensorArgumentSpec> specs,
             std::string *loweredLLVMIR, Translate translate) {
  auto compile = [&] {
    auto context = makeCPUContext();
    mlir::OwningOpRef<mlir::ModuleOp> module =
        mlir::ModuleOp::create(mlir::UnknownLoc::get(context.get()));
    detail::CPUKernel kernel;
    kernel.shape = translate(*module, specs);
    if (!tensorElementCount(kernel.shape))
      return kernel;
    kernel.engine = compileCPU(*module, loweredLLVMIR, true);
    auto function =
        kernel.engine->lookup("_mlir_ciface_shaped_tensor_expression");
    if (!function)
      throwLLVMError(function.takeError(), "shaped CPU JIT lookup failed");
    kernel.function = *function;
    return kernel;
  };
  if (loweredLLVMIR)
    return std::make_shared<const detail::CPUKernel>(compile());
  detail::appendKey(key, specs);
  return detail::cachedCPU<detail::CPUKernel>(key, compile);
}
template <class Translate>
ShapedTensorResult
runShapedCPU(std::string key, std::span<const ShapedTensorArgument> arguments,
             std::string *loweredLLVMIR, Translate translate) {
  if (loweredLLVMIR)
    loweredLLVMIR->clear();
  std::vector<ShapedTensorArgumentSpec> specs;
  std::vector<TensorArgument> flat;
  for (const auto &argument : arguments) {
    specs.push_back({argument.name, argument.values.size(), argument.shape});
    flat.push_back({argument.name, argument.values});
  }
  const auto kernel =
      shapedKernel("i32 " + key, specs, loweredLLVMIR, translate);
  ShapedTensorResult result{
      std::vector<int32_t>(tensorElementCount(kernel->shape)), kernel->shape};
  if (kernel->function)
    invokeFlatBuffers(kernel->function, std::span<const TensorArgument>(flat),
                      result.values);
  return result;
}

template <class Translate>
ShapedTensorF32Result
runShapedF32CPU(std::string key,
                std::span<const ShapedTensorF32Argument> arguments,
                std::string *loweredLLVMIR, Translate translate) {
  if (loweredLLVMIR)
    loweredLLVMIR->clear();
  if (std::fegetround() != FE_TONEAREST)
    throw std::invalid_argument(
        "f32-ftz requires round-to-nearest host environment");
  std::vector<ShapedTensorArgumentSpec> specs;
  for (const auto &argument : arguments) {
    if (!argument.values.empty() && !argument.values.data())
      throw std::invalid_argument(
          "f32 nonempty input requires nonnull storage");
    specs.push_back({argument.name, argument.values.size(), argument.shape});
  }
  const auto kernel =
      shapedKernel("f32 " + key, specs, loweredLLVMIR, translate);
  ShapedTensorF32Result result{
      std::vector<float>(tensorElementCount(kernel->shape)), kernel->shape};
  if (kernel->function)
    invokeFlatBuffers(kernel->function, arguments, result.values);
  return result;
}
std::string mapKey(const std::string &expression) {
  std::string key = "text ";
  detail::appendKey(key, expression);
  return key;
}
std::string mapKey(const ScalarProgram &program) {
  std::string key = "graph ";
  detail::appendKey(key, program);
  return key;
}

// The JIT wrapper binds at most three buffers.
void requireCPUArity(size_t count) {
  if (count > 3)
    throw std::invalid_argument("CPU map supports at most three inputs");
}
} // namespace
ShapedTensorResult
runShapedTensorCPU(const std::string &expression,
                   std::span<const ShapedTensorArgument> arguments,
                   std::string *loweredLLVMIR) {
  return runShapedCPU(mapKey(expression), arguments, loweredLLVMIR,
                      [&](mlir::ModuleOp module, const auto &specs) {
                        return translateShapedTensorExpression(
                            module, expression, specs);
                      });
}
ShapedTensorF32Result
runShapedTensorF32CPU(const std::string &expression,
                      std::span<const ShapedTensorF32Argument> arguments,
                      std::string *loweredLLVMIR) {
  return runShapedF32CPU(mapKey(expression), arguments, loweredLLVMIR,
                         [&](mlir::ModuleOp module, const auto &specs) {
                           return translateShapedTensorF32Expression(
                               module, expression, specs);
                         });
}
ShapedTensorResult
runShapedTensorCPU(const ScalarProgram &program,
                   std::span<const ShapedTensorArgument> arguments) {
  requireCPUArity(arguments.size());
  return runShapedCPU(mapKey(program), arguments, nullptr,
                      [&](mlir::ModuleOp module, const auto &specs) {
                        return translateShapedTensorMap(module, program, specs,
                                                        false);
                      });
}
ShapedTensorF32Result
runShapedTensorF32CPU(const ScalarProgram &program,
                      std::span<const ShapedTensorF32Argument> arguments) {
  requireCPUArity(arguments.size());
  return runShapedF32CPU(mapKey(program), arguments, nullptr,
                         [&](mlir::ModuleOp module, const auto &specs) {
                           return translateShapedTensorMap(module, program,
                                                           specs, true);
                         });
}
} // namespace sconeml::tensor
