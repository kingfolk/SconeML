#include "src/conversion/MetalExporter.h"
#include "src/conversion/ShapedGPUIndexing.h"
#include "src/kernel/KernelProgram.h"
#include "src/tensor/F32Support.h"
#include "src/tensor/TensorFrontend.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Verifier.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/TypeSwitch.h"

#include <iterator>
#include <limits>

namespace sconeml {
namespace {

void reject(mlir::Operation *op, llvm::StringRef reason) {
  op->emitOpError("MSL export: ") << reason;
}

bool isGlobalBuffer(mlir::Type type) {
  auto buffer = mlir::dyn_cast<mlir::MemRefType>(type);
  if (!buffer || buffer.getRank() != 1 || !buffer.isDynamicDim(0) ||
      (!buffer.getElementType().isSignlessInteger(32) &&
       !buffer.getElementType().isSignlessInteger(16) &&
       !buffer.getElementType().isF16() && !buffer.getElementType().isF32()) ||
      !buffer.getLayout().isIdentity())
    return false;
  auto space = mlir::dyn_cast_or_null<mlir::gpu::AddressSpaceAttr>(
      buffer.getMemorySpace());
  return space && space.getValue() == mlir::gpu::AddressSpace::Global;
}

bool supportedOperation(mlir::Operation *op) {
  return mlir::isa<
             mlir::ModuleOp, mlir::gpu::GPUModuleOp, mlir::gpu::GPUFuncOp,
             mlir::gpu::BlockIdOp, mlir::gpu::BlockDimOp, mlir::gpu::ThreadIdOp,
             mlir::gpu::ReturnOp, mlir::arith::ConstantOp, mlir::arith::AddIOp,
             mlir::arith::SubIOp, mlir::arith::MulIOp,
             mlir::arith::IndexCastUIOp, mlir::arith::CmpIOp, mlir::scf::IfOp,
             mlir::scf::YieldOp, mlir::memref::LoadOp, mlir::memref::StoreOp,
             mlir::arith::AddFOp, mlir::arith::SubFOp, mlir::arith::MulFOp,
             mlir::arith::BitcastOp, mlir::arith::AndIOp, mlir::arith::OrIOp,
             mlir::arith::ShRUIOp, mlir::arith::ShRSIOp, mlir::arith::SelectOp,
             mlir::arith::XOrIOp, mlir::arith::DivFOp, mlir::arith::CmpFOp>(
             op) ||
         tensor::isMixedConversion(op) ||
         !tensor::elementaryF32Function(op).empty();
}

mlir::FailureOr<std::optional<BroadcastIndexPlan>>
readBroadcastPlan(mlir::ModuleOp module, mlir::gpu::GPUFuncOp kernel,
                  size_t arity) {
  auto attr = module->getAttr("sconeml.broadcast");
  auto marker = kernel->getAttr("sconeml.broadcast_kernel");
  auto stridesAttr = module->getAttr("sconeml.input_strides");
  if (!attr && !marker && !stridesAttr)
    return std::optional<BroadcastIndexPlan>{};
  auto fail = [&]() -> mlir::FailureOr<std::optional<BroadcastIndexPlan>> {
    reject(module, "invalid broadcast kernel metadata");
    return mlir::failure();
  };
  if (!attr || !marker || !mlir::isa<mlir::UnitAttr>(marker) ||
      module->hasAttr("sconeml.shaped") ||
      kernel->hasAttr("sconeml.shaped_kernel"))
    return fail();
  auto metadata = mlir::dyn_cast<mlir::DictionaryAttr>(attr);
  auto shape = metadata ? metadata.getAs<mlir::DenseI64ArrayAttr>("shape")
                        : mlir::DenseI64ArrayAttr();
  auto shapes = metadata ? metadata.getAs<mlir::ArrayAttr>("input_shapes")
                         : mlir::ArrayAttr();
  auto counts = metadata
                    ? metadata.getAs<mlir::DenseI64ArrayAttr>("input_counts")
                    : mlir::DenseI64ArrayAttr();
  auto output = metadata ? metadata.getAs<mlir::IntegerAttr>("output_count")
                         : mlir::IntegerAttr();
  if (!metadata || metadata.size() != 4 || !shape || !shapes || !counts ||
      !output || shapes.size() != arity || counts.size() != arity ||
      !output.getType().isSignlessInteger(64))
    return fail();
  using Arrays = std::vector<std::vector<int64_t>>;
  auto read = [&](mlir::ArrayAttr source, Arrays &target) {
    for (auto attribute : source) {
      auto input = mlir::dyn_cast<mlir::DenseI64ArrayAttr>(attribute);
      if (!input)
        return false;
      target.emplace_back(input.asArrayRef().begin(), input.asArrayRef().end());
    }
    return target.size() == arity;
  };
  Arrays inputs, strides;
  if (!read(shapes, inputs))
    return fail();
  if (stridesAttr) {
    auto array = mlir::dyn_cast<mlir::ArrayAttr>(stridesAttr);
    if (!array || !read(array, strides))
      return fail();
  } else
    for (const auto &input : inputs)
      strides.push_back(input.size() > tensor::MaxTensorRank
                            ? std::vector<int64_t>{}
                            : tensor::rowMajorStrides(input));
  try {
    auto plan = makeBroadcastIndexPlan(
        inputs, strides,
        {shape.asArrayRef().begin(), shape.asArrayRef().end()});
    if (output.getInt() < 0 || static_cast<uint64_t>(output.getInt()) !=
                                   plan.layout.outputElementCount)
      return fail();
    for (size_t i = 0; i < arity; ++i)
      if (counts[i] < 0 ||
          static_cast<uint64_t>(counts[i]) != plan.layout.inputElementCounts[i])
        return fail();
    return std::optional<BroadcastIndexPlan>{std::move(plan)};
  } catch (const std::exception &) {
    return fail();
  }
}

// Consume only the canonical index prefix for this input. Scalar values and
// index values remain separate: no arbitrary index arithmetic is authorized.
mlir::Value readInputIndex(mlir::Block &body, mlir::Block::iterator &cursor,
                           mlir::Operation *store, mlir::Value index,
                           llvm::ArrayRef<tensor::IndexTerm> terms) {
  auto take = [&]() -> mlir::Operation * {
    if (cursor == body.end() || &*cursor == store)
      return nullptr;
    return &*cursor++;
  };
  auto constant = [&](uint64_t expected) -> mlir::Value {
    auto op = mlir::dyn_cast_or_null<mlir::arith::ConstantOp>(take());
    auto value = op ? mlir::dyn_cast<mlir::IntegerAttr>(op.getValue())
                    : mlir::IntegerAttr();
    return op && op.getType().isIndex() && value &&
                   value.getValue().getZExtValue() == expected
               ? op.getResult()
               : mlir::Value();
  };
  // One operation of the expected kind on exactly these operands, without
  // exactness or no-wrap promises.
  auto arithmetic = [&]<class Op>(Op, mlir::Value left,
                                  mlir::Value right) -> mlir::Value {
    auto op = left && right ? mlir::dyn_cast_or_null<Op>(take()) : Op();
    if (!op || !op.getType().isIndex() || op.getLhs() != left ||
        op.getRhs() != right)
      return {};
    if constexpr (std::is_same_v<Op, mlir::arith::DivUIOp>) {
      if (op.getIsExact())
        return {};
    } else if (auto flags = mlir::dyn_cast<
                   mlir::arith::ArithIntegerOverflowFlagsInterface>(
                   op.getOperation());
               flags && (flags.hasNoSignedWrap() || flags.hasNoUnsignedWrap()))
      return {};
    return op.getResult();
  };
  if (terms.empty())
    return constant(0);
  // Positive divisors and moduli are proved by nonempty output metadata.
  mlir::Value sum;
  for (const auto &term : terms) {
    auto value = index;
    if (term.divisor != 1)
      value = arithmetic(mlir::arith::DivUIOp(), value, constant(term.divisor));
    if (value && term.modulus)
      value = arithmetic(mlir::arith::RemUIOp(), value, constant(term.modulus));
    if (value && term.stride != 1)
      value = arithmetic(mlir::arith::MulIOp(), value, constant(term.stride));
    if (value && sum)
      value = arithmetic(mlir::arith::AddIOp(), sum, value);
    if (!value)
      return {};
    sum = value;
  }
  return sum;
}

// A validated kernel. Its thread i loads one element of each input, evaluates
// the scalar operations and stores the result as element i.
struct Map {
  mlir::gpu::GPUFuncOp kernel;
  std::optional<BroadcastIndexPlan> broadcast;
  llvm::SmallVector<mlir::Value> loaded;
  mlir::Block::iterator scalars, store;
  mlir::Value result;
};
// Validate the complete envelope before emitting any source. This is a
// restricted exporter, not a general lowering of arbitrary MLIR index values.
mlir::FailureOr<Map> validate(mlir::ModuleOp module) {
  if (mlir::failed(mlir::verify(module))) {
    reject(module, "input IR verification failed");
    return mlir::failure();
  }
  auto walk = module.walk([&](mlir::Operation *op) {
    if (!supportedOperation(op) &&
        !(module->hasAttr("sconeml.broadcast") &&
          mlir::isa<mlir::arith::DivUIOp, mlir::arith::RemUIOp>(op))) {
      reject(op, "unsupported operation");
      return mlir::WalkResult::interrupt();
    }
    return mlir::WalkResult::advance();
  });
  if (walk.wasInterrupted())
    return mlir::failure();
  auto devices = module.getOps<mlir::gpu::GPUModuleOp>();
  if (!llvm::hasSingleElement(module.getBody()->getOperations()) ||
      !llvm::hasSingleElement(devices)) {
    reject(module, "expected exactly one gpu.module");
    return mlir::failure();
  }
  auto device = *devices.begin();
  auto kernels = device.getOps<mlir::gpu::GPUFuncOp>();
  if (!llvm::hasSingleElement(device.getBody()->getOperations()) ||
      !llvm::hasSingleElement(kernels)) {
    reject(device, "expected exactly one defined GPU kernel");
    return mlir::failure();
  }
  auto kernel = *kernels.begin();
  auto type = kernel.getFunctionType();
  auto profile =
      module->getAttrOfType<mlir::StringAttr>("sconeml.float_profile");
  const bool mixed = profile && profile.getValue() == MixedFloatProfile;
  const auto parameters = type.getNumInputs();
  bool signature =
      kernel.isKernel() && llvm::hasSingleElement(kernel.getBody()) &&
      parameters >= 3 &&
      parameters <=
          (module->hasAttr("sconeml.broadcast") ? tensor::MaxMapInputs : 3) +
              2 && type.getNumResults() == 0;
  if (signature) {
    signature = kernel.getBody().front().getNumArguments() == parameters &&
                type.getInput(parameters - 1).isSignlessInteger(32);
    for (unsigned i = 0; i + 1 < parameters; ++i) {
      signature &= isGlobalBuffer(type.getInput(i));
      if (signature && !mixed)
        signature &=
            mlir::cast<mlir::MemRefType>(type.getInput(i)).getElementType() ==
            mlir::cast<mlir::MemRefType>(type.getInput(0)).getElementType();
    }
  }
  if (!signature) {
    reject(kernel,
           "expected global identity-layout rank-1 dynamic i32 "
           "input/output and an i32 count, with no memory attributions");
    return mlir::failure();
  }
  const auto elementType =
      mlir::cast<mlir::MemRefType>(type.getInput(0)).getElementType();
  const bool f32 = !mixed && elementType.isF32();
  bool words = !mixed && !elementType.isF16();
  for (unsigned i = 0; mixed && i + 1 < parameters; ++i)
    words |= mlir::cast<mlir::MemRefType>(type.getInput(i))
                 .getElementType()
                 .isSignlessInteger(16);
  if (mixed ? words || !module->hasAttr("sconeml.broadcast") : !words) {
    reject(kernel, "invalid element types for the floating-point profile");
    return mlir::failure();
  }
  auto element = module->getAttrOfType<mlir::TypeAttr>("sconeml.element_type");
  auto bytes =
      module->getAttrOfType<mlir::IntegerAttr>("sconeml.element_bytes");
  if (f32 ? (!profile || profile.getValue() != "f32-ftz" || !element ||
             element.getValue() != elementType || !bytes ||
             !bytes.getType().isSignlessInteger(64) || bytes.getInt() != 4 ||
             !module->hasAttr("sconeml.broadcast"))
          : ((!mixed && module->hasAttr("sconeml.float_profile")) ||
             module->hasAttr("sconeml.element_type") ||
             module->hasAttr("sconeml.element_bytes"))) {
    reject(
        module,
        "invalid element dtype/byte size or floating-point profile metadata");
    return mlir::failure();
  }
  const unsigned inputCount = parameters - 2;
  auto broadcastResult = readBroadcastPlan(module, kernel, inputCount);
  if (mlir::failed(broadcastResult))
    return mlir::failure();
  const auto &broadcast = *broadcastResult;
  auto &entry = kernel.getBody().front();
  llvm::SmallVector<mlir::Operation *> ops;
  for (auto &op : entry)
    ops.push_back(&op);
  const llvm::StringRef expected[] = {
      "gpu.block_id", "gpu.block_dim", "gpu.thread_id",
      "arith.muli",   "arith.addi",    "arith.index_castui",
      "arith.cmpi",   "scf.if",        "gpu.return"};
  if (ops.size() != std::size(expected)) {
    reject(kernel,
           "expected the one-dimensional map index/guard/return envelope");
    return mlir::failure();
  }
  for (size_t i = 0; i < ops.size(); ++i)
    if (ops[i]->getName().getStringRef() != expected[i]) {
      reject(ops[i], "unexpected operation in the map kernel envelope");
      return mlir::failure();
    }
  auto block = mlir::cast<mlir::gpu::BlockIdOp>(ops[0]);
  auto width = mlir::cast<mlir::gpu::BlockDimOp>(ops[1]);
  auto thread = mlir::cast<mlir::gpu::ThreadIdOp>(ops[2]);
  auto base = mlir::cast<mlir::arith::MulIOp>(ops[3]);
  auto index = mlir::cast<mlir::arith::AddIOp>(ops[4]);
  auto count = mlir::cast<mlir::arith::IndexCastUIOp>(ops[5]);
  auto cmp = mlir::cast<mlir::arith::CmpIOp>(ops[6]);
  auto guard = mlir::cast<mlir::scf::IfOp>(ops[7]);
  if (block.getDimension() != mlir::gpu::Dimension::x ||
      width.getDimension() != mlir::gpu::Dimension::x ||
      thread.getDimension() != mlir::gpu::Dimension::x ||
      base.getLhs() != block.getResult() ||
      base.getRhs() != width.getResult() ||
      index.getLhs() != base.getResult() ||
      index.getRhs() != thread.getResult() ||
      count.getIn() != entry.getArgument(inputCount + 1) ||
      !count.getType().isIndex() ||
      cmp.getPredicate() != mlir::arith::CmpIPredicate::ult ||
      cmp.getLhs() != index.getResult() || cmp.getRhs() != count.getResult() ||
      guard.getCondition() != cmp.getResult() || guard.getNumResults() != 0 ||
      !guard.getElseRegion().empty() ||
      !llvm::hasSingleElement(guard.getThenRegion())) {
    reject(kernel,
           "expected x-dimensional linear indexing, unsigned count "
           "cast/comparison, and a result-free bounds guard without else");
    return mlir::failure();
  }
  for (auto *op : {ops[3], ops[4]}) {
    auto flags =
        mlir::cast<mlir::arith::ArithIntegerOverflowFlagsInterface>(op);
    if (flags.hasNoSignedWrap() || flags.hasNoUnsignedWrap()) {
      reject(op, "no-wrap promises are not supported");
      return mlir::failure();
    }
  }

  auto &body = guard.getThenRegion().front();
  if (body.getOperations().size() < inputCount + 2) {
    reject(guard,
           "expected a guarded load, scalar computation, store and yield");
    return mlir::failure();
  }
  auto store =
      mlir::dyn_cast<mlir::memref::StoreOp>(&*std::prev(body.end(), 2));
  auto yield = mlir::dyn_cast<mlir::scf::YieldOp>(&body.back());
  if (!store || !yield || yield.getNumOperands() != 0 ||
      store.getMemref() != entry.getArgument(inputCount) ||
      store.getIndices().size() != 1 ||
      store.getIndices()[0] != index.getResult()) {
    reject(guard,
           "expected input[index] load and output[index] store inside guard");
    return mlir::failure();
  }
  llvm::DenseSet<mlir::Value> scalars;
  llvm::SmallVector<mlir::Value> loaded;
  auto scalarBegin = body.begin();
  for (unsigned i = 0; i < inputCount; ++i) {
    auto expectedIndex =
        broadcast ? readInputIndex(body, scalarBegin, store.getOperation(),
                                   index.getResult(), broadcast->inputs[i])
                  : index.getResult();
    auto load = scalarBegin != body.end()
                    ? mlir::dyn_cast<mlir::memref::LoadOp>(&*scalarBegin)
                    : mlir::memref::LoadOp();
    if (!expectedIndex || !load || load.getMemref() != entry.getArgument(i) ||
        load.getIndices().size() != 1 ||
        load.getIndices()[0] != expectedIndex) {
      reject(guard, broadcast
                        ? "input index does not match verified broadcast map"
                        : "expected input[index] load and output[index] store "
                          "inside guard");
      return mlir::failure();
    }
    ++scalarBegin;
    scalars.insert(load.getResult());
    loaded.push_back(load.getResult());
  }
  if (f32 || mixed) {
    if (!tensor::validateF32Scalars(scalarBegin, store->getIterator(), loaded,
                                    store.getValue(), mixed)) {
      reject(guard, "f32-ftz scalar body requires canonical normalization and "
                    "no fast-math");
      return mlir::failure();
    }
    return Map{
        kernel,          broadcast, loaded, scalarBegin, store->getIterator(),
        store.getValue()};
  }
  for (auto it = scalarBegin; &*it != store.getOperation(); ++it) {
    auto *op = &*it;
    if (op->getNumResults() != 1 || !tensor::isI32ScalarOperation(*op) ||
        (!broadcast &&
         mlir::isa<mlir::arith::CmpIOp, mlir::arith::SelectOp>(op))) {
      reject(op, "scalar body supports only i32 constants and add/sub/mul");
      return mlir::failure();
    }
    for (auto operand : op->getOperands())
      if (!scalars.contains(operand)) {
        reject(op, "scalar operand is not a local element value");
        return mlir::failure();
      }
    if (auto constant = mlir::dyn_cast<mlir::arith::ConstantOp>(op)) {
      if (!mlir::isa<mlir::IntegerAttr>(constant.getValue())) {
        reject(op, "expected an i32 integer constant");
        return mlir::failure();
      }
    } else if (auto flags = mlir::dyn_cast<
                   mlir::arith::ArithIntegerOverflowFlagsInterface>(op)) {
      if (flags.hasNoSignedWrap() || flags.hasNoUnsignedWrap()) {
        reject(op, "no-wrap promises are not supported");
        return mlir::failure();
      }
    }
    scalars.insert(op->getResult(0));
  }
  if (!scalars.contains(store.getValue())) {
    reject(store, "stored value must be a local i32 element result");
    return mlir::failure();
  }
  return Map{
      kernel,          broadcast, loaded, scalarBegin, store->getIterator(),
      store.getValue()};
}

// Words of 16 bits only move, which the kernel form does with F16 elements.
tensor::TensorDType elementType(mlir::Type type) {
  return type.isF32()                         ? tensor::TensorDType::F32
         : type.getIntOrFloatBitWidth() == 16 ? tensor::TensorDType::F16
                                              : tensor::TensorDType::I32;
}
std::string call(llvm::StringRef operation, const std::string &a,
                 const std::string &b = {}) {
  return ("(" + operation + " " + a + (b.empty() ? "" : " ") + b + ")").str();
}
// The value of a scalar operation in the kernel form, where I32 numbers are u32
// words.
std::string scalarValue(mlir::Operation &op,
                        llvm::ArrayRef<std::string> operands) {
  namespace arith = mlir::arith;
  const auto signedWord = [](const std::string &x) {
    return call("bits i32", x);
  };
  const auto &a = operands.empty() ? std::string() : operands[0];
  const auto &b = operands.size() < 2 ? std::string() : operands[1];
  if (auto constant = mlir::dyn_cast<arith::ConstantOp>(op)) {
    const auto number = mlir::dyn_cast<mlir::FloatAttr>(constant.getValue());
    const auto bits =
        number ? number.getValue().bitcastToAPInt()
               : mlir::cast<mlir::IntegerAttr>(constant.getValue()).getValue();
    return number ? call("f32", "0x" + llvm::utohexstr(bits.getZExtValue()))
                  : call("u32", std::to_string(bits.getZExtValue()));
  }
  if (auto compare = mlir::dyn_cast<arith::CmpIOp>(op))
    switch (compare.getPredicate()) {
    case arith::CmpIPredicate::eq:
      return call("eq", a, b);
    case arith::CmpIPredicate::ne:
      return call("ne", a, b);
    case arith::CmpIPredicate::ult:
      return call("lt", a, b);
    case arith::CmpIPredicate::slt:
      return call("lt", signedWord(a), signedWord(b));
    default:
      return {};
    }
  if (auto compare = mlir::dyn_cast<arith::CmpFOp>(op))
    // The ordered comparisons and unordered inequality, as in the kernel form.
    switch (compare.getPredicate()) {
    case arith::CmpFPredicate::OEQ:
      return call("eq", a, b);
    case arith::CmpFPredicate::UNE:
      return call("ne", a, b);
    case arith::CmpFPredicate::OLT:
      return call("lt", a, b);
    case arith::CmpFPredicate::OGT:
      return call("lt", b, a);
    default:
      return {};
    }
  return llvm::TypeSwitch<mlir::Operation *, std::string>(&op)
      .Case<arith::AddIOp, arith::AddFOp>(
          [&](auto) { return call("add", a, b); })
      .Case<arith::SubIOp, arith::SubFOp>(
          [&](auto) { return call("sub", a, b); })
      .Case<arith::MulIOp, arith::MulFOp>(
          [&](auto) { return call("mul", a, b); })
      .Case<arith::DivFOp>([&](auto) { return call("div", a, b); })
      .Case<arith::AndIOp>([&](auto) { return call("and", a, b); })
      .Case<arith::OrIOp>([&](auto) { return call("or", a, b); })
      .Case<arith::XOrIOp>([&](auto) { return call("xor", a, b); })
      .Case<arith::ShRUIOp>([&](auto) { return call("shr", a, b); })
      .Case<arith::ShRSIOp>(
          [&](auto) { return call("bits u32", call("shr", signedWord(a), b)); })
      .Case<arith::SelectOp>(
          [&](auto) { return call("select", a, b + " " + operands[2]); })
      .Case<arith::BitcastOp>([&](auto cast) {
        return call(cast.getType().isF32() ? "bits f32" : "bits u32", a);
      })
      .Case<arith::TruncFOp>([&](auto) { return call("convert f16", a); })
      .Case<arith::ExtFOp>([&](auto) { return call("convert f32", a); })
      .Case<arith::SIToFPOp>(
          [&](auto) { return call("convert f32", signedWord(a)); })
      .Case<arith::FPToSIOp>(
          [&](auto) { return call("bits u32", call("convert i32", a)); })
      .Case<mlir::math::SqrtOp>([&](auto) { return call("sqrt", a); })
      .Case<mlir::math::ExpOp>([&](auto) { return call("exp", a); })
      .Case<mlir::math::LogOp>([&](auto) { return call("log", a); })
      .Case<mlir::math::TanhOp>([&](auto) { return call("tanh", a); })
      .Default([](auto) { return std::string(); });
}
// The scalar operations as statements. Constants have no name of their own.
mlir::LogicalResult writeScalars(const Map &map, tensor::MapElement &element) {
  llvm::DenseMap<mlir::Value, std::string> names;
  size_t next = 0;
  const auto define = [&](mlir::Value value) {
    return names[value] = "%" + std::to_string(next++);
  };
  for (auto value : map.loaded)
    define(value);
  for (auto it = map.scalars; it != map.store; ++it) {
    llvm::SmallVector<std::string> operands;
    for (auto operand : it->getOperands())
      operands.push_back(names.lookup(operand));
    const auto value = scalarValue(*it, operands);
    if (value.empty()) {
      reject(&*it, "unsupported scalar operation");
      return mlir::failure();
    }
    if (mlir::isa<mlir::arith::ConstantOp>(*it))
      names[it->getResult(0)] = value;
    else
      element.body += "(let " + define(it->getResult(0)) + " " + value + ")\n";
  }
  element.result = names.lookup(map.result);
  return mlir::success();
}

} // namespace

mlir::FailureOr<MetalKernelSource> exportMetalKernel(mlir::ModuleOp module) {
  auto map = validate(module);
  if (mlir::failed(map))
    return mlir::failure();
  auto kernel = map->kernel;
  MetalKernelSource result;
  result.entrypoint = "compute_kernel";
  auto &entry = kernel.getBody().front();
  result.inputCount = entry.getNumArguments() - 2;
  const auto shapedAttr = module->getAttr("sconeml.shaped");
  const auto marker = kernel->getAttr("sconeml.shaped_kernel");
  if (static_cast<bool>(shapedAttr) != static_cast<bool>(marker) ||
      (marker && !mlir::isa<mlir::UnitAttr>(marker))) {
    reject(module, "invalid shaped kernel metadata marker");
    return mlir::failure();
  }
  if (auto attr = shapedAttr) {
    auto metadata = mlir::dyn_cast<mlir::DictionaryAttr>(attr);
    auto shape = metadata ? metadata.getAs<mlir::DenseI64ArrayAttr>("shape")
                          : mlir::DenseI64ArrayAttr();
    auto counts = metadata
                      ? metadata.getAs<mlir::DenseI64ArrayAttr>("input_counts")
                      : mlir::DenseI64ArrayAttr();
    auto output = metadata ? metadata.getAs<mlir::IntegerAttr>("output_count")
                           : mlir::IntegerAttr();
    auto fail = [&]() {
      reject(module, "invalid shaped kernel metadata");
      return mlir::failure();
    };
    if (!metadata || metadata.size() != 3 || !shape || !counts || !output ||
        !output.getType().isSignlessInteger(64) || shape.size() < 1 ||
        shape.size() > static_cast<int64_t>(tensor::MaxTensorRank) ||
        counts.size() != result.inputCount)
      return fail();
    uint64_t product = 1;
    const auto hostLimit = std::min<uint64_t>(
        std::vector<int32_t>().max_size(),
        std::min<uint64_t>(std::numeric_limits<int64_t>::max(),
                           std::numeric_limits<size_t>::max() /
                               sizeof(int32_t)));
    // All dimensions must be validated even after a zero extent. Multiply in
    // reverse order to also bound canonical strides, as on the host frontend.
    for (auto extent : shape.asArrayRef())
      if (extent < 0)
        return fail();
    for (size_t axis = shape.size(); axis-- > 0;) {
      const auto extent = static_cast<uint64_t>(shape[axis]);
      if (extent && product > hostLimit / extent)
        return fail();
      product *= extent;
    }
    if (product > std::numeric_limits<uint32_t>::max() || output.getInt() < 0 ||
        static_cast<uint64_t>(output.getInt()) != product)
      return fail();
    tensor::MetalKernelLayout layout;
    layout.outputElementCount = product;
    for (auto count : counts.asArrayRef()) {
      // Same-index kernels require identical per-buffer counts in M3-C.
      if (count < 0 || static_cast<uint64_t>(count) != product)
        return fail();
      layout.inputElementCounts.push_back(count);
    }
    result.shapedLayout = std::move(layout);
  }
  if (map->broadcast)
    result.shapedLayout = map->broadcast->layout;
  std::vector<mlir::Type> types; // of the inputs and the output
  for (unsigned i = 0; i <= result.inputCount; ++i)
    types.push_back(mlir::cast<mlir::MemRefType>(entry.getArgument(i).getType())
                        .getElementType());
  auto &element = result.element;
  element.type = elementType(types.back());
  for (unsigned i = 0; i < result.inputCount; ++i) {
    tensor::MapInput input{elementType(types[i])};
    if (result.shapedLayout)
      input.length = result.shapedLayout->inputElementCounts[i];
    if (map->broadcast)
      input.terms = map->broadcast->inputs[i];
    element.inputs.push_back(std::move(input));
  }
  if (mlir::failed(writeScalars(*map, element)))
    return mlir::failure();
  if (!result.shapedLayout) {
    // The kernel takes the lengths of its buffers and the count from a block.
    result.kernel = tensor::mapKernel(element, 1).text;
    result.source =
        kernel::exportKernelMetal(kernel::parseKernel(result.kernel), false)
            .source;
    return result;
  }
  describeElements(
      *result.shapedLayout, types,
      module->getAttrOfType<mlir::StringAttr>("sconeml.float_profile"));
  const auto count = result.shapedLayout->outputElementCount;
  if (count) {
    const auto sized = tensor::mapKernel(element, count);
    result.kernel = sized.text;
    result.source = tensor::exportMapMetal(sized);
  }
  return result;
}

} // namespace sconeml
