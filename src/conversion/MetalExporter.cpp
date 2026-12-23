#include "src/conversion/MetalExporter.h"
#include "src/conversion/ShapedGPUIndexing.h"
#include "src/tensor/F32Support.h"
#include "src/tensor/TensorFrontend.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Verifier.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/raw_ostream.h"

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
       !buffer.getElementType().isF32()) ||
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
      mlir::arith::SubIOp, mlir::arith::MulIOp, mlir::arith::IndexCastUIOp,
      mlir::arith::CmpIOp, mlir::scf::IfOp, mlir::scf::YieldOp,
      mlir::memref::LoadOp, mlir::memref::StoreOp, mlir::arith::AddFOp,
      mlir::arith::SubFOp, mlir::arith::MulFOp, mlir::arith::BitcastOp,
      mlir::arith::AndIOp, mlir::arith::OrIOp, mlir::arith::ShRUIOp,
      mlir::arith::ExtUIOp, mlir::arith::SelectOp, mlir::arith::XOrIOp,
      mlir::arith::DivFOp, mlir::arith::CmpFOp>(op);
}

mlir::FailureOr<std::optional<BroadcastIndexPlan>>
readBroadcastPlan(mlir::ModuleOp module, mlir::gpu::GPUFuncOp kernel,
                  size_t arity) {
  auto attr = module->getAttr("sconeml.broadcast");
  auto marker = kernel->getAttr("sconeml.broadcast_kernel");
  if (!attr && !marker)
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
  std::vector<std::vector<int64_t>> inputs;
  for (auto attribute : shapes) {
    auto input = mlir::dyn_cast<mlir::DenseI64ArrayAttr>(attribute);
    if (!input)
      return fail();
    inputs.emplace_back(input.asArrayRef().begin(), input.asArrayRef().end());
  }
  try {
    auto plan = makeBroadcastIndexPlan(
        inputs, {shape.asArrayRef().begin(), shape.asArrayRef().end()});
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
                           BroadcastIndex kind, int64_t columns) {
  auto take = [&]() -> mlir::Operation * {
    if (cursor == body.end() || &*cursor == store)
      return nullptr;
    return &*cursor++;
  };
  if (kind == BroadcastIndex::Identity)
    return index;
  auto *operation = take();
  auto constant = mlir::dyn_cast_or_null<mlir::arith::ConstantOp>(operation);
  auto value = constant ? mlir::dyn_cast<mlir::IntegerAttr>(constant.getValue())
                        : mlir::IntegerAttr();
  const int64_t expected = kind == BroadcastIndex::Zero ? 0 : columns;
  if (!constant || !constant.getType().isIndex() || !value ||
      value.getInt() != expected)
    return {};
  if (kind == BroadcastIndex::Zero)
    return constant.getResult();
  // Positive C is proved by nonempty output metadata; zero output uses Zero.
  if (columns <= 0)
    return {};
  auto *arithmetic = take();
  if (!arithmetic || arithmetic->getNumResults() != 1 ||
      !arithmetic->getResult(0).getType().isIndex() ||
      arithmetic->getNumOperands() != 2 || arithmetic->getOperand(0) != index ||
      arithmetic->getOperand(1) != constant.getResult())
    return {};
  if (kind == BroadcastIndex::Row) {
    auto divide = mlir::dyn_cast<mlir::arith::DivUIOp>(arithmetic);
    if (!divide || divide.getIsExact())
      return {};
  } else if (!mlir::isa<mlir::arith::RemUIOp>(arithmetic))
    return {};
  return arithmetic->getResult(0);
}

// Validate the complete envelope before emitting any source. This is a
// restricted exporter, not a general lowering of arbitrary MLIR index values.
mlir::FailureOr<mlir::gpu::GPUFuncOp> validate(mlir::ModuleOp module) {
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
      if (signature)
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
  const bool f32 = elementType.isF32();
  auto profile =
      module->getAttrOfType<mlir::StringAttr>("sconeml.float_profile");
  auto element = module->getAttrOfType<mlir::TypeAttr>("sconeml.element_type");
  auto bytes =
      module->getAttrOfType<mlir::IntegerAttr>("sconeml.element_bytes");
  if (f32 ? (!profile || profile.getValue() != "f32-ftz" || !element ||
             element.getValue() != elementType || !bytes ||
             !bytes.getType().isSignlessInteger(64) || bytes.getInt() != 4 ||
             !module->hasAttr("sconeml.broadcast"))
          : (module->hasAttr("sconeml.float_profile") ||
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
  int64_t columns = 1;
  if (broadcast) {
    auto metadata =
        module->getAttrOfType<mlir::DictionaryAttr>("sconeml.broadcast");
    columns =
        metadata.getAs<mlir::DenseI64ArrayAttr>("shape").asArrayRef().back();
  }
  for (unsigned i = 0; i < inputCount; ++i) {
    auto expectedIndex =
        broadcast
            ? readInputIndex(body, scalarBegin, store.getOperation(),
                             index.getResult(), broadcast->inputs[i], columns)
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
  if (f32) {
    if (!tensor::validateF32Scalars(scalarBegin, store->getIterator(), loaded,
                                    store.getValue())) {
      reject(guard, "f32-ftz scalar body requires canonical normalization and "
                    "no fast-math");
      return mlir::failure();
    }
    return kernel;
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
  return kernel;
}

const char *scalarName(mlir::Type type) {
  if (type.isF32())
    return "float";
  if (type.isInteger(1))
    return "bool";
  if (type.isInteger(64))
    return "ulong";
  return "uint";
}
class Emitter {
public:
  explicit Emitter(llvm::raw_ostream &stream) : stream(stream) {}

  void emitBlock(mlir::Block &block, unsigned indent) {
    for (auto &op : block) {
      if (auto guard = mlir::dyn_cast<mlir::scf::IfOp>(op)) {
        stream.indent(indent)
            << "if (" << names.lookup(guard.getCondition()) << ") {\n";
        emitBlock(guard.getThenRegion().front(), indent + 2);
        stream.indent(indent) << "}\n";
      } else if (auto store = mlir::dyn_cast<mlir::memref::StoreOp>(op)) {
        stream.indent(indent)
            << "output[" << names.lookup(store.getIndices()[0])
            << "] = " << names.lookup(store.getValue()) << ";\n";
      } else if (mlir::isa<mlir::gpu::ReturnOp, mlir::scf::YieldOp>(op)) {
        // Function/block delimiters represent these zero-value terminators.
      } else {
        auto name = "v" + std::to_string(nextValue++);
        names[op.getResult(0)] = name;
        stream.indent(indent)
            << "const " << scalarName(op.getResult(0).getType()) << " " << name
            << " = ";
        if (mlir::isa<mlir::gpu::BlockIdOp>(op))
          stream << "group_id.x";
        else if (mlir::isa<mlir::gpu::BlockDimOp>(op))
          stream << "group_size.x";
        else if (mlir::isa<mlir::gpu::ThreadIdOp>(op))
          stream << "local_id.x";
        else if (auto constant = mlir::dyn_cast<mlir::arith::ConstantOp>(op)) {
          if (auto value = mlir::dyn_cast<mlir::FloatAttr>(constant.getValue()))
            stream << "as_type<float>("
                   << value.getValue().bitcastToAPInt().getZExtValue() << "u)";
          else
            stream << mlir::cast<mlir::IntegerAttr>(constant.getValue())
                          .getValue()
                          .getZExtValue()
                   << (constant.getType().isInteger(64) ? "ul" : "u");
        } else if (auto load = mlir::dyn_cast<mlir::memref::LoadOp>(op))
          stream << names.lookup(load.getMemref()) << "["
                 << names.lookup(load.getIndices()[0]) << "]";
        else if (mlir::isa<mlir::arith::IndexCastUIOp>(op))
          stream << names.lookup(op.getOperand(0));
        else if (mlir::isa<mlir::arith::BitcastOp>(op))
          stream << "as_type<" << scalarName(op.getResult(0).getType()) << ">("
                 << names.lookup(op.getOperand(0)) << ")";
        else if (mlir::isa<mlir::arith::ExtUIOp>(op))
          stream << "ulong(" << names.lookup(op.getOperand(0)) << ")";
        else if (auto select = mlir::dyn_cast<mlir::arith::SelectOp>(op))
          stream << names.lookup(select.getCondition()) << " ? "
                 << names.lookup(select.getTrueValue()) << " : "
                 << names.lookup(select.getFalseValue());
        else if (auto compare = mlir::dyn_cast<mlir::arith::CmpIOp>(op);
                 compare && compare.getPredicate() ==
                                mlir::arith::CmpIPredicate::slt)
          stream << "int(" << names.lookup(compare.getLhs()) << ") < int("
                 << names.lookup(compare.getRhs()) << ")";
        else if (auto compare = mlir::dyn_cast<mlir::arith::CmpFOp>(op)) {
          // Validation admits exactly these predicates; C++ comparisons give
          // the ordered forms and unordered inequality.
          auto predicate = compare.getPredicate();
          stream << names.lookup(compare.getLhs())
                 << (predicate == mlir::arith::CmpFPredicate::OLT   ? " < "
                     : predicate == mlir::arith::CmpFPredicate::OGT ? " > "
                     : predicate == mlir::arith::CmpFPredicate::OEQ ? " == "
                                                                    : " != ")
                 << names.lookup(compare.getRhs());
        } else {
          const char *symbol =
              mlir::isa<mlir::arith::AddIOp, mlir::arith::AddFOp>(op)   ? " + "
              : mlir::isa<mlir::arith::SubIOp, mlir::arith::SubFOp>(op) ? " - "
              : mlir::isa<mlir::arith::MulIOp, mlir::arith::MulFOp>(op) ? " * "
              : mlir::isa<mlir::arith::AndIOp>(op)                      ? " & "
              : mlir::isa<mlir::arith::OrIOp>(op)                       ? " | "
              : mlir::isa<mlir::arith::ShRUIOp>(op)                     ? " >> "
              : mlir::isa<mlir::arith::XOrIOp>(op)                      ? " ^ "
              : mlir::isa<mlir::arith::DivFOp>(op)                      ? " / "
              : (mlir::isa<mlir::arith::CmpIOp>(op) &&
                 mlir::cast<mlir::arith::CmpIOp>(op).getPredicate() ==
                     mlir::arith::CmpIPredicate::ne)
                  ? " != "
              : (mlir::isa<mlir::arith::CmpIOp>(op) &&
                 mlir::cast<mlir::arith::CmpIOp>(op).getPredicate() ==
                     mlir::arith::CmpIPredicate::eq)
                  ? " == "
              : mlir::isa<mlir::arith::DivUIOp>(op) ? " / "
              : mlir::isa<mlir::arith::RemUIOp>(op) ? " % "
                                                    : " < ";
          stream << names.lookup(op.getOperand(0)) << symbol
                 << names.lookup(op.getOperand(1));
        }
        stream << ";\n";
      }
    }
  }

  llvm::DenseMap<mlir::Value, std::string> names;

private:
  llvm::raw_ostream &stream;
  unsigned nextValue = 0;
};

} // namespace

mlir::FailureOr<MetalKernelSource> exportMetalKernel(mlir::ModuleOp module) {
  auto kernel = validate(module);
  if (mlir::failed(kernel))
    return mlir::failure();
  MetalKernelSource result;
  result.entrypoint = "tensor_map";
  llvm::raw_string_ostream stream(result.source);
  auto &entry = (*kernel).getBody().front();
  result.inputCount = entry.getNumArguments() - 2;
  const auto shapedAttr = module->getAttr("sconeml.shaped");
  const auto marker = (*kernel)->getAttr("sconeml.shaped_kernel");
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
        shape.size() > 2 || counts.size() != result.inputCount)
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
  auto broadcast = readBroadcastPlan(module, *kernel, result.inputCount);
  if (mlir::failed(broadcast)) return mlir::failure();
  if (*broadcast) result.shapedLayout = (**broadcast).layout;
  const bool f32 = mlir::cast<mlir::MemRefType>(entry.getArgument(0).getType())
                       .getElementType()
                       .isF32();
  if (f32) {
    result.shapedLayout->elementType = tensor::MetalElementType::F32;
    result.shapedLayout->elementByteSize = 4;
    result.shapedLayout->floatProfile = tensor::MetalFloatProfile::SignedFTZ;
  }
  Emitter emitter(stream);
  stream << "#include <metal_stdlib>\nusing namespace metal;\n\n";
  if (f32)
    stream << "#pragma STDC FP_CONTRACT OFF\n\n";
  for (unsigned i = 0; i < result.inputCount; ++i) {
    auto name = result.inputCount == 1 ? std::string("input")
                                       : "input" + std::to_string(i);
    stream << (i == 0 ? "kernel void tensor_map(" : "                       ")
           << "device const " << (f32 ? "float" : "uint") << " *" << name
           << " [[buffer(" << i << ")]],\n";
    emitter.names[entry.getArgument(i)] = name;
  }
  stream << "                       device " << (f32 ? "float" : "uint")
         << " *output [[buffer(" << result.inputCount << ")]],\n"
         << "                       constant uint &count [[buffer("
         << result.inputCount + 1 << ")]],\n"
         << "                       uint3 group_id "
            "[[threadgroup_position_in_grid]],\n"
         << "                       uint3 group_size "
            "[[threads_per_threadgroup]],\n"
         << "                       uint3 local_id "
            "[[thread_position_in_threadgroup]]) {\n";
  emitter.names[entry.getArgument(result.inputCount)] = "output";
  emitter.names[entry.getArgument(result.inputCount + 1)] = "count";
  emitter.emitBlock(entry, 2);
  stream << "}\n";
  return result;
}

} // namespace sconeml
