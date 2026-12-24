#include "src/conversion/MetalExporter.h"
#include "ElementaryF32Source.h"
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
             mlir::arith::ShRUIOp, mlir::arith::ExtUIOp, mlir::arith::SelectOp,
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
  bool integers = !mixed && !elementType.isF16();
  for (unsigned i = 0; mixed && i + 1 < parameters; ++i)
    integers |= mlir::cast<mlir::MemRefType>(type.getInput(i))
                    .getElementType()
                    .isSignlessInteger(16);
  if (mixed ? integers || !module->hasAttr("sconeml.broadcast") : !integers) {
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
  if (type.isF16())
    return "half";
  if (type.isInteger(16))
    return "ushort";
  if (type.isInteger(1))
    return "bool";
  if (type.isInteger(64))
    return "ulong";
  return "uint";
}
class Emitter {
public:
  // For an element function, the stored value is returned instead.
  explicit Emitter(llvm::raw_ostream &stream, bool element = false)
      : stream(stream), element(element) {}

  void emitBlock(mlir::Block &block, unsigned indent) {
    for (auto &op : block) {
      if (auto guard = mlir::dyn_cast<mlir::scf::IfOp>(op)) {
        stream.indent(indent)
            << "if (" << names.lookup(guard.getCondition()) << ") {\n";
        emitBlock(guard.getThenRegion().front(), indent + 2);
        stream.indent(indent) << "}\n";
      } else if (auto store = mlir::dyn_cast<mlir::memref::StoreOp>(op)) {
        if (element)
          stream.indent(indent)
              << "return " << names.lookup(store.getValue()) << ";\n";
        else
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
        else if (auto name = tensor::elementaryF32Function(&op); !name.empty())
          stream << name << "(" << names.lookup(op.getOperand(0)) << ")";
        else if (mlir::isa<mlir::arith::TruncFOp>(op))
          stream << "to_half(" << names.lookup(op.getOperand(0)) << ")";
        else if (mlir::isa<mlir::arith::ExtFOp>(op))
          stream << "float(" << names.lookup(op.getOperand(0)) << ")";
        else if (mlir::isa<mlir::arith::SIToFPOp>(op))
          stream << "float(int(" << names.lookup(op.getOperand(0)) << "))";
        else if (mlir::isa<mlir::arith::FPToSIOp>(op))
          stream << "to_int(" << names.lookup(op.getOperand(0)) << ")";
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
  bool element;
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
  auto broadcast = readBroadcastPlan(module, *kernel, result.inputCount);
  if (mlir::failed(broadcast)) return mlir::failure();
  if (*broadcast) result.shapedLayout = (**broadcast).layout;
  std::vector<mlir::Type> types; // of the inputs and the output
  for (unsigned i = 0; i <= result.inputCount; ++i)
    types.push_back(mlir::cast<mlir::MemRefType>(entry.getArgument(i).getType())
                        .getElementType());
  const auto profile =
      module->getAttrOfType<mlir::StringAttr>("sconeml.float_profile");
  if (result.shapedLayout)
    describeElements(*result.shapedLayout, types, profile);
  Emitter emitter(stream);
  stream << "#include <metal_stdlib>\nusing namespace metal;\n\n";
  if (profile)
    stream << "#pragma STDC FP_CONTRACT OFF\n\n";
  bool conversions = false;
  (*kernel)->walk([&](mlir::Operation *op) {
    conversions |= tensor::isMixedConversion(op);
  });
  if (conversions)
    stream << tensor::MetalConversions << "\n";
  bool elementary = false;
  (*kernel)->walk([&](mlir::Operation *op) {
    elementary |= !tensor::elementaryF32Function(op).empty();
  });
  if (elementary)
    stream << "inline uint elementary_bits(float x) { return as_type<uint>(x); "
              "}\ninline float elementary_float(uint x) { return "
              "as_type<float>(x); }\n"
           << tensor::ElementaryF32Source << "\n";
  for (unsigned i = 0; i < result.inputCount; ++i) {
    auto name = result.inputCount == 1 ? std::string("input")
                                       : "input" + std::to_string(i);
    stream << (i == 0 ? "kernel void tensor_map(" : "                       ")
           << "device const " << scalarName(types[i]) << " *" << name
           << " [[buffer(" << i << ")]],\n";
    emitter.names[entry.getArgument(i)] = name;
  }
  stream << "                       device " << scalarName(types.back())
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
  // The same computation as a function: the guarded body for a given index.
  auto &function = result.element;
  function.conversions = conversions;
  function.elementary = elementary;
  function.resultType = scalarName(types.back());
  llvm::raw_string_ostream body(function.body);
  Emitter elements(body, true);
  for (unsigned i = 0; i < result.inputCount; ++i) {
    function.inputTypes.push_back(scalarName(types[i]));
    elements.names[entry.getArgument(i)] = "input" + std::to_string(i);
  }
  auto guard = *entry.getOps<mlir::scf::IfOp>().begin();
  auto &guarded = guard.getThenRegion().front();
  auto store = mlir::cast<mlir::memref::StoreOp>(*std::prev(guarded.end(), 2));
  elements.names[store.getIndices()[0]] = "index";
  elements.emitBlock(guarded, 2);
  return result;
}

} // namespace sconeml
