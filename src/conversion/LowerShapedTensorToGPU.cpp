#include "src/conversion/LowerShapedTensorToGPU.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Verifier.h"
#include "src/conversion/LowerTensorToGPU.h"
#include "src/conversion/ShapedGPUIndexing.h"
#include "src/tensor/TensorFrontend.h"
#include <limits>
#include <stdexcept>

namespace sconeml {
namespace {
struct InputViews {
  std::vector<std::vector<int64_t>> shapes, strides;
};
// Validation established static strided layouts.
InputViews inputViews(mlir::linalg::GenericOp map) {
  InputViews views;
  for (auto input : map.getInputs()) {
    auto type = mlir::cast<mlir::MemRefType>(input.getType());
    auto strides =
        mlir::cast<mlir::StridedLayoutAttr>(type.getLayout()).getStrides();
    views.shapes.emplace_back(type.getShape().begin(), type.getShape().end());
    views.strides.emplace_back(strides.begin(), strides.end());
  }
  return views;
}
} // namespace
namespace {
void setElementTypes(tensor::MetalKernelLayout &layout, mlir::ModuleOp module) {
  auto function = *module.getOps<mlir::func::FuncOp>().begin();
  std::vector<mlir::Type> types;
  for (auto type : function.getArgumentTypes())
    types.push_back(mlir::cast<mlir::MemRefType>(type).getElementType());
  describeElements(
      layout, types,
      function->getAttrOfType<mlir::StringAttr>("sconeml.float_profile"));
}
} // namespace
tensor::MetalKernelLayout validateShapedTensorGPU(mlir::ModuleOp module) {
  tensor::validateShapedTensorExpression(module);
  auto function = *module.getOps<mlir::func::FuncOp>().begin();
  auto map = *function.getOps<mlir::linalg::GenericOp>().begin();
  auto outputType =
      mlir::cast<mlir::MemRefType>(map.getOutputs().front().getType());
  const auto views = inputViews(map);
  auto shape = outputType.getShape();
  auto layout = makeBroadcastIndexPlan(views.shapes, views.strides,
                                       {shape.begin(), shape.end()})
                    .layout;
  setElementTypes(layout, module);
  return layout;
}

namespace {
mlir::FailureOr<mlir::OwningOpRef<mlir::ModuleOp>>
lowerBroadcast(mlir::linalg::GenericOp generic, const InputViews &views,
               const std::vector<int64_t> &outputShape) {
  const auto &shapes = views.shapes;
  const auto plan =
      makeBroadcastIndexPlan(views.shapes, views.strides, outputShape);
  auto *context = generic.getContext();
  context->getOrLoadDialect<mlir::gpu::GPUDialect>();
  context->getOrLoadDialect<mlir::scf::SCFDialect>();
  mlir::OpBuilder builder(context);
  const auto loc = generic.getLoc();
  mlir::OwningOpRef<mlir::ModuleOp> module = mlir::ModuleOp::create(loc);
  builder.setInsertionPointToStart(module->getBody());
  auto device = mlir::gpu::GPUModuleOp::create(builder, loc, "kernels");
  builder.setInsertionPointToStart(device.getBody());
  auto global = mlir::gpu::AddressSpaceAttr::get(
      context, mlir::gpu::AddressSpace::Global);
  const auto k = shapes.size();
  llvm::SmallVector<mlir::Type> parameters;
  for (auto operand : generic->getOperands())
    parameters.push_back(mlir::MemRefType::get(
        {mlir::ShapedType::kDynamic},
        mlir::cast<mlir::MemRefType>(operand.getType()).getElementType(),
        mlir::MemRefLayoutAttrInterface{}, global));
  parameters.push_back(builder.getI32Type());
  auto kernel = mlir::gpu::GPUFuncOp::create(
      builder, loc, "tensor_map", builder.getFunctionType(parameters, {}));
  kernel->setAttr(mlir::gpu::GPUDialect::getKernelFuncAttrName(),
                  builder.getUnitAttr());
  kernel->setAttr("sconeml.broadcast_kernel", builder.getUnitAttr());
  auto &entry = kernel.getBody().front();
  builder.setInsertionPointToStart(&entry);
  auto block =
      mlir::gpu::BlockIdOp::create(builder, loc, mlir::gpu::Dimension::x);
  auto width =
      mlir::gpu::BlockDimOp::create(builder, loc, mlir::gpu::Dimension::x);
  auto thread =
      mlir::gpu::ThreadIdOp::create(builder, loc, mlir::gpu::Dimension::x);
  auto base = mlir::arith::MulIOp::create(builder, loc, block, width);
  auto index = mlir::arith::AddIOp::create(builder, loc, base, thread);
  auto count = mlir::arith::IndexCastUIOp::create(
      builder, loc, builder.getIndexType(), entry.getArgument(k + 1));
  auto inBounds = mlir::arith::CmpIOp::create(
      builder, loc, mlir::arith::CmpIPredicate::ult, index, count);
  mlir::scf::IfOp::create(
      builder, loc, inBounds,
      [&](mlir::OpBuilder &body, mlir::Location bodyLoc) {
        mlir::IRMapping mapping;
        auto &source = generic.getRegion().front();
        for (size_t i = 0; i < k; ++i) {
          // The exporter accepts exactly this operation sequence.
          mlir::Value inputIndex;
          auto constant = [&](uint64_t value) -> mlir::Value {
            return mlir::arith::ConstantIndexOp::create(body, bodyLoc, value);
          };
          for (const auto &term : plan.inputs[i]) {
            mlir::Value value = index;
            if (term.divisor != 1) {
              auto divisor = constant(term.divisor);
              value =
                  mlir::arith::DivUIOp::create(body, bodyLoc, value, divisor);
            }
            if (term.modulus) {
              auto modulus = constant(term.modulus);
              value =
                  mlir::arith::RemUIOp::create(body, bodyLoc, value, modulus);
            }
            if (term.stride != 1) {
              auto stride = constant(term.stride);
              value = mlir::arith::MulIOp::create(body, bodyLoc, value, stride);
            }
            inputIndex = inputIndex ? mlir::Value(mlir::arith::AddIOp::create(
                                          body, bodyLoc, inputIndex, value))
                                    : value;
          }
          if (!inputIndex)
            inputIndex = constant(0);
          auto element =
              mlir::memref::LoadOp::create(body, bodyLoc, entry.getArgument(i),
                                           mlir::ValueRange{inputIndex});
          mapping.map(source.getArgument(i), element.getResult());
        }
        for (auto &op : source.without_terminator())
          body.clone(op, mapping);
        auto yield = mlir::cast<mlir::linalg::YieldOp>(source.getTerminator());
        mlir::memref::StoreOp::create(
            body, bodyLoc, mapping.lookup(yield.getValues().front()),
            entry.getArgument(k), mlir::ValueRange{index});
        mlir::scf::YieldOp::create(body, bodyLoc);
      });
  mlir::gpu::ReturnOp::create(builder, loc);
  llvm::SmallVector<mlir::Attribute> shapeAttrs, strideAttrs;
  llvm::SmallVector<int64_t> counts;
  bool permuted = false;
  for (size_t i = 0; i < k; ++i) {
    shapeAttrs.push_back(builder.getDenseI64ArrayAttr(shapes[i]));
    strideAttrs.push_back(builder.getDenseI64ArrayAttr(views.strides[i]));
    permuted |= views.strides[i] != tensor::rowMajorStrides(shapes[i]);
  }
  for (auto count : plan.layout.inputElementCounts)
    counts.push_back(count);
  (*module)->setAttr(
      "sconeml.broadcast",
      builder.getDictionaryAttr(
          {builder.getNamedAttr("shape",
                                builder.getDenseI64ArrayAttr(outputShape)),
           builder.getNamedAttr("input_shapes",
                                builder.getArrayAttr(shapeAttrs)),
           builder.getNamedAttr("input_counts",
                                builder.getDenseI64ArrayAttr(counts)),
           builder.getNamedAttr(
               "output_count",
               builder.getI64IntegerAttr(plan.layout.outputElementCount))}));
  if (permuted)
    (*module)->setAttr("sconeml.input_strides",
                       builder.getArrayAttr(strideAttrs));
  const auto profile =
      generic->getParentOfType<mlir::func::FuncOp>()
          ->getAttrOfType<mlir::StringAttr>("sconeml.float_profile");
  if (profile && profile.getValue() == MixedFloatProfile)
    (*module)->setAttr("sconeml.float_profile", profile);
  else if (profile) {
    const auto elementType = builder.getF32Type();
    (*module)->setAttr("sconeml.element_type",
                       mlir::TypeAttr::get(elementType));
    (*module)->setAttr("sconeml.element_bytes", builder.getI64IntegerAttr(4));
    (*module)->setAttr("sconeml.float_profile",
                       builder.getStringAttr("f32-ftz"));
  }
  if (mlir::failed(mlir::verify(*module)))
    return mlir::failure();
  return std::move(module);
}
} // namespace

mlir::FailureOr<mlir::OwningOpRef<mlir::ModuleOp>>
lowerShapedTensorToGPU(mlir::ModuleOp module) {
  tensor::MetalKernelLayout layout;
  try {
    layout = validateShapedTensorGPU(module);
  } catch (const std::exception &error) {
    module.emitError(error.what());
    return mlir::failure();
  }
  auto function = *module.getOps<mlir::func::FuncOp>().begin();
  auto generic = *function.getOps<mlir::linalg::GenericOp>().begin();
  auto shape =
      mlir::cast<mlir::MemRefType>(generic.getOutputs().front().getType())
          .getShape();
  std::vector<int64_t> outputShape(shape.begin(), shape.end());
  const auto views = inputViews(generic);
  const auto canonicalStrides = tensor::rowMajorStrides(outputShape);
  bool identical = true;
  for (size_t i = 0; i < views.shapes.size(); ++i)
    identical &=
        views.shapes[i] == outputShape && views.strides[i] == canonicalStrides;
  // The letalg map form covers one to three inputs and add/sub/mul only.
  const bool elementary =
      views.shapes.size() <= 3 &&
      llvm::none_of(generic.getRegion().front(), [](mlir::Operation &op) {
        return mlir::isa<mlir::arith::CmpIOp, mlir::arith::SelectOp>(op);
      });
  if (!identical || !elementary ||
      layout.floatProfile != tensor::MetalFloatProfile::None ||
      layout.elementByteSize != 4)
    return lowerBroadcast(generic, views, outputShape);
  auto *context = module.getContext();
  context->getOrLoadDialect<letalg::LetAlgDialect>();
  mlir::OpBuilder builder(context);
  const auto loc = generic.getLoc();
  mlir::OwningOpRef<mlir::ModuleOp> flat = mlir::ModuleOp::create(loc);
  builder.setInsertionPointToStart(flat->getBody());
  auto buffer = mlir::MemRefType::get(
      {static_cast<int64_t>(layout.outputElementCount)}, builder.getI32Type());
  const auto k = layout.inputElementCounts.size();
  auto wrapper = mlir::func::FuncOp::create(
      builder, loc, "shaped_flat_map",
      builder.getFunctionType(llvm::SmallVector<mlir::Type>(k + 1, buffer),
                              {}));
  auto *entry = wrapper.addEntryBlock();
  builder.setInsertionPointToStart(entry);
  auto map = letalg::TensorMapOp::create(builder, loc,
                                         entry->getArguments().drop_back(),
                                         entry->getArguments().back());
  llvm::SmallVector<mlir::Type> types(k, builder.getI32Type());
  llvm::SmallVector<mlir::Location> locations(k, loc);
  auto *body = builder.createBlock(&map.getBody(), {}, types, locations);
  builder.setInsertionPointToStart(body);
  mlir::IRMapping mapping;
  auto &source = generic.getRegion().front();
  for (size_t i = 0; i < k; ++i)
    mapping.map(source.getArgument(i), body->getArgument(i));
  for (auto &op : source.without_terminator())
    builder.clone(op, mapping);
  auto yield = mlir::cast<mlir::linalg::YieldOp>(source.getTerminator());
  letalg::YieldOp::create(builder, loc,
                          mapping.lookup(yield.getValues().front()));
  builder.setInsertionPointAfter(map);
  mlir::func::ReturnOp::create(builder, loc);
  if (mlir::failed(mlir::verify(*flat)))
    return mlir::failure();
  auto device = lowerTensorMapToGPU(map);
  if (mlir::failed(device))
    return mlir::failure();
  (**device).walk([&](mlir::gpu::GPUFuncOp kernel) {
    kernel->setAttr("sconeml.shaped_kernel", builder.getUnitAttr());
  });
  llvm::SmallVector<int64_t> counts(k, layout.outputElementCount);
  (**device)->setAttr(
      "sconeml.shaped",
      builder.getDictionaryAttr(
          {builder.getNamedAttr("shape", builder.getDenseI64ArrayAttr(shape)),
           builder.getNamedAttr("input_counts",
                                builder.getDenseI64ArrayAttr(counts)),
           builder.getNamedAttr(
               "output_count",
               builder.getI64IntegerAttr(layout.outputElementCount))}));
  return std::move(*device);
}
} // namespace sconeml
