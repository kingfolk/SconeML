#include "src/tensor/CPURunner.h"
#include "src/tensor/Half.h"
#include "src/tensor/Matmul.h"
#include "src/tensor/Movement.h"
#include "src/tensor/Sum.h"
#include "src/tensor/TensorIndexing.h"
#include "src/tensor/TensorProgramExecutionInternal.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <type_traits>
namespace sconeml::tensor {
namespace {
// F16 elements are kept widened to F32, which preserves all bits of theirs. So
// the F32 implementation computes every F16 operation, and round() finishes it.
struct Value {
  ShapedTensorF32Result f32; // also F16
  ShapedTensorResult i32;
  std::span<uint32_t> bits(TensorDType type) {
    auto words = [](auto &values) {
      return std::span(reinterpret_cast<uint32_t *>(values.data()),
                       values.size());
    };
    return type == TensorDType::I32 ? words(i32.values) : words(f32.values);
  }
};
void read(const TensorValue &n, std::span<const std::byte> bytes, Value &v) {
  const auto to = v.bits(n.dtype);
  if (n.dtype != TensorDType::F16) {
    if (!bytes.empty())
      std::memcpy(to.data(), bytes.data(), bytes.size());
    return;
  }
  for (size_t i = 0; i < to.size(); ++i) {
    uint16_t half;
    std::memcpy(&half, &bytes[2 * i], 2);
    v.f32.values[i] = widenHalf(half);
  }
}
void write(const TensorValue &n, Value &v, std::span<std::byte> bytes) {
  const auto from = v.bits(n.dtype);
  if (n.dtype != TensorDType::F16) {
    if (!bytes.empty())
      std::memcpy(bytes.data(), from.data(), bytes.size());
    return;
  }
  for (size_t i = 0; i < from.size(); ++i) {
    const auto half = roundHalf(std::bit_cast<float>(from[i]));
    std::memcpy(&bytes[2 * i], &half, 2);
  }
}
void round(const TensorValue &n, Value &v) {
  if (n.dtype == TensorDType::F16)
    for (auto &x : v.f32.values)
      x = widenHalf(roundHalf(x));
}
int32_t toInteger(float x) {
  return x != x         ? 0
         : x >= 0x1p31f ? INT32_MAX
         : x < -0x1p31f ? INT32_MIN
                        : int32_t(x);
}
void cast(TensorDType from, const Value &a, TensorDType to, Value &r) {
  if (to == TensorDType::I32)
    std::transform(a.f32.values.begin(), a.f32.values.end(),
                   r.i32.values.begin(), toInteger);
  else if (from == TensorDType::I32)
    std::copy(a.i32.values.begin(), a.i32.values.end(), r.f32.values.begin());
  else
    std::transform(a.f32.values.begin(), a.f32.values.end(),
                   r.f32.values.begin(), [](float x) {
                     return std::abs(x) < std::numeric_limits<float>::min()
                                ? std::copysign(0.0f, x)
                                : x;
                   });
}
// Maps, sums and products by compiled code.
template <class Arg, class Part, class Map, class Sum>
auto compute(const TensorValue &n, std::span<Value *const> operands, Part part,
             Map map, Sum sum) {
  std::vector<Arg> inputs;
  for (size_t i = 0; i < operands.size(); ++i) {
    const auto &v = part(*operands[i]);
    inputs.push_back(
        {std::string(1, char('a' + i)), v.values,
         n.op == TensorOp::Sum ? v.shape : detail::programMapShape(v.shape)});
  }
  if (n.op == TensorOp::Sum)
    return sum(detail::programSumSource(n), inputs).values;
  if constexpr (std::is_same_v<Arg, ShapedTensorF32Argument>)
    if (n.op == TensorOp::Matmul)
      return runMatmulF32CPU("matmul(a,b)", inputs).values;
  return map(detail::programMap(n), inputs).values;
}
} // namespace
void executeTensorProgramBytesCPU(
    const TensorProgram &p, std::span<const std::span<const std::byte>> inputs,
    std::span<const std::span<std::byte>> outputs) {
  detail::checkBytes(p, inputs, outputs);
  std::vector<Value> values(p.values().size());
  for (size_t id = 0; id < values.size(); ++id) {
    const auto &n = p.values()[id];
    auto &r = values[id];
    const bool integer = n.dtype == TensorDType::I32;
    const auto count = tensorProgramElements(n.shape);
    if (integer)
      r.i32 = {std::vector<int32_t>(count), n.shape};
    else
      r.f32 = {std::vector<float>(count), n.shape};
    auto operand = [&](size_t i) {
      const auto from = n.operands[i];
      return values[from].bits(p.values()[from].dtype);
    };
    if (n.op == TensorOp::Input)
      read(n, inputs[n.input], r);
    else if (detail::isLeaf(n.op)) {
      std::vector<std::byte> bytes(detail::valueBytes(n));
      detail::writeLeaf(n, bytes);
      read(n, bytes, r);
    } else if (detail::keepsStorageOrder(p.values(), n))
      std::ranges::copy(operand(0), r.bits(n.dtype).begin());
    else if (detail::isMovement(n.op)) {
      std::vector<std::span<const uint32_t>> operands;
      for (auto from : detail::movementOperands(p.values(), n))
        operands.push_back(values[from].bits(p.values()[from].dtype));
      detail::moveCPU(p.values(), n, operands, r.bits(n.dtype));
      if (n.op == TensorOp::ScatterAdd)
        round(n, r);
    } else if (const auto reduction = reductionOperation(n.op);
               reduction && *reduction != Reduction::Sum) {
      reduceExtremumCPU(
          makeSumPlan(p.values()[n.operands[0]].shape, n.axis, *reduction),
          !integer, operand(0), r.bits(n.dtype));
    } else if (n.op == TensorOp::Transpose) {
      const auto from = operand(0), to = r.bits(n.dtype);
      if (count) {
        const auto terms = makeIndexTerms(
            n.shape, detail::transposeStrides(p.values(), n), n.shape);
        for (size_t i = 0; i < count; ++i)
          to[i] = from[applyIndexTerms(terms, i)];
      }
    } else if (n.op == TensorOp::Cast) {
      const auto from = n.operands[0];
      cast(p.values()[from].dtype, values[from], n.dtype, r);
      round(n, r);
    } else {
      std::vector<Value *> operands;
      for (auto from : n.operands)
        operands.push_back(&values[from]);
      if (integer)
        r.i32.values = compute<ShapedTensorArgument>(
            n, operands, [](Value &v) -> auto & { return v.i32; },
            [](const auto &map, const auto &args) {
              return runShapedTensorCPU(map, args);
            },
            [](const auto &sum, const auto &args) {
              return runSumI32CPU(sum, args);
            });
      else
        r.f32.values = compute<ShapedTensorF32Argument>(
            n, operands, [](Value &v) -> auto & { return v.f32; },
            [](const auto &map, const auto &args) {
              return runShapedTensorF32CPU(map, args);
            },
            [](const auto &sum, const auto &args) {
              return runSumF32CPU(sum, args);
            });
      round(n, r);
    }
    if (r.bits(n.dtype).size() != count)
      throw std::runtime_error("tensor program stage result size mismatch");
  }
  for (size_t i = 0; i < outputs.size(); ++i) {
    const auto id = p.results()[i];
    write(p.values()[id], values[id], outputs[i]);
  }
}
ShapedTensorF32Result
executeTensorProgramF32CPU(const TensorProgram &p,
                           std::span<const ShapedTensorF32Argument> args) {
  return detail::single(p, [&] {
    return detail::executeTyped<ShapedTensorF32Result>(
        p, args, [&](auto inputs, auto outputs) {
          executeTensorProgramBytesCPU(p, inputs, outputs);
        });
  });
}
ShapedTensorResult
executeTensorProgramI32CPU(const TensorProgram &p,
                           std::span<const ShapedTensorArgument> args) {
  return detail::single(p, [&] {
    return detail::executeTyped<ShapedTensorResult>(
        p, args, [&](auto inputs, auto outputs) {
          executeTensorProgramBytesCPU(p, inputs, outputs);
        });
  });
}
ShapedTensorF32Result
runTensorProgramF32CPU(const std::string &s,
                       std::span<const ShapedTensorF32Argument> args) {
  return executeTensorProgramF32CPU(
      prepareTensorProgram(s, detail::programSpecs(args)), args);
}
ShapedTensorResult
runTensorProgramI32CPU(const std::string &s,
                       std::span<const ShapedTensorArgument> args) {
  return executeTensorProgramI32CPU(
      prepareTensorProgram(s, detail::programSpecs(args), TensorDType::I32),
      args);
}
} // namespace sconeml::tensor
