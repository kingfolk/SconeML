#include "src/tensor/MatmulGPU.h"
#include <algorithm>
#include <stdexcept>
namespace sconeml::tensor {
namespace {
constexpr size_t Lanes = 32, Fragment = 8;
// Fewer SIMD groups leave much of the device idle.
constexpr size_t EnoughGroups = 96;
size_t ceilDivide(size_t a, size_t b) { return a / b + (a % b != 0); }
void validateBlock(const MatmulPlan &p, MatmulBlock block) {
  auto known = [](size_t extent) {
    return extent == 8 || extent == 16 || extent == 32;
  };
  if (!known(block.columns) || (!known(block.rows) && block.rows != 64))
    throw std::invalid_argument(
        "fast matmul blocks have 8, 16, 32 or 64 rows and up to 32 columns");
  if (p.outputCount && (block.rows > p.m || block.columns > p.n))
    throw std::invalid_argument("fast matmul block exceeds the result");
}
// MSL declarations of element offsets leftBase, rightBase and outputBase for a
// batch index expression.
std::string matmulBatchOffsets(const MatmulPlan &plan,
                               const std::string &batch) {
  if (plan.batch == 1)
    return "  const uint leftBase = 0u, rightBase = 0u, outputBase = 0u;\n";
  auto declare = [&](const char *name, const std::vector<IndexTerm> &terms) {
    std::string text = std::string("  const uint ") + name + " = ";
    for (size_t i = 0; i < terms.size(); ++i) {
      const auto &t = terms[i];
      auto value = batch;
      if (t.divisor != 1)
        value = "(" + value + " / " + std::to_string(t.divisor) + "u)";
      if (t.modulus)
        value = "(" + value + " % " + std::to_string(t.modulus) + "u)";
      text += (i ? " + " : "") + value + " * " + std::to_string(t.stride) + "u";
    }
    return text + (terms.empty() ? "0u;\n" : ";\n");
  };
  return declare("leftBase", plan.left().batch) +
         declare("rightBase", plan.right().batch) +
         declare("outputBase", {IndexTerm{.stride = plan.m * plan.n}});
}
// The parameters of a kernel for the operands and the result.
std::string matmulParameters(const MatmulPlan &plan, const char *kernel) {
  auto name = [](TensorDType type) {
    return std::string(type == TensorDType::F16 ? "half" : "float");
  };
  const auto start = std::string("kernel void ") + kernel + "(",
             indent = ",\n" + std::string(start.size(), ' ');
  return start + "device const " + name(plan.leftType) + " *a [[buffer(0)]]" +
         indent + "device const " + name(plan.rightType) + " *b [[buffer(1)]]" +
         indent + "device " + name(plan.outputType) + " *output [[buffer(2)]]" +
         indent;
}
// Functions for the conversion of results, if they are F16.
std::string matmulConversions(const MatmulPlan &plan) {
  return plan.outputType == TensorDType::F16 ? MetalConversions : "";
}
// A total as an element of the result.
std::string matmulResult(const MatmulPlan &plan, const std::string &total) {
  return plan.outputType == TensorDType::F16 ? "to_half(" + total + ")" : total;
}
// A stride in MSL: `name` holds `extent`.
std::string matmulStride(size_t stride, const char *name, size_t extent) {
  return stride == extent ? name : std::to_string(stride) + "u";
}
// The product of an index and a stride.
std::string matmulOffset(const std::string &index, size_t stride,
                         const char *name, size_t extent) {
  return stride == 1 ? index
                     : index + " * " + matmulStride(stride, name, extent);
}
} // namespace
MatmulTileLaunch planMatmulFast(const MatmulPlan &p, MetalLaunchOptions options,
                                MatmulTileLimits limits, MatmulBlock block) {
  validateMatmulPlan(p);
  validateBlock(p, block);
  if (!detail::matmulReadsStrides(p))
    throw std::invalid_argument(
        "fast matmul requires contiguous rows or columns");
  if (options.threadsPerThreadgroup != 0 &&
      options.threadsPerThreadgroup != Lanes)
    throw std::invalid_argument("fast matmul requires 32 threads");
  if (!p.outputCount || !p.k)
    return {};
  // A fragment of f32 numbers, and one of f16 for such operands.
  const bool half =
      p.leftType == TensorDType::F16 || p.rightType == TensorDType::F16;
  const size_t shared = Fragment * Fragment * (half ? 6 : 4);
  if (limits.maxThreads < Lanes || limits.maxWidth < Lanes ||
      limits.maxSharedBytes < shared)
    throw std::invalid_argument("fast matmul exceeds threadgroup limits");
  for (size_t count : {p.leftCount, p.rightCount, p.outputCount})
    planMetalLaunch(count, count, count, {1},
                    std::numeric_limits<uint32_t>::max(),
                    limits.maxBufferBytes);
  return {ceilDivide(p.n, block.columns), ceilDivide(p.m, block.rows),
          ceilDivide(p.k, Fragment), shared, p.batch};
}
std::optional<MatmulBlock> detail::fastMatmulBlock(const MatmulPlan &p) {
  if (p.m < Fragment || p.n < Fragment)
    return std::nullopt;
  // Larger blocks load less per output. Tall ones read the right operand, often
  // weights beyond the size of the caches, fewer times.
  constexpr MatmulBlock blocks[] = {{64, 32}, {32, 32}, {16, 32}, {32, 16},
                                    {16, 16}, {8, 32},  {32, 8},  {8, 16},
                                    {16, 8},  {8, 8}};
  for (auto block : blocks)
    if (block.rows <= p.m && block.columns <= p.n) {
      const size_t groups =
          ceilDivide(p.m, block.rows) * ceilDivide(p.n, block.columns);
      if (groups * p.batch >= EnoughGroups)
        return block;
    }
  return MatmulBlock{Fragment, Fragment};
}
// Each SIMD group owns a block of 8x8 fragments in registers. Blocks that would
// pass the end of the result move back inside, so that operands load directly;
// they store only outputs that no other block owns. The last K % 8 terms are
// padded with zeros in both operands. The source is unrolled, because compilers
// keep arrays of matrices in memory.
MatmulMetalProgram detail::exportMatmulFast(const MatmulPlan &plan,
                                            MatmulBlock block) {
  planMatmulFast(plan, {}, {}, block);
  auto p = matmulProgram(plan, {MatmulKernel::Fast, block});
  if (!plan.k || !plan.outputCount)
    return p;
  const size_t rows = block.rows / Fragment, columns = block.columns / Fragment;
  const bool partial = plan.k % Fragment,
             shifted = plan.m % block.rows || plan.n % block.columns;
  auto text = [](size_t v) { return std::to_string(v); };
  auto constant = [&](const char *name, size_t value) {
    return std::string("constant uint ") + name + " = " + text(value) + "u;\n";
  };
  auto each = [&](auto f) {
    std::string result;
    for (size_t i = 0; i < rows; ++i)
      for (size_t j = 0; j < columns; ++j)
        result += f(text(i), text(j), text(i * Fragment) + "u",
                    text(j * Fragment) + "u");
    return result;
  };
  p.source = R"(#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
)";
  p.source += constant("Rows", plan.m) + constant("Columns", plan.n) +
              constant("Inner", plan.k) + constant("R", block.rows) +
              constant("C", block.columns);
  const bool halfResult = plan.outputType == TensorDType::F16,
             halfLeft = plan.leftType == TensorDType::F16,
             halfRight = plan.rightType == TensorDType::F16;
  p.source += matmulConversions(plan) + matmulParameters(plan, "matmul_fast") +
              R"(uint3 group [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
  const uint firstRow = group.y * R, firstColumn = group.x * C;
  const uint row = min(firstRow, Rows - R), column = min(firstColumn, Columns - C);
)";
  p.source += matmulBatchOffsets(plan, "group.z");
  const auto x = plan.left(), y = plan.right();
  auto inner = [&](const std::string &index, size_t stride) {
    return matmulOffset(index, stride, "Inner", plan.k);
  };
  auto across = [&](const std::string &index, size_t stride) {
    return matmulOffset(index, stride, "Columns", plan.n);
  };
  p.source += "  device const auto *left = a + leftBase + " +
              inner("row", x.rowStride) +
              ";\n  device const auto *right = b + rightBase + " +
              across("column", y.columnStride) +
              ";\n  device auto *result = output + outputBase;\n";
  // The step between the rows of a fragment. A fragment with contiguous columns
  // loads as its transpose.
  auto step = [](const MatmulOperand &from, const char *name, size_t extent) {
    return from.columnStride == 1
               ? matmulStride(from.rowStride, name, extent) + ");\n"
               : matmulStride(from.columnStride, name, extent) +
                     ", ulong2(0, 0), true);\n";
  };
  if ((partial && !(halfLeft && halfRight)) || shifted || halfResult)
    p.source += "  threadgroup float scratch[64];\n";
  if (partial && (halfLeft || halfRight))
    p.source += "  threadgroup half scratch_half[64];\n";
  const std::string barrier =
      "simdgroup_barrier(mem_flags::mem_threadgroup);\n";
  const std::string elements = "for (uint z = lane; z < 64u; z += 32u)";
  p.source += each([](auto i, auto j, auto, auto) {
    return "  simdgroup_float8x8 sum" + i + j +
           " = simdgroup_float8x8(0.0f);\n";
  });
  const auto accumulate = each([](auto i, auto j, auto, auto) {
    const auto sum = "sum" + i + j;
    return "    simdgroup_multiply_accumulate(" + sum + ", x" + i + ", y" + j +
           ", " + sum + ");\n";
  });
  std::string declare;
  for (const bool left : {true, false}) {
    declare += (left ? halfLeft : halfRight) ? "    simdgroup_half8x8 "
                                             : "    simdgroup_float8x8 ";
    for (size_t i = 0; i < (left ? rows : columns); ++i)
      declare += (i ? ", " : "") + std::string(left ? "x" : "y") + text(i);
    declare += ";\n";
  }
  if (plan.k >= Fragment) {
    p.source += "  for (uint k = 0u; k < " +
                text(plan.k / Fragment * Fragment) + "u; k += 8u) {\n" +
                declare;
    for (size_t i = 0; i < rows; ++i)
      p.source += "    simdgroup_load(x" + text(i) + ", left + " +
                  inner(text(i * Fragment) + "u", x.rowStride) + " + " +
                  inner("k", x.columnStride) + ", " + step(x, "Inner", plan.k);
    for (size_t j = 0; j < columns; ++j)
      p.source += "    simdgroup_load(y" + text(j) + ", right + " +
                  across("k", y.rowStride) + " + " +
                  across(text(j * Fragment) + "u", y.columnStride) + ", " +
                  step(y, "Columns", plan.n);
    p.source += accumulate + "  }\n";
  }
  if (partial) {
    p.source +=
        "  {\n    const uint k = " + text(plan.k / Fragment * Fragment) +
        "u;\n" + declare;
    auto load = [&](const std::string &name, const std::string &term,
                    const std::string &element) {
      const bool half = name[0] == 'x' ? halfLeft : halfRight;
      const std::string to = half ? "scratch_half" : "scratch";
      p.source += "    " + barrier + "    " + elements + " " + to +
                  "[z] = k + " + term + " < Inner ? " + element +
                  (half ? " : 0.0h;\n    " : " : 0.0f;\n    ") + barrier +
                  "    simdgroup_load(" + name + ", " + to + ", 8);\n";
    };
    for (size_t i = 0; i < rows; ++i)
      load("x" + text(i), "z % 8u",
           "left[" +
               inner("(" + text(i * Fragment) + "u + z / 8u)", x.rowStride) +
               " + " + inner("(k + z % 8u)", x.columnStride) + "]");
    for (size_t j = 0; j < columns; ++j)
      load(
          "y" + text(j), "z / 8u",
          "right[" + across("(k + z / 8u)", y.rowStride) + " + " +
              across("(" + text(j * Fragment) + "u + z % 8u)", y.columnStride) +
              "]");
    p.source += accumulate + "  }\n";
  }
  // F16 results are rounded one by one, from threadgroup memory.
  if (!halfResult) {
    if (shifted)
      p.source += "  if (row == firstRow && column == firstColumn) {\n";
    p.source += each([](auto i, auto j, auto y, auto x) {
      return "    simdgroup_store(sum" + i + j + ", result + (row + " + y +
             ") * Columns + column + " + x + ", Columns);\n";
    });
    if (shifted)
      p.source += "    return;\n  }\n";
  }
  if (shifted || halfResult)
    p.source += each([&](auto i, auto j, auto y, auto x) {
      return "  " + barrier + "  simdgroup_store(sum" + i + j +
             ", scratch, 8);\n  " + barrier + "  " + elements +
             " {\n    const uint r = row + " + y + " + z / 8u, c = column + " +
             x +
             " + z % 8u;\n    if (r >= firstRow && c >= "
             "firstColumn) result[r * Columns + c] = " +
             matmulResult(plan, "scratch[z]") + ";\n  }\n";
    });
  p.source += "}\n";
  return p;
}
} // namespace sconeml::tensor
