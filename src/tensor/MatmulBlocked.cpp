#include "src/tensor/MatmulGPU.h"
#include <algorithm>
#include <stdexcept>
#include <vector>
namespace sconeml::tensor {
namespace {
constexpr size_t BlockThreadsX = 8, BlockThreadsY = 4, BlockChunk = 32;
// Up to this many outputs per element, spread operands are not loaded twice.
constexpr size_t FewOutputs = 16;
// Bytes of an operand that the caches of a device may not hold.
constexpr size_t LargeOperand = size_t(4) << 20;
size_t ceilDivide(size_t a, size_t b) { return a / b + (a % b != 0); }
void validateBlock(MatmulBlock block) {
  for (size_t extent : {block.rows, block.columns})
    if (extent != 1 && extent != 2 && extent != 4 && extent != 8)
      throw std::invalid_argument("matmul blocks extend 1, 2, 4 or 8 outputs");
}
} // namespace
MatmulTileLaunch planMatmulBlocked(const MatmulPlan &p,
                                   MetalLaunchOptions options,
                                   MatmulTileLimits limits, MatmulBlock block) {
  validateMatmulPlan(p);
  validateBlock(block);
  if (options.threadsPerThreadgroup != 0 &&
      options.threadsPerThreadgroup != BlockThreadsX * BlockThreadsY)
    throw std::invalid_argument("blocked matmul requires 32 threads (8x4)");
  if (!p.outputCount || !p.k)
    return {};
  if (limits.maxThreads < BlockThreadsX * BlockThreadsY ||
      limits.maxWidth < BlockThreadsX || limits.maxHeight < BlockThreadsY)
    throw std::invalid_argument("blocked matmul exceeds threadgroup limits");
  for (size_t count : {p.leftCount, p.rightCount, p.outputCount})
    planMetalLaunch(count, count, count, {1},
                    std::numeric_limits<uint32_t>::max(),
                    limits.maxBufferBytes);
  const size_t spanX = BlockThreadsX * std::min(p.n, block.columns),
               spanY = BlockThreadsY * std::min(p.m, block.rows);
  MatmulTileLaunch result{ceilDivide(p.n, spanX), ceilDivide(p.m, spanY),
                          ceilDivide(p.k, BlockChunk), 0, p.batch};
  // Padded coordinates cannot wrap: a span is either a power of two, dividing
  // 2^32, or belongs to an extent below the block size.
  return result;
}
namespace {
// An operand as the kernel reads it: `extent` lines of the block, each with one
// element per term. Four neighbours load as one vector.
struct BlockSide {
  std::string name; // x or y
  size_t extent, lineStride, termStride;
  const char *lineName, *termName;
  size_t lineLength, termLength;
  bool half;

  // Code that declares the elements of terms k to k + terms - 1, and the
  // expressions for them as F32 numbers by [term][line].
  std::string load(size_t terms, bool flush,
                   std::vector<std::vector<std::string>> &elements) const {
    const std::string buffer = name == "x" ? "a" : "b", base = name + "Base";
    std::string code;
    elements.assign(terms, std::vector<std::string>(extent));
    auto declare = [&](const std::string &variable, size_t width,
                       const std::string &index) {
      const auto suffix = width == 1 ? "" : std::to_string(width);
      auto value = width == 1
                       ? buffer + "[" + index + "]"
                       : "*(device const packed_" +
                             std::string(half ? "half" : "float") + suffix +
                             " *)(" + buffer + " + " + index + ")";
      value = "float" + suffix + "(" + value + ")";
      code += "const float" + suffix + " " + variable + " = " +
              (flush ? "flush(" + value + ")" : value) + ";\n";
    };
    auto position = [&](size_t line, size_t term) {
      auto k = term ? "(k + " + std::to_string(term) + "u)" : "k";
      return base + " + " +
             detail::matmulOffset(std::to_string(line) + "u", lineStride,
                                  lineName, lineLength) +
             " + " + detail::matmulOffset(k, termStride, termName, termLength);
    };
    constexpr char lanes[] = "xyzw";
    if (terms == 4 && termStride == 1) {
      for (size_t line = 0; line < extent; ++line) {
        const auto variable = name + std::to_string(line);
        declare(variable, 4, position(line, 0));
        for (size_t term = 0; term < 4; ++term)
          elements[term][line] = variable + "." + lanes[term];
      }
      return code;
    }
    for (size_t term = 0; term < terms; ++term)
      for (size_t line = 0; line < extent;) {
        size_t width = 1;
        if (lineStride == 1)
          width = extent - line >= 4 ? 4 : extent - line >= 2 ? 2 : 1;
        const auto variable =
            name + std::to_string(line) + "_" + std::to_string(term);
        declare(variable, width, position(line, term));
        for (size_t lane = 0; lane < width; ++lane)
          elements[term][line + lane] =
              width == 1 ? variable : variable + "." + lanes[lane];
        line += width;
      }
    return code;
  }
};
} // namespace
// Each thread owns up to a block of outputs and visits k in ascending order.
// Blocks that would pass the end of the result move back inside, and store only
// outputs that no other block owns.
//
// The numerical contract flushes every operand, product and accumulator that is
// tiny. A chunk omits those steps when they provably change nothing. Let ex and
// ey be lower bounds on the biased exponents of all nonzero operands on each
// side. If both are normal and ex + ey >= 152, every nonzero product P has
// |P| >= 2^-102, so P is a multiple of 2^-125. For a normal or zero accumulator
// A, either |A| >= 2^-103, where A and P are multiples of 2^-126 and so is
// their exact sum, which is therefore zero or normal; or |A| < 2^-103 and
// |A + P| > 2^-103. The accumulator starts at +0 and nearest rounding never
// produces -0 from it. Other chunks apply every normalization.
//
// All nonzero f16 numbers have biased f32 exponents of at least 103, so an f16
// operand needs no test, and the other one passes from 49, that is, 2^-78. A
// matmul of two f16 operands needs no test at all. Its products are even exact,
// and fusing them with the sum changes no bit.
//
// The threads of a group share rows and columns, and with them the test: each
// one takes a part of the terms, and the SIMD group combines the results. A
// group that is not one SIMD group repeats the test in every thread instead.
//
// The exact path detects a product that is tiny before rounding without 64-bit
// arithmetic. Only a rounded magnitude of exactly 2^-126 is ambiguous. There
// the 48-bit significand product is within 2^31 of a multiple of 2^32, and lies
// below it exactly when its low word is negative.
MatmulMetalProgram detail::exportMatmulBlocked(const MatmulPlan &plan,
                                               MatmulBlock block) {
  const auto launch = planMatmulBlocked(plan, {}, {}, block);
  auto p = exportMatmulMetal(plan, MatmulKernel::Baseline);
  p.variant = {MatmulKernel::Blocked, block};
  p.entrypoint = "matmul_blocked";
  if (!plan.k || !plan.outputCount)
    return p;
  const size_t R = std::min(plan.m, block.rows),
               C = std::min(plan.n, block.columns);
  const bool halfLeft = plan.leftType == TensorDType::F16,
             halfRight = plan.rightType == TensorDType::F16,
             exact = halfLeft && halfRight;
  auto text = [](size_t v) { return std::to_string(v); };
  auto constant = [&](const char *name, size_t value) {
    return std::string("constant uint ") + name + " = " + text(value) + "u;\n";
  };
  p.source = R"(#include <metal_stdlib>
using namespace metal;
#pragma STDC FP_CONTRACT OFF
)";
  p.source += constant("Rows", plan.m) + constant("Columns", plan.n) +
              constant("Inner", plan.k) + constant("R", R) + constant("C", C) +
              constant("Chunk", BlockChunk) +
              constant("Chunks", launch.innerTiles);
  if (!exact)
    p.source += R"(inline float flush(float v) {
  uint bits = as_type<uint>(v);
  return as_type<float>((bits & 0x7fffffffu) < 0x00800000u ? (bits & 0x80000000u) : bits);
}
inline float2 flush(float2 v) { return float2(flush(v.x), flush(v.y)); }
inline float4 flush(float4 v) { return float4(flush(v.xy), flush(v.zw)); }
inline float accumulate(float a, float product) {
  uint bits = as_type<uint>(a + product);
  return as_type<float>((bits & 0x7fffffffu) < 0x00800000u ? 0u : bits);
}
inline float exact_product(float a, float b) {
  uint bits = as_type<uint>(a * b);
  uint low = ((as_type<uint>(a) & 0x007fffffu) | 0x00800000u) *
             ((as_type<uint>(b) & 0x007fffffu) | 0x00800000u);
  uint magnitude = (bits & 0x7fffffffu) + uint(int(low) >> 31);
  return as_type<float>(magnitude < 0x00800000u ? (bits & 0x80000000u) : bits);
}
// Orders magnitudes and maps zeros to the maximum, so a minimum ignores them.
inline uint nonzero_key(float v) { return (as_type<uint>(v) << 1u) - 1u; }
)";
  p.source +=
      matmulConversions(plan) + matmulParameters(plan, "matmul_blocked");
  p.source += R"(constant uint &count [[buffer(3)]],
                           uint3 position [[thread_position_in_grid]],
                           uint3 local [[thread_position_in_threadgroup]],
                           uint simd_groups [[simdgroups_per_threadgroup]]) {
  const uint firstRow = position.y * R, firstColumn = position.x * C;
  const bool inside = firstRow < Rows && firstColumn < Columns;
)";
  if (exact)
    p.source += "  if (!inside) return;\n";
  p.source += "  const uint row = min(firstRow, Rows - R), column = "
              "min(firstColumn, Columns - C);\n";
  p.source += matmulBatchOffsets(plan, "position.z");
  const auto x = plan.left(), y = plan.right();
  p.source += "  const uint xBase = leftBase + " +
              matmulOffset("row", x.rowStride, "Inner", plan.k) +
              ", yBase = rightBase + " +
              matmulOffset("column", y.columnStride, "Columns", plan.n) + ";\n";
  const BlockSide left{"x",     R,      x.rowStride, x.columnStride, "Inner",
                       "Inner", plan.k, plan.k,      halfLeft},
      right{"y",       C,      y.columnStride, y.rowStride, "Columns",
            "Columns", plan.n, plan.n,         halfRight};
  auto sum = [&](size_t i, size_t j) { return "s" + text(i) + "_" + text(j); };
  p.source += "  float ";
  for (size_t i = 0; i < R; ++i)
    for (size_t j = 0; j < C; ++j)
      p.source += (i + j ? ", " : "") + sum(i, j) + " = 0.0f";
  p.source += ";\n";
  using Elements = std::vector<std::vector<std::string>>;
  Elements xs, ys;
  // Adds the loaded terms in ascending order.
  auto add = [&](bool normalize, bool flushed) {
    auto operand = [&](const std::string &element, bool half) {
      return normalize && !flushed && !half ? "flush(" + element + ")"
                                            : element;
    };
    std::string code;
    for (size_t term = 0; term < xs.size(); ++term)
      for (size_t i = 0; i < R; ++i)
        for (size_t j = 0; j < C; ++j) {
          const auto s = sum(i, j), a = operand(xs[term][i], halfLeft),
                     b = operand(ys[term][j], halfRight);
          code += s + " = " +
                  (exact       ? "fma(" + a + ", " + b + ", " + s + ")"
                   : normalize ? "accumulate(" + s + ", exact_product(" + a +
                                     ", " + b + "))"
                               : s + " + " + a + " * " + b) +
                  ";\n";
        }
    return code;
  };
  const std::string normal =
      halfLeft    ? "lowY >= 49u"
      : halfRight ? "lowX >= 49u"
                  : "lowX != 0u && lowY != 0u && lowX + lowY >= 152u";
  auto lower = [](const char *low, const Elements &elements) {
    std::string code;
    for (const auto &term : elements)
      for (const auto &element : term)
        code += std::string(low) + " = min(" + low + ", nonzero_key(" +
                element + "));\n";
    return code;
  };
  // Code for four terms at a time, and for the last terms one by one.
  auto terms = [&](auto body) {
    std::string code;
    if (plan.k >= 4)
      code += "for (uint k = begin; k < whole; k += 4u) {\n" + body(4) + "}\n";
    if (plan.k % 4)
      code += "for (uint k = whole; k < end; ++k) {\n" + body(1) + "}\n";
    return code;
  };
  auto accumulate = [&](bool normalize) {
    return terms([&](size_t count) {
      const auto loads = left.load(count, normalize && !halfLeft, xs) +
                         right.load(count, normalize && !halfRight, ys);
      return loads + add(normalize, true);
    });
  };
  // Tests the terms of a chunk. Threads with other columns share the left
  // operand, and threads with other rows the right one.
  auto test = [&](const BlockSide &side, const char *thread, size_t threads) {
    const auto low = side.name == "x" ? "lowX" : "lowY";
    auto lowest = [&](size_t count) {
      Elements elements;
      const auto loads = side.load(count, false, elements);
      return loads + lower(low, elements);
    };
    std::string code = std::string("uint ") + low + " = ~0u;\n";
    if (plan.k >= 4)
      code += std::string("for (uint part = shared ? ") + thread +
              " : 0u; part < " + text(BlockChunk / 4) + "u; part += shared ? " +
              text(threads) +
              "u : 1u) {\nconst uint k = begin + 4u * part;\n"
              "if (k >= whole) break;\n" +
              lowest(4) + "}\n";
    if (plan.k % 4)
      code += "for (uint k = whole; k < end; ++k) {\n" + lowest(1) + "}\n";
    return code + low + " = simd_min(" + low + ") >> 24u;\n";
  };
  // Loading an operand again for the test costs much if few outputs use it and
  // its terms lie apart. Then every thread tests the terms that it holds.
  auto costly = [](const BlockSide &side, size_t outputs) {
    return !side.half && side.termStride != 1 && outputs <= FewOutputs;
  };
  const bool held = !exact && (costly(left, plan.n) || costly(right, plan.m));
  if (!exact && !held)
    p.source += "  const bool shared = simd_groups == 1u;\n";
  else if (held)
    p.source += "  if (!inside) return;\n";
  p.source += "  for (uint chunk = 0u; chunk < Chunks; ++chunk) {\n"
              "const uint begin = chunk * Chunk;\n"
              "const uint end = begin + min(Chunk, Inner - begin);\n"
              "const uint whole = begin + (end - begin) / 4u * 4u;\n";
  if (exact)
    p.source += accumulate(false);
  else if (held)
    p.source += terms([&](size_t count) {
      auto code = left.load(count, false, xs) + right.load(count, false, ys);
      if (!halfLeft)
        code += "uint lowX = ~0u;\n" + lower("lowX", xs) + "lowX >>= 24u;\n";
      if (!halfRight)
        code += "uint lowY = ~0u;\n" + lower("lowY", ys) + "lowY >>= 24u;\n";
      return code + "if (" + normal + ") {\n" + add(false, false) +
             "} else {\n" + add(true, false) + "}\n";
    });
  else {
    if (!halfLeft)
      p.source += test(left, "local.x", BlockThreadsX);
    if (!halfRight)
      p.source += test(right, "local.y", BlockThreadsY);
    p.source += "if (!inside) continue;\nif (" + normal + ") {\n" +
                accumulate(false) + "} else {\n" + accumulate(true) + "}\n";
  }
  p.source += "  }\n  if (!inside) return;\n";
  for (size_t i = 0; i < R; ++i)
    for (size_t j = 0; j < C; ++j)
      p.source += "  store(output, count, outputBase, row + " + text(i) +
                  "u, column + " + text(j) + "u, firstRow, firstColumn, " +
                  matmulResult(plan, sum(i, j)) + ");\n";
  p.source += "}\n";
  // Declared before the kernel, whose text names the type of the output.
  const std::string store =
      std::string("inline void store(device ") +
      (plan.outputType == TensorDType::F16 ? "half" : "float") +
      R"( *output, uint count, uint base, uint r, uint c,
                  uint firstRow, uint firstColumn, )" +
      (plan.outputType == TensorDType::F16 ? "half" : "float") + R"( value) {
  const uint index = base + r * Columns + c;
  if (r >= firstRow && c >= firstColumn && index < count) output[index] = value;
}
)";
  p.source.insert(p.source.find("kernel void "), store);
  return p;
}
MatmulVariant resolveMatmulKernel(MatmulKernel kernel, const MatmulPlan &plan) {
  if (kernel == MatmulKernel::Fast) {
    if (const auto block = detail::fastMatmulBlock(plan))
      return {MatmulKernel::Fast, *block};
    kernel = MatmulKernel::Auto;
  }
  if (kernel != MatmulKernel::Auto)
    return {kernel};
  // Few 4x4 blocks leave most of the device idle.
  const size_t blocks = ceilDivide(plan.m, 4) * ceilDivide(plan.n, 4);
  const auto atMost = [&](size_t count) {
    return blocks <= count && blocks * plan.batch <= count;
  };
  if (atMost(1024))
    return {MatmulKernel::Blocked, {2, 2}};
  // Every row of blocks reads the right operand. If the caches cannot hold it,
  // taller blocks read it from memory fewer times.
  const size_t bytes = plan.k * plan.n * elementBytes(plan.rightType);
  if (plan.m >= 32 && !atMost(8191) && bytes >= LargeOperand)
    return {MatmulKernel::Blocked, {8, 4}};
  return {MatmulKernel::Blocked, {4, 4}};
}
bool matmulKernelIsKnown(MatmulKernel kernel) {
  switch (kernel) {
  case MatmulKernel::Baseline:
  case MatmulKernel::Tiled16:
  case MatmulKernel::Blocked:
  case MatmulKernel::Auto:
  case MatmulKernel::Fast:
    return true;
  case MatmulKernel::Measured:
    break;
  }
  return false;
}
std::optional<MatmulGrid> planMatmulGrid(const MatmulVariant &variant,
                                         const MatmulPlan &plan,
                                         MetalLaunchOptions options,
                                         MatmulTileLimits limits) {
  switch (variant.kernel) {
  case MatmulKernel::Tiled16:
    return MatmulGrid{planMatmulTiled(plan, options, limits), 16, 16};
  case MatmulKernel::Blocked:
    return MatmulGrid{planMatmulBlocked(plan, options, limits, variant.block),
                      BlockThreadsX, BlockThreadsY};
  case MatmulKernel::Fast:
    return MatmulGrid{planMatmulFast(plan, options, limits, variant.block), 32,
                      1};
  default:
    return std::nullopt;
  }
}
} // namespace sconeml::tensor
