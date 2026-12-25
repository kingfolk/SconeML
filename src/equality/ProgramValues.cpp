#include "src/equality/ProgramValues.h"
#include <algorithm>
#include <bit>
#include <functional>
#include <limits>
namespace sconeml::equality {
namespace {
using kernel::Element;
using kernel::Op;
using kernel::ValueId;
using tensor::TensorDType;
using tensor::TensorOp;
using tensor::TensorValue;
using Elements = std::vector<ValueId>;
using Shape = std::vector<int64_t>;
constexpr uint32_t Sign = 0x80000000, Magnitude = 0x7fffffff,
                   Infinity = 0x7f800000, NaN = 0x7fc00000,
                   Greatest = 0x7fffffff,
                   Lowest = 0x80000000; // of i32

size_t count(std::span<const int64_t> shape) {
  size_t n = 1;
  for (auto extent : shape)
    n *= size_t(extent);
  return n;
}
Element element(TensorDType type) {
  return type == TensorDType::I32   ? Element::I32
         : type == TensorDType::F16 ? Element::F16
                                    : Element::F32;
}
// The coordinates of a row-major position, and the reverse. A coordinate of an
// axis of extent 1 counts as 0, and missing leading axes do not count.
Shape coordinates(size_t position, const Shape &shape) {
  Shape at(shape.size());
  for (size_t axis = shape.size(); axis-- > 0;) {
    at[axis] = int64_t(position % size_t(shape[axis]));
    position /= size_t(shape[axis]);
  }
  return at;
}
size_t position(std::span<const int64_t> at, const Shape &shape) {
  const auto own = at.last(shape.size());
  size_t result = 0;
  for (size_t axis = 0; axis < shape.size(); ++axis)
    result = result * size_t(shape[axis]) +
             (shape[axis] == 1 ? 0 : size_t(own[axis]));
  return result;
}
// The elements before, along and behind an axis.
struct Around {
  size_t outer = 1, extent, inner = 1;
  Around(const Shape &shape, size_t axis) : extent(size_t(shape[axis])) {
    for (size_t i = 0; i < axis; ++i)
      outer *= size_t(shape[i]);
    for (size_t i = axis + 1; i < shape.size(); ++i)
      inner *= size_t(shape[i]);
  }
};

class Evaluator {
public:
  Evaluator(const tensor::TensorProgram &program, kernel::Values &values,
            std::span<const Elements> arguments)
      : program(program), v(values), arguments(arguments) {}
  std::vector<Elements> run() {
    for (const auto &n : program.values()) {
      results.push_back(evaluate(n));
      if (results.back().size() != count(n.shape))
        throw std::logic_error("a value has another size than its shape");
    }
    std::vector<Elements> outputs;
    for (auto id : program.results())
      outputs.push_back(results[id]);
    return outputs;
  }

private:
  const tensor::TensorProgram &program;
  kernel::Values &v;
  std::span<const Elements> arguments;
  std::vector<Elements> results; // by node

  const TensorValue &node(size_t id) const { return program.values()[id]; }
  ValueId word(uint32_t bits) { return v.constant(bits); }
  ValueId f32(Op op, ValueId a, ValueId b = 0) {
    const bool compares = op == Op::Less || op == Op::Equal;
    return v.apply(op, Element::F32, compares ? Element::Bool : Element::F32, a,
                   b);
  }
  ValueId u32(Op op, ValueId a, ValueId b) {
    const bool compares = op == Op::Less || op == Op::Equal;
    return v.apply(op, Element::U32, compares ? Element::Bool : Element::U32, a,
                   b);
  }
  ValueId widen(TensorDType type, ValueId x) {
    return v.convert(element(type), Element::F32, x);
  }
  ValueId narrow(TensorDType type, ValueId x) {
    return v.convert(Element::F32, element(type), x);
  }

  // Elementwise operations.
  ValueId integer(TensorOp op, std::span<const ValueId> x) {
    const auto i32 = [&](Op o, Element to = Element::I32) {
      return v.apply(o, Element::I32, to, x[0], x[1]);
    };
    switch (op) {
    case TensorOp::Add:
      return i32(Op::Add);
    case TensorOp::Subtract:
      return i32(Op::Subtract);
    case TensorOp::Multiply:
      return i32(Op::Multiply);
    case TensorOp::Minimum:
      return i32(Op::Minimum);
    case TensorOp::Maximum:
      return i32(Op::Maximum);
    case TensorOp::Less:
      return i32(Op::Less, Element::Bool);
    case TensorOp::Equal:
      return i32(Op::Equal, Element::Bool);
    case TensorOp::Select:
      return v.select(u32(Op::Equal, x[0], word(0)), x[2], x[1]);
    default:
      throw UnsupportedProgram("an operation on i32 without definition");
    }
  }
  // On f32 numbers, of which none is subnormal.
  ValueId number(TensorOp op, std::span<const ValueId> x) {
    const auto one = word(std::bit_cast<uint32_t>(1.0f)), zero = word(0);
    switch (op) {
    case TensorOp::Add:
      return v.flush(f32(Op::Add, x[0], x[1]));
    case TensorOp::Subtract:
      return v.flush(f32(Op::Subtract, x[0], x[1]));
    case TensorOp::Multiply:
      return v.flushProduct(x[0], x[1]);
    case TensorOp::Divide:
      return v.flushQuotient(x[0], x[1]);
    case TensorOp::Less:
      return v.select(f32(Op::Less, x[0], x[1]), one, zero);
    case TensorOp::Equal:
      return v.select(f32(Op::Equal, x[0], x[1]), one, zero);
    case TensorOp::Minimum:
    case TensorOp::Maximum: {
      // Two numbers of which none is less are equal, or zeros of any sign, or
      // one is a NaN. Then the bits that one of them has are those of -0 or of
      // a NaN, and the bits that both have those of +0.
      const bool maximum = op == TensorOp::Maximum;
      const auto below = f32(Op::Less, x[0], x[1]),
                 above = f32(Op::Less, x[1], x[0]);
      auto tie = u32(Op::Or, x[0], x[1]);
      if (maximum) {
        const auto sign = word(Sign);
        tie =
            u32(Op::Xor,
                u32(Op::Or, u32(Op::Xor, x[0], sign), u32(Op::Xor, x[1], sign)),
                sign);
      }
      return v.select(maximum ? above : below, x[0],
                      v.select(maximum ? below : above, x[1], tie));
    }
    case TensorOp::Select: // NaN is not equal to zero
      return v.select(f32(Op::Equal, x[0], zero), x[2], x[1]);
    case TensorOp::SquareRoot:
      return f32(Op::SquareRoot, x[0]);
    case TensorOp::Exponential:
      return f32(Op::Exponential, x[0]);
    case TensorOp::Logarithm:
      return f32(Op::Logarithm, x[0]);
    case TensorOp::HyperbolicTangent:
      return f32(Op::HyperbolicTangent, x[0]);
    default:
      throw UnsupportedProgram("an operation on numbers without definition");
    }
  }
  Elements map(const TensorValue &n) {
    Elements result;
    for (size_t i = 0; i < count(n.shape); ++i) {
      const auto at = coordinates(i, n.shape);
      std::vector<ValueId> x;
      for (auto id : n.operands) {
        const auto value = results[id][position(at, node(id).shape)];
        x.push_back(n.dtype == TensorDType::I32
                        ? value
                        : v.flush(widen(n.dtype, value)));
      }
      result.push_back(n.dtype == TensorDType::I32
                           ? integer(n.op, x)
                           : narrow(n.dtype, number(n.op, x)));
    }
    return result;
  }
  ValueId cast(TensorDType from, TensorDType to, ValueId x) {
    if (from == TensorDType::I32)
      return v.convert(Element::I32, element(to), x);
    return narrow(to, v.flush(widen(from, x)));
  }

  // Each sum starts at +0 and takes its terms in ascending order. A tiny
  // product becomes a zero of its sign, and a tiny sum +0.
  Elements matmul(const TensorValue &n) {
    const auto &left = node(n.operands[0]), &right = node(n.operands[1]);
    const auto &a = results[n.operands[0]], &b = results[n.operands[1]];
    const auto inner = left.shape.back();
    Elements result;
    for (size_t i = 0; i < count(n.shape); ++i) {
      auto x = coordinates(i, n.shape), y = x;
      auto total = word(0);
      for (int64_t k = 0; k < inner; ++k) {
        x[x.size() - 1] = k, y[y.size() - 2] = k;
        const auto product = v.flushProduct(
            v.flush(widen(n.dtype, a[position(x, left.shape)])),
            v.flush(widen(n.dtype, b[position(y, right.shape)])));
        total = v.positive(f32(Op::Add, total, product));
      }
      result.push_back(narrow(n.dtype, total));
    }
    return result;
  }

  // The operand's elements along the axis of a reduction, or all of them.
  Elements reduce(const TensorValue &n,
                  const std::function<ValueId(Elements)> &combine) {
    const auto id = n.operands[0];
    const auto &shape = node(id).shape;
    const auto &x = results[id];
    if (!n.axis)
      return {combine(x)};
    const Around a(shape, size_t(*n.axis));
    Elements result;
    for (size_t outer = 0; outer < a.outer; ++outer)
      for (size_t inner = 0; inner < a.inner; ++inner) {
        Elements row;
        for (size_t k = 0; k < a.extent; ++k)
          row.push_back(x[(outer * a.extent + k) * a.inner + inner]);
        result.push_back(combine(std::move(row)));
      }
    return result;
  }
  // Rows are filled up with zeros to a multiple of 256, of which adjacent pairs
  // are added until one is left of each 256. This repeats until one is left.
  // Every number, also of the operand, is +0 if it is tiny or -0.
  ValueId sum(TensorDType type, Elements row) {
    const bool isInteger = type == TensorDType::I32;
    const auto normal = [&](ValueId x) {
      return isInteger ? x : v.positive(x);
    };
    if (row.empty())
      return word(0);
    for (auto &x : row)
      if (!isInteger)
        x = normal(widen(type, x));
    do {
      row.resize((row.size() + 255) / 256 * 256, word(0));
      for (int depth = 0; depth < 8; ++depth) {
        Elements next;
        for (size_t i = 0; i < row.size(); i += 2)
          next.push_back(normal(v.add(isInteger ? Element::I32 : Element::F32,
                                      row[i], row[i + 1])));
        row = std::move(next);
      }
    } while (row.size() > 1);
    return isInteger ? row[0] : narrow(type, row[0]);
  }
  ValueId extremum(TensorDType type, bool maximum, Elements row) {
    const auto op = maximum ? Op::Maximum : Op::Minimum;
    const bool isInteger = type == TensorDType::I32;
    ValueId result = 0;
    for (auto x : row) {
      if (!isInteger)
        x = orderKey(v, element(type), x, maximum);
      result = result ? v.apply(op, Element::I32, Element::I32, result, x) : x;
    }
    return isInteger ? result : fromOrderKey(v, element(type), result, maximum);
  }

  // Movement. An index truncates toward zero and is clamped to the axis.
  size_t index(TensorDType type, ValueId x, size_t extent) {
    const auto id = v.convert(element(type), Element::I32, x);
    if (!v.isConstant(id))
      throw UnsupportedProgram("an index depends on the values of an input");
    const int64_t i = int32_t(v[id].literal);
    return size_t(std::clamp<int64_t>(i, 0, int64_t(extent) - 1));
  }
  Elements move(const TensorValue &n) {
    const auto operand = [&](size_t i) -> const Elements & {
      return results[n.operands[i]];
    };
    const auto shapeOf = [&](size_t i) -> const Shape & {
      return node(n.operands[i]).shape;
    };
    const auto total = count(n.shape);
    Elements result;
    if (!total)
      return result;
    switch (n.op) {
    case TensorOp::Reshape:
      return operand(0);
    case TensorOp::Broadcast:
      for (size_t i = 0; i < total; ++i)
        result.push_back(
            operand(0)[position(coordinates(i, n.shape), shapeOf(0))]);
      return result;
    case TensorOp::Transpose: {
      const auto axes = tensor::transposeAxes(n);
      for (size_t i = 0; i < total; ++i) {
        const auto at = coordinates(i, n.shape);
        Shape from(at.size());
        for (size_t axis = 0; axis < at.size(); ++axis)
          from[size_t(axes[axis])] = at[axis];
        result.push_back(operand(0)[position(from, shapeOf(0))]);
      }
      return result;
    }
    case TensorOp::Slice:
      for (size_t i = 0; i < total; ++i) {
        auto at = coordinates(i, n.shape);
        at[size_t(*n.axis)] += n.literal;
        result.push_back(operand(0)[position(at, shapeOf(0))]);
      }
      return result;
    case TensorOp::Concatenate:
      for (size_t i = 0; i < total; ++i) {
        auto at = coordinates(i, n.shape);
        auto &along = at[size_t(*n.axis)];
        size_t k = 0;
        for (; along >= shapeOf(k)[size_t(*n.axis)]; ++k)
          along -= shapeOf(k)[size_t(*n.axis)];
        result.push_back(operand(k)[position(at, shapeOf(k))]);
      }
      return result;
    case TensorOp::Gather: {
      const Around from(shapeOf(0), size_t(*n.axis));
      const auto type = node(n.operands[1]).dtype;
      for (size_t outer = 0; outer < from.outer; ++outer)
        for (auto x : operand(1)) {
          const auto k = index(type, x, from.extent);
          for (size_t inner = 0; inner < from.inner; ++inner)
            result.push_back(
                operand(0)[(outer * from.extent + k) * from.inner + inner]);
        }
      return result;
    }
    case TensorOp::ScatterAdd: {
      const bool isInteger = n.dtype == TensorDType::I32;
      const Around to(n.shape, size_t(*n.axis));
      const auto type = node(n.operands[1]).dtype;
      const auto &indices = operand(1), &terms = operand(0);
      result.assign(total, word(0));
      for (size_t outer = 0; outer < to.outer; ++outer)
        for (size_t i = 0; i < indices.size(); ++i) {
          const auto k = index(type, indices[i], to.extent);
          for (size_t inner = 0; inner < to.inner; ++inner) {
            auto &sum = result[(outer * to.extent + k) * to.inner + inner];
            const auto x =
                terms[(outer * indices.size() + i) * to.inner + inner];
            sum = isInteger ? v.add(Element::I32, sum, x)
                            : v.positive(f32(Op::Add, sum,
                                             v.positive(widen(n.dtype, x))));
          }
        }
      if (!isInteger)
        for (auto &x : result)
          x = narrow(n.dtype, x);
      return result;
    }
    default:
      throw UnsupportedProgram("an operation without definition");
    }
  }

  Elements evaluate(const TensorValue &n) {
    switch (n.op) {
    case TensorOp::Input:
      return arguments[n.input];
    case TensorOp::Constant:
      return {word(n.literal)};
    case TensorOp::Range: {
      Elements result;
      for (size_t i = 0; i < count(n.shape); ++i)
        result.push_back(
            v.convert(Element::I32, element(n.dtype), word(uint32_t(i))));
      return result;
    }
    case TensorOp::Cast: {
      Elements result;
      for (auto x : results[n.operands[0]])
        result.push_back(cast(node(n.operands[0]).dtype, n.dtype, x));
      return result;
    }
    case TensorOp::Matmul:
      return matmul(n);
    case TensorOp::Sum:
      return reduce(n,
                    [&](Elements row) { return sum(n.dtype, std::move(row)); });
    case TensorOp::ReduceMinimum:
    case TensorOp::ReduceMaximum:
      return reduce(n, [&](Elements row) {
        return extremum(n.dtype, n.op == TensorOp::ReduceMaximum,
                        std::move(row));
      });
    case TensorOp::Transpose:
    case TensorOp::Reshape:
    case TensorOp::Slice:
    case TensorOp::Concatenate:
    case TensorOp::Gather:
    case TensorOp::Broadcast:
    case TensorOp::ScatterAdd:
      return move(n);
    default:
      return map(n);
    }
  }
};
} // namespace
std::vector<Elements> programValues(const tensor::TensorProgram &program,
                                    kernel::Values &values,
                                    std::span<const Elements> arguments) {
  const auto &inputs = program.arguments();
  bool fits = arguments.size() == inputs.size();
  for (size_t i = 0; fits && i < inputs.size(); ++i)
    fits = arguments[i].size() == inputs[i].elementCount;
  if (!fits)
    throw std::invalid_argument("the values do not fit the arguments");
  return Evaluator(program, values, arguments).run();
}
// Numbers order as integers do if those with a sign have their other bits
// inverted. This puts -0 below +0. A NaN is beyond all others, so that it
// remains.
static ValueId invertedIfNegative(kernel::Values &v, ValueId x) {
  const auto isPositive =
      v.apply(Op::Less, Element::U32, Element::Bool, x, v.constant(Sign));
  return v.select(
      isPositive, x,
      v.apply(Op::Xor, Element::U32, Element::U32, x, v.constant(Magnitude)));
}
ValueId orderKey(kernel::Values &v, Element element, ValueId x, bool maximum) {
  const auto wide = v.convert(element, Element::F32, x);
  const auto isNaN =
      v.apply(Op::Less, Element::U32, Element::Bool, v.constant(Infinity),
              v.apply(Op::And, Element::U32, Element::U32, wide,
                      v.constant(Magnitude)));
  return v.select(isNaN, v.constant(maximum ? Greatest : Lowest),
                  invertedIfNegative(v, v.flush(wide)));
}
ValueId fromOrderKey(kernel::Values &v, Element element, ValueId key,
                     bool maximum) {
  const auto isNaN = v.apply(Op::Equal, Element::U32, Element::Bool, key,
                             v.constant(maximum ? Greatest : Lowest));
  return v.convert(
      Element::F32, element,
      v.select(isNaN, v.constant(NaN), invertedIfNegative(v, key)));
}
} // namespace sconeml::equality
