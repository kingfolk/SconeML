// Reverse-mode differentiation. The gradient is ordinary nodes of the same
// graph, so every backend computes it, with the same bits, and it can be
// differentiated again.
#include "src/tensor/TensorProgramValidation.h"
#include <algorithm>
#include <functional>
#include <numeric>
#include <stdexcept>
namespace sconeml::tensor {
namespace {
using Shape = std::vector<int64_t>;
int64_t product(Shape::const_iterator begin, Shape::const_iterator end) {
  return std::accumulate(begin, end, int64_t{1}, std::multiplies<>());
}
// The operands that a value depends on smoothly.
std::span<const size_t> smooth(const TensorValue &n) {
  const std::span operands(n.operands);
  switch (n.op) {
  case TensorOp::Less:
  case TensorOp::Equal:
    return {};
  case TensorOp::Select:
    return operands.subspan(1);
  case TensorOp::Gather:
    return operands.first(1);
  default:
    return operands;
  }
}
} // namespace
// Gradients of the nodes 0 to `last`, computed from users to operands.
struct TensorProgramBuilder::Differentiation {
  TensorProgramBuilder &b;
  std::vector<bool> active; // depends on a requested node
  std::vector<std::optional<size_t>> gradient;
  std::optional<size_t> zero, one;

  size_t constant(std::optional<size_t> &cached, int32_t value) {
    if (!cached)
      cached = b.constant(value);
    return *cached;
  }
  size_t binary(TensorOp op, size_t x, size_t y) { return b.binary(op, x, y); }
  size_t times(size_t x, size_t y) { return binary(TensorOp::Multiply, x, y); }
  // Shapes are copied, because a new node may move the shapes of others.
  size_t shaped(size_t x, Shape shape) {
    return b.shape(x) == shape ? x : b.reshape(x, shape);
  }
  size_t repeated(size_t x, Shape shape) {
    return b.shape(x) == shape ? x : b.broadcast(x, shape);
  }
  size_t zeros(Shape shape) { return repeated(constant(zero, 0), shape); }
  // Undoes the removal of a reduced axis, or of all.
  size_t unreduced(size_t x, const TensorValue &reduction) {
    const auto shape = b.shape(reduction.operands[0]);
    if (reduction.axis) {
      auto kept = shape;
      kept[*reduction.axis] = 1;
      x = shaped(x, kept);
    }
    return repeated(x, shape);
  }
  // Undoes broadcasting: adds the elements that came from one element.
  // Neighboring axes are added together.
  size_t reduced(size_t x, Shape to) {
    const auto from = b.shape(x);
    const auto leading = from.size() - to.size();
    Shape groups;
    std::vector<bool> repeats;
    for (size_t i = 0; i < from.size(); ++i) {
      if (from[i] == 1)
        continue;
      const bool repeat = i < leading || to[i - leading] == 1;
      if (repeats.empty() || repeats.back() != repeat) {
        groups.push_back(1);
        repeats.push_back(repeat);
      }
      groups.back() *= from[i];
    }
    if (std::find(repeats.begin(), repeats.end(), true) != repeats.end()) {
      x = shaped(x, groups);
      for (size_t i = groups.size(); i-- > 0;)
        if (repeats[i])
          x = b.sum(x, int64_t(i));
    }
    return shaped(x, to);
  }
  size_t turned(size_t matrix) {
    std::vector<int64_t> axes(b.shape(matrix).size());
    std::iota(axes.begin(), axes.end(), 0);
    std::swap(axes[axes.size() - 1], axes[axes.size() - 2]);
    return b.transpose(matrix, axes);
  }
  // Adds a contribution, given in the shape of the operand's user.
  void add(size_t operand, const std::function<size_t()> &contribution) {
    if (!active[operand])
      return;
    const auto value = reduced(contribution(), b.shape(operand));
    auto &total = gradient[operand];
    total = total ? binary(TensorOp::Add, *total, value) : value;
  }
  void matmul(const TensorValue &n, size_t g) {
    const auto x = n.operands[0], y = n.operands[1];
    add(x, [&] { return binary(TensorOp::Matmul, g, turned(y)); });
    add(y, [&] {
      const auto from = b.shape(x), to = b.shape(y), all = b.shape(g);
      // A batch that shares one matrix is one product over all rows.
      if (to.size() == 2 && from.size() > 2) {
        const auto rows = product(all.begin(), all.end() - 1);
        return binary(TensorOp::Matmul,
                      turned(b.reshape(x, Shape{rows, from.back()})),
                      b.reshape(g, Shape{rows, all.back()}));
      }
      return binary(TensorOp::Matmul, turned(x), g);
    });
  }
  // Adds each selected element where it came from, as a product with the
  // matrix that is 1 where an index selects an element of the axis.
  size_t scattered(const TensorValue &n, size_t g) {
    const auto to = b.shape(n.operands[0]);
    const auto axis = to.begin() + *n.axis;
    const auto outer = product(to.begin(), axis),
               inner = product(axis + 1, to.end()),
               count = product(b.shape(n.operands[1]).begin(),
                               b.shape(n.operands[1]).end());
    const auto positions = b.range(*axis);
    const auto selected = b.gather(
        positions, shaped(n.operands[1], Shape{count}), 0); // clamped integers
    const auto matrix = binary(TensorOp::Equal,
                               b.reshape(positions, Shape{*axis, 1}), selected);
    return shaped(binary(TensorOp::Matmul, matrix,
                         outer == 1 ? shaped(g, Shape{count, inner})
                                    : shaped(g, Shape{outer, count, inner})),
                  to);
  }
  size_t padded(const TensorValue &n, size_t g) {
    const auto to = b.shape(n.operands[0]);
    auto before = to, after = to;
    before[*n.axis] = n.literal;
    after[*n.axis] -= before[*n.axis] + n.shape[*n.axis];
    std::vector<size_t> parts;
    if (before[*n.axis])
      parts.push_back(zeros(before));
    parts.push_back(g);
    if (after[*n.axis])
      parts.push_back(zeros(after));
    return b.concatenate(parts, *n.axis);
  }
  // Equal extrema share the gradient.
  size_t shared(size_t id, const TensorValue &n, size_t g) {
    const auto chosen =
        binary(TensorOp::Equal, n.operands[0], unreduced(id, n));
    const auto count = b.sum(chosen, n.axis);
    return times(unreduced(binary(TensorOp::Divide, g, count), n), chosen);
  }
  void visit(size_t id) {
    if (!gradient[id] || !active[id])
      return;
    // Copies, because every new node may move the others.
    const auto n = b.nodes[id];
    const auto g = *gradient[id];
    auto operand = [&](size_t i) { return n.operands[i]; };
    auto choose = [&](size_t condition, size_t yes, size_t no) {
      add(yes, [&] { return b.select(condition, g, constant(zero, 0)); });
      add(no, [&] { return b.select(condition, constant(zero, 0), g); });
    };
    switch (n.op) {
    case TensorOp::Input:
    case TensorOp::Constant:
    case TensorOp::Range:
    case TensorOp::Less:
    case TensorOp::Equal:
      return;
    case TensorOp::Add:
      add(operand(0), [&] { return g; });
      add(operand(1), [&] { return g; });
      return;
    case TensorOp::Subtract:
      add(operand(0), [&] { return g; });
      add(operand(1), [&] { return b.negate(g); });
      return;
    case TensorOp::Multiply:
      add(operand(0), [&] { return times(g, operand(1)); });
      add(operand(1), [&] { return times(g, operand(0)); });
      return;
    case TensorOp::Divide:
      add(operand(0), [&] { return binary(TensorOp::Divide, g, operand(1)); });
      add(operand(1), [&] {
        return b.negate(times(binary(TensorOp::Divide, g, operand(1)), id));
      });
      return;
    case TensorOp::Minimum:
    case TensorOp::Maximum:
      return choose(binary(TensorOp::Equal, id, operand(0)), operand(0),
                    operand(1));
    case TensorOp::Select:
      return choose(operand(0), operand(1), operand(2));
    case TensorOp::SquareRoot:
      return add(operand(0), [&] {
        return binary(TensorOp::Divide, times(g, b.constantBits(0x3f000000)),
                      id);
      });
    case TensorOp::Exponential:
      return add(operand(0), [&] { return times(g, id); });
    case TensorOp::Logarithm:
      return add(operand(0),
                 [&] { return binary(TensorOp::Divide, g, operand(0)); });
    case TensorOp::HyperbolicTangent:
      return add(operand(0), [&] {
        return times(
            g, binary(TensorOp::Subtract, constant(one, 1), times(id, id)));
      });
    case TensorOp::Matmul:
      return matmul(n, g);
    case TensorOp::Sum:
      return add(operand(0), [&] { return unreduced(g, n); });
    case TensorOp::ReduceMinimum:
    case TensorOp::ReduceMaximum:
      return add(operand(0), [&] { return shared(id, n, g); });
    case TensorOp::Transpose:
      return add(operand(0), [&] {
        const auto axes = transposeAxes(n);
        std::vector<int64_t> inverse(axes.size());
        for (size_t i = 0; i < axes.size(); ++i)
          inverse[axes[i]] = int64_t(i);
        return b.transpose(g, inverse);
      });
    case TensorOp::Reshape:
      return add(operand(0),
                 [&] { return b.reshape(g, Shape(b.shape(operand(0)))); });
    case TensorOp::Slice:
      return add(operand(0), [&] { return padded(n, g); });
    case TensorOp::Concatenate: {
      int64_t begin = 0;
      for (auto part : n.operands) {
        const auto end = begin + b.shape(part)[*n.axis];
        add(part, [&] { return b.slice(g, *n.axis, begin, end); });
        begin = end;
      }
      return;
    }
    case TensorOp::Gather:
      return add(operand(0), [&] { return scattered(n, g); });
    case TensorOp::Broadcast:
      return add(operand(0), [&] { return g; });
    }
    throw std::logic_error("operation has no gradient rule");
  }
};
std::vector<size_t>
TensorProgramBuilder::gradients(size_t scalar, std::span<const size_t> wrt) {
  if (type != TensorDType::F32)
    throw std::invalid_argument("gradients require an f32 program");
  if (tensorProgramElements(shape(scalar)) != 1)
    throw std::invalid_argument("gradients require a value of one element");
  for (auto id : wrt)
    node(id);
  const auto before = nodes.size();
  try {
    Differentiation d{*this,
                      std::vector<bool>(scalar + 1),
                      std::vector<std::optional<size_t>>(scalar + 1),
                      {}};
    for (auto id : wrt)
      if (id <= scalar)
        d.active[id] = true;
    for (size_t id = 0; id <= scalar; ++id)
      for (auto operand : smooth(nodes[id]))
        if (d.active[operand])
          d.active[id] = true;
    d.gradient[scalar] = d.repeated(d.constant(d.one, 1), shape(scalar));
    for (size_t id = scalar + 1; id-- > 0;)
      d.visit(id);
    std::vector<size_t> result;
    for (auto id : wrt)
      result.push_back(id <= scalar && d.gradient[id] ? *d.gradient[id]
                                                      : d.zeros(shape(id)));
    return result;
  } catch (...) {
    nodes.resize(before);
    throw;
  }
}
} // namespace sconeml::tensor
