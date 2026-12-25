// Reverse-mode differentiation. The gradient is ordinary nodes of the same
// graph, so every backend computes it, with the same bits, and it can be
// differentiated again.
#include "src/tensor/TensorProgramValidation.h"
#include <algorithm>
#include <functional>
#include <map>
#include <numeric>
#include <stdexcept>
namespace sconeml::tensor {
namespace {
using Shape = std::vector<int64_t>;
int64_t product(Shape::const_iterator begin, Shape::const_iterator end) {
  return std::accumulate(begin, end, int64_t{1}, std::multiplies<>());
}
// The operands that a value depends on smoothly.
std::span<const size_t> smooth(std::span<const TensorValue> nodes, size_t id) {
  const auto &n = nodes[id];
  const std::span operands(n.operands);
  switch (n.op) {
  case TensorOp::Less:
  case TensorOp::Equal:
    return {};
  case TensorOp::Select:
    return operands.subspan(1);
  case TensorOp::Gather:
  case TensorOp::ScatterAdd:
    return operands.first(1);
  case TensorOp::Cast:
    // I32 values are steps.
    return n.dtype == TensorDType::I32 ||
                   nodes[operands[0]].dtype == TensorDType::I32
               ? operands.first(0)
               : operands;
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
  std::map<std::pair<int32_t, TensorDType>, size_t> constants;
  std::shared_ptr<const std::string> label; // of the caller

  // A number of the type of the node.
  size_t constant(int32_t value, size_t like) {
    const auto type = b.dtype(like);
    const auto [found, added] = constants.try_emplace({value, type}, 0);
    if (added)
      found->second = b.constant(value, type);
    return found->second;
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
  size_t zeros(Shape shape, size_t like) {
    return repeated(constant(0, like), shape);
  }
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
  size_t padded(const TensorValue &n, size_t g) {
    const auto to = b.shape(n.operands[0]);
    auto before = to, after = to;
    before[*n.axis] = n.literal;
    after[*n.axis] -= before[*n.axis] + n.shape[*n.axis];
    std::vector<size_t> parts;
    if (before[*n.axis])
      parts.push_back(zeros(before, g));
    parts.push_back(g);
    if (after[*n.axis])
      parts.push_back(zeros(after, g));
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
    if (n.label)
      b.label(*n.label + " (gradient)");
    else
      b.currentLabel = label;
    auto operand = [&](size_t i) { return n.operands[i]; };
    auto choose = [&](size_t condition, size_t yes, size_t no) {
      add(yes, [&] { return b.select(condition, g, constant(0, g)); });
      add(no, [&] { return b.select(condition, constant(0, g), g); });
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
        const auto half =
            b.dtype(id) == TensorDType::F16 ? 0x3800u : 0x3f000000u;
        return binary(TensorOp::Divide,
                      times(g, b.constantBits(half, b.dtype(id))), id);
      });
    case TensorOp::Exponential:
      return add(operand(0), [&] { return times(g, id); });
    case TensorOp::Logarithm:
      return add(operand(0),
                 [&] { return binary(TensorOp::Divide, g, operand(0)); });
    case TensorOp::HyperbolicTangent:
      return add(operand(0), [&] {
        return times(
            g, binary(TensorOp::Subtract, constant(1, id), times(id, id)));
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
      return add(operand(0), [&] {
        return b.scatterAdd(g, operand(1), *n.axis,
                            b.shape(operand(0))[*n.axis]);
      });
    case TensorOp::ScatterAdd:
      return add(operand(0), [&] { return b.gather(g, operand(1), *n.axis); });
    case TensorOp::Broadcast:
      return add(operand(0), [&] { return g; });
    case TensorOp::Cast:
      return add(operand(0), [&] { return b.cast(g, b.dtype(operand(0))); });
    }
    throw std::logic_error("operation has no gradient rule");
  }
};
std::vector<size_t>
TensorProgramBuilder::gradients(size_t scalar, std::span<const size_t> wrt) {
  if (dtype(scalar) == TensorDType::I32)
    throw std::invalid_argument("gradients require an f32 or f16 value");
  if (tensorProgramElements(shape(scalar)) != 1)
    throw std::invalid_argument("gradients require a value of one element");
  for (auto id : wrt)
    if (dtype(id) == TensorDType::I32)
      throw std::invalid_argument("i32 values have no gradients");
  const auto before = nodes.size();
  const auto label = currentLabel;
  try {
    Differentiation d{*this,
                      std::vector<bool>(scalar + 1),
                      std::vector<std::optional<size_t>>(scalar + 1),
                      {},
                      label};
    for (auto id : wrt)
      if (id <= scalar)
        d.active[id] = true;
    for (size_t id = 0; id <= scalar; ++id)
      for (auto operand : smooth(nodes, id))
        if (d.active[operand])
          d.active[id] = true;
    d.gradient[scalar] = d.repeated(d.constant(1, scalar), shape(scalar));
    for (size_t id = scalar + 1; id-- > 0;)
      d.visit(id);
    currentLabel = label;
    std::vector<size_t> result;
    for (auto id : wrt)
      result.push_back(id <= scalar && d.gradient[id] ? *d.gradient[id]
                                                      : d.zeros(shape(id), id));
    return result;
  } catch (...) {
    nodes.resize(before);
    currentLabel = label;
    throw;
  }
}
} // namespace sconeml::tensor
