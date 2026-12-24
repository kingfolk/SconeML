// Plain loops over coordinates as a reference for tensor programs. The number
// type is free, so that it can also carry derivatives.
#ifndef SCONEML_TEST_GRAPH_INTERPRETER_H
#define SCONEML_TEST_GRAPH_INTERPRETER_H
#include "src/tensor/TensorProgram.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <vector>
namespace sconeml::test {
using namespace sconeml::tensor;
using Shape = std::vector<int64_t>;
inline size_t count(const Shape &s) {
  return std::accumulate(s.begin(), s.end(), size_t{1}, std::multiplies<>());
}
// Reference tensors are addressed only by coordinates.
template <class T> struct Dense {
  Shape shape;
  std::vector<T> values;
  T &at(const Shape &coordinate) {
    size_t index = 0;
    for (size_t i = 0; i < shape.size(); ++i)
      index = index * shape[i] + coordinate[i];
    return values.at(index);
  }
  // Trailing-axis broadcast read.
  T read(const Shape &coordinate) {
    Shape own(coordinate.end() - shape.size(), coordinate.end());
    for (size_t i = 0; i < own.size(); ++i)
      if (shape[i] == 1)
        own[i] = 0;
    return at(own);
  }
};
inline void each(const Shape &shape,
                 const std::function<void(const Shape &)> &f) {
  Shape coordinate(shape.size(), 0);
  for (size_t i = 0, n = count(shape); i < n; ++i) {
    f(coordinate);
    for (size_t axis = shape.size(); axis-- > 0;) {
      if (++coordinate[axis] < shape[axis])
        break;
      coordinate[axis] = 0;
    }
  }
}
template <class T, class F> T elementwise(TensorOp op, T a, T b, F third) {
  switch (op) {
  case TensorOp::Add:
    return a + b;
  case TensorOp::Subtract:
    return a - b;
  case TensorOp::Multiply:
    return a * b;
  case TensorOp::Minimum:
    return std::min(a, b);
  case TensorOp::Maximum:
    return std::max(a, b);
  case TensorOp::Less:
    return T(a < b);
  case TensorOp::Equal:
    return T(a == b);
  case TensorOp::Select:
    return a != T(0) ? b : third();
  case TensorOp::Cast: // rounding is up to the caller
    return a;
  default:
    break;
  }
  if constexpr (!std::is_integral_v<T>) {
    using std::exp, std::log, std::sqrt, std::tanh;
    switch (op) {
    case TensorOp::Divide:
      return a / b;
    case TensorOp::SquareRoot:
      return sqrt(a);
    case TensorOp::Exponential:
      return exp(a);
    case TensorOp::Logarithm:
      return log(a);
    case TensorOp::HyperbolicTangent:
      return tanh(a);
    default:
      break;
    }
  }
  throw std::logic_error("operation without a reference");
}
// `finish` may change the value of each node, given its operands.
template <class T, class Finish>
std::vector<Dense<T>> interpret(const TensorProgram &p,
                                const std::vector<std::vector<T>> &inputs,
                                Finish finish) {
  std::vector<Dense<T>> v;
  for (const auto &n : p.values()) {
    Dense<T> r{n.shape, std::vector<T>(count(n.shape))};
    auto arg = [&](size_t i) -> Dense<T> & { return v[n.operands[i]]; };
    switch (n.op) {
    case TensorOp::Input:
      r.values = inputs[n.input];
      break;
    case TensorOp::Constant:
      if constexpr (std::is_integral_v<T>)
        r.values = {std::bit_cast<T>(n.literal)};
      else
        r.values = {
            n.dtype == TensorDType::I32 ? T(double(int32_t(n.literal)))
            : n.dtype == TensorDType::F16
                ? T(double(std::bit_cast<_Float16>(uint16_t(n.literal))))
                : T(std::bit_cast<float>(n.literal))};
      break;
    case TensorOp::Reshape:
      r.values = arg(0).values;
      break;
    case TensorOp::Transpose: {
      const auto axes = transposeAxes(n);
      each(n.shape, [&](const Shape &c) {
        Shape from(c.size());
        for (size_t i = 0; i < c.size(); ++i)
          from[axes[i]] = c[i];
        r.at(c) = arg(0).at(from);
      });
      break;
    }
    case TensorOp::Sum:
      each(arg(0).shape, [&](const Shape &c) {
        Shape to;
        if (n.axis) {
          to = c;
          to.erase(to.begin() + *n.axis);
        }
        r.at(to) += arg(0).at(c);
      });
      break;
    case TensorOp::ReduceMinimum:
    case TensorOp::ReduceMaximum: {
      const bool maximum = n.op == TensorOp::ReduceMaximum;
      std::fill(r.values.begin(), r.values.end(), T(maximum ? -1e9 : 1e9));
      each(arg(0).shape, [&](const Shape &c) {
        Shape to;
        if (n.axis) {
          to = c;
          to.erase(to.begin() + *n.axis);
        }
        auto &best = r.at(to);
        best = maximum ? std::max(best, arg(0).at(c))
                       : std::min(best, arg(0).at(c));
      });
      break;
    }
    case TensorOp::Slice:
      each(n.shape, [&](const Shape &c) {
        auto from = c;
        from[*n.axis] += n.literal;
        r.at(c) = arg(0).at(from);
      });
      break;
    case TensorOp::Concatenate: {
      int64_t begin = 0;
      for (size_t i = 0; i < n.operands.size(); ++i) {
        each(arg(i).shape, [&](const Shape &c) {
          auto to = c;
          to[*n.axis] += begin;
          r.at(to) = arg(i).at(c);
        });
        begin += arg(i).shape[*n.axis];
      }
      break;
    }
    case TensorOp::Gather: {
      const auto rank = arg(1).shape.size();
      each(n.shape, [&](const Shape &c) {
        const auto begin = c.begin() + *n.axis;
        const auto index = int64_t(arg(1).at({begin, begin + rank}));
        Shape from(c.begin(), begin);
        from.push_back(
            std::clamp<int64_t>(index, 0, arg(0).shape[*n.axis] - 1));
        from.insert(from.end(), begin + rank, c.end());
        r.at(c) = arg(0).at(from);
      });
      break;
    }
    case TensorOp::ScatterAdd: {
      const auto rank = arg(1).shape.size();
      std::fill(r.values.begin(), r.values.end(), T(0));
      each(arg(0).shape, [&](const Shape &c) {
        const auto begin = c.begin() + *n.axis;
        const auto index = int64_t(arg(1).at({begin, begin + rank}));
        Shape to(c.begin(), begin);
        to.push_back(std::clamp<int64_t>(index, 0, n.shape[*n.axis] - 1));
        to.insert(to.end(), begin + rank, c.end());
        r.at(to) += arg(0).at(c);
      });
      break;
    }
    case TensorOp::Range:
      std::iota(r.values.begin(), r.values.end(), T(0));
      break;
    case TensorOp::Broadcast:
      each(n.shape, [&](const Shape &c) { r.at(c) = arg(0).read(c); });
      break;
    case TensorOp::Matmul:
      each(n.shape, [&](const Shape &c) {
        const auto inner = arg(0).shape.back();
        for (int64_t k = 0; k < inner; ++k) {
          auto left = c, right = c;
          left.back() = k;
          right[c.size() - 2] = k;
          // Matrix axes match exactly; only batch axes broadcast.
          r.at(c) += arg(0).read(left) * arg(1).read(right);
        }
      });
      break;
    default:
      each(n.shape, [&](const Shape &c) {
        const T a = arg(0).read(c);
        const T b = n.operands.size() > 1 ? arg(1).read(c) : a;
        r.at(c) = elementwise(n.op, a, b, [&] { return arg(2).read(c); });
      });
    }
    std::vector<Dense<T> *> operands;
    for (auto id : n.operands)
      operands.push_back(&v[id]);
    finish(n, operands, r);
    v.push_back(std::move(r));
  }
  std::vector<Dense<T>> results;
  for (auto id : p.results())
    results.push_back(v[id]);
  return results;
}
template <class T>
std::vector<Dense<T>> interpret(const TensorProgram &p,
                                const std::vector<std::vector<T>> &inputs) {
  return interpret(p, inputs, [](auto &, auto &, auto &) {});
}
} // namespace sconeml::test
#endif
