#include "src/tensor/TensorProgram.h"
#include "src/tensor/Matmul.h"
#include "src/tensor/Sum.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/Support/Error.h"
#include <algorithm>
#include <cctype>
#include <charconv>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
namespace sconeml::tensor {
size_t tensorProgramElements(std::span<const int64_t> shape) {
  if (shape.size() > 2)
    throw std::invalid_argument("tensor program rank must be 0, 1 or 2");
  for (auto d : shape)
    if (d < 0 || uint64_t(d) > UINT32_MAX)
      throw std::invalid_argument(
          "tensor program extents require nonnegative u32 range");
  size_t count = 1;
  const auto limit = std::min<uint64_t>(
      UINT32_MAX,
      std::min<uint64_t>(std::vector<float>().max_size(), SIZE_MAX / 4));
  for (size_t i = shape.size(); i-- > 0;) {
    if (shape[i] && count > limit / shape[i])
      throw std::invalid_argument(
          "tensor program shape exceeds index/byte range");
    count *= shape[i];
  }
  return count;
}
namespace {
bool letter(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}
bool digit(char c) { return c >= '0' && c <= '9'; }
bool identifier(std::string_view s) {
  if (s.empty() || !letter(s[0]))
    return false;
  for (auto c : s)
    if (!letter(c) && !digit(c))
      return false;
  for (auto reserved :
       {"let",  "in",   "matmul", "sum",   "axis",  "nan",  "inf",  "if",
        "then", "else", "fun",    "rec",   "match", "with", "type", "module",
        "open", "true", "false",  "print", "and",   "or"})
    if (s == reserved)
      return false;
  return true;
}
std::vector<int64_t> broadcast(const std::vector<int64_t> &a,
                               const std::vector<int64_t> &b) {
  std::vector<int64_t> shape(std::max(a.size(), b.size()), 1);
  for (const auto *p : {&a, &b})
    for (size_t i = 0; i < p->size(); ++i) {
      auto &d = shape[shape.size() - p->size() + i];
      auto e = (*p)[i];
      if (d == e || e == 1)
        continue;
      if (d != 1)
        throw std::invalid_argument(
            "tensor program incompatible broadcast dimensions");
      d = e;
    }
  tensorProgramElements(shape);
  return shape;
}
struct Parser {
  std::string_view source;
  TensorDType dtype;
  std::vector<TensorValue> nodes;
  std::map<std::string, size_t> names;
  size_t pos = 0, depth = 0;
  [[noreturn]] void error(const std::string &message) const {
    throw std::invalid_argument("tensor program at byte " +
                                std::to_string(pos) + ": " + message);
  }
  void space() {
    while (pos < source.size() &&
           std::isspace(static_cast<unsigned char>(source[pos])))
      ++pos;
  }
  bool eat(std::string_view token) {
    space();
    if (source.substr(pos, token.size()) != token)
      return false;
    if (letter(token.back()) && pos + token.size() < source.size() &&
        (letter(source[pos + token.size()]) ||
         digit(source[pos + token.size()])))
      return false;
    pos += token.size();
    return true;
  }
  void need(std::string_view token) {
    if (!eat(token))
      error("expected " + std::string(token));
  }
  std::string name() {
    space();
    auto start = pos;
    if (pos < source.size() && letter(source[pos])) {
      ++pos;
      while (pos < source.size() && (letter(source[pos]) || digit(source[pos])))
        ++pos;
    }
    if (start == pos)
      error("expected identifier");
    return std::string(source.substr(start, pos - start));
  }
  size_t add(TensorValue node) {
    if (nodes.size() >= 4096)
      error("node limit exceeded");
    nodes.push_back(std::move(node));
    return nodes.size() - 1;
  }
  size_t binary(TensorOp op, size_t a, size_t b) {
    auto shape = op == TensorOp::Matmul
                     ? std::vector<int64_t>{}
                     : broadcast(nodes[a].shape, nodes[b].shape);
    if (op == TensorOp::Matmul) {
      if (dtype != TensorDType::F32)
        error("matmul requires f32");
      auto plan = makeMatmulPlan(nodes[a].shape, nodes[b].shape);
      shape = {int64_t(plan.m), int64_t(plan.n)};
    }
    return add({op, dtype, std::move(shape), {a, b}, {}});
  }
  size_t expression() {
    if (++depth > 128)
      error("nesting limit exceeded");
    size_t result;
    if (eat("let")) {
      auto n = name();
      if (!identifier(n))
        error("invalid let name");
      need("=");
      auto value = expression();
      need("in");
      auto old = names.find(n);
      std::optional<size_t> previous;
      if (old != names.end())
        previous = old->second;
      names[n] = value;
      result = expression();
      if (previous)
        names[n] = *previous;
      else
        names.erase(n);
    } else
      result = sum();
    --depth;
    return result;
  }
  size_t sum() {
    auto a = product();
    while (true) {
      if (eat("+"))
        a = binary(TensorOp::Add, a, product());
      else if (eat("-"))
        a = binary(TensorOp::Subtract, a, product());
      else
        return a;
    }
  }
  size_t product() {
    auto a = atom();
    while (eat("*"))
      a = binary(TensorOp::Multiply, a, atom());
    return a;
  }
  size_t atom() {
    if (eat("(")) {
      auto a = expression();
      need(")");
      return a;
    }
    if (eat("matmul")) {
      need("(");
      auto a = expression();
      need(",");
      auto b = expression();
      need(")");
      return binary(TensorOp::Matmul, a, b);
    }
    if (eat("sum")) {
      need("(");
      auto a = expression();
      std::optional<int64_t> axis;
      if (eat(",")) {
        need("axis");
        need("=");
        space();
        auto start = pos;
        if (pos < source.size() && (source[pos] == '-' || source[pos] == '+'))
          ++pos;
        while (pos < source.size() && digit(source[pos]))
          ++pos;
        int64_t parsed = 0;
        auto text = source.substr(start, pos - start);
        if (!text.empty() && text[0] == '+')
          text.remove_prefix(1);
        auto r =
            std::from_chars(text.data(), text.data() + text.size(), parsed);
        if (r.ec != std::errc{} || r.ptr != text.data() + text.size())
          error("invalid sum axis");
        axis = parsed;
      }
      need(")");
      auto p = makeSumPlan(nodes[a].shape, axis);
      return add({TensorOp::Sum, dtype, p.outputShape, {a}, p.axis});
    }
    space();
    if (pos < source.size() && (digit(source[pos]) || source[pos] == '.' ||
                                source[pos] == '+' || source[pos] == '-')) {
      auto start = pos;
      if (source[pos] == '+' || source[pos] == '-')
        ++pos;
      bool digits = false;
      while (pos < source.size() && digit(source[pos])) {
        digits = true;
        ++pos;
      }
      if (pos < source.size() && source[pos] == '.') {
        ++pos;
        while (pos < source.size() && digit(source[pos])) {
          digits = true;
          ++pos;
        }
      }
      if (!digits)
        error("expected numeric literal (unary variables are unsupported)");
      if (pos < source.size() && (source[pos] == 'e' || source[pos] == 'E')) {
        ++pos;
        if (pos < source.size() && (source[pos] == '+' || source[pos] == '-'))
          ++pos;
        auto exponent = pos;
        while (pos < source.size() && digit(source[pos]))
          ++pos;
        if (pos == exponent)
          error("invalid literal exponent");
      }
      auto text = source.substr(start, pos - start);
      uint32_t bits;
      if (dtype == TensorDType::F32) {
        llvm::APFloat f(llvm::APFloat::IEEEsingle());
        auto status =
            f.convertFromString(llvm::StringRef(text.data(), text.size()),
                                llvm::APFloat::rmNearestTiesToEven);
        if (!status) {
          llvm::consumeError(status.takeError());
          error("invalid f32 literal");
        }
        if (!f.isFinite())
          error("literal outside finite f32 range");
        if (f.isDenormal())
          f = llvm::APFloat::getZero(f.getSemantics(), f.isNegative());
        bits = uint32_t(f.bitcastToAPInt().getZExtValue());
      } else {
        if (text[0] == '+')
          text.remove_prefix(1);
        int32_t value;
        auto r = std::from_chars(text.data(), text.data() + text.size(), value);
        if (r.ec != std::errc{} || r.ptr != text.data() + text.size())
          error("expected i32 literal");
        bits = uint32_t(value);
      }
      return add({TensorOp::Constant, dtype, {}, {}, {}, bits});
    }
    auto n = name();
    auto found = names.find(n);
    if (found == names.end())
      error("unknown value " + n);
    return found->second;
  }
};
} // namespace
TensorProgram
prepareTensorProgram(const std::string &source,
                     std::span<const ShapedTensorArgumentSpec> args,
                     TensorDType dtype) {
  if (dtype != TensorDType::F32 && dtype != TensorDType::I32)
    throw std::invalid_argument("unknown tensor program dtype");
  if (source.size() > 1024 * 1024 || args.size() > 64)
    throw std::invalid_argument("tensor program source/input limit exceeded");
  Parser p{source, dtype, {}, {}};
  for (size_t i = 0; i < args.size(); ++i) {
    const auto &a = args[i];
    if (!identifier(a.name) || p.names.contains(a.name))
      throw std::invalid_argument(
          "invalid or duplicate tensor program input name");
    if (tensorProgramElements(a.shape) != a.elementCount)
      throw std::invalid_argument(
          "tensor program storage count does not match shape");
    p.names[a.name] = p.add({TensorOp::Input, dtype, a.shape, {}, {}, 0, i});
  }
  TensorProgram result;
  result.type = dtype;
  result.inputs.assign(args.begin(), args.end());
  result.output = p.expression();
  p.space();
  if (p.pos != source.size())
    p.error("unexpected trailing syntax");
  result.nodes = std::move(p.nodes);
  return result;
}
std::string TensorProgram::dump() const {
  std::ostringstream s;
  constexpr const char *ops[] = {"input",    "constant", "add", "subtract",
                                 "multiply", "matmul",   "sum"};
  for (size_t i = 0; i < nodes.size(); ++i) {
    const auto &n = nodes[i];
    s << '%' << i << " = " << ops[int(n.op)] << " : "
      << (n.dtype == TensorDType::F32 ? "f32" : "i32") << '[';
    for (size_t j = 0; j < n.shape.size(); ++j) {
      if (j)
        s << ',';
      s << n.shape[j];
    }
    s << ']';
    for (auto a : n.operands)
      s << " %" << a;
    if (n.op == TensorOp::Input)
      s << " name=" << inputs[n.input].name;
    if (n.op == TensorOp::Constant)
      s << " bits=" << n.literal;
    if (n.axis)
      s << " axis=" << *n.axis;
    s << '\n';
  }
  s << "return %" << output << '\n';
  return s.str();
}
} // namespace sconeml::tensor
