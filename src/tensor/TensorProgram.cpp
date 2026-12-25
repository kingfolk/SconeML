#include "src/tensor/TensorProgram.h"
#include "src/tensor/TensorProgramValidation.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/Support/Error.h"
#include <cctype>
#include <charconv>
#include <map>
#include <sstream>
#include <stdexcept>
namespace sconeml::tensor {
namespace {
bool letter(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}
bool digit(char c) { return c >= '0' && c <= '9'; }
struct Parser {
  std::string_view source;
  TensorDType dtype;
  TensorProgramBuilder builder;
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
  size_t binary(TensorOp op, size_t a, size_t b) {
    return builder.binary(op, a, b);
  }
  // The rest of a let after its keyword; `body` parses what follows "in".
  template <class Body> auto binding(Body body) {
    auto n = name();
    if (!detail::tensorProgramIdentifier(n))
      error("invalid let name");
    need("=");
    auto value = expression();
    need("in");
    auto old = names.find(n);
    std::optional<size_t> previous;
    if (old != names.end())
      previous = old->second;
    names[n] = value;
    auto result = body();
    if (previous)
      names[n] = *previous;
    else
      names.erase(n);
    return result;
  }
  // Results separated by commas, which may follow outer lets.
  std::vector<size_t> program() {
    if (++depth > 128)
      error("nesting limit exceeded");
    std::vector<size_t> results;
    if (eat("let"))
      results = binding([&] { return program(); });
    else
      do
        results.push_back(expression());
      while (eat(","));
    --depth;
    return results;
  }
  size_t expression() {
    if (++depth > 128)
      error("nesting limit exceeded");
    size_t result;
    if (eat("let")) {
      result = binding([&] { return expression(); });
    } else if (eat("if")) {
      auto condition = comparison();
      need("then");
      auto yes = expression();
      need("else");
      result = builder.select(condition, yes, expression());
    } else
      result = comparison();
    --depth;
    return result;
  }
  // One optional, nonassociative comparison giving 1 or 0.
  size_t comparison() {
    auto a = sum();
    // Longer tokens first.
    if (eat("<="))
      return builder.lessEqual(a, sum());
    if (eat(">=")) {
      auto b = sum();
      return builder.lessEqual(b, a);
    }
    if (eat("<>"))
      return builder.notEqual(a, sum());
    if (eat("<"))
      return binary(TensorOp::Less, a, sum());
    if (eat(">")) {
      auto b = sum();
      return binary(TensorOp::Less, b, a);
    }
    if (eat("="))
      return binary(TensorOp::Equal, a, sum());
    return a;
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
    while (true) {
      if (eat("*"))
        a = binary(TensorOp::Multiply, a, atom());
      else if (eat("/"))
        a = binary(TensorOp::Divide, a, atom());
      else
        return a;
    }
  }
  // Newer operations are not reserved names: they are calls only before "(".
  bool callee(std::string_view token) {
    auto start = pos;
    if (eat(token)) {
      space();
      if (pos < source.size() && source[pos] == '(')
        return true;
    }
    pos = start;
    return false;
  }
  size_t call(TensorOp op) {
    need("(");
    auto a = expression();
    need(",");
    auto b = expression();
    need(")");
    return binary(op, a, b);
  }
  // min and max of two operands, or of the elements of one.
  size_t extremum(bool maximum) {
    need("(");
    auto a = expression();
    std::optional<int64_t> axis;
    if (eat(",")) {
      if (!eat("axis")) {
        auto b = expression();
        need(")");
        return binary(maximum ? TensorOp::Maximum : TensorOp::Minimum, a, b);
      }
      need("=");
      axis = integer("invalid axis");
    }
    need(")");
    return maximum ? builder.maximum(a, axis) : builder.minimum(a, axis);
  }
  int64_t named(const char *name) {
    need(",");
    need(name);
    need("=");
    return integer("expected an integer");
  }
  size_t slice() {
    need("(");
    auto a = expression();
    const auto axis = named("axis"), start = named("start"),
               stop = named("stop");
    need(")");
    return builder.slice(a, axis, start, stop);
  }
  size_t concatenate() {
    need("(");
    std::vector<size_t> operands{expression()};
    need(",");
    while (!eat("axis")) {
      operands.push_back(expression());
      need(",");
    }
    need("=");
    const auto axis = integer("invalid axis");
    need(")");
    return builder.concatenate(operands, axis);
  }
  size_t gather() {
    need("(");
    auto a = expression();
    need(",");
    auto indices = expression();
    const auto axis = named("axis");
    need(")");
    return builder.gather(a, indices, axis);
  }
  size_t scatterAdd() {
    need("(");
    auto a = expression();
    need(",");
    auto indices = expression();
    const auto axis = named("axis"), size = named("size");
    need(")");
    return builder.scatterAdd(a, indices, axis, size);
  }
  TensorDType type() {
    for (auto [name, type] : {std::pair{"i32", TensorDType::I32},
                              {"f32", TensorDType::F32},
                              {"f16", TensorDType::F16}})
      if (eat(name))
        return type;
    error("expected i32, f32 or f16");
  }
  size_t range() {
    need("(");
    const auto count = integer("invalid range count");
    const auto of = eat(",") ? type() : dtype;
    need(")");
    return builder.range(count, of);
  }
  size_t cast() {
    need("(");
    auto a = expression();
    need(",");
    const auto to = type();
    need(")");
    return builder.cast(a, to);
  }
  // The type of a literal, from the letter after its last digit.
  TensorDType suffix() {
    const auto after = pos + 1;
    if (pos < source.size() &&
        (after == source.size() ||
         (!letter(source[after]) && !digit(source[after]))))
      for (auto [letter, type] : {std::pair{'l', TensorDType::I32},
                                  {'f', TensorDType::F32},
                                  {'h', TensorDType::F16}})
        if (source[pos] == letter) {
          ++pos;
          return type;
        }
    return dtype;
  }
  int64_t integer(const char *message) {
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
    auto r = std::from_chars(text.data(), text.data() + text.size(), parsed);
    if (r.ec != std::errc{} || r.ptr != text.data() + text.size())
      error(message);
    return parsed;
  }
  std::vector<int64_t> integers(const char *message) {
    std::vector<int64_t> values;
    need("[");
    if (eat("]"))
      return values;
    do
      values.push_back(integer(message));
    while (eat(","));
    need("]");
    return values;
  }
  size_t transpose() {
    need("(");
    auto a = expression();
    std::optional<std::vector<int64_t>> axes;
    if (eat(",")) {
      need("axes");
      need("=");
      axes = integers("invalid transpose axis");
    }
    need(")");
    return axes ? builder.transpose(a, *axes) : builder.transpose(a);
  }
  size_t reshape(bool broadcast) {
    need("(");
    auto a = expression();
    need(",");
    need("shape");
    need("=");
    auto shape = integers("invalid extent");
    need(")");
    return broadcast ? builder.broadcast(a, shape) : builder.reshape(a, shape);
  }
  size_t atom() {
    if (eat("(")) {
      auto a = expression();
      need(")");
      return a;
    }
    if (eat("matmul"))
      return call(TensorOp::Matmul);
    if (callee("min"))
      return extremum(false);
    if (callee("max"))
      return extremum(true);
    for (auto [name, op] : {std::pair{"sqrt", TensorOp::SquareRoot},
                            {"exp", TensorOp::Exponential},
                            {"log", TensorOp::Logarithm},
                            {"tanh", TensorOp::HyperbolicTangent}})
      if (callee(name)) {
        need("(");
        auto a = expression();
        need(")");
        try {
          return builder.unary(op, a);
        } catch (const std::invalid_argument &e) {
          error(e.what());
        }
      }
    if (callee("transpose"))
      return transpose();
    if (callee("reshape"))
      return reshape(false);
    if (callee("broadcast"))
      return reshape(true);
    if (callee("slice"))
      return slice();
    if (callee("concat"))
      return concatenate();
    if (callee("gather"))
      return gather();
    if (callee("scatter_add"))
      return scatterAdd();
    if (callee("range"))
      return range();
    if (callee("cast"))
      return cast();
    if (eat("sum")) {
      need("(");
      auto a = expression();
      std::optional<int64_t> axis;
      if (eat(",")) {
        need("axis");
        need("=");
        axis = integer("invalid sum axis");
      }
      need(")");
      return builder.sum(a, axis);
    }
    space();
    if (pos < source.size() && (digit(source[pos]) || source[pos] == '.' ||
                                source[pos] == '+' || source[pos] == '-')) {
      auto start = pos;
      if (source[pos] == '-' && pos + 1 < source.size() &&
          (letter(source[pos + 1]) || source[pos + 1] == '(')) {
        ++pos;
        return builder.negate(atom());
      }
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
        error("expected numeric literal");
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
      const auto type = suffix();
      uint32_t bits;
      if (type != TensorDType::I32) {
        const bool f32 = type == TensorDType::F32;
        llvm::APFloat f(f32 ? llvm::APFloat::IEEEsingle()
                            : llvm::APFloat::IEEEhalf());
        auto status =
            f.convertFromString(llvm::StringRef(text.data(), text.size()),
                                llvm::APFloat::rmNearestTiesToEven);
        if (!status) {
          llvm::consumeError(status.takeError());
          error(f32 ? "invalid f32 literal" : "invalid f16 literal");
        }
        if (!f.isFinite())
          error(f32 ? "literal outside finite f32 range"
                    : "literal outside finite f16 range");
        if (f32 && f.isDenormal())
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
      return builder.constantBits(bits, type);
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
  if (source.size() > 1024 * 1024)
    throw std::invalid_argument("tensor program source/input limit exceeded");
  Parser p{source, dtype, TensorProgramBuilder(args, dtype), {}};
  for (size_t i = 0; i < args.size(); ++i)
    p.names[args[i].name] = p.builder.input(i);
  auto outputs = p.program();
  p.space();
  if (p.pos != source.size())
    p.error("unexpected trailing syntax");
  return p.builder.build(outputs);
}
const char *tensorOpName(TensorOp op) {
  constexpr const char *ops[] = {
      "input",  "constant",   "add",         "subtract", "multiply", "matmul",
      "sum",    "divide",     "minimum",     "maximum",  "less",     "equal",
      "select", "transpose",  "reshape",     "sqrt",     "exp",      "log",
      "tanh",   "reduce_min", "reduce_max",  "slice",    "concat",   "gather",
      "range",  "broadcast",  "scatter_add", "cast"};
  return ops[int(op)];
}
std::string TensorProgram::dump() const {
  std::ostringstream s;
  for (size_t i = 0; i < nodes.size(); ++i) {
    const auto &n = nodes[i];
    s << '%' << i << " = " << tensorOpName(n.op) << " : "
      << (n.dtype == TensorDType::F32   ? "f32"
          : n.dtype == TensorDType::F16 ? "f16"
                                        : "i32")
      << '[';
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
    if (n.op == TensorOp::Transpose) {
      const char *separator = " axes=";
      for (auto axis : transposeAxes(n)) {
        s << separator << axis;
        separator = ",";
      }
    }
    if (n.op == TensorOp::Slice)
      s << " start=" << n.literal;
    s << '\n';
  }
  s << "return";
  for (auto output : outputs)
    s << " %" << output;
  s << '\n';
  return s.str();
}
} // namespace sconeml::tensor
