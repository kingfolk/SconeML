#include "src/kernel/KernelProgram.h"
#include <algorithm>
#include <bit>
#include <charconv>
#include <map>
#include <span>
#include <stdexcept>
namespace sconeml::kernel {
namespace {
struct Node {
  size_t offset = 0;
  std::string_view atom; // empty for lists
  std::vector<Node> items;
  bool list = false;
};
struct Signature {
  Op op;
  size_t arity;
  enum class Rule {
    Same,       // number -> number, as are the next two by component
    Float,      // f32/f16
    Integer,    // u32/i32
    Bitwise,    // u32/i32/bool
    Comparison, // number -> bool, no vectors
    Equality,   // any -> bool, no vectors
    Shift       // by one u32
  } rule;
};
using Rule = Signature::Rule;
const std::map<std::string_view, Signature> operations{
    {"add", {Op::Add, 2, Rule::Same}},
    {"sub", {Op::Subtract, 2, Rule::Same}},
    {"mul", {Op::Multiply, 2, Rule::Same}},
    {"div", {Op::Divide, 2, Rule::Same}},
    {"rem", {Op::Remainder, 2, Rule::Integer}},
    {"neg", {Op::Negate, 1, Rule::Same}},
    {"min", {Op::Minimum, 2, Rule::Same}},
    {"max", {Op::Maximum, 2, Rule::Same}},
    {"minimum", {Op::OrderedMinimum, 2, Rule::Same}},
    {"maximum", {Op::OrderedMaximum, 2, Rule::Same}},
    {"and", {Op::And, 2, Rule::Bitwise}},
    {"or", {Op::Or, 2, Rule::Bitwise}},
    {"xor", {Op::Xor, 2, Rule::Bitwise}},
    {"not", {Op::Not, 1, Rule::Bitwise}},
    {"shl", {Op::ShiftLeft, 2, Rule::Shift}},
    {"shr", {Op::ShiftRight, 2, Rule::Shift}},
    {"lt", {Op::Less, 2, Rule::Comparison}},
    {"le", {Op::LessEqual, 2, Rule::Comparison}},
    {"eq", {Op::Equal, 2, Rule::Equality}},
    {"ne", {Op::NotEqual, 2, Rule::Equality}},
    {"fma", {Op::FusedMultiplyAdd, 3, Rule::Float}},
    {"sqrt", {Op::SquareRoot, 1, Rule::Float}},
    {"exp", {Op::Exponential, 1, Rule::Float}},
    {"log", {Op::Logarithm, 1, Rule::Float}},
    {"tanh", {Op::HyperbolicTangent, 1, Rule::Float}},
    {"abs", {Op::Absolute, 1, Rule::Same}},
    {"floor", {Op::Floor, 1, Rule::Float}},
    {"subgroup_sum", {Op::SubgroupSum, 1, Rule::Same}},
    {"subgroup_min", {Op::SubgroupMinimum, 1, Rule::Same}},
    {"subgroup_max", {Op::SubgroupMaximum, 1, Rule::Same}},
    {"subgroup_prefix_sum", {Op::SubgroupPrefixSum, 1, Rule::Same}}};
const std::map<std::string_view, Op> axes{{"global_id", Op::GlobalId},
                                          {"local_id", Op::LocalId},
                                          {"group_id", Op::GroupId},
                                          {"group_count", Op::GroupCount},
                                          {"global_count", Op::GroupCount}};
const std::map<std::string_view, Op> values{{"local_index", Op::LocalIndex},
                                            {"lane", Op::Lane},
                                            {"lane_count", Op::LaneCount},
                                            {"subgroup_id", Op::SubgroupId}};
bool isEffect(Op op) { return op >= Op::AtomicAdd; }

class Parser {
public:
  explicit Parser(std::string_view text) : text(text) {}
  Kernel parse() {
    if (text.size() > 1u << 20)
      fail(0, "kernel text exceeds 1 MiB", Code::Limit);
    auto root = read(0);
    skip();
    if (position != text.size())
      fail(position, "unexpected text after the kernel");
    expect(root, "kernel");
    if (root.items.size() < 3)
      fail(root.offset, "kernel requires a name and a group size");
    kernel.name = identifier(root.items[1]);
    size_t i = 2;
    header(root.items, i);
    kernel.body = block({root.items.begin() + i, root.items.end()});
    findUniformity();
    checkBarriers(kernel.body, true);
    return std::move(kernel);
  }

private:
  struct Binding {
    enum class Kind { Variable, Parameter, Array } kind;
    size_t index;
  };
  std::string_view text;
  size_t position = 0, nodes = 0, depth = 0;
  bool inInvariant = false;
  Kernel kernel;
  using Scope = std::map<std::string, Binding, std::less<>>;
  Scope scope;
  std::vector<Scope::iterator> declared; // in this order

  // Start offsets of lines, and of comments that name a source position.
  std::vector<size_t> lines{0};
  std::vector<std::pair<size_t, std::string>> labels;

  Place place(size_t offset) const {
    auto label = std::upper_bound(
        labels.begin(), labels.end(), offset,
        [](size_t offset, const auto &l) { return offset < l.first; });
    auto line = std::upper_bound(lines.begin(), lines.end(), offset);
    return {uint32_t(offset), uint32_t(line - lines.begin()),
            uint32_t(offset - *std::prev(line) + 1),
            label != labels.begin() ? std::prev(label)->second : ""};
  }
  using Code = KernelError::Code;
  [[noreturn]] void fail(size_t offset, const std::string &message,
                         Code code = Code::Syntax) const {
    throw KernelError(code, place(offset), message);
  }

  // Structure.
  void skip() {
    while (position < text.size()) {
      const char c = text[position];
      if (c == ';') {
        const auto begin = position;
        position = std::min(text.find('\n', begin), text.size());
        if (text.substr(begin, 3) == ";@ ")
          labels.emplace_back(begin,
                              text.substr(begin + 3, position - begin - 3));
      } else if (c == ' ' || c == '\n' || c == '\t' || c == '\r') {
        if (c == '\n')
          lines.push_back(position + 1);
        ++position;
      } else
        return;
    }
  }
  Node read(size_t level) {
    skip();
    if (position == text.size())
      fail(position, "unexpected end of text");
    if (++nodes > 200000)
      fail(position, "kernel is too large", Code::Limit);
    Node node;
    node.offset = position;
    if (text[position] == ')')
      fail(position, "unexpected )");
    if (text[position] == '(') {
      if (level > 200)
        fail(position, "kernel is nested too deeply", Code::Limit);
      node.list = true;
      ++position;
      for (skip(); position < text.size() && text[position] != ')'; skip())
        node.items.push_back(read(level + 1));
      if (position == text.size())
        fail(node.offset, "missing )");
      ++position;
      return node;
    }
    while (position < text.size() &&
           std::string_view(" \n\t\r();").find(text[position]) ==
               std::string_view::npos)
      ++position;
    node.atom = text.substr(node.offset, position - node.offset);
    return node;
  }
  static std::string_view head(const Node &node) {
    return node.list && !node.items.empty() ? node.items[0].atom
                                            : std::string_view();
  }
  void expect(const Node &node, std::string_view name) const {
    if (head(node) != name)
      fail(node.offset, "expected (" + std::string(name) + " ...)");
  }
  void size(const Node &node, size_t count) const {
    if (node.items.size() != count)
      fail(node.offset, std::string(head(node)) + " expects " +
                            std::to_string(count - 1) + " operands");
  }
  std::string identifier(const Node &node) const {
    auto letter = [](char c) {
      return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
    };
    bool ok = !node.list && letter(node.atom[0]) && node.atom.size() <= 128;
    for (char c : node.atom)
      ok = ok && (letter(c) || (c >= '0' && c <= '9') || c == '.' || c == '\'');
    if (!ok)
      fail(node.offset, "expected a name");
    return std::string(node.atom);
  }
  template <class T>
  T number(const Node &node, const char *what, int base = 10) const {
    T value{};
    auto atom = node.atom;
    if (base == 16 && atom.starts_with("0x"))
      atom.remove_prefix(2);
    else if (base == 16)
      atom = {};
    auto [end, status] =
        std::from_chars(atom.data(), atom.data() + atom.size(), value, base);
    if (atom.empty() || status != std::errc() ||
        end != atom.data() + atom.size())
      fail(node.offset, std::string("expected ") + what);
    return value;
  }
  Type type(const Node &node) const {
    static const std::map<std::string_view, Element> elements{
        {"f32", Element::F32},
        {"f16", Element::F16},
        {"i32", Element::I32},
        {"u32", Element::U32}};
    const auto found = elements.find(node.atom.substr(0, 3));
    const auto suffix = node.atom.substr(std::min<size_t>(node.atom.size(), 3));
    if (found == elements.end() ||
        (!suffix.empty() && suffix != "x2" && suffix != "x4"))
      fail(node.offset, "expected f32, f16, i32, u32 or a vector such as f32x4",
           Code::Type);
    return {found->second, uint8_t(suffix.empty()   ? 1
                                   : suffix == "x2" ? 2
                                                    : 4)};
  }
  void declare(const Node &name, Binding binding) {
    const auto [place, isNew] = scope.emplace(identifier(name), binding);
    if (!isNew)
      fail(name.offset, "duplicate name " + std::string(name.atom), Code::Name);
    declared.push_back(place);
  }
  // Names never hide others, so leaving a block only removes its own.
  void leave(size_t outer) {
    for (; declared.size() > outer; declared.pop_back())
      scope.erase(declared.back());
  }
  size_t variable(const Node &name, Type type, bool isMutable) {
    const auto index = kernel.variables.size();
    declare(name, {Binding::Kind::Variable, index});
    kernel.variables.push_back({std::string(name.atom), type, isMutable});
    return index;
  }

  void header(const std::vector<Node> &items, size_t &i) {
    expect(items[i], "group");
    size(items[i], 4);
    for (size_t axis = 0; axis < 3; ++axis) {
      auto &extent = kernel.group[axis];
      extent = number<uint32_t>(items[i].items[axis + 1], "a group extent");
      if (extent < 1 || extent > MaxGroupThreads)
        fail(items[i].offset, "group extents must be between 1 and 1024",
             Code::Limit);
    }
    if (kernel.groupThreads() > MaxGroupThreads)
      fail(items[i].offset, "a group has at most 1024 threads", Code::Limit);
    if (++i < items.size() && head(items[i]) == "subgroup") {
      size(items[i], 2);
      kernel.subgroup = number<uint32_t>(items[i].items[1], "a lane count");
      if (kernel.subgroup < 4 || kernel.subgroup > 128 ||
          kernel.subgroup & (kernel.subgroup - 1))
        fail(items[i].offset,
             "subgroup size must be a power of two from 4 "
             "to 128",
             Code::Limit);
      ++i;
    }
    for (; i < items.size(); ++i) {
      const auto &item = items[i];
      const auto kind = head(item);
      if (kind == "input" || kind == "output") {
        size(item, 3);
        if (kernel.arrays.size() != kernel.bufferCount())
          fail(item.offset, "buffers must precede shared arrays");
        if (kernel.arrays.size() == MaxKernelBuffers)
          fail(item.offset,
               "a kernel has at most " + std::to_string(MaxKernelBuffers) +
                   " buffers",
               Code::Limit);
        declare(item.items[1], {Binding::Kind::Array, kernel.arrays.size()});
        kernel.arrays.push_back(
            {std::string(item.items[1].atom), type(item.items[2]),
             kind == "input" ? Space::Input : Space::Output});
      } else if (kind == "parameter") {
        size(item, 3);
        if (kernel.parameters.size() == MaxKernelParameters)
          fail(item.offset,
               "a kernel has at most " + std::to_string(MaxKernelParameters) +
                   " parameters",
               Code::Limit);
        declare(item.items[1],
                {Binding::Kind::Parameter, kernel.parameters.size()});
        kernel.parameters.push_back(
            {std::string(item.items[1].atom), type(item.items[2])});
        if (kernel.parameters.back().type.width > 1)
          fail(item.items[2].offset, "a parameter is a single number",
               Code::Type);
      } else if (kind == "shared")
        array(item, Space::Shared);
      else if (kind == "requires") {
        size(item, 2);
        auto condition = typed(item.items[1], Type::Bool);
        requirementBits(condition, item.items[1].offset);
        kernel.requirements.push_back(
            {std::move(condition), place(item.offset)});
      } else
        return;
    }
  }
  // Checks the condition of a launch and returns the size of its exact value.
  uint32_t requirementBits(const Expression &e, size_t offset) const {
    std::vector<uint32_t> bits;
    for (const auto &operand : e.operands)
      bits.push_back(requirementBits(operand, offset));
    uint32_t result = 0;
    if (e.type.width == 1 && !e.type.isFloat())
      switch (e.op) {
      case Op::Literal:
        result = e.type == Type::I32
                     ? 32
                     : std::max(1u, uint32_t(std::bit_width(e.literal)));
        break;
      case Op::Parameter:
      case Op::Length:
      case Op::GroupCount:
        result = 32;
        break;
      case Op::Add:
      case Op::Subtract:
        result = std::max(bits[0], bits[1]) + 1;
        break;
      case Op::Multiply:
        result = bits[0] + bits[1];
        break;
      case Op::Negate:
      case Op::Absolute:
      case Op::Divide:
      case Op::Remainder:
        result = bits[0];
        break;
      case Op::Minimum:
      case Op::Maximum:
      case Op::OrderedMinimum:
      case Op::OrderedMaximum:
        result = std::max(bits[0], bits[1]);
        break;
      case Op::Less:
      case Op::LessEqual:
      case Op::Equal:
      case Op::NotEqual:
        if (!e.operands[0].type.isFloat())
          result = 1;
        break;
      case Op::And:
      case Op::Or:
      case Op::Not:
        if (e.type == Type::Bool)
          result = 1;
        break;
      default:
        break;
      }
    if (!result)
      fail(offset,
           "a requirement consists of parameters, lengths, group_count, "
           "global_count, literals, comparisons and + - * / mod min max "
           "abs",
           Code::Requirement);
    if (result > 120)
      fail(offset, "a requirement multiplies at most three numbers",
           Code::Requirement);
    return result;
  }
  size_t array(const Node &node, Space space) {
    size(node, 4);
    const auto index = kernel.arrays.size();
    const auto element = type(node.items[2]);
    const auto count = number<uint32_t>(node.items[3], "an element count");
    if (count < 1 || count > 65536)
      fail(node.items[3].offset, "array size must be between 1 and 65536",
           Code::Limit);
    declare(node.items[1], {Binding::Kind::Array, index});
    kernel.arrays.push_back(
        {std::string(node.items[1].atom), element, space, count});
    return index;
  }

  // Expressions.
  Expression literal(Type type, uint32_t bits) {
    return {Op::Literal, type, bits, 0, {}};
  }
  const Array &arrayOperand(const Node &node, Expression &result) {
    auto found = scope.find(node.atom);
    if (found == scope.end() || found->second.kind != Binding::Kind::Array)
      fail(node.offset, "expected an array", Code::Name);
    result.reference = found->second.index;
    return kernel.arrays[result.reference];
  }
  Expression typed(const Node &node, Type type) {
    auto value = expression(node);
    if (value.type != type)
      fail(node.offset,
           "expected " + name(type) + ", found " + name(value.type),
           Code::Type);
    return value;
  }
  static std::string name(Type type) {
    static constexpr const char *elements[] = {"bool", "i32", "u32", "f32",
                                               "f16"};
    return elements[size_t(type.element)] +
           (type.width > 1 ? "x" + std::to_string(type.width) : "");
  }
  // The result of comparing vectors, which only select and component take.
  static bool isMask(Type type) {
    return type.element == Element::Bool && type.width > 1;
  }
  Expression expression(const Node &node, bool effects = false) {
    if (++depth > 200)
      fail(node.offset, "expression is nested too deeply", Code::Limit);
    auto result = parseExpression(node, effects);
    --depth;
    if (isEffect(result.op) && !effects)
      fail(node.offset, "atomic and subgroup operations must be the whole "
                        "value of a let");
    return result;
  }
  Expression parseExpression(const Node &node, bool) {
    if (!node.list) {
      auto found = scope.find(node.atom);
      if (found == scope.end())
        fail(node.offset, "unknown name " + std::string(node.atom), Code::Name);
      const auto [kind, index] = found->second;
      if (kind == Binding::Kind::Variable)
        return {Op::Variable, kernel.variables[index].type, 0, index, {}};
      if (kind == Binding::Kind::Parameter)
        return {Op::Parameter, kernel.parameters[index].type, 0, index, {}};
      fail(node.offset, "an array is not a value", Code::Name);
    }
    const auto op = head(node);
    const auto &items = node.items;
    if (op.empty())
      fail(node.offset, "expected an operation");
    if (op == "partial")
      return partial(node);
    if (op == "u32" || op == "i32" || op == "f32" || op == "f16" ||
        op == "bool") {
      size(node, 2);
      if (op == "u32")
        return literal(Type::U32,
                       number<uint32_t>(items[1], "a decimal u32 number"));
      if (op == "i32")
        return literal(Type::I32,
                       uint32_t(number<int32_t>(items[1], "an i32 value")));
      if (op == "f32")
        return literal(Type::F32, number<uint32_t>(
                                      items[1], "binary32 bits as 0x...", 16));
      if (op == "f16")
        return literal(Type::F16, number<uint16_t>(
                                      items[1], "binary16 bits as 0x...", 16));
      if (items[1].atom != "true" && items[1].atom != "false")
        fail(items[1].offset, "expected true or false");
      return literal(Type::Bool, items[1].atom == "true");
    }
    if (auto found = axes.find(op); found != axes.end()) {
      size(node, 2);
      const auto axis = number<uint32_t>(items[1], "an axis");
      if (axis > 2)
        fail(items[1].offset, "axis must be 0, 1 or 2");
      Expression result{found->second, Type::U32, axis};
      if (op == "global_count" && kernel.group[axis] > 1)
        return {Op::Multiply,
                Type::U32,
                0,
                0,
                {result, literal(Type::U32, kernel.group[axis])}};
      return result;
    }
    if (auto found = values.find(op); found != values.end()) {
      size(node, 1);
      return {found->second, Type::U32, 0, 0, {}};
    }
    if (op == "length") {
      size(node, 2);
      Expression result{Op::Length, Type::U32};
      const auto &array = arrayOperand(items[1], result);
      if (array.count)
        return literal(Type::U32, array.count);
      return result;
    }
    if (op == "load") {
      if (items.size() != 4)
        size(node, 3);
      Expression result{Op::Load, Type::U32};
      result.type = arrayOperand(items[1], result).type;
      result.operands.push_back(typed(items[2], Type::U32));
      if (items.size() == 4) {
        const auto width = number<uint32_t>(items[3], "a number of elements");
        if (width != 2 && width != 4)
          fail(items[3].offset, "a load takes 2 or 4 neighbours, or one");
        if (result.type.width != 1)
          fail(items[1].offset, "only numbers load as a vector of neighbours",
               Code::Type);
        result.type.width = uint8_t(width);
      }
      return result;
    }
    if (op == "atomic_add" || op == "atomic_min" || op == "atomic_max") {
      size(node, 4);
      Expression result{op == "atomic_add"   ? Op::AtomicAdd
                        : op == "atomic_min" ? Op::AtomicMinimum
                                             : Op::AtomicMaximum,
                        Type::U32};
      const auto &array = arrayOperand(items[1], result);
      if ((array.space != Space::Output && array.space != Space::Shared) ||
          (array.type != Type::I32 && array.type != Type::U32))
        fail(items[1].offset,
             "atomics need an i32 or u32 output or shared array", Code::Type);
      result.type = array.type;
      result.operands.push_back(typed(items[2], Type::U32));
      result.operands.push_back(typed(items[3], array.type));
      return result;
    }
    if (op == "select") {
      size(node, 4);
      Expression result{Op::Select, Type::U32};
      auto condition = expression(items[1]);
      if (condition.type.element != Element::Bool)
        fail(items[1].offset, "expected bool, found " + name(condition.type),
             Code::Type);
      const auto width = condition.type.width;
      result.operands.push_back(std::move(condition));
      result.operands.push_back(expression(items[2]));
      result.type = result.operands[1].type;
      if (width > 1 && result.type.width != width)
        fail(items[2].offset,
             "expected a vector of " + std::to_string(width) + ", found " +
                 name(result.type),
             Code::Type);
      result.operands.push_back(typed(items[3], result.type));
      return result;
    }
    if (op == "convert" || op == "bits") {
      size(node, 3);
      const auto to = type(items[1]);
      auto value = expression(items[2]);
      const auto from = value.type;
      if (isMask(from))
        fail(items[2].offset, "expected numbers, found " + name(from),
             Code::Type);
      if (op == "bits"
              ? from.element == Element::Bool || from.bytes() != to.bytes()
              : from.width != to.width)
        fail(items[2].offset,
             name(from) + " and " + name(to) + " differ in " +
                 (op == "bits" ? "size" : "width"),
             Code::Type);
      return {op == "bits" ? Op::Bits : Op::Convert, to, 0, 0, {value}};
    }
    if (op == "vector") {
      if (items.size() < 2)
        fail(node.offset, "vector expects a type");
      const auto to = type(items[1]);
      if (to.width == 1)
        fail(items[1].offset, "expected a vector type", Code::Type);
      if (items.size() != 3 && items.size() != to.width + 2u)
        fail(node.offset, "vector expects one component or all of them");
      Expression result{Op::Vector, to};
      for (size_t i = 2; i < items.size(); ++i)
        result.operands.push_back(typed(items[i], {to.element}));
      return result;
    }
    if (op == "component") {
      size(node, 3);
      auto value = expression(items[1]);
      const auto index = number<uint32_t>(items[2], "a component");
      if (index >= value.type.width || value.type.width == 1)
        fail(items[2].offset,
             name(value.type) + " has no component " + std::to_string(index),
             Code::Type);
      return {Op::Component, {value.type.element}, index, 0, {value}};
    }
    if (op == "subgroup_broadcast" || op == "subgroup_shuffle") {
      size(node, 3);
      Expression result{op == "subgroup_shuffle" ? Op::SubgroupShuffle
                                                 : Op::SubgroupBroadcast,
                        Type::U32};
      result.operands.push_back(expression(items[1]));
      result.type = result.operands[0].type;
      if (result.type.element == Element::Bool)
        fail(items[1].offset, "expected a number", Code::Type);
      result.operands.push_back(typed(items[2], Type::U32));
      if (result.op == Op::SubgroupBroadcast &&
          result.operands[1].op != Op::Literal)
        fail(items[2].offset, "broadcast lane must be a literal");
      return result;
    }
    if (op == "subgroup_any" || op == "subgroup_all") {
      size(node, 2);
      return {op == "subgroup_any" ? Op::SubgroupAny : Op::SubgroupAll,
              Type::Bool,
              0,
              0,
              {typed(items[1], Type::Bool)}};
    }
    auto found = operations.find(op);
    if (found == operations.end())
      fail(node.offset, "unknown operation " + std::string(op));
    const auto &signature = found->second;
    size(node, signature.arity + 1);
    Expression result{signature.op, Type::Bool};
    result.operands.push_back(expression(items[1]));
    const auto operand = result.operands[0].type;
    for (size_t i = 2; i < items.size(); ++i)
      result.operands.push_back(
          typed(items[i], signature.rule == Rule::Shift ? Type::U32 : operand));
    bool ok = operand.element != Element::Bool;
    switch (signature.rule) {
    case Rule::Same:
    case Rule::Comparison:
      break;
    case Rule::Float:
      ok = operand.isFloat();
      break;
    case Rule::Integer:
    case Rule::Shift:
      ok = operand.isInteger();
      break;
    case Rule::Bitwise:
      ok = !operand.isFloat() && !isMask(operand);
      break;
    case Rule::Equality:
      ok = !isMask(operand);
      break;
    }
    if (signature.op == Op::Absolute || signature.op == Op::Negate)
      ok = operand.isFloat() || operand.element == Element::I32;
    if (!ok)
      fail(items[1].offset,
           std::string(op) + " is not defined for " + name(operand),
           Code::Type);
    result.type =
        signature.rule == Rule::Comparison || signature.rule == Rule::Equality
            ? Type{Element::Bool, operand.width}
            : operand;
    return result;
  }

  // Statements.
  std::vector<Statement> block(std::span<const Node> items) {
    const auto outer = declared.size();
    auto result = statements(items);
    leave(outer);
    return result;
  }
  std::vector<Statement> statements(std::span<const Node> items) {
    if (++depth > 100)
      fail(items.empty() ? 0 : items[0].offset,
           "statements are nested too deeply", Code::Limit);
    std::vector<Statement> result;
    for (const auto &item : items) {
      result.push_back(statement(item));
      result.back().place = place(item.offset);
    }
    --depth;
    return result;
  }
  // Those at the beginning of the body of a loop, which it takes away.
  std::vector<Invariant> invariants(std::span<const Node> &body) {
    std::vector<Invariant> result;
    inInvariant = true;
    for (; !body.empty() && head(body[0]) == "invariant";
         body = body.subspan(1)) {
      size(body[0], 2);
      result.push_back(
          {typed(body[0].items[1], Type::Bool), place(body[0].offset)});
    }
    inInvariant = false;
    return result;
  }
  // (partial TYPE OUTPUT (COORDINATE ...) COUNT)
  Expression partial(const Node &node) {
    const auto &items = node.items;
    if (!inInvariant)
      fail(node.offset, "partial is only for invariants");
    size(node, 5);
    Expression result{Op::Partial, type(items[1])};
    if (result.type.width > 1)
      fail(items[1].offset, "a partial result is a single number", Code::Type);
    if (arrayOperand(items[2], result).space != Space::Output)
      fail(items[2].offset, "expected an output buffer", Code::Name);
    if (!items[3].list)
      fail(items[3].offset, "expected the coordinates in parentheses");
    for (const auto &coordinate : items[3].items)
      result.operands.push_back(typed(coordinate, Type::U32));
    result.operands.push_back(typed(items[4], Type::U32));
    return result;
  }
  Statement statement(const Node &node) {
    using Kind = Statement::Kind;
    const auto op = head(node);
    const auto &items = node.items;
    std::span<const Node> all(items);
    if (op == "let" || op == "var") {
      size(node, 3);
      auto value = expression(items[2], true);
      const auto index = variable(items[1], value.type, op == "var");
      return {Kind::Let, index, {std::move(value)}, {}, {}};
    }
    if (op == "set") {
      size(node, 3);
      auto found = scope.find(items[1].atom);
      if (found == scope.end() ||
          found->second.kind != Binding::Kind::Variable ||
          !kernel.variables[found->second.index].isMutable)
        fail(items[1].offset, "expected a mutable variable", Code::Name);
      const auto index = found->second.index;
      return {Kind::Set,
              index,
              {typed(items[2], kernel.variables[index].type)},
              {},
              {}};
    }
    if (op == "array")
      return {Kind::Array, array(node, Space::Private), {}, {}, {}};
    if (op == "store") {
      size(node, 4);
      Expression target{Op::Load, Type::U32};
      const auto &array = arrayOperand(items[1], target);
      if (array.space == Space::Input)
        fail(items[1].offset, "an input buffer is read-only", Code::Name);
      return {Kind::Store,
              target.reference,
              {typed(items[2], Type::U32), typed(items[3], array.type)},
              {},
              {}};
    }
    if (op == "if") {
      if (items.size() != 3 && items.size() != 4)
        fail(node.offset, "if expects a condition, (then ...) and an optional "
                          "(else ...)");
      Statement result{Kind::If, 0, {typed(items[1], Type::Bool)}, {}, {}};
      expect(items[2], "then");
      result.body = block(std::span(items[2].items).subspan(1));
      if (items.size() == 4) {
        expect(items[3], "else");
        result.otherwise = block(std::span(items[3].items).subspan(1));
      }
      return result;
    }
    if (op == "for") {
      if (items.size() < 4)
        fail(node.offset, "for expects a name and two bounds");
      Statement result{Kind::For,
                       0,
                       {typed(items[2], Type::U32), typed(items[3], Type::U32)},
                       {},
                       {}};
      const auto outer = declared.size();
      result.reference = variable(items[1], Type::U32, false);
      auto body = all.subspan(4);
      result.invariants = invariants(body);
      result.body = statements(body);
      leave(outer);
      return result;
    }
    if (op == "while") {
      if (items.size() < 2)
        fail(node.offset, "while expects (test ... CONDITION)");
      expect(items[1], "test");
      std::span<const Node> test(items[1].items);
      if (test.size() < 2)
        fail(items[1].offset, "test expects a condition");
      const auto outer = declared.size();
      Statement result{Kind::While};
      auto body = all.subspan(2);
      result.invariants = invariants(body); // without the names of the test
      result.otherwise = statements(test.subspan(1, test.size() - 2));
      result.values.push_back(typed(test.back(), Type::Bool));
      // Names of the test are visible in the body.
      result.body = statements(body);
      leave(outer);
      return result;
    }
    if (op == "barrier" || op == "storage_barrier") {
      size(node, 1);
      return {op == "barrier" ? Kind::GroupBarrier : Kind::StorageBarrier};
    }
    fail(node.offset, "expected a statement");
  }

  // A value is uniform if it is computed from uniform values, and a mutable
  // variable also needs every assignment to be reached by all threads.
  bool uniform(const Expression &e) const {
    switch (e.op) {
    case Op::Variable:
      return kernel.variables[e.reference].uniform;
    case Op::GlobalId:
    case Op::LocalId:
    case Op::LocalIndex:
    case Op::Lane:
    case Op::SubgroupId:
      return false;
    case Op::Load:
      if (kernel.arrays[e.reference].space != Space::Input)
        return false;
      break;
    default:
      if (isEffect(e.op))
        return false;
    }
    for (const auto &operand : e.operands)
      if (!uniform(operand))
        return false;
    return true;
  }
  void findUniformity() {
    while (propagate(kernel.body, true)) {
    }
  }
  bool propagate(const std::vector<Statement> &statements, bool reached) {
    using Kind = Statement::Kind;
    bool changed = false;
    for (const auto &s : statements) {
      auto lower = [&](bool value) {
        auto &variable = kernel.variables[s.reference];
        if (variable.uniform && !value) {
          variable.uniform = false;
          changed = true;
        }
      };
      bool inside = reached;
      if (s.kind == Kind::Let)
        lower(uniform(s.values[0]));
      else if (s.kind == Kind::Set)
        lower(reached && uniform(s.values[0]));
      else if (s.kind == Kind::For) {
        inside = reached && uniform(s.values[0]) && uniform(s.values[1]);
        lower(inside);
      } else if (s.kind == Kind::If || s.kind == Kind::While)
        inside = reached && uniform(s.values[0]);
      changed |= propagate(s.otherwise, inside);
      changed |= propagate(s.body, inside);
    }
    return changed;
  }
  void checkBarriers(std::vector<Statement> &statements, bool reached) {
    using Kind = Statement::Kind;
    for (auto &s : statements) {
      s.uniformControl = reached;
      bool inside = reached;
      if (s.kind == Kind::GroupBarrier || s.kind == Kind::StorageBarrier) {
        if (!reached)
          throw KernelError(
              Code::Barrier, s.place,
              "a barrier must be reached by every thread of a group, so its "
              "conditions and loop bounds cannot depend on a thread or on "
              "written memory");
      } else if (s.kind == Kind::For)
        inside = reached && uniform(s.values[0]) && uniform(s.values[1]);
      else if (s.kind == Kind::If || s.kind == Kind::While)
        inside = reached && uniform(s.values[0]);
      checkBarriers(s.otherwise, inside);
      checkBarriers(s.body, inside);
    }
  }
};
} // namespace
size_t Kernel::bufferCount() const {
  size_t count = 0;
  while (count < arrays.size() && (arrays[count].space == Space::Input ||
                                   arrays[count].space == Space::Output))
    ++count;
  return count;
}
Kernel parseKernel(std::string_view text) { return Parser(text).parse(); }
namespace {
void addLiterals(const Expression &e, Element element,
                 std::set<uint32_t> &result) {
  if (e.op == Op::Literal && e.type.element == element)
    result.insert(e.literal);
  for (const auto &operand : e.operands)
    addLiterals(operand, element, result);
}
void addLiterals(const std::vector<Statement> &body, Element element,
                 std::set<uint32_t> &result) {
  for (const auto &s : body) {
    for (const auto &value : s.values)
      addLiterals(value, element, result);
    addLiterals(s.body, element, result);
    addLiterals(s.otherwise, element, result);
  }
}
} // namespace
std::set<uint32_t> literalsOf(const Kernel &kernel, Element element) {
  std::set<uint32_t> result;
  addLiterals(kernel.body, element, result);
  return result;
}
} // namespace sconeml::kernel
