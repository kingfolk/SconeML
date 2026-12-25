// What a proof about the accesses of a kernel to one of its arrays depends on.
#ifndef SCONEML_TEST_KERNEL_OUTLINE_H
#define SCONEML_TEST_KERNEL_OUTLINE_H
#include "src/kernel/KernelProgram.h"
#include <algorithm>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
namespace sconeml::test {
// A kernel, in text form, that accesses only this array: at the same indices,
// in the same order, and in the same loops and between the same barriers. It
// omits what the kernel computes, and may omit conditions and requirements,
// that is, it may access more under fewer assumptions. A data race concerns one
// array and an outer index one access. So a kernel has neither if the outlines
// for all of its arrays have neither, whatever their sizes. The same holds for
// reads of undefined shared memory, since all conditions of its writes stay.
// Kernels that differ only in arithmetic have the same outlines.
class KernelOutline {
public:
  // Conditions and requirements stay if `relevant` holds for the names of all
  // parameters in them.
  using Relevant = std::function<bool(const std::string &)>;
  KernelOutline(const kernel::Kernel &k, size_t array, const Relevant &relevant)
      : k(k), array(array), values(k.variables.size()) {
    for (const auto &p : k.parameters)
      kept.push_back(relevant(p.name));
    std::string body = list(k.body);
    text = "(kernel outline (group";
    for (auto extent : k.group)
      text += " " + std::to_string(extent);
    text += ")";
    if (k.subgroup)
      text += " (subgroup " + std::to_string(k.subgroup) + ")";
    const auto space = k.arrays[array].space;
    const bool shared = space == kernel::Space::Shared;
    if (!shared)
      text += space == kernel::Space::Input ? "\n(input x u32)"
                                            : "\n(output x u32)";
    std::string requirements;
    for (const auto &r : k.requirements)
      for (const auto &part : parts(r.condition))
        if (part.known && part.relevant)
          requirements += "\n(requires " + part.text + ")";
    for (const auto &p : k.parameters)
      if (mentions(body, p.name) || mentions(requirements, p.name))
        text += "\n(parameter " + p.name + " u32)";
    text += requirements;
    if (shared)
      text += "\n(shared x u32 " + std::to_string(k.arrays[array].count) + ")";
    text += body + ")\n";
  }
  const std::string &kernel() const { return text; }

private:
  using Kind = kernel::Statement::Kind;
  using Op = kernel::Op;
  // An expression, in which variables are replaced by their values.
  struct Value {
    bool known = false; // whether it depends only on threads and sizes
    bool relevant = true;
    std::string text = {};
  };
  const kernel::Kernel &k;
  const size_t array;
  std::vector<uint8_t> kept; // parameters
  std::vector<Value> values; // of variables
  // What immutable variables were defined as.
  std::map<size_t, const kernel::Expression *> definitions;
  std::string text;
  size_t names = 0;

  static void require(bool ok, const char *message) {
    if (!ok)
      throw std::runtime_error(std::string("kernel outline: ") + message);
  }
  static bool mentions(const std::string &text, const std::string &name) {
    for (size_t at = 0; (at = text.find(name, at)) != std::string::npos; ++at)
      if (text[at - 1] == ' ' &&
          (text[at + name.size()] == ' ' || text[at + name.size()] == ')'))
        return true;
    return false;
  }
  static std::string indexed(const std::string &operation, size_t i) {
    return "(" + operation + " " + std::to_string(i) + ")";
  }
  // The accesses of an expression are appended to `out`.
  Value value(const kernel::Expression &e, std::string &out) {
    static const std::map<Op, std::string> operations{
        {Op::Add, "add"},         {Op::Subtract, "sub"},
        {Op::Multiply, "mul"},    {Op::Divide, "div"},
        {Op::Remainder, "rem"},   {Op::Negate, "neg"},
        {Op::Minimum, "min"},     {Op::Maximum, "max"},
        {Op::And, "and"},         {Op::Or, "or"},
        {Op::Xor, "xor"},         {Op::Not, "not"},
        {Op::ShiftLeft, "shl"},   {Op::ShiftRight, "shr"},
        {Op::Less, "lt"},         {Op::LessEqual, "le"},
        {Op::Equal, "eq"},        {Op::NotEqual, "ne"},
        {Op::Select, "select"},   {Op::Absolute, "abs"},
        {Op::Convert, "convert"}, {Op::Bits, "bits"}};
    const bool isBool = e.type == kernel::Type::Bool,
               isSigned = e.type == kernel::Type::I32,
               isNumber = isSigned || e.type == kernel::Type::U32;
    switch (e.op) {
    case Op::Literal:
      if (isBool)
        return {true, true, e.literal ? "(bool true)" : "(bool false)"};
      if (isNumber)
        return {true, true,
                isSigned ? "(i32 " + std::to_string(int32_t(e.literal)) + ")"
                         : indexed("u32", e.literal)};
      return {};
    case Op::Variable:
      return values[e.reference];
    case Op::Parameter:
      if (!isNumber)
        return {};
      return {true, bool(kept[e.reference]), k.parameters[e.reference].name};
    case Op::Length:
      return {true, e.reference == array, "(length x)"};
    case Op::GlobalId:
      return {true, true, indexed("global_id", e.literal)};
    case Op::LocalId:
      return {true, true, indexed("local_id", e.literal)};
    case Op::GroupId:
      return {true, true, indexed("group_id", e.literal)};
    case Op::GroupCount:
      return {true, true, indexed("group_count", e.literal)};
    case Op::LocalIndex:
      return {true, true, "(local_index)"};
    case Op::Lane:
      return {true, true, "(lane)"};
    case Op::LaneCount:
      return {true, true, "(lane_count)"};
    case Op::SubgroupId:
      return {true, true, "(subgroup_id)"};
    case Op::Load: {
      const auto index = value(e.operands[0], out);
      require(index.known, "an index depends on data");
      const auto width = e.type.width / k.arrays[e.reference].type.width;
      if (e.reference == array)
        out += "\n(let x" + std::to_string(names++) + " (load x " + index.text +
               (width > 1 ? " " + std::to_string(width) : "") + "))";
      return {};
    }
    default:
      break;
    }
    require(e.op < Op::AtomicAdd || e.op > Op::AtomicMaximum,
            "atomics are not supported");
    // The other operands of these are evaluated only if the first one says so.
    const bool lazy = (e.op == Op::Select && e.operands[0].type.width == 1) ||
                      (isBool && (e.op == Op::And || e.op == Op::Or));
    Value result{true, true, {}};
    std::string conditions;
    for (size_t i = 0; i < e.operands.size(); ++i) {
      std::string accesses;
      const auto operand = value(e.operands[i], accesses);
      if (lazy && i && !accesses.empty())
        out += guarded(e.operands[0], (e.op == Op::Or) != (i == 1), accesses);
      else
        out += accesses;
      result.known &= operand.known;
      result.relevant &= operand.relevant;
      result.text += " " + operand.text;
    }
    const auto name = operations.find(e.op);
    if (!result.known || name == operations.end() || !(isBool || isNumber) ||
        std::any_of(e.operands.begin(), e.operands.end(), [](const auto &o) {
          return o.type.isFloat() || o.type.width > 1;
        }))
      return {};
    result.text =
        "(" + name->second +
        (e.op == Op::Convert || e.op == Op::Bits ? (isSigned ? " i32" : " u32")
                                                 : "") +
        result.text + ")";
    return result;
  }
  // The parts of a condition that must all hold.
  std::vector<Value> parts(const kernel::Expression &e) {
    if (e.op == Op::Variable && e.type == kernel::Type::Bool)
      if (const auto found = definitions.find(e.reference);
          found != definitions.end())
        return parts(*found->second);
    if (e.op == Op::And && e.type == kernel::Type::Bool) {
      auto result = parts(e.operands[0]);
      for (auto &part : parts(e.operands[1]))
        result.push_back(std::move(part));
      return result;
    }
    std::string accesses; // which the caller has written
    return {value(e, accesses)};
  }
  // Accesses that need a condition to hold, or not to hold.
  std::string guarded(const kernel::Expression &condition, bool holds,
                      const std::string &accesses) {
    std::string known;
    bool complete = true;
    if (holds) {
      for (const auto &part : parts(condition))
        if (part.known && part.relevant)
          known = known.empty() ? part.text
                                : "(and " + known + " " + part.text + ")";
        else
          complete = false;
    } else {
      std::string ignored;
      if (const auto all = value(condition, ignored); all.known && all.relevant)
        known = "(not " + all.text + ")";
      else
        complete = false;
    }
    require(complete || k.arrays[array].space != kernel::Space::Shared ||
                accesses.find("(store x ") == std::string::npos,
            "a write of a shared array has a condition that is not known");
    return accesses.empty() || known.empty()
               ? accesses
               : "\n(if " + known + " (then" + accesses + "))";
  }
  std::string list(const std::vector<kernel::Statement> &statements) {
    std::string out;
    for (const auto &s : statements)
      out += statement(s);
    return out;
  }
  std::string statement(const kernel::Statement &s) {
    std::string out;
    switch (s.kind) {
    case Kind::Let:
      values[s.reference] = value(s.values[0], out);
      if (k.variables[s.reference].isMutable)
        values[s.reference] = {};
      else
        definitions[s.reference] = &s.values[0];
      break;
    case Kind::Set: // not known, so that no index may depend on it
      value(s.values[0], out);
      break;
    case Kind::Store: {
      const auto index = value(s.values[0], out);
      require(index.known, "an index depends on data");
      value(s.values[1], out);
      if (s.reference == array)
        out += "\n(store x " + index.text + " (u32 0))";
      break;
    }
    case Kind::If: {
      value(s.values[0], out);
      const auto before = names;
      const auto yes = guarded(s.values[0], true, list(s.body));
      const auto after = std::exchange(names, before);
      auto no = guarded(s.values[0], false, list(s.otherwise));
      if (yes == no) // the same accesses either way
        no.clear();
      else {
        names = after;
        no = guarded(s.values[0], false, list(s.otherwise));
      }
      require((yes + no).find("(barrier)") == std::string::npos,
              "a barrier depends on a condition");
      out += yes + no;
      break;
    }
    case Kind::For: {
      const auto first = value(s.values[0], out),
                 last = value(s.values[1], out);
      require(first.known && last.known, "a loop depends on data");
      const auto name = "i" + std::to_string(names++);
      values[s.reference] = {true, true, name};
      const auto body = list(s.body);
      if (!body.empty())
        out +=
            "\n(for " + name + " " + first.text + " " + last.text + body + ")";
      break;
    }
    case Kind::GroupBarrier:
      out += "\n(barrier)";
      break;
    default:
      require(false, "unexpected statement");
    }
    return out;
  }
};
} // namespace sconeml::test
#endif
