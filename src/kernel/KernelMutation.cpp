#include "src/kernel/KernelMutation.h"
#include <algorithm>
#include <charconv>
#include <optional>
#include <set>
namespace sconeml::kernel {
namespace {
// A form of the text, from begin to end.
struct Form {
  size_t begin = 0, end = 0;
  std::vector<Form> items{}; // empty for names and numbers
};
class Mutator {
public:
  explicit Mutator(std::string_view text) : text(text) {}
  std::vector<KernelMutation> run() {
    parseKernel(text); // so that the forms below are complete
    const auto root = read();
    // (kernel NAME declarations statements)
    size_t first = 2;
    while (first < root.items.size() && isDeclaration(root.items[first]))
      ++first;
    if (first == root.items.size())
      return {};
    const auto &body = root.items[first];
    add(body, {body.begin, root.items.back().end}, "",
        "all statements are missing");
    for (; first < root.items.size(); ++first)
      visit(root.items[first]);
    return std::move(result);
  }

private:
  const std::string_view text;
  size_t at = 0;
  std::vector<KernelMutation> result;
  std::set<std::string> known;
  std::vector<std::pair<size_t, std::string>> labels;

  void skip() {
    while (at < text.size())
      if (text[at] == ';') {
        const auto end = std::min(text.find('\n', at), text.size());
        if (text.substr(at, 3) == ";@ ")
          labels.emplace_back(at, text.substr(at + 3, end - at - 3));
        at = end;
      } else if (std::string_view(" \t\r\n").find(text[at]) != text.npos)
        ++at;
      else
        return;
  }
  Form read() {
    skip();
    Form form{at};
    if (text[at] != '(') {
      while (at < text.size() &&
             std::string_view(" \t\r\n();").find(text[at]) == text.npos)
        ++at;
      form.end = at;
      return form;
    }
    for (++at, skip(); text[at] != ')'; skip())
      form.items.push_back(read());
    form.end = ++at;
    return form;
  }
  std::string_view of(const Form &form) const {
    return text.substr(form.begin, form.end - form.begin);
  }
  std::string_view head(const Form &form) const {
    return form.items.empty() ? std::string_view{} : of(form.items[0]);
  }
  bool isDeclaration(const Form &form) const {
    static const std::set<std::string_view> Heads{
        "group",     "subgroup", "input",   "output",
        "parameter", "shared",   "requires"};
    return Heads.contains(head(form));
  }
  // Replaces a part of the text, unless the result is no kernel.
  bool add(const Form &where, std::pair<size_t, size_t> range,
           const std::string &replacement, std::string change) {
    std::string changed(text.substr(0, range.first));
    changed += replacement;
    changed += text.substr(range.second);
    if (changed == text || known.contains(changed))
      return false;
    try {
      parseKernel(changed);
    } catch (const KernelError &) {
      return false;
    }
    known.insert(changed);
    result.push_back({std::move(changed), std::move(change), place(where)});
    return true;
  }
  bool replace(const Form &form, const std::string &replacement,
               std::string change) {
    return add(form, {form.begin, form.end}, replacement, std::move(change));
  }
  Place place(const Form &form) const {
    Place p{uint32_t(form.begin)};
    const auto before = text.substr(0, form.begin);
    p.line = uint32_t(1 + std::count(before.begin(), before.end(), '\n'));
    const auto line = before.rfind('\n');
    p.column = uint32_t(form.begin - (line == before.npos ? 0 : line + 1) + 1);
    for (const auto &[offset, label] : labels) // the latest, as in the parser
      if (offset < form.begin)
        p.label = label;
    return p;
  }
  void visit(const Form &form) {
    if (form.items.empty())
      return;
    const auto op = head(form);
    if (op == "invariant") // says nothing about what the kernel does
      return;
    const auto count = form.items.size();
    const auto item = [&](size_t i) { return std::string(of(form.items[i])); };
    static const std::vector<std::pair<std::string, std::string>> Others{
        {"add", "sub"}, {"sub", "add"},         {"mul", "add"},
        {"div", "mul"}, {"rem", "div"},         {"min", "max"},
        {"max", "min"}, {"minimum", "maximum"}, {"maximum", "minimum"},
        {"lt", "le"},   {"le", "lt"},           {"eq", "ne"},
        {"ne", "eq"},   {"and", "or"},          {"or", "and"},
        {"xor", "or"},  {"shl", "shr"},         {"shr", "shl"}};
    for (const auto &[from, to] : Others)
      if (op == from)
        replace(form.items[0], to, from + " becomes " + to);
    static const std::set<std::string_view> Removable{
        "not", "neg", "abs", "floor", "sqrt", "exp", "log", "tanh"};
    if (Removable.contains(op) && count == 2)
      replace(form, item(1), std::string(op) + " is missing");
    if ((op == "u32" || op == "i32") && count == 2) {
      int64_t number = 0;
      const auto digits = of(form.items[1]);
      const auto r =
          std::from_chars(digits.data(), digits.data() + digits.size(), number);
      if (r.ec == std::errc{} && r.ptr == digits.data() + digits.size())
        for (auto other : {number + 1, number - 1})
          replace(form.items[1], std::to_string(other),
                  std::string(digits) + " becomes " + std::to_string(other));
    }
    if ((op == "f32" || op == "f16") && count == 2) {
      const std::string one = op == "f32" ? "0x3f800000" : "0x3c00";
      if (!replace(form.items[1], "0x0", item(1) + " becomes 0"))
        replace(form.items[1], one, item(1) + " becomes 1");
    }
    if ((op == "global_id" || op == "local_id" || op == "group_id") &&
        count == 2)
      for (const auto *axis : {"0", "1", "2"})
        replace(form.items[1], axis, "axis " + item(1) + " becomes " + axis);
    if (op == "set" || op == "store" || op == "barrier" ||
        op == "storage_barrier")
      replace(form, "", "the " + std::string(op) + " is missing");
    if (op == "select" && count == 4)
      add(form, {form.items[2].begin, form.items[3].end},
          item(3) + " " + item(2), "the values of select are exchanged");
    if (op == "if" && count >= 3)
      replace(form.items[1], "(not " + item(1) + ")",
              "the condition is reversed");
    if (op == "for" && count >= 4) {
      replace(form.items[2], "(add " + item(2) + " (u32 1))",
              "the loop begins one later");
      replace(form.items[3], "(sub " + item(3) + " (u32 1))",
              "the loop ends one earlier");
    }
    for (const auto &inner : form.items)
      visit(inner);
  }
};
} // namespace
std::vector<KernelMutation> mutateKernel(std::string_view text) {
  return Mutator(text).run();
}
} // namespace sconeml::kernel
