#include "src/tools/KernelSpecification.h"
#include "src/tensor/TensorProgramAPI.h"
#include "src/tools/ToolInput.h"
#include <algorithm>
#include <cctype>
#include <set>
namespace sconeml::tools {
namespace {
using llvm::json::Array;
using llvm::json::Object;
using llvm::json::Value;
using Sizes = KernelSpecification::Sizes;
constexpr size_t MaxCases = 1000;
bool isName(const std::string &text) {
  return !text.empty() && !std::isdigit(uint8_t(text[0])) &&
         std::all_of(text.begin(), text.end(), [](uint8_t c) {
           return c < 128 && (std::isalnum(c) || c == '_');
         });
}
// Integers, names of sizes, + - * / % and parentheses. Division rounds down.
class Expression {
public:
  Expression(const std::string &text, const Sizes &sizes,
             std::set<std::string> &used)
      : text(text), sizes(sizes), used(used) {}
  int64_t value() {
    const auto result = sum();
    if (at != text.size())
      fail("unexpected '" + text.substr(at, 1) + "'");
    return result;
  }

private:
  const std::string &text;
  const Sizes &sizes;
  std::set<std::string> &used;
  size_t at = 0, depth = 0;
  [[noreturn]] void fail(const std::string &message) const {
    bad("in \"" + text + "\": " + message);
  }
  bool next(char c) {
    while (at < text.size() && text[at] == ' ')
      ++at;
    if (at == text.size() || text[at] != c)
      return false;
    ++at;
    next(0); // skips spaces
    return true;
  }
  int64_t join(char op, int64_t a, int64_t b) const {
    int64_t result = 0;
    if ((op == '/' || op == '%') && b <= 0)
      fail("division by " + std::to_string(b));
    const bool overflow = op == '+'   ? __builtin_add_overflow(a, b, &result)
                          : op == '-' ? __builtin_sub_overflow(a, b, &result)
                          : op == '*' ? __builtin_mul_overflow(a, b, &result)
                                      : false;
    if (overflow)
      fail("too large");
    if (op == '/' || op == '%') {
      const auto rest = (a % b + b) % b;
      result = op == '%' ? rest : (a - rest) / b;
    }
    return result;
  }
  int64_t sum() {
    auto result = product();
    while (true)
      if (next('+'))
        result = join('+', result, product());
      else if (next('-'))
        result = join('-', result, product());
      else
        return result;
  }
  int64_t product() {
    auto result = atom();
    while (true)
      if (next('*'))
        result = join('*', result, atom());
      else if (next('/'))
        result = join('/', result, atom());
      else if (next('%'))
        result = join('%', result, atom());
      else
        return result;
  }
  int64_t atom() {
    if (next('(')) {
      if (++depth > 100)
        fail("too many parentheses");
      const auto result = sum();
      if (!next(')'))
        fail("a parenthesis is not closed");
      --depth;
      return result;
    }
    const auto begin = at;
    while (at < text.size() &&
           (std::isalnum(uint8_t(text[at])) || text[at] == '_'))
      ++at;
    const auto word = text.substr(begin, at - begin);
    next(0);
    if (word.empty())
      fail("a number or a size is missing");
    if (isName(word)) {
      const auto found = sizes.find(word);
      if (found == sizes.end())
        fail("no size " + word);
      used.insert(word);
      return found->second;
    }
    int64_t number = 0;
    for (char c : word) {
      if (!std::isdigit(uint8_t(c)))
        fail("no number: " + word);
      number = join('+', join('*', number, 10), c - '0');
    }
    return number;
  }
};
int64_t integer(const Value &v, const Sizes &sizes, std::set<std::string> &used,
                const char *what) {
  if (const auto n = v.getAsInteger())
    return *n;
  const auto text = v.getAsString();
  if (!text)
    bad(std::string(what) + " must be an integer or an expression");
  return Expression(text->str(), sizes, used).value();
}
// Replaces {expression} in a program.
std::string fill(const std::string &text, const Sizes &sizes,
                 std::set<std::string> &used) {
  std::string result;
  for (size_t at = 0; at < text.size(); ++at) {
    if (text[at] != '{') {
      result += text[at];
      continue;
    }
    const auto end = text.find('}', at);
    if (end == text.npos)
      bad("a { in the program is not closed");
    result += std::to_string(
        Expression(text.substr(at + 1, end - at - 1), sizes, used).value());
    at = end;
  }
  return result;
}
tensor::TensorDType type(const Object &o, tensor::TensorDType otherwise) {
  const auto *value = o.get("dtype");
  if (!value)
    return otherwise;
  const auto name = value->getAsString();
  if (name && *name == "f32")
    return tensor::TensorDType::F32;
  if (name && *name == "f16")
    return tensor::TensorDType::F16;
  if (!name || *name != "i32")
    bad("dtype must be f32, f16 or i32");
  return tensor::TensorDType::I32;
}
std::vector<std::string> names(const Object &o) {
  std::vector<std::string> result;
  for (const auto &entry : o)
    result.push_back(entry.first.str());
  std::sort(result.begin(), result.end());
  return result;
}
// An object whose values may be lists stands for all combinations.
void addSizes(const Object &o, std::vector<Sizes> &result) {
  std::vector<Sizes> combinations(1);
  for (const auto &name : names(o)) {
    if (!isName(name))
      bad("not the name of a size: " + name);
    const auto &value = *o.get(name);
    const auto *list = value.getAsArray();
    const Array choices = list ? *list : Array{value};
    std::vector<Sizes> next;
    for (const auto &sizes : combinations)
      for (const auto &choice : choices) {
        const auto n = choice.getAsInteger();
        if (!n || *n < 0)
          bad("the size " + name + " must be a natural number or a list");
        next.push_back(sizes);
        next.back()[name] = *n;
        if (result.size() + next.size() > MaxCases)
          bad("a specification has at most 1000 cases");
      }
    combinations = std::move(next);
  }
  result.insert(result.end(), combinations.begin(), combinations.end());
}
} // namespace

KernelSpecification::KernelSpecification(const std::string &json) {
  const auto root = parseJSON(json);
  const auto *o = root.getAsObject();
  if (!o)
    bad("a specification must be an object");
  onlyFields(*o, {"program", "dtype", "inputs", "outputs", "parameters",
                  "threads", "groups", "sizes", "tiny"});
  const auto source = o->getString("program");
  if (!source)
    bad("a specification needs a program");
  const auto dtype = type(*o, tensor::TensorDType::F32);
  if (const auto *tiny = o->get("tiny")) {
    const auto text = tiny->getAsString();
    if (!text || (*text != "exact" && *text != "ignored"))
      bad("tiny must be exact or ignored");
    ignoreTiny = *text == "ignored";
  }
  const auto *in = o->getObject("inputs");
  if (!in)
    bad("inputs must be an object");
  inputs = names(*in);
  const auto *out = o->getArray("outputs");
  if (!out || out->empty())
    bad("outputs must be a list of buffers");
  for (const auto &entry : *out) {
    const auto name = entry.getAsString();
    if (!name)
      bad("outputs must be a list of buffers");
    outputs.push_back(name->str());
  }
  static const Object None;
  const auto *given = o->get("parameters");
  if (given && !given->getAsObject())
    bad("parameters must be an object");
  const auto &parameters = given ? *given->getAsObject() : None;
  countsThreads = o->get("threads");
  const auto *extent = o->getArray(countsThreads ? "threads" : "groups");
  if (!extent || extent->size() != 3 || (countsThreads && o->get("groups")))
    bad("either threads or groups must be a list of three numbers");
  const auto *list = o->getArray("sizes");
  if (!list || list->empty())
    bad("sizes must be a list of objects");
  std::vector<Sizes> all;
  for (const auto &entry : *list) {
    if (!entry.getAsObject())
      bad("sizes must be a list of objects");
    addSizes(*entry.getAsObject(), all);
  }
  if (all.empty())
    bad("a specification needs sizes");
  for (const auto &sizes : all) {
    std::set<std::string> used;
    const auto number = [&](const Value &v, const char *what) {
      return integer(v, sizes, used, what);
    };
    std::vector<tensor::ShapedTensorArgumentSpec> specs;
    for (const auto &name : inputs) {
      const auto *input = in->getObject(name);
      const auto *extents = input ? input->getArray("shape") : nullptr;
      if (!extents)
        bad("the input " + name + " needs a shape");
      onlyFields(*input, {"shape", "dtype"});
      std::vector<int64_t> shape;
      for (const auto &e : *extents)
        shape.push_back(number(e, "an extent"));
      const auto count = tensor::tensorProgramElements(shape);
      specs.push_back({name, count, std::move(shape), {}, type(*input, dtype)});
    }
    Case c{sizes,
           tensor::prepareTensorProgram(fill(source->str(), sizes, used), specs,
                                        dtype),
           {},
           {}};
    if (c.program.results().size() != outputs.size())
      bad("the program has " + std::to_string(c.program.results().size()) +
          " results, but there are " + std::to_string(outputs.size()) +
          " outputs");
    for (size_t axis = 0; axis < 3; ++axis) {
      c.extent[axis] = number((*extent)[axis], "a number of threads or groups");
      if (c.extent[axis] < 1 || c.extent[axis] > UINT32_MAX)
        bad("a launch needs 1 to 2^32 - 1 threads or groups along each axis");
    }
    for (const auto &entry : parameters) {
      // Exact bits of floating-point numbers remain as they are.
      const auto text = entry.second.getAsString();
      c.parameters.emplace(entry.first.str(),
                           text && text->starts_with("0x")
                               ? entry.second
                               : Value(number(entry.second, "a parameter")));
    }
    for (const auto &[name, _] : sizes)
      if (!used.contains(name))
        bad("nothing depends on the size " + name);
    cases.push_back(std::move(c));
  }
}
} // namespace sconeml::tools
