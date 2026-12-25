#include "src/tools/KernelSpecification.h"
#include "src/tensor/ScalarProgram.h"
#include "src/tensor/TensorProgramAPI.h"
#include "src/tools/ToolInput.h"
#include <algorithm>
#include <cctype>
#include <random>
#include <set>
#include <stdexcept>
namespace sconeml::tools {
namespace {
using llvm::json::Array;
using llvm::json::Object;
using llvm::json::Value;
using Sizes = KernelSpecification::Sizes;
using kernel::SizeExpression;
using Kind = SizeExpression::Kind;
constexpr size_t MaxCases = 1000;
bool isName(const std::string &text) {
  return !text.empty() && !std::isdigit(uint8_t(text[0])) &&
         std::all_of(text.begin(), text.end(), [](uint8_t c) {
           return c < 128 && (std::isalnum(c) || c == '_');
         });
}
// Integers, names of sizes, + - * / % and parentheses. Division rounds down.
class Reader {
public:
  explicit Reader(const std::string &text) : text(text) {}
  SizeExpression read() {
    next(0); // skips spaces
    auto result = sum();
    if (at != text.size())
      fail("unexpected '" + text.substr(at, 1) + "'");
    return result;
  }

private:
  const std::string &text;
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
    next(0);
    return true;
  }
  SizeExpression join(Kind kind, SizeExpression a, SizeExpression b) {
    if (++joined > 1000)
      fail("too long");
    return {kind, 0, {}, {std::move(a), std::move(b)}};
  }
  size_t joined = 0;
  SizeExpression sum() {
    auto result = product();
    while (true)
      if (next('+'))
        result = join(Kind::Add, std::move(result), product());
      else if (next('-'))
        result = join(Kind::Subtract, std::move(result), product());
      else
        return result;
  }
  SizeExpression product() {
    auto result = atom();
    while (true)
      if (next('*'))
        result = join(Kind::Multiply, std::move(result), atom());
      else if (next('/'))
        result = join(Kind::Divide, std::move(result), atom());
      else if (next('%'))
        result = join(Kind::Remainder, std::move(result), atom());
      else
        return result;
  }
  SizeExpression atom() {
    if (next('(')) {
      if (++depth > 100)
        fail("too many parentheses");
      auto result = sum();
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
    if (isName(word))
      return {Kind::Size, 0, word};
    int64_t number = 0;
    for (char c : word)
      if (!std::isdigit(uint8_t(c)))
        fail("no number: " + word);
      else if (__builtin_mul_overflow(number, 10, &number) ||
               __builtin_add_overflow(number, c - '0', &number))
        fail("too large");
    return {Kind::Number, number};
  }
};
void addNames(const SizeExpression &e, std::set<std::string> &names) {
  if (e.kind == Kind::Size)
    names.insert(e.name);
  for (const auto &operand : e.operands)
    addNames(operand, names);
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

int64_t KernelSpecification::Number::value(const Sizes &sizes) const {
  try {
    return expression.value(sizes);
  } catch (const std::invalid_argument &e) {
    bad("in \"" + text + "\": " + e.what());
  }
}
KernelSpecification::Number
KernelSpecification::number(const Value &v, const char *what) const {
  if (const auto n = v.getAsInteger())
    return {std::to_string(*n), {Kind::Number, *n}};
  const auto text = v.getAsString();
  if (!text)
    bad(std::string(what) + " must be an integer or an expression");
  return {text->str(), Reader(text->str()).read()};
}
std::vector<KernelSpecification::Number>
KernelSpecification::numbers(const Array &a, const char *what) const {
  std::vector<Number> result;
  for (const auto &v : a)
    result.push_back(number(v, what));
  return result;
}

KernelSpecification::KernelSpecification(const std::string &json) {
  const auto root = parseJSON(json);
  const auto *o = root.getAsObject();
  if (!o)
    bad("a specification must be an object");
  onlyFields(*o, {"program", "dtype", "inputs", "outputs", "parameters",
                  "threads", "groups", "sizes", "supports", "general", "tiny"});
  const auto source = o->getString("program");
  if (!source)
    bad("a specification needs a program");
  // {expression} stands for a number.
  for (std::string rest = source->str();;) {
    const auto begin = rest.find('{'), end = rest.find('}', begin);
    text.push_back(rest.substr(0, begin));
    if (begin == rest.npos)
      break;
    if (end == rest.npos)
      bad("a { in the program is not closed");
    holes.push_back(
        number(Value(rest.substr(begin + 1, end - begin - 1)), "a number"));
    rest = rest.substr(end + 1);
  }
  dtype = type(*o, tensor::TensorDType::F32);
  if (const auto *tiny = o->get("tiny")) {
    const auto text = tiny->getAsString();
    if (!text || (*text != "exact" && *text != "ignored"))
      bad("tiny must be exact or ignored");
    ignoreTiny = *text == "ignored";
  }
  const auto *in = o->getObject("inputs");
  if (!in)
    bad("inputs must be an object");
  for (const auto &name : names(*in)) {
    const auto *input = in->getObject(name);
    const auto *shape = input ? input->getArray("shape") : nullptr;
    if (!shape)
      bad("the input " + name + " needs a shape");
    onlyFields(*input, {"shape", "dtype"});
    inputs.push_back({name, numbers(*shape, "an extent"), type(*input, dtype)});
  }
  const auto *out = o->getArray("outputs");
  if (!out || out->empty())
    bad("outputs must be a list of buffers");
  for (const auto &entry : *out) {
    const auto *object = entry.getAsObject();
    const auto name = object ? object->getString("name") : entry.getAsString();
    if (!name)
      bad("outputs must be a list of buffers");
    outputs.push_back(name->str());
    if (!object)
      continue;
    onlyFields(*object, {"name", "shape"});
    const auto *shape = object->getArray("shape");
    if (!shape)
      bad("the output " + name->str() + " needs a shape");
    shapes.push_back(numbers(*shape, "an extent"));
  }
  if (!shapes.empty() && shapes.size() != outputs.size())
    bad("either all outputs have shapes or none");
  static const Object None;
  const auto *given = o->get("parameters");
  if (given && !given->getAsObject())
    bad("parameters must be an object");
  for (const auto &entry : given ? *given->getAsObject() : None) {
    // Exact bits of floating-point numbers remain as they are.
    const auto bits = entry.second.getAsString();
    parameters.emplace(entry.first.str(),
                       bits && bits->starts_with("0x")
                           ? Number{bits->str(), {}, entry.second}
                           : number(entry.second, "a parameter"));
  }
  countsThreads = o->get("threads");
  const auto *size = o->getArray(countsThreads ? "threads" : "groups");
  if (!size || size->size() != 3 || (countsThreads && o->get("groups")))
    bad("either threads or groups must be a list of three numbers");
  for (size_t axis = 0; axis < 3; ++axis)
    extent[axis] = number((*size)[axis], "a number of threads or groups");

  std::set<std::string> used;
  const auto use = [&](const std::vector<Number> &numbers) {
    for (const auto &n : numbers)
      addNames(n.expression, used);
  };
  use(holes);
  use({extent.begin(), extent.end()});
  for (const auto &input : inputs)
    use(input.shape);
  for (const auto &shape : shapes)
    use(shape);
  for (const auto &[_, parameter] : parameters)
    use({parameter});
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
    for (const auto &[name, _] : sizes)
      if (!used.contains(name))
        bad("nothing depends on the size " + name);
    cases.push_back(at(sizes));
  }
  // A kernel that does nothing would pass otherwise.
  for (size_t i = 0; i < outputs.size(); ++i)
    if (std::none_of(cases.begin(), cases.end(), [&](const Case &c) {
          return tensor::tensorProgramElements(
              c.program.values()[c.program.results()[i]].shape);
        }))
      bad("the output " + outputs[i] + " has no element for any of the sizes");
  const auto *ranges = o->get("supports");
  if (const auto *value = o->get("general")) {
    const auto wanted = value->getAsBoolean();
    if (!wanted)
      bad("general must be true or false");
    general = *wanted;
  }
  if (general && !ranges)
    bad("general needs supports, the sizes that it is about");
  if (!ranges)
    return;
  if (!ranges->getAsObject())
    bad("supports must be an object");
  for (const auto &entry : *ranges->getAsObject()) {
    const auto name = entry.first.str();
    const auto *range = entry.second.getAsArray();
    const auto low = range && range->size() == 2 ? (*range)[0].getAsInteger()
                                                 : std::nullopt,
               high = range && range->size() == 2 ? (*range)[1].getAsInteger()
                                                  : std::nullopt;
    if (!low || !high || *low < 0 || *low > *high || *high > UINT32_MAX)
      bad("supports must have the least and the greatest value of " + name +
          ", below 2^32");
    if (!used.contains(name))
      bad("nothing depends on the size " + name);
    supports[name] = {uint32_t(*low), uint32_t(*high)};
  }
  for (const auto &name : used)
    if (!supports.contains(name))
      bad("supports has no range for " + name);
  if (supports.empty())
    bad("supports needs a size");
  if (shapes.empty())
    bad("supports needs outputs with shapes, such as "
        "{\"name\": \"y\", \"shape\": [\"n\"]}");
  // A program that does not fit is an error of the specification.
  sample(0, 20);
  if (!general)
    return;
  // The program is known at the cases only. It is the same at all other sizes
  // if just the extents of its values depend on them.
  for (const auto &hole : holes) {
    std::set<std::string> names;
    addNames(hole.expression, names);
    if (!names.empty())
      bad("general needs a program that names no size, unlike {" + hole.text +
          "}");
  }
  for (const auto &v : cases.front().program.values())
    if (v.dtype == tensor::TensorDType::F32 && !ignoreTiny)
      bad("general needs \"tiny\": \"ignored\" for programs with f32 numbers");
}

KernelSpecification::Case KernelSpecification::at(const Sizes &sizes) const {
  std::vector<tensor::ShapedTensorArgumentSpec> specs;
  for (const auto &input : inputs) {
    std::vector<int64_t> shape;
    for (const auto &e : input.shape)
      shape.push_back(e.value(sizes));
    const auto count = tensor::tensorProgramElements(shape);
    specs.push_back({input.name, count, std::move(shape), {}, input.dtype});
  }
  auto source = text[0];
  for (size_t i = 0; i < holes.size(); ++i)
    source += std::to_string(holes[i].value(sizes)) + text[i + 1];
  Case c{sizes, tensor::prepareTensorProgram(source, specs, dtype), {}, {}};
  const auto &results = c.program.results();
  if (results.size() != outputs.size())
    bad("the program has " + std::to_string(results.size()) +
        " results, but there are " + std::to_string(outputs.size()) +
        " outputs");
  for (size_t i = 0; i < shapes.size(); ++i) {
    std::vector<int64_t> shape;
    for (const auto &e : shapes[i])
      shape.push_back(e.value(sizes));
    if (shape != c.program.values()[results[i]].shape)
      bad("the program gives another shape for the output " + outputs[i]);
  }
  for (size_t axis = 0; axis < 3; ++axis) {
    c.extent[axis] = extent[axis].value(sizes);
    if (c.extent[axis] < 1 || c.extent[axis] > UINT32_MAX)
      bad("a launch needs 1 to 2^32 - 1 threads or groups along each axis");
  }
  for (const auto &[name, parameter] : parameters)
    c.parameters.emplace(name, parameter.bits ? *parameter.bits
                                              : Value(parameter.value(sizes)));
  return c;
}

std::vector<KernelSpecification::Case>
KernelSpecification::sample(uint32_t seed, size_t count,
                            const std::set<uint32_t> &numbers,
                            bool beyond) const {
  auto ranges = supports;
  if (ranges.empty() && beyond)
    for (const auto &c : cases)
      for (const auto &[name, value] : c.sizes) {
        auto &range = ranges.try_emplace(name, UINT32_MAX, 0u).first->second;
        const auto n = uint32_t(std::min<int64_t>(value, UINT32_MAX));
        range.low = std::min(range.low, n);
        range.high = std::max(range.high, n < 1u << 30 ? 2 * n + 1 : n);
      }
  std::vector<Case> result;
  if (ranges.empty())
    return result;
  // Elements, of matmuls also their products, and threads. A proof takes about
  // a second for a million of them.
  const auto product = [](const std::vector<Number> &shape,
                          const Sizes &sizes) {
    double n = 1;
    for (const auto &e : shape)
      n *= double(e.value(sizes));
    return n;
  };
  const auto elements = [&](const Sizes &sizes) {
    double n = product({extent.begin(), extent.end()}, sizes);
    for (const auto &input : inputs)
      n += product(input.shape, sizes);
    for (const auto &shape : shapes)
      n += product(shape, sizes);
    return n;
  };
  const auto work = [](const Case &c) {
    double result = 0;
    for (const auto &v : c.program.values()) {
      double n = double(tensor::tensorProgramElements(v.shape));
      if (v.op == tensor::TensorOp::Matmul)
        n *= double(c.program.values()[v.operands[0]].shape.back());
      result += n;
    }
    return result;
  };
  std::set<Sizes> known;
  for (const auto &c : cases)
    known.insert(c.sizes);
  // Adds a case unless it is known or too large.
  const auto add = [&](const Sizes &sizes, double limit) {
    double n = 0;
    try {
      n = elements(sizes);
    } catch (const std::invalid_argument &) {
      return 0.0; // There is no such launch.
    }
    if (n > limit || !known.insert(sizes).second)
      return 0.0;
    try {
      auto c = at(sizes);
      n += work(c);
      if (n > limit)
        return 0.0;
      c.sampled = true;
      c.work = n;
      result.push_back(std::move(c));
      return n;
    } catch (const std::invalid_argument &e) {
      if (supports.empty())
        return 0.0;
      std::string text;
      for (const auto &[name, value] : sizes)
        text +=
            (text.empty() ? "" : ", ") + name + " = " + std::to_string(value);
      bad("supports includes " + text + ", but: " + e.what());
    }
  };
  std::mt19937 random(seed);
  // Small and large sizes alike.
  const auto any = [&](const kernel::LaunchFamily::Range &range, int scales) {
    const auto width = uint64_t(range.high) - range.low;
    const auto scale = uint64_t(1) << random() % scales;
    return range.low + int64_t(random() % (std::min(width, scale) + 1));
  };
  // A kernel that is wrong only for certain sizes has to name them.
  double budget = 3e6;
  for (auto number : numbers)
    for (const auto &[name, range] : ranges)
      for (int64_t near : {-1, 0, 1})
        if (const auto n = number + near;
            n >= range.low && n <= range.high && result.size() < 60) {
          Sizes sizes;
          for (const auto &[other, otherRange] : ranges)
            sizes[other] = other == name ? n : any(otherRange, 3);
          budget -= add(sizes, budget / 2);
        }
  const auto wanted = result.size() + count;
  for (size_t trial = 0; trial < 40 * count && result.size() < wanted;
       ++trial) {
    Sizes sizes;
    for (const auto &[name, range] : ranges)
      sizes[name] = any(range, 17);
    add(sizes, 200000);
  }
  // An error at small sizes is easier to understand.
  std::stable_sort(
      result.begin(), result.end(),
      [](const auto &a, const auto &b) { return a.work < b.work; });
  return result;
}

std::string KernelSpecification::mismatch(const kernel::Kernel &kernel) const {
  using kernel::Space;
  std::set<std::string> buffers;
  const auto look = [&](const std::string &name, Space space) -> std::string {
    const auto *kind = space == Space::Input ? "input " : "output ";
    for (size_t i = 0; i < kernel.bufferCount(); ++i)
      if (kernel.arrays[i].name == name && kernel.arrays[i].space == space)
        return buffers.insert(name).second
                   ? ""
                   : std::string("the specification repeats the ") + kind +
                         name;
    return std::string("the kernel has no ") + kind + name;
  };
  for (const auto &input : inputs)
    if (auto problem = look(input.name, Space::Input); !problem.empty())
      return problem;
  for (const auto &name : outputs)
    if (auto problem = look(name, Space::Output); !problem.empty())
      return problem;
  for (size_t i = 0; i < kernel.bufferCount(); ++i)
    if (!buffers.contains(kernel.arrays[i].name))
      return "the specification has no buffer " + kernel.arrays[i].name;
  for (const auto &p : kernel.parameters)
    if (!parameters.contains(p.name))
      return "the specification has no parameter " + p.name;
  for (const auto &[name, _] : parameters)
    if (std::none_of(kernel.parameters.begin(), kernel.parameters.end(),
                     [&](const auto &p) { return p.name == name; }))
      return "the kernel has no parameter " + name;
  return {};
}
namespace {
size_t buffer(const kernel::Kernel &kernel, const std::string &name) {
  size_t i = 0;
  while (kernel.arrays[i].name != name)
    ++i;
  return i;
}
} // namespace
equality::EqualityCase KernelSpecification::launch(const kernel::Kernel &kernel,
                                                   const Case &c) const {
  equality::EqualityCase result{c.program};
  for (size_t axis = 0; axis < 3; ++axis)
    result.groups[axis] =
        uint32_t(countsThreads ? (c.extent[axis] + kernel.group[axis] - 1) /
                                     kernel.group[axis]
                               : c.extent[axis]);
  for (const auto &p : kernel.parameters)
    result.parameters.push_back(
        parseNumber(p.type.element, c.parameters.at(p.name)));
  for (const auto &argument : c.program.arguments())
    result.arguments.push_back(buffer(kernel, argument.name));
  for (const auto &name : outputs)
    result.results.push_back(buffer(kernel, name));
  return result;
}
kernel::LaunchFamily
KernelSpecification::family(const kernel::Kernel &kernel) const {
  kernel::LaunchFamily result;
  result.sizes = supports;
  result.countsThreads = countsThreads;
  for (size_t axis = 0; axis < 3; ++axis)
    result.extent[axis] = extent[axis].expression;
  result.buffers.resize(kernel.bufferCount());
  const auto setLength = [&](const std::string &name,
                             const std::vector<Number> &shape, uint32_t bytes) {
    SizeExpression product{Kind::Number, 1};
    for (size_t i = 0; i < shape.size(); ++i)
      product = i ? SizeExpression{Kind::Multiply,
                                   0,
                                   {},
                                   {std::move(product), shape[i].expression}}
                  : shape[i].expression;
    result.buffers[buffer(kernel, name)] = {std::move(product), bytes};
  };
  const auto bytes = [](tensor::TensorDType type) {
    return uint32_t(tensor::elementBytes(type));
  };
  const auto &program = cases.front().program;
  for (const auto &input : inputs)
    setLength(input.name, input.shape, bytes(input.dtype));
  for (size_t i = 0; i < shapes.size(); ++i)
    setLength(outputs[i], shapes[i],
              bytes(program.values()[program.results()[i]].dtype));
  for (const auto &p : kernel.parameters)
    result.parameters.push_back(parameters.at(p.name).expression);
  return result;
}
equality::GeneralCase
KernelSpecification::generalCase(const kernel::Kernel &kernel) const {
  equality::GeneralCase result;
  for (const auto &c : cases)
    result.programs.push_back(&c.program);
  result.launches = family(kernel);
  const auto expressions = [](const std::vector<Number> &shape) {
    equality::GeneralCase::Shape result;
    for (const auto &n : shape)
      result.push_back(n.expression);
    return result;
  };
  for (const auto &argument : cases.front().program.arguments()) {
    const auto input =
        std::find_if(inputs.begin(), inputs.end(),
                     [&](const auto &i) { return i.name == argument.name; });
    result.argumentShapes.push_back(expressions(input->shape));
    result.arguments.push_back(buffer(kernel, argument.name));
  }
  for (size_t i = 0; i < outputs.size(); ++i) {
    result.resultShapes.push_back(expressions(shapes[i]));
    result.results.push_back(buffer(kernel, outputs[i]));
  }
  for (const auto &p : kernel.parameters)
    result.parameters.push_back(
        p.type.isFloat()
            ? parseNumber(p.type.element, cases.front().parameters.at(p.name))
            : 0);
  result.ignoreTiny = ignoreTiny;
  return result;
}
uint32_t parseNumber(kernel::Element element, const Value &v) {
  using kernel::Element;
  if (element == Element::F32 || element == Element::F16) {
    const auto text = v.getAsString();
    if (!text)
      bad("floating-point values must be explicit hex strings");
    return parseFloatBits(*text, element == Element::F16 ? 4 : 8);
  }
  const auto n = v.getAsInteger();
  if (element == Element::I32) {
    if (!n || *n < INT32_MIN || *n > INT32_MAX)
      bad("i32 values require signed 32-bit integers");
    return uint32_t(int32_t(*n));
  }
  if (!n || *n < 0 || *n > UINT32_MAX)
    bad("u32 values require unsigned 32-bit integers");
  return uint32_t(*n);
}
} // namespace sconeml::tools
