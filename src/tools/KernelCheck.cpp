#include "src/tools/KernelCheck.h"
#include "src/equality/KernelEquality.h"
#include "src/kernel/KernelRuntime.h"
#include "src/kernel/KernelVerifier.h"
#include "src/tensor/TensorProgramAPI.h"
#include "src/tools/KernelSpecification.h"
#include "src/tools/ToolInput.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include <algorithm>
#include <charconv>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string_view>
namespace sconeml::tools {
namespace {
using namespace kernel;
using llvm::json::Array;
using llvm::json::Object;
constexpr const char *Usage =
    "usage: sconeml check KERNEL [--spec JSON] [--timeout MS]\n"
    "       sconeml check KERNEL --launch JSON\n"
    "\n"
    "Proves for all launches of a kernel in its text form that it has no data\n"
    "race, no index outside its arrays, no read of undefined shared memory "
    "and\n"
    "no endless loop. This runs the program z3. KERNEL and JSON are files, or "
    "-\n"
    "for the standard input. The result is one JSON object: whether the "
    "kernel\n"
    "is \"accepted\", the verdict for each of the \"properties\", and\n"
    "\"diagnostics\" with a code, a message and places. An error has the\n"
    "\"launch\" on which it occurs.\n"
    "\n"
    "--spec JSON    also proves that the kernel computes the results of a "
    "tensor\n"
    "               program for all contents of its buffers, at some sizes\n"
    "--launch JSON  proves nothing, but runs the kernel on this launch, "
    "checks\n"
    "               it, and prints the contents of its output buffers\n"
    "--timeout MS   limits each question to the solver, 5000 by default\n"
    "\n"
    "Exit status: 0 accepted, 3 not accepted, 2 wrong arguments, 1 no answer,\n"
    "for example without z3. Only 0 and 3 print JSON.\n";

// Names that other programs may rely on.
const char *name(KernelError::Code code) {
  switch (code) {
  case KernelError::Code::Syntax:
    return "syntax";
  case KernelError::Code::Name:
    return "name";
  case KernelError::Code::Type:
    return "type";
  case KernelError::Code::Limit:
    return "limit";
  case KernelError::Code::Barrier:
    return "barrier";
  case KernelError::Code::Requirement:
    return "requirement";
  }
  throw std::logic_error("unknown code");
}
struct Names {
  const char *code, *open; // and what an open question begins with
};
Names name(KernelProperty property) {
  switch (property) {
  case KernelProperty::Races:
    return {"race", "cannot exclude a data race: "};
  case KernelProperty::Bounds:
    return {"outer-index", "cannot exclude an outer index: "};
  case KernelProperty::Reads:
    return {"undefined-read", "cannot exclude an undefined read: "};
  case KernelProperty::Loops:
    return {"endless-loop", "cannot exclude "};
  }
  throw std::logic_error("unknown property");
}
const char *name(Verdict verdict) {
  return verdict == Verdict::Proven    ? "proven"
         : verdict == Verdict::Refuted ? "refuted"
                                       : "unproven";
}

Object placeJSON(const Place &place) {
  Object o{{"line", int64_t(place.line)}, {"column", int64_t(place.column)}};
  if (!place.label.empty())
    o["source"] = llvm::json::fixUTF8(place.label);
  return o;
}
Array placesJSON(const std::vector<Place> &places) {
  Array a;
  for (const auto &place : places)
    a.push_back(placeJSON(place));
  return a;
}
Array numbers(const std::array<uint32_t, 3> &p) {
  return Array{int64_t(p[0]), int64_t(p[1]), int64_t(p[2])};
}
llvm::json::Value component(Element element, uint32_t bits) {
  switch (element) {
  case Element::F32:
    return floatBits(bits, 8);
  case Element::F16:
    return floatBits(bits, 4);
  case Element::I32:
    return int64_t(int32_t(bits));
  default:
    return int64_t(bits);
  }
}
llvm::json::Value elementJSON(Type type, std::span<const uint32_t> bits) {
  if (type.width == 1)
    return component(type.element, bits[0]);
  Array a;
  for (auto b : bits)
    a.push_back(component(type.element, b));
  return a;
}
uint32_t parseComponent(Element element, const llvm::json::Value &v) {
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
std::vector<uint32_t> parseElement(Type type, const llvm::json::Value &v) {
  if (type.width == 1)
    return {parseComponent(type.element, v)};
  const auto *a = v.getAsArray();
  if (!a || a->size() != type.width)
    bad("a vector requires a list of " + std::to_string(type.width) +
        " values");
  std::vector<uint32_t> result;
  for (const auto &x : *a)
    result.push_back(parseComponent(type.element, x));
  return result;
}

Object launchJSON(const Kernel &kernel, const KernelCounterexample &x) {
  Object parameters, buffers;
  for (size_t i = 0; i < x.parameters.size(); ++i)
    parameters[kernel.parameters[i].name] =
        component(kernel.parameters[i].type.element, x.parameters[i]);
  for (size_t i = 0; i < x.lengths.size(); ++i) {
    const auto type = kernel.arrays[i].type;
    std::map<uint32_t, std::vector<uint32_t>> elements;
    for (const auto &c : x.contents)
      if (c.buffer == i && c.index < x.lengths[i])
        elements.try_emplace(c.index, type.width).first->second[c.component] =
            c.bits;
    Object buffer{{"length", int64_t(x.lengths[i])}}, values;
    for (const auto &[index, bits] : elements)
      values[std::to_string(index)] = elementJSON(type, bits);
    if (!values.empty())
      buffer["values"] = std::move(values);
    buffers[kernel.arrays[i].name] = std::move(buffer);
  }
  return Object{{"groups", numbers(x.groups)},
                {"parameters", std::move(parameters)},
                {"buffers", std::move(buffers)}};
}
uint32_t parseIndex(llvm::StringRef text, uint32_t length) {
  uint32_t index = 0;
  const auto r = std::from_chars(text.begin(), text.end(), index);
  if (r.ec != std::errc{} || r.ptr != text.end() || index >= length)
    bad("no element " + text.str() + " in a buffer of " +
        std::to_string(length));
  return index;
}
// A launch in the form of launchJSON. The values of a buffer may also be a
// list of all of them, which then needs no length.
struct Launch {
  std::array<uint32_t, 3> groups{};
  std::vector<uint32_t> parameters;
  std::vector<std::vector<std::byte>> buffers;
};
Launch parseLaunch(const Kernel &kernel, const std::string &text) {
  constexpr uint64_t MaxBytes = uint64_t(1) << 28;
  const auto json = parseJSON(text);
  const auto *root = json.getAsObject();
  if (!root)
    bad("a launch must be an object");
  onlyFields(*root, {"groups", "parameters", "buffers"});
  Launch launch;
  const auto *groups = root->getArray("groups");
  if (!groups || groups->size() != 3)
    bad("groups must be a list of three numbers");
  for (size_t axis = 0; axis < 3; ++axis)
    launch.groups[axis] = parseComponent(Element::U32, (*groups)[axis]);
  static const Object None;
  const auto entries = [&](const char *field) -> const Object & {
    const auto *value = root->get(field);
    if (value && !value->getAsObject())
      bad(std::string(field) + " must be an object");
    return value ? *value->getAsObject() : None;
  };
  const auto &parameters = entries("parameters"), &buffers = entries("buffers");
  const auto count = kernel.bufferCount();
  for (const auto &p : kernel.parameters) {
    const auto *value = parameters.get(p.name);
    if (!value)
      bad("the launch has no parameter " + p.name);
    launch.parameters.push_back(parseComponent(p.type.element, *value));
  }
  if (parameters.size() != kernel.parameters.size())
    bad("the launch has parameters that the kernel does not have");
  uint64_t total = 0;
  for (size_t i = 0; i < count; ++i) {
    const auto &array = kernel.arrays[i];
    const auto *buffer = buffers.getObject(array.name);
    if (!buffer)
      bad("the launch has no buffer " + array.name);
    onlyFields(*buffer, {"length", "values"});
    const auto *values = buffer->get("values"), *size = buffer->get("length");
    const auto *list = values ? values->getAsArray() : nullptr;
    const auto *some = values ? values->getAsObject() : nullptr;
    if (values && !list && !some)
      bad("values must be a list, or an object with indices as names");
    if (!size && !list)
      bad("buffer " + array.name + " needs a length");
    const auto length =
        size ? parseComponent(Element::U32, *size) : uint32_t(list->size());
    if (list && list->size() != length)
      bad("buffer " + array.name + " has another length than its values");
    total += uint64_t(length) * array.type.bytes();
    if (total > MaxBytes)
      bad("the buffers of a launch have at most 256 MiB");
    auto &data = launch.buffers.emplace_back(length * array.type.bytes());
    const auto put = [&](size_t index, const llvm::json::Value &value) {
      const auto bits = parseElement(array.type, value);
      const auto bytes = array.type.componentBytes();
      for (size_t c = 0; c < bits.size(); ++c)
        std::memcpy(&data[index * array.type.bytes() + c * bytes], &bits[c],
                    bytes);
    };
    if (list)
      for (size_t k = 0; k < list->size(); ++k)
        put(k, (*list)[k]);
    if (some)
      for (const auto &entry : *some)
        put(parseIndex(entry.first, length), entry.second);
  }
  if (buffers.size() != count)
    bad("the launch has buffers that the kernel does not have");
  return launch;
}

Object faultJSON(const char *code, const KernelFault::Details &d) {
  return Object{{"code", code},
                {"message", d.message},
                {"places", placesJSON(d.places)},
                {"thread", numbers(d.thread)},
                {"group", numbers(d.group)}};
}
// Runs a launch once for each property, so that every error is found that a
// proof found on it, and adds the results to the output.
bool run(const Kernel &kernel, const Launch &launch, Object &output) {
  Array diagnostics;
  std::vector<std::unique_ptr<runtime::DeviceBuffer>> storage;
  const auto attempt = [&](InterpreterOptions options) {
    storage.clear();
    std::vector<runtime::DeviceBuffer *> buffers;
    for (const auto &data : launch.buffers) {
      storage.push_back(std::make_unique<runtime::DeviceBuffer>(data.size()));
      storage.back()->write(0, data);
      buffers.push_back(storage.back().get());
    }
    try {
      runKernelCPU(kernel, {buffers, launch.parameters, launch.groups},
                   options);
      return true;
    } catch (const KernelRace &e) {
      diagnostics.push_back(faultJSON("race", e.details));
    } catch (const KernelIndexError &e) {
      diagnostics.push_back(faultJSON("outer-index", e.details));
    } catch (const KernelUndefinedRead &e) {
      diagnostics.push_back(faultJSON("undefined-read", e.details));
    } catch (const KernelEndlessLoop &e) {
      diagnostics.push_back(faultJSON("endless-loop", e.details));
    } catch (const KernelInactiveLane &e) {
      if (diagnostics.empty())
        diagnostics.push_back(faultJSON("inactive-lane", e.details));
    } catch (const KernelLoopLimit &e) {
      if (diagnostics.empty())
        diagnostics.push_back(faultJSON("loop-limit", e.details));
    }
    return false;
  };
  InterpreterOptions none{.reportRaces = false, .reportUndefined = false};
  auto loops = none;
  loops.reportEndless = true;
  bool passed = attempt(loops);
  // The others may find an error before the loop that never ends.
  if (!passed)
    none.steps = 50000;
  auto races = none, bounds = none, reads = none;
  races.reportRaces = bounds.reportBounds = reads.reportUndefined = true;
  for (const auto &options : {races, bounds, reads})
    passed &= attempt(options);
  if (passed) {
    Object buffers;
    for (size_t i = 0; i < storage.size(); ++i) {
      const auto &array = kernel.arrays[i];
      if (array.space != Space::Output)
        continue;
      const auto data = storage[i]->contents();
      const auto bytes = array.type.componentBytes();
      Array values;
      for (size_t at = 0; at < data.size(); at += array.type.bytes()) {
        std::vector<uint32_t> bits(array.type.width);
        for (size_t c = 0; c < bits.size(); ++c)
          std::memcpy(&bits[c], &data[at + c * bytes], bytes);
        values.push_back(elementJSON(array.type, bits));
      }
      buffers[array.name] = Object{{"length", int64_t(values.size())},
                                   {"values", std::move(values)}};
    }
    output["buffers"] = std::move(buffers);
  }
  output["passed"] = passed;
  output["diagnostics"] = std::move(diagnostics);
  return passed;
}
// What keeps the kernel from being launched as the specification says.
std::string mismatch(const Kernel &kernel, const KernelSpecification &s) {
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
  for (const auto &name : s.inputs)
    if (auto problem = look(name, Space::Input); !problem.empty())
      return problem;
  for (const auto &name : s.outputs)
    if (auto problem = look(name, Space::Output); !problem.empty())
      return problem;
  for (size_t i = 0; i < kernel.bufferCount(); ++i)
    if (!buffers.contains(kernel.arrays[i].name))
      return "the specification has no buffer " + kernel.arrays[i].name;
  const auto &given = s.cases.front().parameters;
  for (const auto &p : kernel.parameters)
    if (!given.contains(p.name))
      return "the specification has no parameter " + p.name;
  for (const auto &[name, _] : given)
    if (std::none_of(kernel.parameters.begin(), kernel.parameters.end(),
                     [&](const auto &p) { return p.name == name; }))
      return "the kernel has no parameter " + name;
  return {};
}
equality::EqualityCase caseOf(const Kernel &kernel,
                              const KernelSpecification &s,
                              const KernelSpecification::Case &c) {
  equality::EqualityCase result{c.program};
  for (size_t axis = 0; axis < 3; ++axis)
    result.groups[axis] =
        uint32_t(s.countsThreads ? (c.extent[axis] + kernel.group[axis] - 1) /
                                       kernel.group[axis]
                                 : c.extent[axis]);
  for (const auto &p : kernel.parameters)
    result.parameters.push_back(
        parseComponent(p.type.element, c.parameters.at(p.name)));
  const auto buffer = [&](const std::string &name) {
    size_t i = 0;
    while (kernel.arrays[i].name != name)
      ++i;
    return i;
  };
  for (const auto &argument : c.program.arguments())
    result.arguments.push_back(buffer(argument.name));
  for (const auto &name : s.outputs)
    result.results.push_back(buffer(name));
  return result;
}
// Adds the verdict of each case, and one diagnostic of each kind.
Verdict proveResults(const Kernel &kernel, const KernelSpecification &s,
                     uint32_t timeoutMs, Object &output, Array &diagnostics) {
  if (auto problem = mismatch(kernel, s); !problem.empty()) {
    diagnostics.push_back(Object{{"code", "signature"},
                                 {"verdict", "refuted"},
                                 {"message", std::move(problem)},
                                 {"places", Array{}}});
    return Verdict::Refuted;
  }
  // A kernel of which much stays open would keep the solver busy for long.
  constexpr size_t MaxOpen = 4;
  Array cases;
  Verdict all = Verdict::Proven;
  std::set<std::pair<std::string, Verdict>> known;
  size_t open = 0;
  for (const auto &c : s.cases) {
    const auto launch = caseOf(kernel, s, c);
    const auto result = equality::verifyKernelResult(
        kernel, launch,
        {.timeoutMs = open < MaxOpen ? timeoutMs : 0,
         .ignoreTiny = s.ignoreTiny});
    Object sizes;
    for (const auto &[name, value] : c.sizes)
      sizes[name] = value;
    cases.push_back(
        Object{{"sizes", Object(sizes)}, {"verdict", name(result.verdict)}});
    if (result.verdict == Verdict::Proven)
      continue;
    const bool refuted = result.verdict == Verdict::Refuted;
    open += !refuted;
    if (all != Verdict::Refuted)
      all = result.verdict;
    const auto *code =
        refuted && !result.difference ? "unsupported-size" : "wrong-result";
    if (!known.emplace(code, result.verdict).second)
      continue;
    Object o{{"code", code},
             {"verdict", name(result.verdict)},
             {"message", llvm::json::fixUTF8(result.message)},
             {"places", placesJSON(result.places)},
             {"sizes", std::move(sizes)}};
    if (const auto &d = result.difference) {
      const auto &value = c.program.values()[c.program.results()[d->result]];
      const auto type = value.dtype == tensor::TensorDType::F32 ? Element::F32
                        : value.dtype == tensor::TensorDType::F16
                            ? Element::F16
                            : Element::I32;
      Array position;
      auto rest = int64_t(d->index);
      auto stride = int64_t(tensor::tensorProgramElements(value.shape));
      for (auto extent : value.shape) {
        stride /= extent;
        position.push_back(rest / stride);
        rest %= stride;
      }
      o["element"] = Object{{"buffer", s.outputs[d->result]},
                            {"index", int64_t(d->index)},
                            {"position", std::move(position)},
                            {"expected", component(type, d->expected)},
                            {"actual", component(type, d->actual)}};
      o["launch"] = launchJSON(kernel, d->launch);
    }
    diagnostics.push_back(std::move(o));
  }
  output["cases"] = std::move(cases);
  return all;
}
bool prove(const Kernel &kernel, uint32_t timeoutMs,
           const KernelSpecification *specification, Object &output) {
  const auto result = verifyKernel(kernel, timeoutMs);
  output["accepted"] = result.proven();
  output["properties"] = Object{{"races", name(result.races)},
                                {"bounds", name(result.bounds)},
                                {"reads", name(result.reads)},
                                {"loops", name(result.loops)}};
  Array diagnostics;
  for (const auto &finding : result.findings) {
    const auto [code, open] = name(finding.property);
    Object o{{"code", code},
             {"verdict", finding.refutation ? "refuted" : "unproven"},
             {"message",
              finding.refutation ? finding.message : open + finding.message},
             {"places", placesJSON(finding.places)}};
    if (const auto &r = finding.refutation) {
      o["thread"] = numbers(r->thread);
      o["group"] = numbers(r->group);
      o["launch"] = launchJSON(kernel, r->launch);
    }
    diagnostics.push_back(std::move(o));
  }
  if (specification) {
    const auto verdict =
        proveResults(kernel, *specification, timeoutMs, output, diagnostics);
    (*output.getObject("properties"))["results"] = name(verdict);
    output["accepted"] = result.proven() && verdict == Verdict::Proven;
  }
  output["diagnostics"] = std::move(diagnostics);
  return *output.getBoolean("accepted");
}
} // namespace

int kernelCheck(std::span<char *const> arguments, llvm::raw_ostream &out) {
  std::string kernelPath, launchPath, specificationPath;
  uint32_t timeoutMs = 5000;
  std::set<std::string_view> seen;
  for (size_t i = 0; i < arguments.size(); ++i) {
    const std::string_view arg = arguments[i];
    if (arg == "--help") {
      out << Usage;
      return 0;
    }
    if (arg == "-" || !arg.starts_with("-")) {
      if (!kernelPath.empty())
        bad("one kernel at a time (use --help)");
      kernelPath = arg;
      continue;
    }
    if (!seen.insert(arg).second)
      bad("duplicate option: " + std::string(arg));
    if (arg != "--timeout" && arg != "--launch" && arg != "--spec")
      bad("unknown option: " + std::string(arg));
    if (++i == arguments.size())
      bad("missing value for " + std::string(arg));
    const std::string_view value = arguments[i];
    if (arg == "--launch") {
      launchPath = value;
      continue;
    }
    if (arg == "--spec") {
      specificationPath = value;
      continue;
    }
    const auto *end = value.data() + value.size();
    const auto r = std::from_chars(value.data(), end, timeoutMs);
    if (r.ec != std::errc{} || r.ptr != end || !timeoutMs)
      bad("--timeout takes a number of milliseconds");
  }
  if (kernelPath.empty())
    bad("a kernel is required (use --help)");
  if (kernelPath == "-" && (launchPath == "-" || specificationPath == "-"))
    bad("only one file can be the standard input");
  if (seen.contains("--launch") && seen.size() > 1)
    bad("--timeout and --spec are for proofs, and --launch proves nothing");
  const auto text = readFile(kernelPath, size_t(2) << 20);
  // Its errors come first, whatever the kernel is.
  std::optional<KernelSpecification> specification;
  if (!specificationPath.empty())
    specification.emplace(readFile(specificationPath, size_t(1) << 20));
  Object output{{"version", tensor::TensorProgramVersion}};
  bool ok = false;
  try {
    const auto kernel = parseKernel(text);
    output["kernel"] = kernel.name;
    ok = launchPath.empty()
             ? prove(kernel, timeoutMs,
                     specification ? &*specification : nullptr, output)
             : run(kernel,
                   parseLaunch(kernel, readFile(launchPath, size_t(1) << 28)),
                   output);
  } catch (const KernelError &e) {
    output[launchPath.empty() ? "accepted" : "passed"] = false;
    output["diagnostics"] =
        Array{Object{{"code", name(e.code)},
                     {"message", llvm::json::fixUTF8(e.message)},
                     {"places", Array{placeJSON(e.place)}}}};
  }
  out << llvm::formatv("{0:2}", llvm::json::Value(std::move(output))) << '\n';
  return ok ? 0 : 3;
}
} // namespace sconeml::tools
