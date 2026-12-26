#include "src/tools/KernelCheck.h"
#include "src/equality/GeneralEquality.h"
#include "src/equality/KernelEquality.h"
#include "src/kernel/KernelRuntime.h"
#include "src/kernel/KernelVerifier.h"
#include "src/tensor/TensorProgramAPI.h"
#include "src/tools/KernelMutants.h"
#include "src/tools/KernelSpecification.h"
#include "src/tools/ToolInput.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/SHA256.h"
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
    R"(usage: sconeml check KERNEL [--spec JSON] [OPTIONS]
       sconeml check KERNEL --launch JSON

Proves for all launches of a kernel in its text form that it has no data
race, no index outside its arrays, no read of undefined shared memory and
no endless loop. This runs the program z3. KERNEL and JSON are files, or -
for the standard input. The result is one JSON object: whether the kernel
is "accepted", the verdict for each of the "properties", and
"diagnostics" with a code, a message and places. An error has the
"launch" on which it occurs.

--spec JSON         also proves that the kernel computes the results of a
                    tensor program for all contents of its buffers, at some
                    sizes or at all that it must support
--spec-digest HEX   accepts nothing if the specification has another SHA-256
                    digest
--mutations N       also makes up to N small changes to the kernel, and
                    accepts nothing if the specification overlooks an error
--certificate JSON  an earlier answer, which must be about the same files, and
                    proves again all that it claims
--timeout MS        limits each question to the solver, 5000 by default
--launch JSON       proves nothing, but runs the kernel on this launch, checks
                    it, and prints the contents of its output buffers

Exit status: 0 accepted, 3 not accepted, 2 wrong arguments, 1 no answer,
for example without z3. Only 0 and 3 print JSON.
)";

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
  case KernelProperty::Lanes:
    return {"inactive-lane", "cannot exclude an inactive lane: "};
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
std::vector<uint32_t> parseElement(Type type, const llvm::json::Value &v) {
  if (type.width == 1)
    return {parseNumber(type.element, v)};
  const auto *a = v.getAsArray();
  if (!a || a->size() != type.width)
    bad("a vector requires a list of " + std::to_string(type.width) +
        " values");
  std::vector<uint32_t> result;
  for (const auto &x : *a)
    result.push_back(parseNumber(type.element, x));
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
    launch.groups[axis] = parseNumber(Element::U32, (*groups)[axis]);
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
    launch.parameters.push_back(parseNumber(p.type.element, *value));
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
        size ? parseNumber(Element::U32, *size) : uint32_t(list->size());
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
// Everything that a proof is about.
struct Question {
  const std::string &text;
  const Kernel &kernel;
  const KernelSpecification *specification;
  std::string specificationText;
  std::optional<llvm::json::Value> certificate;
  std::string lock; // the digest that the specification must have, or empty
  size_t mutations;
  uint32_t timeoutMs;
};
std::string digest(const std::string &text) {
  llvm::SHA256 hash;
  hash.update(text);
  return llvm::toHex(hash.final(), true);
}
Object sizesJSON(const KernelSpecification::Sizes &sizes) {
  Object o;
  for (const auto &[name, value] : sizes)
    o[name] = value;
  return o;
}
Object refutation(const char *code, std::string message) {
  return Object{{"code", code},
                {"verdict", "refuted"},
                {"message", llvm::json::fixUTF8(message)},
                {"places", Array{}}};
}
// Adds the element that is wrong and the launch.
void addDifference(Object &o, const Kernel &kernel,
                   const KernelSpecification &s,
                   const KernelSpecification::Case &c,
                   const equality::EqualityResult::Difference &d) {
  const auto &value = c.program.values()[c.program.results()[d.result]];
  const auto type = value.dtype == tensor::TensorDType::F32   ? Element::F32
                    : value.dtype == tensor::TensorDType::F16 ? Element::F16
                                                              : Element::I32;
  Array position;
  auto rest = int64_t(d.index);
  auto stride = int64_t(tensor::tensorProgramElements(value.shape));
  for (auto extent : value.shape) {
    stride /= extent;
    position.push_back(rest / stride);
    rest %= stride;
  }
  o["element"] = Object{{"buffer", s.results()[d.result]},
                        {"index", int64_t(d.index)},
                        {"position", std::move(position)},
                        {"expected", component(type, d.expected)},
                        {"actual", component(type, d.actual)}};
  o["launch"] = launchJSON(kernel, d.launch);
}
// Adds the verdict of each case, and one diagnostic of each kind.
Verdict proveCases(const Question &q,
                   const std::vector<KernelSpecification::Case> &all,
                   Object &output, Array &diagnostics) {
  const auto &s = *q.specification;
  // A kernel of which much stays open would keep the solver busy for long.
  constexpr size_t MaxOpen = 4;
  Array cases;
  Verdict verdict = Verdict::Proven;
  std::set<std::pair<std::string, Verdict>> known;
  size_t open = 0;
  for (const auto &c : all) {
    const auto result = equality::verifyKernelResult(
        q.kernel, s.launch(q.kernel, c),
        {.timeoutMs = open < MaxOpen ? q.timeoutMs : 0,
         .ignoreTiny = s.ignoreTiny});
    Object entry{{"sizes", sizesJSON(c.sizes)},
                 {"verdict", name(result.verdict)}};
    if (c.sampled)
      entry["sampled"] = true;
    cases.push_back(std::move(entry));
    if (result.verdict == Verdict::Proven)
      continue;
    const bool refuted = result.verdict == Verdict::Refuted;
    open += !refuted;
    if (verdict != Verdict::Refuted)
      verdict = result.verdict;
    const auto *code =
        refuted && !result.difference ? "unsupported-size" : "wrong-result";
    if (!known.emplace(code, result.verdict).second)
      continue;
    Object o{{"code", code},
             {"verdict", name(result.verdict)},
             {"message", llvm::json::fixUTF8(result.message)},
             {"places", placesJSON(result.places)},
             {"sizes", sizesJSON(c.sizes)}};
    if (result.difference)
      addDifference(o, q.kernel, s, c, *result.difference);
    diagnostics.push_back(std::move(o));
  }
  output["cases"] = std::move(cases);
  return verdict;
}
Verdict proveSupport(const Question &q, Array &diagnostics) {
  const auto result = verifyKernelLaunches(
      q.kernel, q.specification->family(q.kernel), q.timeoutMs);
  if (result.verdict != Verdict::Proven) {
    Object o{{"code", "unsupported-size"},
             {"verdict", name(result.verdict)},
             {"message", llvm::json::fixUTF8(result.message)},
             {"places", placesJSON(result.places)}};
    if (result.verdict == Verdict::Refuted)
      o["sizes"] = sizesJSON(result.sizes);
    diagnostics.push_back(std::move(o));
  }
  return result.verdict;
}
// Whether the results are right for all sizes that are supported.
Verdict proveGeneral(const Question &q, Array &diagnostics) {
  const auto result = equality::verifyGeneralResult(
      q.kernel, q.specification->generalCase(q.kernel), q.timeoutMs);
  if (result.proven)
    return Verdict::Proven;
  diagnostics.push_back(Object{{"code", "general-result"},
                               {"verdict", name(Verdict::Unproven)},
                               {"message", llvm::json::fixUTF8(result.message)},
                               {"places", placesJSON(result.places)}});
  return Verdict::Unproven;
}
// What a certificate, an earlier answer to the same question, does not fit.
std::string objection(const Question &q) {
  const auto *o = q.certificate->getAsObject();
  const auto *digests = o ? o->getObject("digests") : nullptr;
  if (!digests || !o->getObject("properties"))
    return "this is not an answer of sconeml check";
  if (o->getBoolean("accepted") != true)
    return "the certificate does not say that the kernel is accepted";
  if (digests->getString("kernel") != llvm::StringRef(digest(q.text)))
    return "the certificate is about another kernel";
  const auto specification = digests->getString("specification");
  if (specification.has_value() != bool(q.specification))
    return q.specification ? "the certificate has no specification"
                           : "the certificate has a specification";
  if (specification &&
      *specification != llvm::StringRef(digest(q.specificationText)))
    return "the certificate is about another specification";
  return {};
}
// The cases of the certificate that are not among these.
void addClaims(const Question &q,
               std::vector<KernelSpecification::Case> &cases) {
  const auto *claims = q.certificate->getAsObject()->getArray("cases");
  if (!claims)
    return;
  std::set<KernelSpecification::Sizes> known;
  for (const auto &c : cases)
    known.insert(c.sizes);
  for (const auto &claim : *claims) {
    const auto *o = claim.getAsObject();
    const auto *sizes = o ? o->getObject("sizes") : nullptr;
    KernelSpecification::Sizes at;
    if (sizes)
      for (const auto &entry : *sizes)
        if (const auto n = entry.second.getAsInteger())
          at[entry.first.str()] = *n;
    if (!sizes || at.size() != sizes->size())
      bad("a case of the certificate has no sizes");
    if (!known.insert(at).second)
      continue;
    cases.push_back(q.specification->at(at));
    cases.back().sampled = true;
  }
}
void checkSpecification(const Question &q, bool &accepted, Object &output,
                        Array &diagnostics) {
  auto &properties = *output.getObject("properties");
  const auto &s = *q.specification;
  if (auto problem = s.mismatch(q.kernel); !problem.empty()) {
    diagnostics.push_back(refutation("signature", problem));
    properties["results"] = name(Verdict::Refuted);
    accepted = false;
    return;
  }
  auto supported = Verdict::Proven;
  if (!s.supports.empty()) {
    supported = proveSupport(q, diagnostics);
    properties["supports"] = name(supported);
    accepted &= supported == Verdict::Proven;
  }
  // Which other sizes are tried depends on the kernel, so that it cannot treat
  // them in a special way.
  llvm::SHA256 hash;
  hash.update(q.text);
  hash.update(llvm::StringRef("\0", 1));
  hash.update(q.specificationText);
  std::array<uint32_t, 3> seeds;
  const auto bytes = hash.final();
  std::memcpy(seeds.data(), bytes.data(), sizeof seeds);
  auto cases = s.cases;
  auto literals = literalsOf(q.kernel, Element::U32);
  literals.merge(literalsOf(q.kernel, Element::I32));
  if (supported != Verdict::Refuted)
    for (auto &c : s.sample(seeds[0], 10, literals))
      cases.push_back(std::move(c));
  const auto own = cases.size();
  if (q.certificate)
    addClaims(q, cases);
  const auto verdict = proveCases(q, cases, output, diagnostics);
  properties["results"] = name(verdict);
  accepted &= verdict == Verdict::Proven;
  if (s.general) {
    // This proof assumes all others.
    const auto all =
        accepted ? proveGeneral(q, diagnostics) : Verdict::Unproven;
    properties["general"] = name(all);
    accepted &= all == Verdict::Proven;
  }

  auto count = q.mutations;
  if (!count && q.certificate)
    if (const auto *claimed =
            q.certificate->getAsObject()->getObject("mutations"))
      count = size_t(std::clamp<int64_t>(
          claimed->getInteger("tried").value_or(0), 0, 10000));
  if (!count || !accepted)
    return;
  // More cases in a certificate do not make a specification better.
  cases.erase(cases.begin() + std::ptrdiff_t(own), cases.end());
  const auto report =
      tryMutants(q.text, s, cases, {seeds[1], seeds[2]}, count, q.timeoutMs);
  output["mutations"] = Object{{"tried", int64_t(report.tried)},
                               {"rejected", int64_t(report.rejected)},
                               {"equal", int64_t(report.equal)},
                               {"weak", int64_t(report.weak.size())}};
  accepted = report.weak.empty();
  constexpr size_t MaxShown = 3;
  for (size_t i = 0; i < std::min(MaxShown, report.weak.size()); ++i) {
    const auto &w = report.weak[i];
    auto o = refutation("weak-specification",
                        "the specification accepts a wrong kernel, in which " +
                            w.mutation.change + ": " + w.result.message);
    o["places"] = Array{placeJSON(w.mutation.place)};
    o["sizes"] = sizesJSON(w.wrong.sizes);
    o["mutant"] = llvm::json::fixUTF8(w.mutation.text);
    addDifference(o, w.kernel, s, w.wrong, *w.result.difference);
    diagnostics.push_back(std::move(o));
  }
}
bool prove(const Question &q, Object &output) {
  Array diagnostics;
  Object digests{{"kernel", digest(q.text)}};
  if (q.specification)
    digests["specification"] = digest(q.specificationText);
  output["digests"] = std::move(digests);
  // Proofs about something else would only confuse.
  if (!q.lock.empty() && q.lock != digest(q.specificationText))
    diagnostics.push_back(
        refutation("changed-specification",
                   "the specification does not have the digest " + q.lock));
  if (q.certificate)
    if (auto problem = objection(q); !problem.empty())
      diagnostics.push_back(refutation("certificate", problem));
  if (!diagnostics.empty()) {
    output["accepted"] = false;
    output["diagnostics"] = std::move(diagnostics);
    return false;
  }
  const auto result = verifyKernel(q.kernel, q.timeoutMs);
  output["properties"] = Object{{"races", name(result.races)},
                                {"bounds", name(result.bounds)},
                                {"reads", name(result.reads)},
                                {"loops", name(result.loops)},
                                {"lanes", name(result.lanes)}};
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
      o["launch"] = launchJSON(q.kernel, r->launch);
    }
    diagnostics.push_back(std::move(o));
  }
  bool accepted = result.proven();
  if (q.specification)
    checkSpecification(q, accepted, output, diagnostics);
  output["accepted"] = accepted;
  output["diagnostics"] = std::move(diagnostics);
  return accepted;
}
} // namespace

int kernelCheck(std::span<char *const> arguments, llvm::raw_ostream &out) {
  std::map<std::string_view, std::string> options;
  std::string kernelPath;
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
    if (options.contains(arg))
      bad("duplicate option: " + std::string(arg));
    static const std::set<std::string_view> Known{
        "--spec",    "--spec-digest", "--mutations",
        "--timeout", "--certificate", "--launch"};
    if (!Known.contains(arg))
      bad("unknown option: " + std::string(arg));
    if (++i == arguments.size())
      bad("missing value for " + std::string(arg));
    options[arg] = arguments[i];
  }
  const auto given = [&](std::string_view option) {
    return options.contains(option);
  };
  const auto number = [&](std::string_view option, uint32_t otherwise,
                          const char *what) {
    if (!given(option))
      return otherwise;
    const auto &text = options[option];
    const auto *end = text.data() + text.size();
    uint32_t value = 0;
    const auto r = std::from_chars(text.data(), end, value);
    if (r.ec != std::errc{} || r.ptr != end || !value)
      bad(std::string(option) + " takes a number of " + what);
    return value;
  };
  const auto timeoutMs = number("--timeout", 5000, "milliseconds");
  const auto mutations = number("--mutations", 0, "changes");
  if (kernelPath.empty())
    bad("a kernel is required (use --help)");
  size_t inputs = kernelPath == "-";
  for (const auto *option : {"--spec", "--certificate", "--launch"})
    inputs += given(option) && options[option] == "-";
  if (inputs > 1)
    bad("only one file can be the standard input");
  if (given("--launch") && options.size() > 1)
    bad("the other options are for proofs, and --launch proves nothing");
  if (!given("--spec") && (given("--spec-digest") || given("--mutations")))
    bad("--spec-digest and --mutations need a --spec");
  const auto lock =
      given("--spec-digest") ? options["--spec-digest"] : std::string{};
  if (given("--spec-digest") &&
      (lock.size() != 64 ||
       lock.find_first_not_of("0123456789abcdef") != std::string::npos))
    bad("--spec-digest takes a SHA-256 digest of 64 lowercase hex digits");
  const auto text = readFile(kernelPath, size_t(2) << 20);
  // Errors of the specification come first, whatever the kernel is.
  std::string specificationText;
  std::optional<KernelSpecification> specification;
  if (given("--spec")) {
    specificationText = readFile(options["--spec"], size_t(1) << 20);
    specification.emplace(specificationText);
  }
  std::optional<llvm::json::Value> certificate;
  if (given("--certificate"))
    certificate =
        parseJSON(readFile(options["--certificate"], size_t(1) << 24));
  const bool isLaunch = given("--launch");
  Object output{{"version", tensor::TensorProgramVersion}};
  bool ok = false;
  try {
    const auto kernel = parseKernel(text);
    output["kernel"] = kernel.name;
    ok = isLaunch
             ? run(kernel,
                   parseLaunch(kernel,
                               readFile(options["--launch"], size_t(1) << 28)),
                   output)
             : prove({text, kernel, specification ? &*specification : nullptr,
                      specificationText, std::move(certificate), lock,
                      mutations, timeoutMs},
                     output);
  } catch (const KernelError &e) {
    output[isLaunch ? "passed" : "accepted"] = false;
    output["diagnostics"] =
        Array{Object{{"code", name(e.code)},
                     {"message", llvm::json::fixUTF8(e.message)},
                     {"places", Array{placeJSON(e.place)}}}};
  }
  out << llvm::formatv("{0:2}", llvm::json::Value(std::move(output))) << '\n';
  return ok ? 0 : 3;
}
} // namespace sconeml::tools
