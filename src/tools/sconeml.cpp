#include "src/tensor/TensorProgramSession.h"
#include "src/tools/SelfTest.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"
#include <charconv>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>
using namespace sconeml::tensor;
namespace {
[[noreturn]] void bad(const std::string &message) {
  throw std::invalid_argument(message);
}
std::string readFile(const std::string &path, size_t limit) {
  std::error_code error;
  auto size = std::filesystem::file_size(path, error);
  if (error)
    bad("cannot read " + path + ": " + error.message());
  if (size > limit)
    bad("file exceeds supported size: " + path);
  auto file = llvm::MemoryBuffer::getFile(path);
  if (!file)
    bad("cannot read " + path + ": " + file.getError().message());
  if ((*file)->getBufferSize() > limit)
    bad("file exceeds supported size: " + path);
  return (*file)->getBuffer().str();
}
void fields(const llvm::json::Object &o,
            std::initializer_list<std::string> allowed) {
  std::set<std::string> names(allowed);
  for (const auto &entry : o)
    if (!names.contains(entry.first.str()))
      bad("unknown JSON field: " + entry.first.str());
}
// Exact bits of an f32 or f16 value: 0x and all hex digits.
std::string bits(uint32_t v, TensorDType type) {
  const int digits = type == TensorDType::F16 ? 4 : 8;
  std::string s = "0x" + std::string(digits, '0');
  for (int i = 0; i < digits; ++i)
    s[digits + 1 - i] = "0123456789abcdef"[(v >> (i * 4)) & 15];
  return s;
}
uint32_t parseBits(llvm::StringRef s, TensorDType type) {
  if (s.size() != (type == TensorDType::F16 ? 6 : 10) || !s.starts_with("0x"))
    bad(type == TensorDType::F16
            ? "f16 values require 0x followed by four hex digits"
            : "f32 values require 0x followed by eight hex digits");
  uint32_t v = 0;
  auto r = std::from_chars(s.data() + 2, s.data() + s.size(), v, 16);
  if (r.ec != std::errc{} || r.ptr != s.data() + s.size())
    bad("invalid floating-point bit string");
  return v;
}
TensorDType parseType(std::optional<llvm::StringRef> name) {
  if (name && *name == "f32")
    return TensorDType::F32;
  if (name && *name == "f16")
    return TensorDType::F16;
  if (!name || *name != "i32")
    bad("dtype must be f32, f16 or i32");
  return TensorDType::I32;
}
const char *typeName(TensorDType type) {
  return type == TensorDType::F32   ? "f32"
         : type == TensorDType::F16 ? "f16"
                                    : "i32";
}
struct Input {
  TensorDType dtype;
  std::vector<ShapedTensorArgumentSpec> specs;
  std::vector<std::vector<std::byte>> values;
};
Input decode(const std::string &text) {
  auto value = llvm::json::parse(text);
  if (!value)
    bad(llvm::toString(value.takeError()));
  auto *root = value->getAsObject();
  if (!root)
    bad("input JSON must be an object");
  fields(*root, {"dtype", "arguments"});
  const auto dtype = parseType(root->getString("dtype"));
  auto *args = root->getArray("arguments");
  if (!args || args->size() > MaxProgramInputs)
    bad("arguments must be an array of at most 1024 objects");
  Input result;
  result.dtype = dtype;
  for (const auto &entry : *args) {
    auto *a = entry.getAsObject();
    if (!a)
      bad("each argument must be an object");
    fields(*a, {"name", "shape", "values", "dtype"});
    const auto type =
        a->get("dtype") ? parseType(a->getString("dtype")) : dtype;
    auto name = a->getString("name");
    auto *shape = a->getArray("shape"), *values = a->getArray("values");
    if (!name || !shape || !values)
      bad("argument requires name, shape and values");
    std::vector<int64_t> dims;
    for (const auto &d : *shape) {
      auto n = d.getAsInteger();
      if (!n)
        bad("shape extents must be integers");
      dims.push_back(*n);
    }
    auto count = tensorProgramElements(dims);
    if (values->size() != count)
      bad("argument storage count does not match shape");
    result.specs.push_back({name->str(), count, std::move(dims), {}, type});
    auto &storage = result.values.emplace_back(count * elementBytes(type));
    for (size_t i = 0; i < count; ++i) {
      const auto &v = (*values)[i];
      uint32_t word;
      if (type == TensorDType::I32) {
        auto n = v.getAsInteger();
        if (!n || *n < INT32_MIN || *n > INT32_MAX)
          bad("i32 values require signed 32-bit integers");
        word = uint32_t(int32_t(*n));
      } else {
        auto s = v.getAsString();
        if (!s)
          bad("floating-point values must be explicit hex strings");
        word = parseBits(*s, type);
      }
      std::memcpy(&storage[i * elementBytes(type)], &word, elementBytes(type));
    }
  }
  return result;
}
llvm::json::Array shapeJSON(const std::vector<int64_t> &shape) {
  llvm::json::Array a;
  for (auto d : shape)
    a.push_back(d);
  return a;
}
llvm::json::Value statsJSON(const TensorProgramRunStatistics &s) {
  if (!s.metal)
    return nullptr;
  const auto &m = *s.metal;
  llvm::json::Object o{
      {"uploadedBytes", int64_t(m.uploadedBytes)},
      {"readbackBytes", int64_t(m.readbackBytes)},
      {"commandBuffers", int64_t(m.commandBuffers)},
      {"dispatches", int64_t(m.dispatches)},
      {"allocationCountersComplete", s.allocationCountersComplete}};
  o["bufferAllocations"] = s.allocationCountersComplete
                               ? llvm::json::Value(int64_t(m.bufferAllocations))
                               : llvm::json::Value(nullptr);
  o["allocatedBytes"] = s.allocationCountersComplete
                            ? llvm::json::Value(int64_t(m.allocatedBytes))
                            : llvm::json::Value(nullptr);
  o["constantUploadBytes"] =
      s.constantUploadBytes ? llvm::json::Value(int64_t(*s.constantUploadBytes))
                            : llvm::json::Value(nullptr);
  o["zeroInitializations"] =
      s.zeroInitializations ? llvm::json::Value(int64_t(*s.zeroInitializations))
                            : llvm::json::Value(nullptr);
  return o;
}
llvm::json::Object explain(const TensorProgram &p,
                           TensorProgramRunOptions options) {
  llvm::json::Object o{
      {"graph", p.dump()},
  };
  if (p.results().size() == 1)
    o["resultShape"] = shapeJSON(p.values()[p.result()].shape);
  else {
    llvm::json::Array shapes;
    for (auto id : p.results())
      shapes.push_back(shapeJSON(p.values()[id].shape));
    o["resultShapes"] = std::move(shapes);
  }
  if (options.backend == TensorProgramBackend::CPU)
    return o;
  if (options.backend == TensorProgramBackend::MetalMaterialized) {
    o["needsMetal"] = validateTensorProgramGPU(p, options.kernel);
    return o;
  }
  auto plan = planTensorProgramResident(p, options.kernel);
  if (options.backend == TensorProgramBackend::MetalOptimized)
    plan = optimizeTensorProgramResident(plan, options.optimizations);
  o["needsMetal"] = plan.needsMetal();
  o["requestedBytes"] = int64_t(plan.requestedBytes());
  llvm::json::Array buffers, allocations, steps, fusions;
  for (size_t i = 0; i < plan.buffers().size(); ++i) {
    const auto &b = plan.buffers()[i];
    llvm::json::Object v{{"id", int64_t(i)},
                         {"elements", int64_t(b.elements)},
                         {"needed", b.needed}};
    if (b.needed) {
      v["allocation"] = int64_t(plan.allocationForBuffers()[i]);
      v["firstUse"] = int64_t(b.firstUse);
      v["lastUse"] = int64_t(b.lastUse);
    }
    buffers.push_back(std::move(v));
  }
  for (const auto &a : plan.allocations())
    allocations.push_back(llvm::json::Object{{"bytes", int64_t(a.bytes)},
                                             {"hostVisible", a.hostVisible}});
  for (const auto &step : plan.steps()) {
    llvm::json::Array inputs;
    for (auto id : step.inputs)
      inputs.push_back(int64_t(id));
    steps.push_back(llvm::json::Object{
        {"kind",
         step.kind == ResidentTensorStep::Kind::Compute ? "compute" : "zero"},
        {"value", int64_t(step.value)},
        {"output", int64_t(step.output)},
        {"inputs", std::move(inputs)},
        {"sumPass", int64_t(step.sumPass)}});
    if (!step.moreOutputs.empty()) {
      llvm::json::Array more;
      for (auto id : step.moreOutputs)
        more.push_back(int64_t(id));
      steps.back().getAsObject()->insert({"moreOutputs", std::move(more)});
    }
  }
  for (const auto &f : plan.fusions()) {
    llvm::json::Array members;
    for (auto id : f.members)
      members.push_back(int64_t(id));
    fusions.push_back(llvm::json::Object{{"value", int64_t(f.value)},
                                         {"members", std::move(members)},
                                         {"expression", f.expression}});
  }
  o["buffers"] = std::move(buffers);
  o["allocations"] = std::move(allocations);
  o["steps"] = std::move(steps);
  o["fusions"] = std::move(fusions);
  return o;
}
// The device time of each step of the plan that --explain describes.
llvm::json::Object profileJSON(const TensorProgram &p,
                               TensorProgramRunOptions options,
                               std::span<const std::span<const std::byte>> in) {
  std::vector<std::unique_ptr<sconeml::runtime::DeviceBuffer>> storage;
  auto buffer = [&](size_t bytes) {
    storage.push_back(std::make_unique<sconeml::runtime::DeviceBuffer>(bytes));
    return storage.back().get();
  };
  std::vector<sconeml::runtime::DeviceBuffer *> inputs, outputs;
  for (auto bytes : in) {
    inputs.push_back(buffer(bytes.size()));
    inputs.back()->write(0, bytes);
  }
  for (auto id : p.results()) {
    const auto &n = p.values()[id];
    outputs.push_back(
        buffer(tensorProgramElements(n.shape) * elementBytes(n.dtype)));
  }
  const auto profile =
      compileTensorProgramMetal(p, options).profile(inputs, outputs);
  llvm::json::Array steps;
  for (const auto &step : profile.steps) {
    llvm::json::Array values;
    for (auto id : step.values)
      values.push_back(int64_t(id));
    steps.push_back(
        llvm::json::Object{{"operation", step.operation},
                           {"dtype", typeName(p.values()[step.value].dtype)},
                           {"shape", shapeJSON(p.values()[step.value].shape)},
                           {"values", std::move(values)},
                           {"gpuMs", step.gpuMs}});
  }
  return llvm::json::Object{{"runGpuMs", profile.runMs},
                            {"steps", std::move(steps)}};
}
} // namespace
// The tool lives in libsconeml, so that a package holds LLVM only once. This
// entry is not part of the C ABI.
extern "C" int sconeml_command_line(int argc, char **argv);
int sconeml_command_line(int argc, char **argv) {
  std::string stage = "options";
  try {
    if (argc == 2 && std::string_view(argv[1]) == "--capabilities") {
      llvm::json::Object capabilities{
          {"version", TensorProgramVersion},
          {"metalAvailable", residentTensorMetalIsAvailable()}};
      llvm::outs() << llvm::formatv("{0:2}",
                                    llvm::json::Value(std::move(capabilities)))
                   << '\n';
      return 0;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--self-test") {
      stage = "self-test";
      return sconeml::tools::selfTest(llvm::outs()) ? 0 : 1;
    }
    std::string programPath, inputPath, dumpPath,
        backend = "cpu", kernel = "auto", optimization = "both";
    bool inspect = false, optFlag = false, profile = false;
    std::set<std::string> seen;
    for (int i = 1; i < argc; ++i) {
      std::string arg = argv[i];
      if (arg == "--help") {
        llvm::outs()
            << "usage: sconeml --program SOURCE --inputs JSON [--backend "
               "cpu|metal|resident|optimized] [--kernel "
               "auto|baseline|tiled|blocked|fast] "
               "[--optimizations none|fuse|reuse|both] [--explain] "
               "[--dump-plan PATH] [--profile]\nUse --capabilities to inspect "
               "device "
               "availability, and --self-test to check the results of this "
               "machine.\nf32 JSON values use exact 0xXXXXXXXX bit "
               "strings, f16 values 0xXXXX; i32 values use signed "
               "integers.\nAn argument may have a dtype of its own.\n";
        return 0;
      }
      if (arg == "--version") {
        llvm::outs() << "SconeML " << TensorProgramVersion << '\n';
        return 0;
      }
      if (!seen.insert(arg).second)
        bad("duplicate option: " + arg);
      if (arg == "--explain") {
        inspect = true;
        continue;
      }
      if (arg == "--profile") {
        profile = true;
        continue;
      }
      if (arg != "--program" && arg != "--inputs" && arg != "--backend" &&
          arg != "--kernel" && arg != "--optimizations" && arg != "--dump-plan")
        bad("unknown option: " + arg);
      if (++i == argc)
        bad("missing value for " + arg);
      std::string value = argv[i];
      if (arg == "--program")
        programPath = value;
      else if (arg == "--inputs")
        inputPath = value;
      else if (arg == "--backend")
        backend = value;
      else if (arg == "--kernel")
        kernel = value;
      else if (arg == "--optimizations") {
        optimization = value;
        optFlag = true;
      } else
        dumpPath = value;
    }
    if (programPath.empty() || inputPath.empty())
      bad("--program and --inputs are required (use --help)");
    TensorProgramRunOptions options;
    if (backend == "cpu")
      options.backend = TensorProgramBackend::CPU;
    else if (backend == "metal")
      options.backend = TensorProgramBackend::MetalMaterialized;
    else if (backend == "resident")
      options.backend = TensorProgramBackend::MetalResident;
    else if (backend == "optimized")
      options.backend = TensorProgramBackend::MetalOptimized;
    else
      bad("unknown backend: " + backend);
    if (kernel == "baseline")
      options.kernel = MatmulKernel::Baseline;
    else if (kernel == "tiled")
      options.kernel = MatmulKernel::Tiled16;
    else if (kernel == "blocked")
      options.kernel = MatmulKernel::Blocked;
    else if (kernel == "auto")
      options.kernel = MatmulKernel::Auto;
    else if (kernel == "fast")
      options.kernel = MatmulKernel::Fast;
    else
      bad("unknown kernel: " + kernel);
    if (optimization == "none")
      options.optimizations = {false, false};
    else if (optimization == "fuse")
      options.optimizations = {true, false};
    else if (optimization == "reuse")
      options.optimizations = {false, true};
    else if (optimization != "both")
      bad("unknown optimizations: " + optimization);
    if (optFlag && options.backend != TensorProgramBackend::MetalOptimized)
      bad("--optimizations requires --backend optimized");
    if (profile && options.backend != TensorProgramBackend::MetalResident &&
        options.backend != TensorProgramBackend::MetalOptimized)
      bad("--profile requires --backend resident or optimized");
    if (profile && inspect)
      bad("--profile runs the program, and --explain does not");
    stage = "input";
    auto source = readFile(programPath, 1024 * 1024);
    auto input = decode(readFile(inputPath, 64 * 1024 * 1024));
    if ((options.kernel == MatmulKernel::Tiled16 ||
         options.kernel == MatmulKernel::Blocked) &&
        (input.dtype == TensorDType::I32 ||
         options.backend == TensorProgramBackend::CPU))
      bad(kernel + " kernel requires an explicit f32 Metal backend");
    stage = "frontend";
    auto p = prepareTensorProgram(source, input.specs, input.dtype);
    llvm::json::Object output{{"version", TensorProgramVersion},
                              {"dtype", typeName(input.dtype)},
                              {"backend", backend}};
    if (inspect || !dumpPath.empty()) {
      stage = "planning";
      auto plan = llvm::json::Value(explain(p, options));
      if (!dumpPath.empty()) {
        std::ofstream file(dumpPath);
        if (!file)
          bad("cannot write plan: " + dumpPath);
        file << llvm::formatv("{0:2}", plan).str() << '\n';
        if (!file)
          bad("failed writing plan: " + dumpPath);
      }
      if (inspect) {
        output["plan"] = std::move(plan);
        llvm::outs() << llvm::formatv("{0:2}",
                                      llvm::json::Value(std::move(output)))
                     << '\n';
        return 0;
      }
    }
    stage = "execution";
    TensorProgramRunStatistics statistics;
    llvm::json::Array results;
    std::vector<std::span<const std::byte>> inputs(input.values.begin(),
                                                   input.values.end());
    std::vector<std::vector<std::byte>> storage;
    for (auto id : p.results()) {
      const auto &n = p.values()[id];
      storage.emplace_back(tensorProgramElements(n.shape) *
                           elementBytes(n.dtype));
    }
    std::vector<std::span<std::byte>> outputs(storage.begin(), storage.end());
    executeTensorProgramBytes(p, inputs, outputs, options, &statistics);
    for (size_t r = 0; r < storage.size(); ++r) {
      const auto &n = p.values()[p.results()[r]];
      const auto size = elementBytes(n.dtype);
      llvm::json::Array values;
      for (size_t i = 0; i < storage[r].size(); i += size) {
        uint32_t word = 0;
        std::memcpy(&word, &storage[r][i], size);
        if (n.dtype == TensorDType::I32)
          values.push_back(int64_t(int32_t(word)));
        else
          values.push_back(bits(word, n.dtype));
      }
      llvm::json::Object result{{"shape", shapeJSON(n.shape)},
                                {"values", std::move(values)}};
      // The type of the program, unless the result says otherwise.
      if (n.dtype != input.dtype)
        result["dtype"] = typeName(n.dtype);
      results.push_back(std::move(result));
    }
    // One result is given directly, several in a list.
    if (results.size() == 1)
      for (auto &field : *results[0].getAsObject())
        output[field.first] = std::move(field.second);
    else
      output["results"] = std::move(results);
    output["statistics"] = statsJSON(statistics);
    if (profile)
      output["profile"] = profileJSON(p, options, inputs);
    llvm::outs() << llvm::formatv("{0:2}", llvm::json::Value(std::move(output)))
                 << '\n';
    return 0;
  } catch (const std::invalid_argument &error) {
    llvm::errs() << "sconeml: " << stage << ": " << error.what() << '\n';
    return 2;
  } catch (const std::exception &error) {
    llvm::errs() << "sconeml: " << stage << ": " << error.what() << '\n';
    return 1;
  }
}
