#include "src/tensor/TensorProgramAPI.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"
#include <bit>
#include <charconv>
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
std::string bits(uint32_t v) {
  std::string s = "0x00000000";
  constexpr char digits[] = "0123456789abcdef";
  for (int i = 0; i < 8; ++i)
    s[9 - i] = digits[(v >> (i * 4)) & 15];
  return s;
}
uint32_t parseBits(llvm::StringRef s) {
  if (s.size() != 10 || !s.starts_with("0x"))
    bad("f32 values require 0x followed by eight hex digits");
  uint32_t v = 0;
  auto r = std::from_chars(s.data() + 2, s.data() + s.size(), v, 16);
  if (r.ec != std::errc{} || r.ptr != s.data() + s.size())
    bad("invalid f32 bit string");
  return v;
}
struct Input {
  bool f32;
  std::vector<ShapedTensorArgumentSpec> specs;
  std::vector<std::vector<float>> floats;
  std::vector<std::vector<int32_t>> ints;
};
Input decode(const std::string &text) {
  auto value = llvm::json::parse(text);
  if (!value)
    bad(llvm::toString(value.takeError()));
  auto *root = value->getAsObject();
  if (!root)
    bad("input JSON must be an object");
  fields(*root, {"dtype", "arguments"});
  auto dtype = root->getString("dtype");
  if (!dtype || (*dtype != "f32" && *dtype != "i32"))
    bad("dtype must be f32 or i32");
  auto *args = root->getArray("arguments");
  if (!args || args->size() > MaxProgramInputs)
    bad("arguments must be an array of at most 1024 objects");
  Input result;
  result.f32 = *dtype == "f32";
  for (const auto &entry : *args) {
    auto *a = entry.getAsObject();
    if (!a)
      bad("each argument must be an object");
    fields(*a, {"name", "shape", "values"});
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
    result.specs.push_back({name->str(), count, std::move(dims)});
    if (result.f32) {
      std::vector<float> storage;
      storage.reserve(count);
      for (const auto &v : *values) {
        auto s = v.getAsString();
        if (!s)
          bad("f32 values must be explicit binary32 hex strings");
        storage.push_back(std::bit_cast<float>(parseBits(*s)));
      }
      result.floats.push_back(std::move(storage));
    } else {
      std::vector<int32_t> storage;
      storage.reserve(count);
      for (const auto &v : *values) {
        auto n = v.getAsInteger();
        if (!n || *n < INT32_MIN || *n > INT32_MAX)
          bad("i32 values require signed 32-bit integers");
        storage.push_back(int32_t(*n));
      }
      result.ints.push_back(std::move(storage));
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
    allocations.push_back(llvm::json::Object{{"elements", int64_t(a.elements)},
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
} // namespace
int main(int argc, char **argv) {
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
    std::string programPath, inputPath, dumpPath,
        backend = "cpu", kernel = "auto", optimization = "both";
    bool inspect = false, optFlag = false;
    std::set<std::string> seen;
    for (int i = 1; i < argc; ++i) {
      std::string arg = argv[i];
      if (arg == "--help") {
        llvm::outs()
            << "usage: sconeml --program SOURCE --inputs JSON [--backend "
               "cpu|metal|resident|optimized] [--kernel "
               "auto|baseline|tiled|blocked|fast] "
               "[--optimizations none|fuse|reuse|both] [--explain] "
               "[--dump-plan PATH]\nUse --capabilities to inspect device "
               "availability.\nf32 JSON values use exact 0xXXXXXXXX bit "
               "strings; i32 values use signed integers.\n";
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
    stage = "input";
    auto source = readFile(programPath, 1024 * 1024);
    auto input = decode(readFile(inputPath, 64 * 1024 * 1024));
    if ((options.kernel == MatmulKernel::Tiled16 ||
         options.kernel == MatmulKernel::Blocked) &&
        (!input.f32 || options.backend == TensorProgramBackend::CPU))
      bad(kernel + " kernel requires an explicit f32 Metal backend");
    stage = "frontend";
    auto p = prepareTensorProgram(
        source, input.specs, input.f32 ? TensorDType::F32 : TensorDType::I32);
    llvm::json::Object output{{"version", TensorProgramVersion},
                              {"dtype", input.f32 ? "f32" : "i32"},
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
    auto add = [&](const auto &all, auto element) {
      for (const auto &r : all) {
        llvm::json::Array values;
        for (auto x : r.values)
          values.push_back(element(x));
        results.push_back(llvm::json::Object{{"shape", shapeJSON(r.shape)},
                                             {"values", std::move(values)}});
      }
    };
    if (input.f32) {
      std::vector<ShapedTensorF32Argument> args;
      for (size_t i = 0; i < input.specs.size(); ++i)
        args.push_back(
            {input.specs[i].name, input.floats[i], input.specs[i].shape});
      add(executeTensorProgramResultsF32(p, args, options, &statistics),
          [](float x) { return bits(std::bit_cast<uint32_t>(x)); });
    } else {
      std::vector<ShapedTensorArgument> args;
      for (size_t i = 0; i < input.specs.size(); ++i)
        args.push_back(
            {input.specs[i].name, input.ints[i], input.specs[i].shape});
      add(executeTensorProgramResultsI32(p, args, options, &statistics),
          [](int32_t x) { return int64_t(x); });
    }
    // One result is given directly, several in a list.
    if (results.size() == 1)
      for (auto &field : *results[0].getAsObject())
        output[field.first] = std::move(field.second);
    else
      output["results"] = std::move(results);
    output["statistics"] = statsJSON(statistics);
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
