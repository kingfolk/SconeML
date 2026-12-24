#include "src/runtime/Tuner.h"
#include "src/tensor/TensorProgramSession.h"
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
using namespace sconeml::tensor;
namespace runtime = sconeml::runtime;
void require(bool value, const char *message) {
  if (!value)
    throw std::runtime_error(message);
}
template <class F> void rejects(F f) {
  try {
    f();
  } catch (const std::exception &) {
    return;
  }
  throw std::runtime_error("invalid session request accepted");
}
int main(int argc, char **argv) {
  try {
    bool strict = argc == 2 && std::string_view(argv[1]) == "--require-metal";
    require(argc == 1 || strict, "session contracts [--require-metal]");
    std::array<ShapedTensorArgumentSpec, 1> scalar{{{"a", 4, {4}}}};
    auto identity =
        compileTensorProgramMetal(prepareTensorProgram("a", scalar));
    require(identity.compilationStatistics().events == MetalCompilationEvents{},
            "identity compiles no resources");
    std::vector<float> special{
        std::bit_cast<float>(1u), std::bit_cast<float>(0x80000000u),
        std::bit_cast<float>(0x7fc12345u), std::bit_cast<float>(0xff800000u)};
    std::array<ShapedTensorF32Argument, 1> specialArgs{{{"a", special, {4}}}};
    auto copied = identity.executeF32(specialArgs);
    for (size_t i = 0; i < special.size(); ++i)
      require(std::bit_cast<uint32_t>(copied.values[i]) ==
                  std::bit_cast<uint32_t>(special[i]),
              "identity bits preserved");
    std::array<ShapedTensorArgumentSpec, 2> emptySpecs{
        {{"a", 0, {2, 0}}, {"b", 0, {0, 3}}}};
    auto zeros = compileTensorProgramMetal(
        prepareTensorProgram("matmul(a,b)", emptySpecs));
    std::vector<float> empty;
    std::array<ShapedTensorF32Argument, 2> emptyArgs{
        {{"b", empty, {0, 3}}, {"a", empty, {2, 0}}}};
    require(zeros.executeF32(emptyArgs).values == std::vector<float>(6, 0),
            "K=0 host session identity");
    auto emptySum = compileTensorProgramMetal(prepareTensorProgram(
        "sum(a)", std::array<ShapedTensorArgumentSpec, 1>{{{"a", 0, {0}}}}));
    require(emptySum.executeF32(std::array<ShapedTensorF32Argument, 1>{
                                    {{"a", empty, {0}}}})
                    .values == std::vector<float>{0},
            "empty sum positive zero");
    auto constant = compileTensorProgramMetal(prepareTensorProgram("-0.0", {}));
    require(std::bit_cast<uint32_t>(constant.executeF32({}).values[0]) ==
                0x80000000u,
            "constant identity bits");
    auto emptyMap = compileTensorProgramMetal(prepareTensorProgram(
        "a+1", std::array<ShapedTensorArgumentSpec, 1>{{{"a", 0, {0}}}}));
    require(emptyMap
                .executeF32(
                    std::array<ShapedTensorF32Argument, 1>{{{"a", empty, {0}}}})
                .values.empty(),
            "empty map session");
    auto moved = std::move(identity);
    TensorProgramResidentStatistics stats;
    stats.metal.dispatches = 99;
    rejects([&] { identity.executeF32(specialArgs, &stats); });
    require(stats.metal.dispatches == 0, "moved session clears stats");
    rejects([&] { identity.compilationStatistics(); });
    moved = std::move(zeros);
    require(moved.executeF32(emptyArgs).values == std::vector<float>(6, 0),
            "move assignment replaces owner");
    auto p = prepareTensorProgram("a*a", scalar);
    for (auto backend :
         {TensorProgramBackend::CPU, TensorProgramBackend::MetalMaterialized,
          static_cast<TensorProgramBackend>(99)})
      rejects([&] { compileTensorProgramMetal(p, {backend}); });
    TensorProgramMetalCompilationStatistics failed;
    failed.events.pipelineCreations = 99;
    rejects([&] {
      compileTensorProgramMetal(
          p,
          {TensorProgramBackend::MetalResident, static_cast<MatmulKernel>(99)},
          &failed);
    });
    require(failed.events == MetalCompilationEvents{},
            "compile failure stats clear");
    require(compileTensorProgramMetal(
                prepareTensorProgram("a", scalar),
                {TensorProgramBackend::MetalResident, MatmulKernel::Measured})
                    .compilationStatistics()
                    .events == MetalCompilationEvents{},
            "measured host identity");
    bool available = residentTensorMetalIsAvailable();
#ifdef SCONEML_EXPECT_RESIDENT_STUB
    require(!available, "explicit session stub");
#endif
    if (!available) {
      require(!strict, "real Metal session required");
      rejects([&] { compileTensorProgramMetal(p); });
      auto strictUnused = prepareTensorProgram("let y=a*a in a", scalar);
      rejects([&] { compileTensorProgramMetal(strictUnused); });
      std::cout << "Session host identities, moves, options and explicit "
                   "no-device failures passed; SKIP real Metal\n";
      return 0;
    }
    std::array<ShapedTensorArgumentSpec, 3> specs{
        {{"x", 6, {2, 3}}, {"w", 12, {3, 4}}, {"b", 4, {4}}}};
    const auto program =
        prepareTensorProgram("let y=matmul(x,w)+b in sum(y+b,axis=1)", specs);
    std::vector<float> x(6), w{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12},
        bias{1, 2, 3, 4};
    std::array<ShapedTensorF32Argument, 3> args{
        {{"b", bias, {4}}, {"w", w, {3, 4}}, {"x", x, {2, 3}}}};
    size_t executions = 0;
    // The process shares the queue that its first session creates.
    uint64_t queues = 1;
    for (auto backend : {TensorProgramBackend::MetalResident,
                         TensorProgramBackend::MetalOptimized})
      for (auto kernel : {MatmulKernel::Baseline, MatmulKernel::Tiled16,
                          MatmulKernel::Blocked, MatmulKernel::Auto}) {
        // The compiler and source graph die before execution of this owner.
        auto session = [&] {
          auto local = program;
          return compileTensorProgramMetal(local, {backend, kernel});
        }();
        const auto initial = session.compilationStatistics();
        // The two additions of a resident program have equal kernels.
        // The sum of an optimized one computes both.
        const bool resident = backend == TensorProgramBackend::MetalResident;
        const uint64_t pipelines = resident ? 3 : 2,
                       dispatches = resident ? 4 : 2;
        require(initial.events ==
                    MetalCompilationEvents{pipelines, pipelines,
                                           std::exchange(queues, 0)},
                "creation records actual pipeline/queue calls");
        require(session.options().backend == backend &&
                    session.options().kernel == kernel,
                "policy fixed in owner");
        ShapedTensorF32Result saved;
        for (int iteration = 0; iteration < 40; ++iteration) {
          std::fill(x.begin(), x.end(), float(iteration));
          auto result = session.executeF32(args, &stats);
          ++executions;
          require(result.values ==
                      std::vector<float>(2, float(78 * iteration + 20)),
                  "changed input independent session result");
          require(stats.compilation == MetalCompilationEvents{},
                  "repeat execution must not compile or create queues");
          require(
              stats.metal.dispatches == dispatches &&
                  stats.metal.commandBuffers == 1 &&
                  stats.metal.uploadedBytes == 88 &&
                  stats.metal.readbackBytes == 8 &&
                  stats.metal.retainedBufferBytes ==
                      session.plan().requestedBytes() &&
                  stats.metal.bufferAllocations ==
                      (iteration ? 0 : session.plan().allocations().size()) &&
                  stats.metal.allocatedBytes ==
                      (iteration ? 0 : session.plan().requestedBytes()),
              "only the first call allocates; warm calls retain buffers");
          if (iteration == 0)
            saved = result;
        }
        require(saved.values == std::vector<float>{20, 20},
                "results remain independent");
        require(session.compilationStatistics().events == initial.events,
                "creation counters immutable");
        auto bad = args;
        bad[0].shape = {1, 4};
        stats.compilation.pipelineCreations = 99;
        stats.metal.bufferAllocations = 99;
        rejects([&] { session.executeF32(bad, &stats); });
        require(stats.compilation == MetalCompilationEvents{} &&
                    stats.metal.bufferAllocations == 0,
                "rejection before resources and clear stats");
        require(session.executeF32(args).values == std::vector<float>(2, 3062),
                "valid call after rejection");
        rejects([&] { session.executeI32({}); });
        auto another = std::move(session);
        rejects([&] { session.executeF32(args); });
        require(another.executeF32(args).values == std::vector<float>(2, 3062),
                "move retains pipelines");
      }
    // Limits are inclusive and apply to the complete allocation set. Policies
    // below it allocate per call, with identical results.
    const auto bytes = planTensorProgramResident(program).requestedBytes();
    for (size_t limit : {size_t(0), bytes - 1, bytes}) {
      TensorProgramRunOptions bounded{TensorProgramBackend::MetalResident};
      bounded.maxRetainedBufferBytes = limit;
      auto session = compileTensorProgramMetal(program, bounded);
      std::fill(x.begin(), x.end(), 1.0f);
      for (int i = 0; i < 3; ++i) {
        require(session.executeF32(args, &stats).values ==
                    std::vector<float>(2, 98),
                "bounded retention result");
        bool retained = limit == bytes;
        require(stats.metal.retainedBufferBytes == (retained ? bytes : 0) &&
                    (stats.metal.bufferAllocations == 0) == (retained && i),
                "retention limit controls allocation");
      }
      // Raw signature-ordered bits; rejected sizes keep the owner usable.
      std::array<std::span<const std::byte>, 3> raw{
          std::as_bytes(std::span(x)), std::as_bytes(std::span(w)),
          std::as_bytes(std::span(bias))};
      std::vector<float> direct(2, -1);
      auto out = std::as_writable_bytes(std::span(direct));
      session.executeBytes(raw, out, &stats);
      require(direct == std::vector<float>(2, 98), "direct byte execution");
      rejects([&] { session.executeBytes(raw, out.first(4)); });
      rejects([&] { session.executeBytes(std::span(raw).first(2), out); });
      std::swap(raw[0], raw[1]);
      rejects([&] { session.executeBytes(raw, out); });
      require(direct == std::vector<float>(2, 98),
              "rejection preserves output");
    }
    // Measured selection: each shape is measured once in the process.
    const std::array<ShapedTensorArgumentSpec, 3> batched{
        {{"a", 2 * 70 * 9, {2, 70, 9}},
         {"b", 9 * 33, {9, 33}},
         {"c", 33 * 3, {33, 3}}}};
    const auto twoShapes =
        prepareTensorProgram("matmul(matmul(a,b),c)", batched);
    std::vector<std::vector<float>> operands;
    for (const auto &spec : batched)
      for (auto &values = operands.emplace_back();
           values.size() < spec.elementCount;)
        values.push_back(float(int(values.size() * 7919 % 1000) - 500) / 16);
    std::vector<ShapedTensorF32Argument> batchedArgs;
    for (size_t i = 0; i < batched.size(); ++i)
      batchedArgs.push_back({batched[i].name, operands[i], batched[i].shape});
    const auto expected =
        compileTensorProgramMetal(twoShapes).executeF32(batchedArgs).values;
    auto variants = [](const TensorProgramMetalSession &session) {
      std::vector<MatmulVariant> found;
      for (const auto &stage : session.plan().shaders().stages)
        if (const auto *matmul = std::get_if<MatmulMetalProgram>(&stage))
          found.push_back(matmul->variant);
      return found;
    };
    std::vector<MatmulVariant> chosen;
    for (auto backend : {TensorProgramBackend::MetalResident,
                         TensorProgramBackend::MetalOptimized}) {
      TensorProgramMetalCompilationStatistics creation;
      const auto session = compileTensorProgramMetal(
          twoShapes, {backend, MatmulKernel::Measured}, &creation);
      const bool first = chosen.empty();
      if (first)
        chosen = variants(session);
      require(chosen.size() == 2 && variants(session) == chosen,
              "measured kernels are remembered");
      require((creation.events.pipelineCreations > 2) == first,
              "one measurement of each shape");
      require(session.executeF32(batchedArgs, &stats).values == expected &&
                  stats.compilation == MetalCompilationEvents{},
              "measured kernels compute equal bits");
    }
    const auto tuning =
        (std::filesystem::temp_directory_path() /
         ("sconeml-session-tuning-" + std::to_string(std::random_device{}())))
            .string();
    std::ofstream(tuning) << "sconeml-tuning 1\n"
                          << runtime::deviceName() << "\tmatmul-1 2 70 9 33\t"
                          << "1x1\n"
                          << runtime::deviceName() << "\tmatmul-1 2 70 33 3\t"
                          << "tiled16\n";
    require(runtime::loadTuning(tuning), "tuning file");
    std::filesystem::remove(tuning);
    const auto loaded = compileTensorProgramMetal(
        twoShapes,
        {TensorProgramBackend::MetalOptimized, MatmulKernel::Measured});
    require(variants(loaded) ==
                    std::vector<MatmulVariant>{{MatmulKernel::Blocked, {1, 1}},
                                               {MatmulKernel::Tiled16}} &&
                loaded.compilationStatistics().events.pipelineCreations == 2 &&
                loaded.executeF32(batchedArgs).values == expected,
            "loaded kernels are used without measuring");
    auto noMatmul = compileTensorProgramMetal(
        prepareTensorProgram("a+1", scalar),
        {TensorProgramBackend::MetalResident, MatmulKernel::Measured});
    require(noMatmul.compilationStatistics().events.pipelineCreations == 1,
            "nothing to measure");
    // One-shot control uses the same instrumented native creation sites.
    auto plan = planTensorProgramResident(program);
    for (int i = 0; i < 2; ++i) {
      executeTensorProgramF32ResidentGPU(plan, args, &stats);
      require(stats.compilation == MetalCompilationEvents{3, 3, 0},
              "one-shot control must observe real compilation");
    }
    std::vector<float> longValues(514, 1);
    std::array<ShapedTensorF32Argument, 1> longArgs{
        {{"a", longValues, {2, 257}}}};
    auto reduction = compileTensorProgramMetal(prepareTensorProgram(
        "sum(a,axis=1)",
        std::array<ShapedTensorArgumentSpec, 1>{{{"a", 514, {2, 257}}}}));
    require(reduction.compilationStatistics().events ==
                MetalCompilationEvents{1, 1, 0},
            "multi-pass sum compiles once per stage");
    require(reduction.executeF32(longArgs, &stats).values ==
                    std::vector<float>{257, 257} &&
                stats.metal.dispatches == 2 &&
                stats.compilation == MetalCompilationEvents{},
            "multi-pass cached reduction");
    auto zeroProducer = compileTensorProgramMetal(
        prepareTensorProgram("sum(matmul(a,b)+1,axis=1)", emptySpecs));
    require(zeroProducer.executeF32(emptyArgs, &stats).values ==
                    std::vector<float>{3, 3} &&
                stats.zeroInitializations == 1,
            "zero producers initialized per execution");
    require(zeroProducer.executeF32(emptyArgs, &stats).values ==
                    std::vector<float>{3, 3} &&
                stats.zeroInitializations == 1 &&
                stats.metal.bufferAllocations == 0,
            "retained zero producers are initialized again");
    std::array<ShapedTensorArgumentSpec, 1> integers{{{"a", 2, {2}}}};
    auto integer = compileTensorProgramMetal(
        prepareTensorProgram("sum(a+1)", integers, TensorDType::I32));
    std::vector<int32_t> iv{INT32_MAX, 1};
    std::array<ShapedTensorArgument, 1> ia{{{"a", iv, {2}}}};
    require(integer.executeI32(ia).values ==
                std::vector<int32_t>{INT32_MIN + 2},
            "i32 session wrap");
    auto unused = compileTensorProgramMetal(
        prepareTensorProgram("let y=a*a in a", scalar));
    require(unused.executeF32(specialArgs, &stats).values.size() == 4 &&
                stats.metal.dispatches == 1 && stats.metal.readbackBytes == 0,
            "strict unused work with direct host result");
    std::cout << "Metal sessions: " << executions
              << " repeated executions, zero warm library/pipeline/queue "
                 "creation; one-shot controls and ownership passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
