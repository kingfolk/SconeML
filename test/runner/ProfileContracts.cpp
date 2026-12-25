// Device times of the steps of a program: which nodes and labels each step
// has, that measuring computes the same results, and that times have the right
// order of magnitude with both ways to take them.
#include "src/tensor/TensorProgramResidentMetal.h"
#include "src/tensor/TensorProgramSession.h"
#include <algorithm>
#include <cstring>
#include <functional>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
using namespace sconeml::tensor;
using sconeml::runtime::DeviceBuffer;
namespace {
using Shape = std::vector<int64_t>;
using Labels = std::vector<std::string>;
void require(bool ok, const std::string &message) {
  if (!ok)
    throw std::runtime_error(message);
}
template <class F> void rejects(F f, const std::string &message) {
  try {
    f();
  } catch (const std::exception &) {
    return;
  }
  throw std::runtime_error("accepted: " + message);
}
ShapedTensorArgumentSpec argument(const char *name, Shape shape) {
  const auto count = tensorProgramElements(shape);
  return {name, count, std::move(shape), {}, {}};
}
// Buffers of a program with small random inputs.
struct Bound {
  std::vector<std::unique_ptr<DeviceBuffer>> storage;
  std::vector<DeviceBuffer *> inputs, outputs, others;
  explicit Bound(const TensorProgram &p) {
    auto buffer = [&](size_t bytes) {
      storage.push_back(std::make_unique<DeviceBuffer>(bytes));
      return storage.back().get();
    };
    std::mt19937 random(7);
    for (const auto &spec : p.arguments()) {
      std::vector<float> values(spec.elementCount);
      for (auto &x : values)
        x = float(random() % 2001) / 1000 - 1;
      inputs.push_back(buffer(values.size() * 4));
      inputs.back()->write(0, std::as_bytes(std::span(values)));
    }
    for (auto *results : {&outputs, &others})
      for (auto id : p.results())
        results->push_back(
            buffer(tensorProgramElements(p.values()[id].shape) * 4));
  }
  static std::vector<std::byte> bytes(const DeviceBuffer &b) {
    std::vector<std::byte> values(b.size());
    b.read(0, values);
    return values;
  }
};
Labels labels(const TensorProgramBuilder &b, size_t node) {
  const auto p = b.build(node);
  const auto &label = p.values()[node].label;
  return label ? Labels{*label} : Labels{};
}
void labelledNodes() {
  const std::vector specs{argument("x", {4, 4}), argument("w", {4, 4})};
  TensorProgramBuilder b(specs);
  const auto plain = b.unary(TensorOp::Exponential, 0);
  b.label("product");
  const auto product = b.binary(TensorOp::Matmul, 0, 1);
  b.label("loss");
  const auto loss = b.sum(b.binary(TensorOp::Multiply, product, plain));
  b.label("backward");
  const size_t wrt[] = {1, 0};
  const auto gradients = b.gradients(loss, wrt);
  const auto after = b.negate(loss);
  require(labels(b, plain).empty() && labels(b, 0).empty() &&
              labels(b, product) == Labels{"product"} &&
              labels(b, loss) == Labels{"loss"} &&
              labels(b, after) == Labels{"backward"},
          "labels of new nodes");
  require(labels(b, gradients[0]) == Labels{"product (gradient)"},
          "a gradient has the label of its node");
  const auto program = b.build(gradients[0]);
  for (size_t id = loss + 1; id <= std::max(gradients[0], gradients[1]); ++id) {
    const auto &label = program.values()[id].label;
    require(label && (*label == "product (gradient)" ||
                      *label == "loss (gradient)" || *label == "backward"),
            "labels of all gradient nodes");
  }
  rejects([&] { b.gradients(product, wrt); }, "gradient of a matrix");
  require(labels(b, b.negate(loss)) == Labels{"backward"},
          "a rejected gradient keeps the label");
  const size_t inner[] = {product};
  const auto through = b.gradients(loss, inner);
  require(labels(b, through[0]) == Labels{"loss (gradient)"} &&
              labels(b, b.negate(loss)) == Labels{"backward"},
          "a gradient that ends at a labelled node keeps the label");
  b.label("");
  require(labels(b, b.negate(loss)).empty(), "an empty label ends it");
  // Gradients beyond the limit of nodes leave everything as it was.
  TensorProgramBuilder full(std::vector{argument("x", {})});
  full.label("chain");
  size_t x = 0;
  for (size_t i = 0; i < MaxProgramNodes - 10; ++i)
    x = full.unary(TensorOp::HyperbolicTangent, x);
  full.label("after");
  const size_t input[] = {0};
  rejects([&] { full.gradients(x, input); }, "too many nodes");
  require(labels(full, full.negate(x)) == Labels{"after"},
          "failed gradients keep the label");
}
void hostOnly() {
  TensorProgramBuilder b(std::vector{argument("x", {3})});
  const auto program = b.build(0);
  const auto session = compileTensorProgramMetal(program);
  Bound bound(program);
  const auto profile = session.profile(bound.inputs, bound.outputs);
  require(profile.steps.empty() && profile.runMs == 0 &&
              Bound::bytes(*bound.inputs[0]) == Bound::bytes(*bound.outputs[0]),
          "a program without device work has no steps");
  rejects([&] { session.profile(bound.inputs, bound.outputs, 0); },
          "a profile without runs");
  rejects([&] { session.profile({}, bound.outputs); }, "missing inputs");
  rejects([&] { session.profile(bound.inputs, bound.inputs); },
          "an input as output");
}
// Every step names what it computes, and nothing is left out or repeated.
void checkSteps(const TensorProgramMetalSession &session,
                const TensorProgramProfile &profile, const std::string &name) {
  const auto &plan = session.plan();
  const auto &nodes = plan.program().values();
  require(profile.steps.size() == plan.steps().size() && profile.runMs > 0,
          name + ": number of steps");
  std::map<size_t, size_t> seen; // node to step
  for (size_t i = 0; i < profile.steps.size(); ++i) {
    const auto &step = profile.steps[i];
    const auto &planned = plan.steps()[i];
    require(step.gpuMs > 0 && step.value == planned.value &&
                std::is_sorted(step.values.begin(), step.values.end()) &&
                std::binary_search(step.values.begin(), step.values.end(),
                                   step.value),
            name + ": step");
    Labels expected;
    for (auto id : step.values) {
      const auto [at, added] = seen.emplace(id, i);
      require(added || (planned.sumPass &&
                        profile.steps[at->second].value == step.value),
              name + ": a node in two steps");
      if (nodes[id].label && std::find(expected.begin(), expected.end(),
                                       *nodes[id].label) == expected.end())
        expected.push_back(*nodes[id].label);
    }
    require(step.labels == expected, name + ": labels of a step");
  }
  // Views may be read through the buffers of their operands.
  std::vector<bool> used(nodes.size());
  for (auto id : plan.program().results())
    used[id] = true;
  for (size_t id = nodes.size(); id-- > 0;) {
    const auto op = nodes[id].op;
    if (!used[id])
      continue;
    for (auto operand : nodes[id].operands)
      used[operand] = true;
    if (elementwiseOperation(op) || op == TensorOp::Matmul ||
        op == TensorOp::Sum || op == TensorOp::ReduceMaximum ||
        op == TensorOp::Gather || op == TensorOp::Concatenate)
      require(seen.contains(id) || !tensorProgramElements(nodes[id].shape),
              name + ": node " + std::to_string(id) + " in no step");
  }
}
struct Case {
  std::string name;
  std::vector<ShapedTensorArgumentSpec> inputs;
  std::function<std::vector<size_t>(TensorProgramBuilder &)> build;
};
std::vector<Case> cases() {
  return {
      {"layer",
       {argument("x", {8, 32}), argument("w", {32, 16}), argument("b", {16})},
       [](auto &b) {
         b.label("product");
         const auto product = b.binary(TensorOp::Matmul, 0, 1);
         b.label("bias");
         const auto sum = b.binary(TensorOp::Add, product, 2);
         b.label("activation");
         const auto y = b.unary(TensorOp::HyperbolicTangent, sum);
         b.label("");
         // Some results need no step: an input, a constant and a repetition.
         return std::vector{y, b.maximum(y, 1), size_t{2},
                            b.constantBits(0x40000000), y};
       }},
      // Several passes, an extremum, movement and views.
      {"shapes",
       {argument("x", {40, 5000})},
       [](auto &b) {
         b.label("long");
         const auto long_ = b.sum(b.binary(TensorOp::Multiply, 0, 0), 1);
         b.label("whole");
         const auto whole = b.sum(0);
         b.label("moved");
         const auto turned = b.transpose(0);
         const auto part = b.slice(turned, 0, 10, 50);
         const size_t parts[] = {part, part};
         const auto twice = b.concatenate(parts, 1);
         return std::vector{long_, whole,
                            b.gather(twice, b.constantBits(0x3f800000), 0)};
       }},
      // Independent maps that share operands become one dispatch.
      {"joined",
       {argument("x", {1000}), argument("y", {1000})},
       [](auto &b) {
         b.label("first");
         const auto first =
             b.unary(TensorOp::Exponential, b.binary(TensorOp::Add, 0, 1));
         b.label("second");
         const auto second = b.binary(TensorOp::Subtract, 0, 1);
         return std::vector{first, second};
       }},
      // The zero matrix of an empty product is an operand of a map.
      {"zero",
       {argument("x", {6, 0}), argument("y", {0, 5}), argument("z", {6, 5})},
       [](auto &b) {
         b.label("empty");
         const auto product = b.binary(TensorOp::Matmul, 0, 1);
         b.label("map");
         return std::vector{b.binary(TensorOp::Add, product, 2), product};
       }},
      {"training",
       {argument("x", {16, 24}), argument("w", {24, 24}),
        argument("v", {24, 24})},
       [](auto &b) {
         b.label("first");
         const auto hidden = b.unary(TensorOp::HyperbolicTangent,
                                     b.binary(TensorOp::Matmul, 0, 1));
         b.label("second");
         const auto y = b.binary(TensorOp::Matmul, hidden, 2);
         b.label("loss");
         const auto loss = b.sum(b.binary(TensorOp::Multiply, y, y));
         const size_t weights[] = {1, 2};
         auto results = b.gradients(loss, weights);
         results.push_back(loss);
         return results;
       }}};
}
void profiles() {
  bool zero = false, passes = false, several = false, gradient = false;
  for (const auto &c : cases())
    for (auto backend : {TensorProgramBackend::MetalResident,
                         TensorProgramBackend::MetalOptimized}) {
      TensorProgramBuilder b(c.inputs);
      const auto results = c.build(b);
      const auto program = b.build(results);
      const auto session = compileTensorProgramMetal(program, {backend});
      const auto name =
          c.name +
          (backend == TensorProgramBackend::MetalOptimized ? " optimized" : "");
      Bound bound(program);
      session.launch(bound.inputs, bound.outputs);
      const auto profile = session.profile(bound.inputs, bound.others, 2);
      checkSteps(session, profile, name);
      const auto native = detail::compileResidentTensorMetal(
          std::make_shared<const TensorProgramResidentPlan>(session.plan()));
      Bound separate(program);
      const auto times =
          native->profile(separate.inputs, separate.outputs, 1, false);
      require(times.run > 0 && times.steps.size() == profile.steps.size() &&
                  *std::min_element(times.steps.begin(), times.steps.end()) > 0,
              name + ": steps in commands of their own");
      for (size_t i = 0; i < results.size(); ++i) {
        const auto expected = Bound::bytes(*bound.outputs[i]);
        require(Bound::bytes(*bound.others[i]) == expected &&
                    Bound::bytes(*separate.outputs[i]) == expected,
                name + ": a measured run has other results");
      }
      // The session goes on as before.
      session.launch(bound.inputs, bound.others);
      require(Bound::bytes(*bound.others[0]) == Bound::bytes(*bound.outputs[0]),
              name + ": a later run has other results");
      for (const auto &step : profile.steps) {
        zero |= step.operation == "zero" && step.labels == Labels{"empty"};
        passes |= step.operation == "sum" && step.labels == Labels{"whole"} &&
                  &step != &profile.steps[0] &&
                  (&step)[-1].labels == step.labels;
        several |=
            step.operation == "map" && step.labels == Labels{"first", "second"};
        gradient |= step.operation == "matmul" &&
                    step.labels == Labels{"second (gradient)"};
      }
    }
  require(zero && passes && several && gradient,
          "zero fills, passes, joined maps and gradients occur");
}
// More steps than one buffer of times holds. They have one pipeline.
void manySteps() {
  TensorProgramBuilder b(std::vector{argument("x", {4})});
  size_t x = 0;
  for (size_t i = 0; i < 2100; ++i)
    x = b.binary(TensorOp::Subtract, x, 0);
  const auto program = b.build(x);
  const auto session = compileTensorProgramMetal(program);
  Bound bound(program);
  session.launch(bound.inputs, bound.outputs);
  checkSteps(session, session.profile(bound.inputs, bound.others, 1), "many");
  require(Bound::bytes(*bound.outputs[0]) == Bound::bytes(*bound.others[0]),
          "many: results");
}
// Only the order of magnitude: a wrong unit or a mixed up step would show. The
// product is long, so that what a device adds to a short step does not matter.
void magnitudes() {
  TensorProgramBuilder b(
      std::vector{argument("x", {1536, 1536}), argument("y", {16})});
  const auto small = b.unary(TensorOp::Exponential, 1);
  const auto big = b.binary(TensorOp::Matmul, 0, 0);
  const auto program = b.build(std::vector{small, big});
  const auto session = compileTensorProgramMetal(program);
  const auto native = detail::compileResidentTensorMetal(
      std::make_shared<const TensorProgramResidentPlan>(session.plan()));
  Bound bound(program);
  for (bool sample : {true, false}) {
    const auto times = native->profile(bound.inputs, bound.outputs, 5, sample);
    require(times.steps.size() == 2, "two steps");
    const auto text =
        "steps of " + std::to_string(times.steps[0]) + " and " +
        std::to_string(times.steps[1]) + " ms in a run of " +
        std::to_string(times.run) + " ms, " +
        (sample ? "sampled if the device can" : "in commands of their own");
    std::cout << text << std::endl;
    require(times.steps[1] > 2 * times.steps[0],
            "the product takes longer: " + text);
    const auto sum = times.steps[0] + times.steps[1];
    require(sum > times.run / 8 && sum < times.run * 8, "magnitude: " + text);
  }
}
} // namespace
int main(int argc, char **argv) {
  try {
    const bool strict =
        argc == 2 && std::string_view(argv[1]) == "--require-metal";
    require(argc == 1 || strict, "profile contracts [--require-metal]");
    labelledNodes();
    hostOnly();
    const bool available = residentTensorMetalIsAvailable();
    require(available || !strict, "real Metal required");
    if (available) {
      profiles();
      manySteps();
      magnitudes();
    }
    std::cout << "profiles: labels and host-only programs"
              << (available ? ", steps, results and times" : "; SKIP Metal")
              << " passed\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
