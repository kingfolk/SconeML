#include "src/tensor/TensorIndexing.h"
#include "src/tensor/TensorProgramExecutionInternal.h"
#include "src/tensor/TensorProgramResident.h"
#include <algorithm>
#include <functional>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
namespace sconeml::tensor {
namespace {
constexpr size_t MaxFusedValues = 32;
bool isElementary(ScalarOp op) {
  return op == ScalarOp::Exponential || op == ScalarOp::Logarithm ||
         op == ScalarOp::HyperbolicTangent;
}
// Nodes that only change how elements are read.
bool isView(TensorOp op) {
  return op == TensorOp::Transpose || op == TensorOp::Broadcast;
}
// A buffer read by a region. `value` names the logical node; its storage may
// belong to an operand.
struct RegionInput {
  size_t value;
  ShapedTensorArgumentSpec view;
};
// A fused region as one element program. Shared nodes stay shared, so fusion
// never repeats or reorders arithmetic. Transposes become input strides, and
// broadcasts disappear: map inputs broadcast to the region's shape.
struct Region {
  ScalarProgram program;
  std::vector<RegionInput> inputs;
  std::string text;
};
template <class T>
std::vector<T> permute(const std::vector<T> &values,
                       const std::vector<int64_t> &axes) {
  std::vector<T> result;
  for (auto axis : axes)
    result.push_back(values[axis]);
  return result;
}
// Empty if one computed member would be read in two axis orders, if the root
// reads a member only through a value outside the region, such as a reshape, or
// if there are more input views than one kernel can bind.
std::optional<Region> describe(const TensorProgram &p, size_t root,
                               const std::set<size_t> &members) {
  Region region;
  std::map<size_t, std::vector<int64_t>> orders; // of visited members
  std::map<size_t, size_t> uses;
  // Per reader and operand: the input index, or SIZE_MAX for a member.
  std::map<std::pair<size_t, size_t>, size_t> bound;
  bool valid = true;
  // Axis i of the region's index space is axis order[i] of the visited value.
  std::function<size_t(size_t, const std::vector<int64_t> &)> visit =
      [&](size_t id, const std::vector<int64_t> &order) -> size_t {
    const auto &n = p.values()[id];
    if (members.contains(id)) {
      if (++uses[id] > 1) {
        valid &= orders.at(id) == order;
        return SIZE_MAX;
      }
      orders[id] = order;
      auto inner = order;
      if (n.op == TensorOp::Transpose)
        inner = permute(transposeAxes(n), order);
      for (size_t i = 0; i < n.operands.size(); ++i)
        bound[{id, i}] = visit(n.operands[i], inner);
      return SIZE_MAX;
    }
    auto shape = detail::programMapShape(n.shape);
    std::vector<int64_t> strides;
    if (!std::is_sorted(order.begin(), order.end())) {
      // Broadcast axes must exist before they can be permuted.
      shape.insert(shape.begin(), order.size() - shape.size(), 1);
      strides = permute(rowMajorStrides(shape), order);
      shape = permute(shape, order);
      if (strides == rowMajorStrides(shape))
        strides.clear();
    }
    const auto storage = detail::tensorValueStorage(p, id);
    for (size_t i = 0; i < region.inputs.size(); ++i) {
      const auto &other = region.inputs[i];
      if (detail::tensorValueStorage(p, other.value) == storage &&
          other.view.shape == shape && other.view.strides == strides)
        return i;
    }
    const auto index = region.inputs.size();
    region.inputs.push_back(
        {id,
         {"p" + std::to_string(index), tensorProgramElements(shape),
          std::move(shape), std::move(strides), n.dtype}});
    return index;
  };
  std::vector<int64_t> identity(
      detail::programMapShape(p.values()[root].shape).size());
  std::iota(identity.begin(), identity.end(), 0);
  visit(root, identity);
  if (!valid || orders.size() != members.size() ||
      region.inputs.size() > MaxMapInputs)
    return std::nullopt;
  using Name = std::pair<std::string, int>;
  std::vector<Name> inputNames;
  for (size_t i = 0; i < region.inputs.size(); ++i) {
    const auto &view = region.inputs[i].view;
    inputNames.push_back(
        {view.strides.empty() ? view.name : "transpose(" + view.name + ")", 4});
    region.program.nodes.push_back({ScalarOp::Input, {}, i});
  }
  // Graph IDs are topological. The text is a readable witness of the tree.
  std::map<size_t, size_t> computed;
  std::map<size_t, Name> names;
  size_t shared = 0;
  for (auto id : members) {
    const auto &n = p.values()[id];
    auto operand = [&](size_t i) {
      const auto input = bound.at({id, i});
      return input == SIZE_MAX ? computed.at(n.operands[i]) : input;
    };
    auto name = [&](size_t i) -> const Name & {
      const auto input = bound.at({id, i});
      return input == SIZE_MAX ? names.at(n.operands[i]) : inputNames[input];
    };
    if (isView(n.op)) {
      computed[id] = operand(0);
      names[id] = name(0);
      continue;
    }
    auto op = elementwiseOperation(n.op).value();
    ScalarNode node{op, {}, 0, n.dtype};
    for (size_t i = 0; i < n.operands.size(); ++i)
      node.operands.push_back(operand(i));
    computed[id] = region.program.nodes.size();
    region.program.nodes.push_back(std::move(node));
    auto infix = [&](const char *symbol, int precedence) {
      auto wrap = [&](size_t i, int minimum) {
        const auto &[text, level] = name(i);
        return level < minimum ? "(" + text + ")" : text;
      };
      return Name{wrap(0, precedence) + symbol + wrap(1, precedence + 1),
                  precedence};
    };
    auto function = [&](const char *callee) {
      std::string text = callee;
      for (size_t i = 0; i < n.operands.size(); ++i)
        text += (i ? "," : "(") + name(i).first;
      return Name{text + ")", 4};
    };
    Name value;
    switch (op) {
    case ScalarOp::Add:
      value = infix("+", 2);
      break;
    case ScalarOp::Subtract:
      value = infix("-", 2);
      break;
    case ScalarOp::Multiply:
      value = infix("*", 3);
      break;
    case ScalarOp::Divide:
      value = infix("/", 3);
      break;
    case ScalarOp::Less:
      value = infix("<", 1);
      break;
    case ScalarOp::Equal:
      value = infix("=", 1);
      break;
    case ScalarOp::Minimum:
      value = function("min");
      break;
    case ScalarOp::Maximum:
      value = function("max");
      break;
    case ScalarOp::SquareRoot:
      value = function("sqrt");
      break;
    case ScalarOp::Exponential:
      value = function("exp");
      break;
    case ScalarOp::Logarithm:
      value = function("log");
      break;
    case ScalarOp::HyperbolicTangent:
      value = function("tanh");
      break;
    case ScalarOp::Cast:
      value = function(n.dtype == TensorDType::I32   ? "i32"
                       : n.dtype == TensorDType::F32 ? "f32"
                                                     : "f16");
      break;
    default:
      value = function("select");
    }
    if (id != root && uses[id] > 1) {
      auto name = "t" + std::to_string(shared++);
      region.text += "let " + name + "=" + value.first + " in ";
      value = {name, 4};
    }
    names[id] = value;
  }
  // A region of views alone yields its input.
  if (computed.at(root) + 1 != region.program.nodes.size())
    throw std::logic_error("fused region result is not its last operation");
  region.text += names.at(root).first;
  return region;
}
// Buffers of a dispatch for several maps.
constexpr size_t MaxJoinedBuffers = 24;
// Computes the elements of all maps before storing any, so that the compiler
// can share loads and arithmetic between them.
ShapedMetalProgram
exportJoined(const detail::ProgramMetalStages &stages,
             const std::vector<size_t> &maps,
             const std::map<size_t, std::vector<size_t>> &operands,
             const ResidentTensorStep &step) {
  bool conversions = false, elementary = false;
  std::string functions, parameters, compute, store;
  std::vector<std::string> types(step.inputs.size());
  for (size_t i = 0; i < maps.size(); ++i) {
    const auto &element =
        std::get<ShapedMetalProgram>(stages.stages[maps[i]]).element;
    conversions |= element.conversions;
    elementary |= element.elementary;
    const auto n = std::to_string(i);
    functions += element.define("element" + n);
    compute +=
        "  const " + element.resultType + " value" + n + " = element" + n + "(";
    const auto &reads = operands.at(maps[i]);
    for (size_t k = 0; k < reads.size(); ++k) {
      const auto slot =
          size_t(std::find(step.inputs.begin(), step.inputs.end(), reads[k]) -
                 step.inputs.begin());
      types[slot] = element.inputTypes[k];
      compute += "input" + std::to_string(slot) + ", ";
    }
    compute += "i);\n";
    store += "  output" + n + "[i] = value" + n + ";\n";
  }
  auto buffer = [&](const std::string &declaration, size_t slot) {
    parameters +=
        declaration + " [[buffer(" + std::to_string(slot) + ")]],\n    ";
  };
  for (size_t i = 0; i < types.size(); ++i)
    buffer("device const " + types[i] + " *input" + std::to_string(i), i);
  for (size_t i = 0; i < maps.size(); ++i)
    buffer("device " +
               std::get<ShapedMetalProgram>(stages.stages[maps[i]])
                   .element.resultType +
               " *output" + std::to_string(i),
           types.size() + i);
  buffer("constant uint &count", types.size() + maps.size());
  auto program = std::get<ShapedMetalProgram>(stages.stages[maps[0]]);
  // Only the elements decide the geometry of the launch.
  program.layout.inputElementCounts.clear();
  program.layout.inputTypes.clear();
  program.entrypoint = "tensor_maps";
  program.source = metalPrelude(conversions, elementary) + functions +
                   "kernel void tensor_maps(" + parameters +
                   "uint i [[thread_position_in_grid]]) {\n"
                   "  if (i >= count)\n    return;\n" +
                   compute + store + "}\n";
  return program;
}
} // namespace
TensorProgramResidentPlan
optimizeTensorProgramResident(const TensorProgramResidentPlan &original,
                              ResidentOptimizationOptions options,
                              size_t maxBuffer, size_t maxTotal) {
  if (original.program().values().empty())
    throw std::invalid_argument("moved-from resident plan");
  if (original.isOptimized())
    throw std::invalid_argument("optimize a canonical unoptimized plan once");
  auto plan = original;
  plan.optimized = options.fuseMaps || options.reuseTemporaries;
  if (!plan.needsMetal())
    return plan;
  const auto &p = plan.graph;
  std::vector<std::set<size_t>> regions(p.values().size());
  for (size_t i = 0; i < regions.size(); ++i)
    regions[i].insert(i);
  auto isMap = [&](const ResidentTensorStep &step) {
    return step.kind == ResidentTensorStep::Kind::Compute &&
           (elementwiseOperation(p.values()[step.value].op) ||
            isView(p.values()[step.value].op));
  };
  auto isViewRegion = [&](size_t value) {
    return std::all_of(regions[value].begin(), regions[value].end(),
                       [&](auto id) { return isView(p.values()[id].op); });
  };
  auto readers = [&](size_t buffer) {
    std::vector<ResidentTensorStep *> result;
    for (auto &step : plan.work)
      if (std::find(step.inputs.begin(), step.inputs.end(), buffer) !=
          step.inputs.end())
        result.push_back(&step);
    return result;
  };
  // The shape that a map infers from the inputs of a region.
  auto inferred = [](const Region &region) {
    std::vector<int64_t> shape;
    for (const auto &input : region.inputs) {
      const auto &from = input.view.shape;
      if (shape.size() < from.size())
        shape.insert(shape.begin(), from.size() - shape.size(), 1);
      for (size_t i = 0; i < from.size(); ++i)
        if (auto &extent = shape[shape.size() - from.size() + i]; extent == 1)
          extent = from[i];
    }
    return shape;
  };
  // What a map costs, in 4-byte elements moved between memory and the GPU,
  // which dominate. Functions take about a quarter of the time of a move.
  auto cost = [&](const Region &region, size_t value) {
    const double elements = plan.storage[value].elements;
    auto size = [&](size_t id) {
      return double(detail::valueBytes(p.values()[id])) / 4;
    };
    double moved = size(value);
    for (const auto &input : region.inputs)
      moved += size(input.value);
    size_t functions = 0;
    for (const auto &node : region.program.nodes)
      functions += isElementary(node.op);
    return moved +
           elements * (functions * 0.25 + region.program.nodes.size() * 0.01);
  };
  // The map `consumer` together with `producer`, whose result it reads.
  auto merged = [&](size_t producer, size_t consumer)
      -> std::optional<std::pair<std::set<size_t>, Region>> {
    const auto &to = p.values()[consumer].shape;
    if (p.values()[producer].shape.size() != to.size())
      return std::nullopt;
    auto members = regions[consumer];
    members.insert(regions[producer].begin(), regions[producer].end());
    if (members.size() > MaxFusedValues)
      return std::nullopt;
    auto region = describe(p, consumer, members);
    // Another view of a computed producer would force computing it twice.
    if (!region || inferred(*region) != detail::programMapShape(to))
      return std::nullopt;
    if (!isViewRegion(producer))
      for (const auto &leaf : region->inputs)
        if (detail::tensorValueStorage(p, leaf.value) == producer)
          return std::nullopt;
    return std::pair{std::move(members), std::move(*region)};
  };
  auto replace = [&](ResidentTensorStep &step, std::set<size_t> members,
                     const Region &region) {
    regions[step.value] = std::move(members);
    step.inputs.clear();
    for (const auto &leaf : region.inputs)
      step.inputs.push_back(detail::tensorValueStorage(p, leaf.value));
  };
  // Absorb a producer read only by maps into all of them. It moves later, so
  // every value it reads is still computed before use. A view computes nothing,
  // so each of several maps can read its operand directly; its own dispatch
  // disappears with the last reader. With `repeat`, several maps compute a
  // value again if that moves fewer elements than storing it.
  // Returns the number of steps removed before the consumer, if any changed.
  auto absorb = [&](size_t consumer, bool repeat) -> std::optional<size_t> {
    auto &root = plan.work[consumer];
    if (!isMap(root))
      return std::nullopt;
    const auto current = describe(p, root.value, regions[root.value]);
    for (const auto &input : current->inputs) {
      auto producer =
          std::find_if(plan.work.begin(), plan.work.begin() + consumer,
                       [&](const auto &step) {
                         return step.value == input.value && isMap(step);
                       });
      if (producer == plan.work.begin() + consumer ||
          plan.isComputedResult(input.value) ||
          input.view.shape !=
              detail::programMapShape(p.values()[root.value].shape))
        continue;
      const auto uses = readers(input.value);
      if (!std::all_of(uses.begin(), uses.end(),
                       [&](const auto *step) { return isMap(*step); }))
        continue;
      if (isViewRegion(input.value)) {
        auto both = merged(input.value, root.value);
        if (!both)
          continue;
        replace(root, std::move(both->first), both->second);
        if (!readers(input.value).empty())
          return 0;
        plan.work.erase(producer);
        return 1;
      }
      if (uses.size() > 1 && !repeat)
        continue;
      double before =
          cost(*describe(p, input.value, regions[input.value]), input.value);
      double after = 0;
      std::vector<std::pair<std::set<size_t>, Region>> all;
      for (const auto *step : uses) {
        auto both = merged(input.value, step->value);
        if (!both)
          break;
        before +=
            cost(*describe(p, step->value, regions[step->value]), step->value);
        after += cost(both->second, step->value);
        all.push_back(std::move(*both));
      }
      if (all.size() != uses.size() || (uses.size() > 1 && after >= before))
        continue;
      for (size_t i = 0; i < uses.size(); ++i)
        replace(*uses[i], std::move(all[i].first), all[i].second);
      plan.work.erase(producer);
      return 1;
    }
    return std::nullopt;
  };
  // Whether a matmul had better read a transposed operand in place. Strided
  // loads slow it down, by more the more often it reads each element, while
  // copying costs the same. Break-even points were measured on an M1.
  auto prefersViews = [](const MatmulMetalProgram &matmul, size_t side) {
    const auto &m = matmul.plan;
    const double reads = double(m.outputCount) * double(m.k) /
                         double(side ? m.rightCount : m.leftCount);
    return reads <= (matmul.variant.kernel == MatmulKernel::Fast ? 1024 : 64);
  };
  // Let a matmul read transposed operands from where they are transposed from,
  // and f16 operands that were cast to f32 as they are: loading them converts.
  auto readInPlace = [&](ResidentTensorStep &step) {
    auto *matmul =
        std::get_if<MatmulMetalProgram>(&plan.exported.stages[step.value]);
    if (!matmul || step.kind != ResidentTensorStep::Kind::Compute)
      return;
    bool changed = false;
    auto viewed = matmul->plan;
    for (size_t side = 0; side < 2; ++side) {
      const auto operand = p.values()[step.value].operands[side];
      std::set<size_t> chain;
      for (auto id = operand;; id = p.values()[id].operands[0]) {
        const auto &n = p.values()[id];
        const bool widens = n.op == TensorOp::Cast &&
                            n.dtype == TensorDType::F32 &&
                            p.values()[n.operands[0]].dtype == TensorDType::F16;
        if (!widens &&
            (n.op != TensorOp::Transpose || !prefersViews(*matmul, side)))
          break;
        chain.insert(id);
      }
      if (chain.empty())
        continue;
      const auto source = describe(p, operand, chain)->inputs.front();
      auto candidate = viewed;
      (side ? candidate.rightStrides : candidate.leftStrides) =
          source.view.strides;
      (side ? candidate.rightType : candidate.leftType) =
          source.view.dtype.value();
      if (!detail::matmulReadsStrides(candidate))
        continue;
      viewed = std::move(candidate);
      step.inputs[side] = detail::tensorValueStorage(p, source.value);
      changed = true;
    }
    if (changed)
      *matmul = exportMatmulMetal(viewed, matmul->variant);
  };
  if (options.fuseMaps) {
    for (auto &step : plan.work)
      readInPlace(step);
    for (size_t i = plan.work.size(); i-- > 0;)
      if (const auto value = plan.work[i].value;
          (p.values()[value].op == TensorOp::Transpose ||
           p.values()[value].op == TensorOp::Cast) &&
          !plan.isComputedResult(value) && readers(value).empty())
        plan.work.erase(plan.work.begin() + i);
    // What needs no repetition comes first, so that nothing is repeated that
    // could have been computed once inside a region.
    for (const bool repeat : {false, true})
      for (size_t i = 0; i < plan.work.size(); ++i)
        while (auto removed = absorb(i, repeat))
          i -= *removed;
    // Export only final regions.
    for (const auto &step : plan.work) {
      if (regions[step.value].size() == 1)
        continue;
      auto region = describe(p, step.value, regions[step.value]).value();
      std::vector<ShapedTensorArgumentSpec> specs;
      for (auto &input : region.inputs)
        specs.push_back(std::move(input.view));
      // Pure data movement keeps every bit pattern, as unfused transposes do.
      const bool arithmetic = region.program.nodes.back().op != ScalarOp::Input;
      auto fused = prepareShapedMetal(
          region.program, specs,
          arithmetic && p.values()[step.value].dtype == TensorDType::F32);
      if (fused.shape != detail::programMapShape(p.values()[step.value].shape))
        throw std::runtime_error("fused map shape differs from logical graph");
      plan.exported.stages[step.value] = std::move(fused);
    }
  }
  // Reductions that compute the elements of a map themselves: by reduction, the
  // map. Reading its operands once more for each of several reductions must
  // cost less than storing its result.
  std::map<size_t, size_t> reduced;
  auto isFloatMap = [&](const ResidentTensorStep &step) {
    return isMap(step) && !isViewRegion(step.value);
  };
  auto reduceMap = [&](size_t index) {
    const auto map = plan.work[index];
    if (!isFloatMap(map) || plan.isComputedResult(map.output))
      return false;
    const auto uses = readers(map.output);
    if (uses.empty() || !std::all_of(uses.begin(), uses.end(), [&](auto *use) {
          return use->kind == ResidentTensorStep::Kind::Compute &&
                 std::holds_alternative<SumMetalProgram>(
                     plan.exported.stages[use->value]) &&
                 use->sumPass == 0 && !reduced.contains(use->value);
        }))
      return false;
    const auto region = describe(p, map.value, regions[map.value]).value();
    const double own = cost(region, map.value),
                 result = plan.storage[map.output].bytes() / 4.0;
    if (uses.size() * (own - result) >= own + uses.size() * result)
      return false;
    const auto &element =
        std::get<ShapedMetalProgram>(plan.exported.stages[map.value]).element;
    for (auto *use : uses) {
      auto &stage = std::get<SumMetalProgram>(plan.exported.stages[use->value]);
      stage = exportMapSumMetal(stage.plan, stage.dtype, element);
      use->inputs = map.inputs;
      reduced[use->value] = map.value;
    }
    plan.work.erase(plan.work.begin() + index);
    return true;
  };
  // One dispatch for maps of equally many elements that read common buffers,
  // such as the parts of an optimizer's state. It loads those once.
  std::map<size_t, std::vector<size_t>> joined; // steps by their first value
  auto joinMaps = [&](size_t first, size_t second) {
    auto &a = plan.work[first], &b = plan.work[second];
    if (!isFloatMap(a) || !isFloatMap(b) ||
        plan.storage[a.output].elements != plan.storage[b.output].elements)
      return false;
    auto reads = [](const ResidentTensorStep &step, size_t buffer) {
      return std::find(step.inputs.begin(), step.inputs.end(), buffer) !=
             step.inputs.end();
    };
    // A map may read one buffer through several views.
    std::vector<size_t> inputs;
    bool shares = false;
    for (const auto *step : {&a, &b})
      for (auto id : step->inputs)
        if (std::find(inputs.begin(), inputs.end(), id) == inputs.end())
          inputs.push_back(id);
        else
          shares |= step == &b && reads(a, id);
    if (!shares || inputs.size() + a.outputs().size() + b.outputs().size() >
                       MaxJoinedBuffers)
      return false;
    // The first one moves down to the second, or else that one up.
    auto depends = [&](const ResidentTensorStep &later,
                       const ResidentTensorStep &earlier) {
      const auto written = earlier.outputs();
      return std::any_of(written.begin(), written.end(),
                         [&](auto id) { return reads(later, id); });
    };
    bool down = true, up = true;
    for (size_t i = first + 1; i <= second; ++i)
      down &= !depends(plan.work[i], a);
    for (size_t i = first; i < second; ++i)
      up &= !depends(b, plan.work[i]);
    if (!down && !up)
      return false;
    auto both = a;
    both.inputs = std::move(inputs);
    for (auto id : b.outputs())
      both.moreOutputs.push_back(id);
    auto maps = joined.try_emplace(a.value, std::vector{a.value}).first->second;
    const auto &more =
        joined.try_emplace(b.value, std::vector{b.value}).first->second;
    maps.insert(maps.end(), more.begin(), more.end());
    joined[a.value] = std::move(maps);
    plan.work[down ? second : first] = std::move(both);
    plan.work.erase(plan.work.begin() + (down ? first : second));
    return true;
  };
  if (options.fuseMaps) {
    for (size_t i = plan.work.size(); i-- > 0;)
      reduceMap(i);
    std::map<size_t, std::vector<size_t>> operands; // of each map by itself
    for (const auto &step : plan.work)
      operands[step.value] = step.inputs;
    for (size_t i = 0; i < plan.work.size(); ++i)
      for (size_t j = i + 1; j < plan.work.size();)
        if (joinMaps(i, j)) // another step may take place i
          j = i + 1;
        else
          ++j;
    for (const auto &step : plan.work)
      if (!step.moreOutputs.empty())
        plan.exported.stages[step.value] =
            exportJoined(plan.exported, joined[step.value], operands, step);
  }
  plan.fused.clear();
  for (const auto &step : plan.work)
    if (const auto map = reduced.find(step.value);
        map != reduced.end() && step.sumPass == 0) {
      const auto &n = p.values()[step.value];
      const auto e = describe(p, map->second, regions[map->second]).value();
      std::vector<size_t> members(regions[map->second].begin(),
                                  regions[map->second].end());
      members.push_back(step.value);
      const std::string name = n.op == TensorOp::Sum             ? "sum("
                               : n.op == TensorOp::ReduceMinimum ? "min("
                                                                 : "max(";
      plan.fused.push_back(
          {step.value, std::move(members),
           name + e.text +
               (n.axis ? ",axis=" + std::to_string(*n.axis) + ")" : ")")});
    } else {
      const auto maps = joined.find(step.value);
      for (auto value :
           step.moreOutputs.empty() ? std::vector{step.value} : maps->second)
        if (regions[value].size() > 1)
          plan.fused.push_back({value,
                                {regions[value].begin(), regions[value].end()},
                                describe(p, value, regions[value])->text});
    }
  plan.trackLifetimes();
  plan.physical.clear();
  plan.placement.assign(plan.storage.size(), SIZE_MAX);
  plan.bytes = 0;
  std::vector<size_t> order;
  for (size_t i = 0; i < plan.storage.size(); ++i)
    if (plan.storage[i].needed)
      order.push_back(i);
  std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) {
    return plan.storage[a].firstUse < plan.storage[b].firstUse;
  });
  std::vector<size_t> last;
  for (auto id : order) {
    const auto &b = plan.storage[id];
    const bool visible = plan.isHostVisible(id);
    size_t selected = plan.physical.size();
    if (options.reuseTemporaries && !visible)
      for (size_t slot = 0; slot < plan.physical.size(); ++slot) {
        const auto &a = plan.physical[slot];
        if (!a.hostVisible && last[slot] < b.firstUse && a.bytes >= b.bytes() &&
            (selected == plan.physical.size() ||
             a.bytes < plan.physical[selected].bytes))
          selected = slot;
      }
    if (selected == plan.physical.size()) {
      plan.physical.push_back({b.bytes(), visible});
      last.push_back(b.lastUse);
    } else
      last[selected] = b.lastUse;
    plan.placement[id] = selected;
  }
  for (const auto &a : plan.physical) {
    if (a.bytes > maxBuffer || a.bytes > maxTotal - plan.bytes)
      throw std::invalid_argument(
          "optimized resident physical byte budget exceeded");
    plan.bytes += a.bytes;
  }
  plan.findWaits();
  return plan;
}
} // namespace sconeml::tensor
