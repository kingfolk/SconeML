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
bool hostVisible(const TensorProgramResidentPlan &plan, size_t id) {
  const auto &values = plan.program().values();
  return id == plan.resultBuffer() ||
         (id < values.size() && (values[id].op == TensorOp::Input ||
                                 values[id].op == TensorOp::Constant));
}
// A buffer read by a region. `value` names the logical node; its storage may
// belong to an operand.
struct RegionInput {
  size_t value;
  ShapedTensorArgumentSpec view;
};
// A fused region as one element program. Shared nodes stay shared, so fusion
// never repeats or reorders arithmetic. Transposes become input strides.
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
// Empty if one computed member would be read in two axis orders, or if there
// are more input views than one kernel can bind.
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
          std::move(shape), std::move(strides)}});
    return index;
  };
  std::vector<int64_t> identity(
      detail::programMapShape(p.values()[root].shape).size());
  std::iota(identity.begin(), identity.end(), 0);
  visit(root, identity);
  if (!valid || region.inputs.size() > MaxMapInputs)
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
    if (n.op == TensorOp::Transpose) {
      computed[id] = operand(0);
      names[id] = name(0);
      continue;
    }
    auto op = elementwiseOperation(n.op).value();
    ScalarNode node{op, {}};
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
  // A region of transposes alone yields its input.
  if (computed.at(root) + 1 != region.program.nodes.size())
    throw std::logic_error("fused region result is not its last operation");
  region.text += names.at(root).first;
  return region;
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
           std::holds_alternative<ShapedMetalProgram>(
               plan.exported.stages[step.value]);
  };
  auto readers = [&](size_t buffer) {
    std::vector<const ResidentTensorStep *> result;
    for (const auto &step : plan.work)
      if (std::find(step.inputs.begin(), step.inputs.end(), buffer) !=
          step.inputs.end())
        result.push_back(&step);
    return result;
  };
  // Absorb a producer read only by this map. The producer moves later, to its
  // sole consumer, so every value it reads is still computed before use. A
  // transpose computes nothing, so each of several maps can read its operand
  // directly; its own dispatch disappears with the last reader.
  // Returns the number of steps removed before the consumer, if any changed.
  auto absorb = [&](size_t consumer) -> std::optional<size_t> {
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
          input.value == plan.resultBuffer() ||
          input.view.shape !=
              detail::programMapShape(p.values()[root.value].shape) ||
          p.values()[input.value].shape.size() !=
              p.values()[root.value].shape.size())
        continue;
      const auto &source = regions[input.value];
      const bool view = std::all_of(source.begin(), source.end(), [&](auto id) {
        return p.values()[id].op == TensorOp::Transpose;
      });
      const auto uses = readers(input.value);
      if (view ? !std::all_of(uses.begin(), uses.end(),
                              [&](const auto *step) { return isMap(*step); })
               : uses.size() != 1)
        continue;
      auto members = regions[root.value];
      members.insert(source.begin(), source.end());
      if (members.size() > 16)
        continue;
      auto region = describe(p, root.value, members);
      // Another view of a computed producer would force computing it twice.
      if (!region ||
          (!view && std::any_of(region->inputs.begin(), region->inputs.end(),
                                [&](const auto &leaf) {
                                  return detail::tensorValueStorage(
                                             p, leaf.value) == input.value;
                                })))
        continue;
      regions[root.value] = std::move(members);
      root.inputs.clear();
      for (const auto &leaf : region->inputs)
        root.inputs.push_back(detail::tensorValueStorage(p, leaf.value));
      if (!readers(input.value).empty())
        return 0;
      plan.work.erase(producer);
      return 1;
    }
    return std::nullopt;
  };
  if (options.fuseMaps) {
    for (size_t i = 0; i < plan.work.size(); ++i)
      while (auto removed = absorb(i))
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
          region.program, specs, arithmetic && p.dtype() == TensorDType::F32);
      if (fused.shape != detail::programMapShape(p.values()[step.value].shape))
        throw std::runtime_error("fused map shape differs from logical graph");
      plan.exported.stages[step.value] = std::move(fused);
    }
  }
  plan.fused.clear();
  for (const auto &step : plan.work)
    if (regions[step.value].size() > 1) {
      auto e = describe(p, step.value, regions[step.value]).value();
      plan.fused.push_back(
          {step.value,
           {regions[step.value].begin(), regions[step.value].end()},
           e.text});
    }
  for (auto &b : plan.storage) {
    b.needed = false;
    b.firstUse = plan.work.size();
    b.lastUse = 0;
  }
  auto mark = [&](size_t id) {
    if (plan.storage[id].elements)
      plan.storage[id].needed = true;
  };
  for (const auto &step : plan.work)
    if (step.kind == ResidentTensorStep::Kind::Compute) {
      mark(step.output);
      for (auto id : step.inputs)
        mark(id);
    }
  const auto result = plan.resultBuffer();
  const auto &out = p.values()[result];
  if (out.op != TensorOp::Input && out.op != TensorOp::Constant)
    mark(result);
  std::erase_if(plan.work, [&](const auto &s) {
    return s.kind == ResidentTensorStep::Kind::Zero &&
           !plan.storage[s.output].needed;
  });
  for (auto &b : plan.storage)
    b.firstUse = plan.work.size();
  for (size_t t = 0; t < plan.work.size(); ++t) {
    auto touch = [&](size_t id) {
      auto &b = plan.storage[id];
      b.firstUse = std::min(b.firstUse, t);
      b.lastUse = std::max(b.lastUse, t);
    };
    touch(plan.work[t].output);
    for (auto id : plan.work[t].inputs)
      touch(id);
  }
  if (out.op != TensorOp::Input && out.op != TensorOp::Constant &&
      plan.storage[result].needed)
    plan.storage[result].lastUse = plan.work.size();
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
    bool visible = hostVisible(plan, id);
    size_t selected = plan.physical.size();
    if (options.reuseTemporaries && !visible)
      for (size_t slot = 0; slot < plan.physical.size(); ++slot) {
        const auto &a = plan.physical[slot];
        if (!a.hostVisible && last[slot] < b.firstUse &&
            a.elements >= b.elements &&
            (selected == plan.physical.size() ||
             a.elements < plan.physical[selected].elements))
          selected = slot;
      }
    if (selected == plan.physical.size()) {
      plan.physical.push_back({b.elements, visible});
      last.push_back(b.lastUse);
    } else
      last[selected] = b.lastUse;
    plan.placement[id] = selected;
  }
  for (const auto &a : plan.physical) {
    if (a.elements > maxBuffer / 4 || a.elements > (maxTotal - plan.bytes) / 4)
      throw std::invalid_argument(
          "optimized resident physical byte budget exceeded");
    plan.bytes += a.elements * 4;
  }
  return plan;
}
} // namespace sconeml::tensor
