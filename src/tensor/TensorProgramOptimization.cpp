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
bool hostVisible(const TensorProgram &p, size_t id) {
  return id == p.result() ||
         (id < p.values().size() && (p.values()[id].op == TensorOp::Input ||
                                     p.values()[id].op == TensorOp::Constant));
}
// A fused region as one element program. Shared nodes stay shared, so fusion
// never repeats or reorders arithmetic.
struct Region {
  ScalarProgram program;
  std::vector<size_t> inputs;
  std::string text;
};
Region describe(const TensorProgram &p, size_t root,
                const std::set<size_t> &members) {
  Region region;
  std::map<size_t, size_t> computed, uses;
  std::function<void(size_t)> visit = [&](size_t id) {
    ++uses[id];
    if (!members.contains(id)) {
      if (std::find(region.inputs.begin(), region.inputs.end(), id) ==
          region.inputs.end())
        region.inputs.push_back(id);
    } else if (uses[id] == 1)
      for (auto operand : p.values()[id].operands)
        visit(operand);
  };
  visit(root);
  std::map<size_t, std::pair<std::string, int>> names;
  for (size_t i = 0; i < region.inputs.size(); ++i) {
    computed[region.inputs[i]] = i;
    names[region.inputs[i]] = {"p" + std::to_string(i), 4};
    region.program.nodes.push_back({ScalarOp::Input, {}, i});
  }
  // Graph IDs are topological. The text is a readable witness of the tree.
  size_t shared = 0;
  for (auto id : members) {
    const auto &n = p.values()[id];
    auto op = elementwiseOperation(n.op).value();
    ScalarNode node{op, {}};
    for (auto operand : n.operands)
      node.operands.push_back(computed.at(operand));
    computed[id] = region.program.nodes.size();
    region.program.nodes.push_back(std::move(node));
    auto infix = [&](const char *symbol, int precedence) {
      auto wrap = [&](size_t operand, int minimum) {
        const auto &[text, level] = names.at(operand);
        return level < minimum ? "(" + text + ")" : text;
      };
      return std::pair{wrap(n.operands[0], precedence) + symbol +
                           wrap(n.operands[1], precedence + 1),
                       precedence};
    };
    auto function = [&](const char *name) {
      std::string text = name;
      for (size_t i = 0; i < n.operands.size(); ++i)
        text += (i ? "," : "(") + names.at(n.operands[i]).first;
      return std::pair{text + ")", 4};
    };
    std::pair<std::string, int> value;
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
  // Absorb a producer read only by this map. The producer moves later, to its
  // sole consumer, so every value it reads is still computed before use.
  auto absorb = [&](size_t consumer) {
    auto &root = plan.work[consumer];
    if (!isMap(root))
      return false;
    for (auto input : root.inputs) {
      auto producer =
          std::find_if(plan.work.begin(), plan.work.begin() + consumer,
                       [&](const auto &step) {
                         return step.output == input && isMap(step);
                       });
      if (producer == plan.work.begin() + consumer || input == p.result() ||
          p.values()[producer->value].shape != p.values()[root.value].shape)
        continue;
      auto readers = std::count_if(
          plan.work.begin(), plan.work.end(), [&](const auto &step) {
            return std::find(step.inputs.begin(), step.inputs.end(), input) !=
                   step.inputs.end();
          });
      auto members = regions[root.value];
      members.insert(regions[producer->value].begin(),
                     regions[producer->value].end());
      if (readers != 1 || members.size() > 16)
        continue;
      auto region = describe(p, root.value, members);
      if (region.inputs.size() > MaxMapInputs)
        continue;
      regions[root.value] = std::move(members);
      root.inputs = std::move(region.inputs);
      plan.work.erase(producer);
      return true;
    }
    return false;
  };
  if (options.fuseMaps) {
    for (size_t i = 0; i < plan.work.size(); ++i)
      while (absorb(i))
        --i;
    // Export only final regions.
    for (const auto &step : plan.work) {
      if (regions[step.value].size() == 1)
        continue;
      auto region = describe(p, step.value, regions[step.value]);
      std::vector<ShapedTensorArgumentSpec> specs;
      for (size_t j = 0; j < region.inputs.size(); ++j) {
        const auto &n = p.values()[region.inputs[j]];
        specs.push_back({"p" + std::to_string(j),
                         tensorProgramElements(n.shape),
                         detail::programMapShape(n.shape)});
      }
      auto fused = prepareShapedMetal(region.program, specs,
                                      p.dtype() == TensorDType::F32);
      if (fused.shape != detail::programMapShape(p.values()[step.value].shape))
        throw std::runtime_error("fused map shape differs from logical graph");
      plan.exported.stages[step.value] = std::move(fused);
    }
  }
  plan.fused.clear();
  for (const auto &step : plan.work)
    if (regions[step.value].size() > 1) {
      auto e = describe(p, step.value, regions[step.value]);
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
  const auto &out = p.values()[p.result()];
  if (out.op != TensorOp::Input && out.op != TensorOp::Constant)
    mark(p.result());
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
      plan.storage[p.result()].needed)
    plan.storage[p.result()].lastUse = plan.work.size();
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
    bool visible = hostVisible(p, id);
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
