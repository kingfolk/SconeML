#include "src/tensor/TensorProgramExecutionInternal.h"
#include "src/tensor/TensorProgramResident.h"
#include <algorithm>
#include <functional>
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
struct Expression {
  std::string text;
  std::vector<size_t> inputs;
  bool valid = true;
};
Expression serialize(const TensorProgram &p, size_t root,
                     const std::set<size_t> &members) {
  Expression e;
  std::function<std::pair<std::string, int>(size_t)> visit =
      [&](size_t id) -> std::pair<std::string, int> {
    if (!members.contains(id)) {
      auto found = std::find(e.inputs.begin(), e.inputs.end(), id);
      if (found == e.inputs.end()) {
        e.inputs.push_back(id);
        found = e.inputs.end() - 1;
      }
      if (e.inputs.size() > 3)
        e.valid = false;
      return {"p" + std::to_string(found - e.inputs.begin()), 3};
    }
    const auto &n = p.values()[id];
    int precedence = n.op == TensorOp::Multiply ? 2 : 1;
    auto a = visit(n.operands[0]), b = visit(n.operands[1]);
    // The existing map frontend has no grouping. Do not erase parentheses by
    // reassociating floats; unsupported shapes of expressions simply stay
    // split.
    if (a.second < precedence || b.second <= precedence)
      e.valid = false;
    char op = n.op == TensorOp::Multiply   ? '*'
              : n.op == TensorOp::Subtract ? '-'
                                           : '+';
    return {a.first + op + b.first, precedence};
  };
  e.text = visit(root).first;
  return e;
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
  if (options.fuseMaps)
    for (size_t i = 1; i < plan.work.size();) {
      const auto &previous = plan.work[i - 1];
      auto &root = plan.work[i];
      auto isMap = [&](const auto &step) {
        return step.kind == ResidentTensorStep::Kind::Compute &&
               std::holds_alternative<ShapedMetalProgram>(
                   plan.exported.stages[step.value]);
      };
      bool candidate =
          isMap(previous) && isMap(root) && previous.output != p.result() &&
          p.values()[previous.value].shape == p.values()[root.value].shape &&
          std::find(root.inputs.begin(), root.inputs.end(), previous.output) !=
              root.inputs.end();
      if (!candidate) {
        ++i;
        continue;
      }
      size_t uses = 0;
      for (const auto &s : plan.work) {
        if (isMap(s)) {
          // Fused binding lists deduplicate external buffers. Count occurrences
          // in the scalar tree as well, so absorbing a shared producer cannot
          // duplicate its arithmetic after an earlier fusion.
          std::function<size_t(size_t)> count = [&](size_t id) -> size_t {
            if (!regions[s.value].contains(id))
              return id == previous.output;
            size_t result = 0;
            for (auto operand : p.values()[id].operands)
              result += count(operand);
            return result;
          };
          uses += count(s.value);
        } else
          uses += std::count(s.inputs.begin(), s.inputs.end(), previous.output);
      }
      if (uses != 1) {
        ++i;
        continue;
      }
      auto members = regions[root.value];
      members.insert(regions[previous.value].begin(),
                     regions[previous.value].end());
      if (members.size() > 16) {
        ++i;
        continue;
      }
      auto expression = serialize(p, root.value, members);
      if (!expression.valid) {
        ++i;
        continue;
      }
      std::vector<ShapedTensorArgumentSpec> specs;
      for (size_t j = 0; j < expression.inputs.size(); ++j) {
        const auto &n = p.values()[expression.inputs[j]];
        specs.push_back({"p" + std::to_string(j),
                         tensorProgramElements(n.shape),
                         detail::programMapShape(n.shape)});
      }
      auto fused = prepareShapedMetal(expression.text, specs,
                                      p.dtype() == TensorDType::F32);
      if (fused.shape != detail::programMapShape(p.values()[root.value].shape))
        throw std::runtime_error("fused map shape differs from logical graph");
      plan.exported.stages[root.value] = std::move(fused);
      root.inputs = expression.inputs;
      regions[root.value] = members;
      plan.work.erase(plan.work.begin() + i - 1);
      if (i > 1)
        --i;
    }
  plan.fused.clear();
  for (const auto &step : plan.work)
    if (regions[step.value].size() > 1) {
      auto e = serialize(p, step.value, regions[step.value]);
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
