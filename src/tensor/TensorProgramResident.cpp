#include "src/tensor/TensorProgramResident.h"
#include "src/tensor/TensorProgramValidation.h"
#include <algorithm>
#include <iterator>
#include <set>
#include <stdexcept>
namespace sconeml::tensor {
TensorProgramResidentPlan::TensorProgramResidentPlan(const TensorProgram &p)
    : graph(p) {
  for (auto id : p.results())
    outputs.push_back(detail::tensorValueStorage(p, id));
}
bool TensorProgramResidentPlan::isComputedResult(size_t buffer) const {
  return std::find(outputs.begin(), outputs.end(), buffer) != outputs.end() &&
         !detail::isLeaf(graph.values()[buffer].op);
}
bool TensorProgramResidentPlan::isHostVisible(size_t buffer) const {
  return isComputedResult(buffer) ||
         (buffer < graph.values().size() &&
          detail::isLeaf(graph.values()[buffer].op));
}
void TensorProgramResidentPlan::trackLifetimes() {
  for (auto &buffer : storage)
    buffer.needed = false;
  auto mark = [&](size_t id) { storage[id].needed = storage[id].elements; };
  for (const auto &step : work)
    if (step.kind == ResidentTensorStep::Kind::Compute) {
      for (auto id : step.outputs())
        mark(id);
      for (auto id : step.inputs)
        mark(id);
    }
  std::vector<size_t> results;
  std::copy_if(outputs.begin(), outputs.end(), std::back_inserter(results),
               [&](auto id) { return isComputedResult(id); });
  for (auto id : results)
    mark(id);
  std::erase_if(work, [&](const auto &step) {
    return step.kind == ResidentTensorStep::Kind::Zero &&
           !storage[step.output].needed;
  });
  for (auto &buffer : storage) {
    buffer.firstUse = work.size();
    buffer.lastUse = 0;
  }
  for (size_t t = 0; t < work.size(); ++t) {
    auto touch = [&](size_t id) {
      auto &b = storage[id];
      b.firstUse = std::min(b.firstUse, t);
      b.lastUse = std::max(b.lastUse, t);
    };
    for (auto id : work[t].outputs())
      touch(id);
    for (auto id : work[t].inputs)
      touch(id);
  }
  for (auto id : results)
    if (storage[id].needed)
      storage[id].lastUse = work.size(); // final readback
}
void TensorProgramResidentPlan::findWaits() {
  waiting.clear();
  // Allocations used since the last step that waits.
  std::set<size_t> read, written;
  for (const auto &step : work) {
    bool wait = step.kind == ResidentTensorStep::Kind::Zero;
    for (auto output : step.outputs())
      wait |= read.contains(placement[output]) ||
              written.contains(placement[output]);
    for (auto input : step.inputs)
      wait |= written.contains(placement[input]);
    if (wait) {
      read.clear();
      written.clear();
    }
    waiting.push_back(wait);
    for (auto output : step.outputs())
      written.insert(placement[output]);
    for (auto input : step.inputs)
      read.insert(placement[input]);
  }
}
TensorProgramResidentPlan planTensorProgramResident(const TensorProgram &p,
                                                    MatmulKernel kernel,
                                                    size_t maxBuffer,
                                                    size_t maxTotal) {
  TensorProgramResidentPlan plan(p);
  plan.exported = detail::prepareTensorProgramStages(p, kernel);
  for (const auto &n : p.values())
    plan.storage.push_back({tensorProgramElements(n.shape), n.dtype});
  for (size_t i = 0; i < p.values().size(); ++i) {
    if (std::holds_alternative<std::monostate>(plan.exported.stages[i]) ||
        !plan.storage[i].elements)
      continue;
    std::vector<size_t> operands;
    for (auto id : detail::stageOperands(p, i))
      operands.push_back(detail::tensorValueStorage(p, id));
    if (const auto *sum =
            std::get_if<SumMetalProgram>(&plan.exported.stages[i])) {
      if (sum->dispatches.empty()) {
        plan.work.push_back({ResidentTensorStep::Kind::Zero, i, i, {}});
        continue;
      }
      auto input = operands[0];
      for (size_t pass = 0; pass < sum->dispatches.size(); ++pass) {
        auto output = i;
        if (pass + 1 < sum->dispatches.size()) {
          output = plan.storage.size();
          plan.storage.push_back(
              {sum->dispatches[pass].groupCount,
               sum->dtype == TensorDType::F16 ? TensorDType::F32 : sum->dtype});
        }
        plan.work.push_back(
            {ResidentTensorStep::Kind::Compute, i, output, {input}, pass});
        input = output;
      }
    } else if (const auto *mat =
                   std::get_if<MatmulMetalProgram>(&plan.exported.stages[i]);
               mat && !mat->plan.k)
      plan.work.push_back({ResidentTensorStep::Kind::Zero, i, i, {}});
    else
      plan.work.push_back(
          {ResidentTensorStep::Kind::Compute, i, i, std::move(operands)});
  }
  // A completely host-only identity graph allocates no Metal resources.
  if (!plan.needsMetal()) {
    plan.work.clear();
    return plan;
  }
  plan.trackLifetimes();
  plan.placement.assign(plan.storage.size(), SIZE_MAX);
  for (size_t i = 0; i < plan.storage.size(); ++i) {
    const auto &buffer = plan.storage[i];
    if (buffer.needed) {
      if (buffer.bytes() > maxBuffer || buffer.bytes() > maxTotal - plan.bytes)
        throw std::invalid_argument(
            "resident tensor buffer/total byte budget exceeded");
      plan.bytes += buffer.bytes();
      plan.placement[i] = plan.physical.size();
      plan.physical.push_back({buffer.bytes(), plan.isHostVisible(i)});
    }
  }
  plan.findWaits();
  return plan;
}
void detail::selectMatmulVariants(
    TensorProgramResidentPlan &plan,
    const std::function<MatmulVariant(const MatmulPlan &)> &select) {
  for (auto &stage : plan.exported.stages)
    if (auto *matmul = std::get_if<MatmulMetalProgram>(&stage);
        matmul && matmul->plan.k && matmul->plan.outputCount)
      *matmul = exportMatmulMetal(matmul->plan, select(matmul->plan));
}
} // namespace sconeml::tensor
