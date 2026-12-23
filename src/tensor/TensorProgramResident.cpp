#include "src/tensor/TensorProgramResident.h"
#include <algorithm>
#include <stdexcept>
namespace sconeml::tensor {
TensorProgramResidentPlan planTensorProgramResident(const TensorProgram &p,
                                                    MatmulKernel kernel,
                                                    size_t maxBuffer,
                                                    size_t maxTotal) {
  TensorProgramResidentPlan plan(p);
  plan.exported = detail::prepareTensorProgramStages(p, kernel);
  for (const auto &n : p.values())
    plan.storage.push_back({tensorProgramElements(n.shape)});
  auto mark = [&](size_t id) {
    if (plan.storage[id].elements)
      plan.storage[id].needed = true;
  };
  auto add = [&](ResidentTensorStep step) {
    for (auto id : step.inputs)
      mark(id);
    mark(step.output);
    plan.work.push_back(std::move(step));
  };
  for (size_t i = 0; i < p.values().size(); ++i) {
    const auto &n = p.values()[i];
    if (std::holds_alternative<std::monostate>(plan.exported.stages[i]) ||
        !plan.storage[i].elements)
      continue;
    std::vector<size_t> operands;
    for (auto id : n.operands)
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
          plan.storage.push_back({sum->dispatches[pass].groupCount});
        }
        add({ResidentTensorStep::Kind::Compute, i, output, {input}, pass});
        input = output;
      }
    } else if (const auto *mat =
                   std::get_if<MatmulMetalProgram>(&plan.exported.stages[i]);
               mat && !mat->plan.k)
      plan.work.push_back({ResidentTensorStep::Kind::Zero, i, i, {}});
    else
      add({ResidentTensorStep::Kind::Compute, i, i, operands});
  }
  const auto result = plan.resultBuffer();
  const auto &output = p.values()[result];
  if (output.op != TensorOp::Input && output.op != TensorOp::Constant)
    mark(result);
  // A completely host-only identity graph allocates no Metal resources.
  if (!plan.needsMetal()) {
    plan.work.clear();
    for (auto &b : plan.storage)
      b.needed = false;
    return plan;
  }
  std::erase_if(plan.work, [&](const auto &s) {
    return s.kind == ResidentTensorStep::Kind::Zero &&
           !plan.storage[s.output].needed;
  });
  for (auto &buffer : plan.storage)
    buffer.firstUse = plan.work.size();
  for (size_t t = 0; t < plan.work.size(); ++t) {
    const auto &step = plan.work[t];
    auto touch = [&](size_t id) {
      auto &b = plan.storage[id];
      b.firstUse = std::min(b.firstUse, t);
      b.lastUse = std::max(b.lastUse, t);
    };
    touch(step.output);
    for (auto id : step.inputs)
      touch(id);
  }
  if (output.op != TensorOp::Input && output.op != TensorOp::Constant &&
      plan.storage[result].needed)
    plan.storage[result].lastUse = plan.work.size(); // final readback
  plan.placement.assign(plan.storage.size(), SIZE_MAX);
  for (size_t i = 0; i < plan.storage.size(); ++i) {
    const auto &buffer = plan.storage[i];
    if (buffer.needed) {
      if (buffer.elements > maxBuffer / 4 ||
          buffer.elements > (maxTotal - plan.bytes) / 4)
        throw std::invalid_argument(
            "resident tensor buffer/total byte budget exceeded");
      plan.bytes += buffer.elements * 4;
      bool leaf =
          i < p.values().size() && (p.values()[i].op == TensorOp::Input ||
                                    p.values()[i].op == TensorOp::Constant);
      plan.placement[i] = plan.physical.size();
      plan.physical.push_back({buffer.elements, leaf || i == result});
    }
  }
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
