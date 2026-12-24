#include "src/tensor/MatmulTuning.h"
#include "src/runtime/Tuner.h"
#include "src/tensor/TensorProgramResidentMetal.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <random>
#include <stdexcept>
namespace sconeml::tensor::detail {
const std::vector<MatmulCandidate> &matmulCandidates() {
  auto blocked = [](size_t rows, size_t columns) {
    return MatmulVariant{MatmulKernel::Blocked, {rows, columns}};
  };
  static const std::vector<MatmulCandidate> candidates{
      {"4x4", blocked(4, 4)},
      {"2x2", blocked(2, 2)},
      {"4x2", blocked(4, 2)},
      {"2x4", blocked(2, 4)},
      {"4x8", blocked(4, 8)},
      {"8x2", blocked(8, 2)},
      {"8x4", blocked(8, 4)},
      {"1x1", blocked(1, 1)},
      {"tiled16", {MatmulKernel::Tiled16}}};
  return candidates;
}
namespace {
// A program of one matmul, compiled with each candidate that takes a turn.
class Problem {
  TensorProgram program;
  runtime::DeviceBuffer a, b, output;
  std::vector<std::unique_ptr<ResidentMetalExecutor>> compiled;

  static TensorProgram build(const std::vector<int64_t> &left,
                             const std::vector<int64_t> &right,
                             TensorDType type) {
    const std::array<ShapedTensorArgumentSpec, 2> signature{
        {{"a", tensorProgramElements(left), left},
         {"b", tensorProgramElements(right), right}}};
    TensorProgramBuilder builder(signature, type);
    return builder.build(
        builder.binary(TensorOp::Matmul, builder.input(0), builder.input(1)));
  }
  static void fill(runtime::DeviceBuffer &buffer, TensorDType type) {
    std::minstd_rand random(1);
    const auto bytes = buffer.contents();
    if (type == TensorDType::F16) {
      for (size_t i = 0; i < bytes.size(); i += 2) {
        const auto r = uint16_t(random()),
                   bits = uint16_t(0x3c00u | (r & 0x83ffu));
        std::memcpy(&bytes[i], &bits, 2);
      }
      return;
    }
    for (size_t i = 0; i < bytes.size(); i += 4) {
      // Magnitudes in [1,2), so that no operand needs normalization.
      const uint32_t r = uint32_t(random()),
                     bits = 0x3f800000u | (r & 0x7fffffu) | (r << 31);
      std::memcpy(&bytes[i], &bits, 4);
    }
  }

public:
  Problem(const std::vector<int64_t> &left, const std::vector<int64_t> &right,
          TensorDType type)
      : program(build(left, right, type)),
        a(tensorProgramElements(left) * elementBytes(type)),
        b(tensorProgramElements(right) * elementBytes(type)),
        output(tensorProgramElements(program.values()[program.result()].shape) *
               elementBytes(type)),
        compiled(matmulCandidates().size()) {
    fill(a, type);
    fill(b, type);
  }
  void compile(size_t candidate, MetalCompilationEvents &events) {
    if (compiled[candidate])
      return;
    auto plan = planTensorProgramResident(program);
    selectMatmulVariants(plan, [&](const MatmulPlan &) {
      return matmulCandidates()[candidate].variant;
    });
    compiled[candidate] = compileResidentTensorMetal(
        std::make_shared<const TensorProgramResidentPlan>(std::move(plan)));
    events += compiled[candidate]->compilationStatistics().events;
  }
  void launch(size_t candidate) {
    runtime::DeviceBuffer *inputs[] = {&a, &b};
    runtime::DeviceBuffer *outputs[] = {&output};
    compiled[candidate]->launch(inputs, outputs, nullptr);
  }
};
} // namespace
MatmulVariant measuredMatmulVariant(const MatmulPlan &plan,
                                    MetalCompilationEvents &events) {
  // Taller blocks spare reads of weights that exceed the caches, which the
  // limited extents below would not show.
  const auto automatic = resolveMatmulKernel(MatmulKernel::Auto, plan);
  if (automatic.block.rows == 8)
    return automatic;
  auto anchor = [](size_t extent) {
    return int64_t(std::min<size_t>(extent, 1024));
  };
  const int64_t m = anchor(plan.m), k = anchor(plan.k), n = anchor(plan.n);
  // Enough layers to occupy the device, with at most the work of 512x512x512.
  const int64_t batch =
      std::min(anchor(plan.batch),
               std::max<int64_t>((int64_t(1) << 27) / (m * k * n), 1));
  std::vector<std::string> names;
  for (const auto &candidate : matmulCandidates())
    names.push_back(candidate.name);
  // The number changes whenever the generated kernels do.
  std::string key = "matmul-3";
  for (auto extent : {batch, m, k, n})
    key += " " + std::to_string(extent);
  // Operands of two types are measured as f32.
  const auto type =
      plan.leftType == plan.rightType ? plan.leftType : TensorDType::F32;
  if (type == TensorDType::F16)
    key += " f16";
  runtime::Tuner tuner(key, names);
  std::optional<Problem> problem;
  while (auto candidate = tuner.next()) {
    if (!problem)
      problem.emplace(std::vector{batch, m, k}, std::vector{batch, k, n}, type);
    try {
      problem->compile(*candidate, events);
    } catch (const std::invalid_argument &) {
      tuner.reject(); // exceeds the threadgroup limits of the device
      continue;
    }
    problem->launch(*candidate);
  }
  return matmulCandidates()[tuner.choice()].variant;
}
} // namespace sconeml::tensor::detail
