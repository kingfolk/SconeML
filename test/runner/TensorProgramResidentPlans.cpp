#include "src/tensor/TensorProgramResident.h"
#include <array>
#include <iostream>
#include <stdexcept>
using namespace sconeml::tensor;
void require(bool b, const char *s) {
  if (!b)
    throw std::runtime_error(s);
}
template <class F> void rejects(F f) {
  try {
    f();
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error("invalid plan accepted");
}
int main() {
  try {
    std::array<ShapedTensorArgumentSpec, 3> args{
        {{"x", 6, {2, 3}}, {"w", 12, {3, 4}}, {"b", 4, {4}}}};
    auto p = prepareTensorProgram("let y=matmul(x,w)+b in sum(y,axis=1)", args);
    for (auto kernel : {MatmulKernel::Baseline, MatmulKernel::Tiled16,
                        MatmulKernel::Blocked, MatmulKernel::Auto}) {
      auto plan = planTensorProgramResident(p, kernel);
      require(plan.needsMetal() && plan.steps().size() == 3 &&
                  plan.buffers().size() == 6 && plan.requestedBytes() == 160,
              "three-stage resident storage");
      require(plan.steps()[0].inputs == std::vector<size_t>{0, 1} &&
                  plan.steps()[1].inputs == std::vector<size_t>{3, 2} &&
                  plan.steps()[2].inputs == std::vector<size_t>{4},
              "direct producer-consumer buffers");
      require(plan.buffers()[3].firstUse == 0 &&
                  plan.buffers()[3].lastUse == 1 &&
                  plan.buffers()[5].lastUse == 3,
              "explicit intermediate/final lifetimes");
      planTensorProgramResident(p, kernel, 48, 160);
      rejects([&] { planTensorProgramResident(p, kernel, 47, 160); });
      rejects([&] { planTensorProgramResident(p, kernel, 48, 159); });
    }
    std::array<ShapedTensorArgumentSpec, 1> a{{{"a", 514, {2, 257}}}};
    auto longSum =
        planTensorProgramResident(prepareTensorProgram("sum(a,axis=1)", a));
    require(longSum.steps().size() == 2 && longSum.buffers().size() == 3 &&
                longSum.buffers()[2].elements == 4 &&
                longSum.steps()[1].inputs == std::vector<size_t>{2},
            "multi-pass sum scratch dependency");
    auto shared = planTensorProgramResident(
        prepareTensorProgram("let y=matmul(x,w) in y*y+y", args));
    require(shared.steps()[1].inputs == std::vector<size_t>{3, 3} &&
                shared.buffers()[3].lastUse == 2 && !shared.buffers()[2].needed,
            "shared fan-out, no duplicate/unused uploads");
    std::array<ShapedTensorArgumentSpec, 2> empty{
        {{"a", 0, {2, 0}}, {"b", 0, {0, 3}}}};
    auto host =
        planTensorProgramResident(prepareTensorProgram("matmul(a,b)", empty));
    require(!host.needsMetal() && host.requestedBytes() == 0 &&
                host.steps().empty(),
            "host-only K0 identity");
    auto consumer = planTensorProgramResident(
        prepareTensorProgram("sum(matmul(a,b)+1,axis=1)", empty));
    require(consumer.needsMetal() &&
                consumer.steps()[0].kind == ResidentTensorStep::Kind::Zero &&
                consumer.steps().size() == 3,
            "GPU zero producer precedes nonempty consumers");
    rejects(
        [&] { planTensorProgramResident(p, static_cast<MatmulKernel>(99)); });
    std::cout << "Resident tensor dependency, lifetime, scratch, identity and "
                 "exact byte-budget plans passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
