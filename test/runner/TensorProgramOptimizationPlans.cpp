#include "src/tensor/TensorProgramResidentExecution.h"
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
  throw std::runtime_error("invalid optimized plan accepted");
}
int main() {
  try {
    std::array<ShapedTensorArgumentSpec, 3> args{
        {{"x", 6, {2, 3}}, {"w", 12, {3, 4}}, {"b", 4, {4}}}};
    auto base = planTensorProgramResident(
        prepareTensorProgram("let y=matmul(x,w)+b in sum(y+b,axis=1)", args));
    require(base.steps().size() == 4 && base.allocations().size() == 7 &&
                base.requestedBytes() == 192,
            "unoptimized epilogue baseline");
    auto fused = optimizeTensorProgramResident(base, {true, false});
    require(fused.steps().size() == 3 && fused.fusions().size() == 1 &&
                fused.fusions()[0].members == std::vector<size_t>({4, 5}) &&
                fused.allocations().size() == 6 &&
                fused.requestedBytes() == 160,
            "two map fusion and bounded storage");
    require(fused.fusions()[0].expression == "p0+p1+p1",
            "preserved left-associated arithmetic");
    auto reuse = optimizeTensorProgramResident(base, {false, true});
    require(
        reuse.steps().size() == 4 && reuse.fusions().empty() &&
            reuse.allocations().size() == 6 && reuse.requestedBytes() == 160 &&
            reuse.allocationForBuffers()[3] == reuse.allocationForBuffers()[5],
        "strictly disjoint private temporary reuse");
    require(reuse.allocationForBuffers()[3] != reuse.allocationForBuffers()[4],
            "no simultaneous input/output alias");
    for (auto options : {ResidentOptimizationOptions{false, false},
                         {true, false},
                         {false, true},
                         {true, true}}) {
      auto p = optimizeTensorProgramResident(base, options);
      for (size_t i = 0; i < p.buffers().size(); ++i)
        if (p.buffers()[i].needed)
          for (size_t j = i + 1; j < p.buffers().size(); ++j)
            if (p.buffers()[j].needed &&
                p.allocationForBuffers()[i] == p.allocationForBuffers()[j]) {
              require(p.buffers()[i].lastUse < p.buffers()[j].firstUse ||
                          p.buffers()[j].lastUse < p.buffers()[i].firstUse,
                      "all physical intervals disjoint");
              require(!p.allocations()[p.allocationForBuffers()[i]].hostVisible,
                      "shared buffers never reused");
            }
    }
    optimizeTensorProgramResident(base, {true, true}, 48, 160);
    rejects(
        [&] { optimizeTensorProgramResident(base, {true, true}, 48, 159); });
    std::array<ShapedTensorArgumentSpec, 3> a{
        {{"a", 4, {4}}, {"b", 4, {4}}, {"c", 4, {4}}}};
    auto make = [&](const std::string &s) {
      return optimizeTensorProgramResident(
          planTensorProgramResident(prepareTensorProgram(s, a)));
    };
    require(make("let y=a+b in y*c").fusions().empty(),
            "required parentheses cannot be erased");
    require(make("a*(b*c)").fusions().empty(),
            "right-associated multiplication cannot be reassociated");
    auto safe = make("a*b+c");
    require(safe.fusions().size() == 1 &&
                safe.fusions()[0].expression == "p0*p1+p2",
            "non-FMA map serialization");
    auto shared = make("let y=a*a in let z=y+b in z+y");
    require(shared.fusions().size() == 1 &&
                shared.fusions()[0].members.size() == 2 &&
                shared.fusions()[0].members[0] != 3,
            "shared producer arithmetic not duplicated after fusion");
    auto final = make("let y=a+b in let unused=y+b in y");
    require(final.fusions().empty(), "visible result cannot be removed");
    std::array<ShapedTensorArgumentSpec, 2> changed{
        {{"a", 4, {4}}, {"b", 8, {2, 4}}}};
    require(optimizeTensorProgramResident(
                planTensorProgramResident(
                    prepareTensorProgram("let y=a*a in y+b", changed)))
                .fusions()
                .empty(),
            "different intermediate shapes stay separate");
    std::array<ShapedTensorArgumentSpec, 1> longInput{{{"a", 4, {4}}}};
    std::string expr = "a";
    for (int i = 0; i < 40; ++i)
      expr += "+a";
    auto bounded = optimizeTensorProgramResident(
        planTensorProgramResident(prepareTensorProgram(expr, longInput)));
    for (const auto &group : bounded.fusions())
      require(group.members.size() <= 16, "bounded fusion region");
    rejects([&] { optimizeTensorProgramResident(fused); });
    std::cout << "Explicit fusion tree/sharing/shape limits and private "
                 "nonoverlapping allocations passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
