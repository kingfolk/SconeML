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
    require(fused.steps().size() == 2 && fused.fusions().size() == 1 &&
                fused.fusions()[0].members == std::vector<size_t>({4, 5, 6}) &&
                fused.allocations().size() == 5 &&
                fused.requestedBytes() == 128,
            "fusion of two maps and a sum, and bounded storage");
    require(fused.fusions()[0].expression == "sum(p0+p1+p1,axis=1)",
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
    optimizeTensorProgramResident(base, {true, true}, 48, 128);
    rejects(
        [&] { optimizeTensorProgramResident(base, {true, true}, 48, 127); });
    std::array<ShapedTensorArgumentSpec, 3> a{
        {{"a", 4, {4}}, {"b", 4, {4}}, {"c", 4, {4}}}};
    auto make = [&](const std::string &s) {
      return optimizeTensorProgramResident(
          planTensorProgramResident(prepareTensorProgram(s, a)));
    };
    auto grouped = make("let y=a+b in y*c");
    require(grouped.fusions().size() == 1 &&
                grouped.fusions()[0].expression == "(p0+p1)*p2",
            "fusion preserves required grouping");
    auto right = make("a*(b*c)");
    require(right.fusions().size() == 1 &&
                right.fusions()[0].expression == "p0*(p1*p2)",
            "right-associated multiplication is not reassociated");
    auto safe = make("a*b+c");
    require(safe.fusions().size() == 1 &&
                safe.fusions()[0].expression == "p0*p1+p2",
            "non-FMA map serialization");
    auto shared = make("let y=a*a in let z=y+b in z+y");
    require(shared.fusions().size() == 1 &&
                shared.fusions()[0].members == std::vector<size_t>({3, 4, 5}) &&
                shared.fusions()[0].expression == "let t0=p0*p0 in t0+p1+t0",
            "shared producer computed once inside its region");
    // Two maps that read one input each recompute `y` instead of loading it.
    auto repeated = make("let y=a+b in matmul(reshape(y*a,shape=[1,4]),"
                         "reshape(y*b,shape=[4,1]))");
    require(repeated.fusions().size() == 2 &&
                repeated.fusions()[0].expression == "(p0+p1)*p0" &&
                repeated.fusions()[1].expression == "(p0+p1)*p1",
            "cheap producer repeated in every reader");
    // Repetition would load six values for the three stored and loaded ones.
    auto stored = make("let y=a*b+c in matmul(reshape(y*2,shape=[1,4]),"
                       "reshape(y*3,shape=[4,1]))");
    require(stored.fusions().size() == 1 &&
                stored.fusions()[0].expression == "p0*p1+p2",
            "expensive producer stored once");
    // One dispatch computes both from one load of their common buffer.
    auto joined = make("a*b, a+c, c*2");
    require(joined.steps().size() == 1 &&
                joined.steps()[0].outputs() == std::vector<size_t>({3, 4, 6}),
            "several results of one dispatch");
    auto chain = make("let y=a*b in y, matmul(reshape(y,shape=[1,4]),"
                      "reshape(a+y,shape=[4,1]))");
    require(chain.steps().size() == 3, "a map does not join its operand");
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
      require(group.members.size() <= 32, "bounded fusion region");
    rejects([&] { optimizeTensorProgramResident(fused); });
    std::cout << "Explicit fusion tree/sharing/shape limits and private "
                 "nonoverlapping allocations passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
