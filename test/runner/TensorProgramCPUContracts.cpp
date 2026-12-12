#include "src/tensor/TensorProgramExecution.h"
#include <array>
#include <bit>
#include <iostream>
using namespace sconeml::tensor;
void require(bool ok, const char *s) {
  if (!ok)
    throw std::runtime_error(s);
}
template <class F> void rejects(F f) {
  try {
    f();
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error("invalid execution accepted");
}
int main() {
  try {
    std::vector<float> x{1, 2, 3, 4, 5, 6},
        w{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, b{1, 2, 3, 4};
    std::array<ShapedTensorF32Argument, 3> args{
        {{"b", b, {4}}, {"w", w, {3, 4}}, {"x", x, {2, 3}}}};
    auto r =
        runTensorProgramF32CPU("let y=matmul(x,w)+b in sum(y,axis=1)", args);
    require(r.shape == std::vector<int64_t>{2} &&
                r.values == std::vector<float>{198, 432},
            "composed independent result");
    auto saved = r;
    std::fill(x.begin(), x.end(), 0);
    require(runTensorProgramF32CPU("let y=matmul(x,w)+b in sum(y,axis=1)", args)
                    .values == std::vector<float>{10, 10},
            "changed inputs");
    require(saved.values == std::vector<float>{198, 432}, "owning result");
    std::array<ShapedTensorArgumentSpec, 3> specs{
        {{"x", 6, {2, 3}}, {"w", 12, {3, 4}}, {"b", 4, {4}}}};
    auto p = prepareTensorProgram("sum(matmul(x,w)+b,axis=0)", specs);
    // x=0 makes each row b; expect 2*b, not the CPU's previous output.
    require(executeTensorProgramF32CPU(p, args).values ==
                std::vector<float>{2, 4, 6, 8},
            "axis0 independent result");
    auto bad = args;
    bad[0].shape = {1, 4};
    rejects([&] { executeTensorProgramF32CPU(p, bad); });
    bad = args;
    bad[0].name = "x";
    rejects([&] { executeTensorProgramF32CPU(p, bad); });
    std::array<ShapedTensorF32Argument, 1> a{{{"a", b, {4}}}};
    require(runTensorProgramF32CPU("let y=a*a in sum(y+y)", a).values ==
                std::vector<float>{60},
            "shared multi consumer");
    require(runTensorProgramF32CPU("sum(a)+0.5", a).shape.empty() &&
                runTensorProgramF32CPU("sum(a)+0.5", a).values ==
                    std::vector<float>{10.5},
            "scalar arithmetic");
    require(
        runTensorProgramF32CPU("matmul(a,a)",
                               std::array<ShapedTensorF32Argument, 1>{
                                   {{"a", std::span<const float>(b), {2, 2}}}})
                .values == std::vector<float>({7, 10, 15, 22}),
        "same-value operands");
    std::vector<int32_t> ints{INT32_MAX, 1};
    std::array<ShapedTensorArgument, 1> ia{{{"a", ints, {2}}}};
    require(runTensorProgramI32CPU("sum(a+1)", ia).values ==
                std::vector<int32_t>{INT32_MIN + 2},
            "wrapping i32 composition");
    require(runTensorProgramI32CPU("-2147483648+2*3", {}).values ==
                std::vector<int32_t>{INT32_MIN + 6},
            "scalar i32");
    std::vector<float> empty;
    std::array<ShapedTensorF32Argument, 2> e{
        {{"a", empty, {2, 0}}, {"b", empty, {0, 3}}}};
    require(runTensorProgramF32CPU("sum(matmul(a,b)+1,axis=1)", e).values ==
                std::vector<float>{3, 3},
            "K0 followed by map/sum");
    std::vector<float> tiny{std::bit_cast<float>(1u),
                            std::bit_cast<float>(0x80000001u)};
    std::array<ShapedTensorF32Argument, 1> ta{{{"a", tiny, {2}}}};
    auto identity = runTensorProgramF32CPU("a", ta);
    require(std::bit_cast<uint32_t>(identity.values[0]) == 1u,
            "direct return bits");
    auto ftz = runTensorProgramF32CPU("a*1", ta);
    require(std::bit_cast<uint32_t>(ftz.values[0]) == 0u &&
                std::bit_cast<uint32_t>(ftz.values[1]) == 0x80000000u,
            "signed FTZ at map boundary");
    auto moved = std::move(p);
    rejects([&] { executeTensorProgramF32CPU(p, args); });
    std::cout << "CPU tensor composition, sharing, scalar/empty, ownership and "
                 "numerical contracts passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
