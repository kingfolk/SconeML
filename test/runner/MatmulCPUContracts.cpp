#include "src/tensor/Matmul.h"
#include <array>
#include <cfenv>
#include <iostream>
using namespace sconeml::tensor;
void check(bool ok, const char *why) {
  if (!ok)
    throw std::runtime_error(why);
}
template <class F> void rejects(const char *message, F f) {
  try {
    f();
  } catch (const std::exception &e) {
    check(std::string(e.what()).find(message) != std::string::npos, e.what());
    return;
  }
  throw std::runtime_error("accepted invalid matmul CPU contract");
}
int main() {
  try {
    std::vector<float> data{1, 2, 3, 4};
    auto original = data;
    std::array<ShapedTensorF32Argument, 2> args{
        {{"a", data, {2, 2}}, {"b", data, {2, 2}}}};
    std::string ir, other;
    auto first = runMatmulF32CPU("matmul(a,b)", args, &ir);
    check(first.values == std::vector<float>({7, 10, 15, 22}) &&
              data == original,
          "overlapping inputs/result");
    data[0] = 2;
    auto later = runMatmulF32CPU("matmul(a,b)", args, &other);
    check(later.values != first.values && ir == other,
          "value specialization or stale inputs");
    data.clear();
    check(first.values == std::vector<float>({7, 10, 15, 22}), "owned output");
    std::array<ShapedTensorF32Argument, 2> empty{
        {{"a", {}, {2, 0}}, {"b", {}, {0, 3}}}};
    auto zero = runMatmulF32CPU("matmul(a,b)", empty, &ir);
    check(zero.values == std::vector<float>(6) &&
              zero.shape == std::vector<int64_t>({2, 3}) && ir.empty(),
          "K=0 identity");
    auto plan = makeMatmulPlan(std::array<int64_t, 2>{2, 3},
                               std::array<int64_t, 2>{3, 4});
    auto bad = plan;
    bad.outputCount++;
    rejects("metadata", [&] { validateMatmulPlan(bad); });
    rejects("range", [&] {
      makeMatmulPlan(std::array<int64_t, 2>{65536, 1},
                     std::array<int64_t, 2>{1, 65536});
    });
    rejects("range", [&] {
      makeMatmulPlan(std::array<int64_t, 2>{0, 4294967296LL},
                     std::array<int64_t, 2>{4294967296LL, 0});
    });
    mlir::MLIRContext context;
    auto module = mlir::OwningOpRef<mlir::ModuleOp>(
        mlir::ModuleOp::create(mlir::UnknownLoc::get(&context)));
    module->getBody()->push_back(
        mlir::ModuleOp::create(mlir::UnknownLoc::get(&context)));
    rejects("raw IR", [&] { buildMatmulCPU(*module, plan); });
    int previous = std::fegetround();
    std::fesetround(FE_DOWNWARD);
    rejects("round-to-nearest", [&] { runMatmulF32CPU("matmul(a,b)", empty); });
    std::fesetround(previous);
    std::cout << "Matmul CPU shape/range, ABI, overlap, ownership and JIT "
                 "contracts passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
