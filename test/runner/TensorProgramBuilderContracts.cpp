#include "src/tensor/TensorProgramExecution.h"
#include "src/tensor/TensorProgramResidentExecution.h"
#include <array>
#include <bit>
#include <iostream>
#include <stdexcept>
using namespace sconeml::tensor;
namespace {
void require(bool ok, const char *message) {
  if (!ok)
    throw std::runtime_error(message);
}
template <class F> void rejects(F f) {
  try {
    f();
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error("invalid graph accepted");
}
void invalidGraphs(const TensorProgram &valid) {
  auto args = valid.arguments();
  auto nodes = valid.values();
  auto check = [&](auto mutate) {
    auto bad = nodes;
    mutate(bad);
    rejects([&] { verifyTensorProgram(args, bad, valid.result()); });
    rejects([&] { buildTensorProgram(args, bad, valid.result()); });
  };
  check([](auto &n) { n[3].op = static_cast<TensorOp>(999); });
  check([](auto &n) { n[3].dtype = TensorDType::I32; });
  check([](auto &n) { n[3].dtype = static_cast<TensorDType>(999); });
  check([](auto &n) { n[3].operands.clear(); });
  check([](auto &n) { n[3].operands.push_back(0); });
  check([](auto &n) { n[3].operands[0] = 3; }); // self reference
  check([](auto &n) { n[3].operands[0] = 4; }); // forward reference
  check([](auto &n) { n[3].operands[0] = SIZE_MAX; });
  check([](auto &n) { n[0].operands = {0}; });
  check([](auto &n) { n[0].input = SIZE_MAX; });
  check([](auto &n) { n[1].input = 0; }); // duplicate/mismatched input
  check([](auto &n) {
    n[2] = {TensorOp::Constant, TensorDType::F32, {}, {}, {}};
  });
  check([](auto &n) { n[3].shape = {2, 3}; });
  check([](auto &n) { n[3].shape = {0, 4294967296LL}; });
  check([](auto &n) { n[3].shape = {-1}; });
  check([](auto &n) { n[3].shape = {1, 1, 1}; });
  check([](auto &n) { n[3].operands[1] = 0; }); // incompatible matmul
  check([](auto &n) { n[4].operands[1] = 0; }); // incompatible broadcast
  check([](auto &n) { n[5].axis = -1; });
  check([](auto &n) { n[5].axis = 2; });
  check([](auto &n) { n[4].axis = 0; });
  check([](auto &n) { n[4].literal = 1; });
  check([](auto &n) { n[4].input = 1; });
  // The result need not be last: invalid unused work must still be rejected.
  auto unused = nodes;
  unused.push_back({TensorOp::Add, TensorDType::F32, {}, {SIZE_MAX, 0}, {}});
  rejects([&] { buildTensorProgram(args, unused, 0); });
  rejects([&] { buildTensorProgram(args, nodes, SIZE_MAX); });
  rejects([&] { buildTensorProgram(args, {}, 0); });
  rejects(
      [&] { buildTensorProgram(args, nodes, 0, static_cast<TensorDType>(9)); });
  for (auto name : {"x", "let", "9bad", "", "a-b"}) {
    auto bad = args;
    bad[2].name = name;
    rejects([&] { buildTensorProgram(bad, nodes, valid.result()); });
  }
  auto bad = args;
  bad[2].elementCount = 3; // also checked when the input is unused
  rejects([&] { buildTensorProgram(bad, nodes, 0); });
  bad = args;
  bad[2].shape = {0, 4294967296LL};
  bad[2].elementCount = 0;
  rejects([&] { TensorProgramBuilder builder(bad); });
  std::vector<ShapedTensorArgumentSpec> many;
  for (size_t i = 0; i <= MaxProgramInputs; ++i)
    many.push_back({"a" + std::to_string(i), 1, {}});
  rejects([&] { TensorProgramBuilder builder(many); });
  rejects([&] { verifyTensorProgram(many, nodes, 0); });
  for (uint32_t bits :
       {1u, 0x80000001u, 0x7f800000u, 0xff800000u, 0x7fc00000u}) {
    std::array<TensorValue, 1> value{
        {{TensorOp::Constant, TensorDType::F32, {}, {}, {}, bits}}};
    rejects([&] { buildTensorProgram({}, value, 0); });
    TensorProgramBuilder builder({});
    rejects([&] { builder.constantBits(bits); });
    require(builder.constantBits(0x80000000u) == 0,
            "failed append changes builder");
  }
  TensorProgramBuilder builder(args);
  rejects([&] { builder.input(3); });
  rejects([&] { builder.binary(TensorOp::Sum, 0, 1); });
  rejects([&] { builder.binary(TensorOp::Add, SIZE_MAX, 0); });
  rejects([&] { builder.binary(TensorOp::Matmul, 0, 0); });
  rejects([&] { builder.sum(0, 2); });
  rejects([&] { builder.build(SIZE_MAX); });
  require(builder.constantBits(0) == 3,
          "failed additions must be transactional");
  rejects([&] { builder.sum(3); }); // scalar sum
  std::array<TensorValue, 1> constant{
      {{TensorOp::Constant, TensorDType::F32, {1}, {}, {}, 0}}};
  rejects([&] { buildTensorProgram({}, constant, 0); });
  constant[0].shape.clear();
  constant[0].operands = {0};
  rejects([&] { buildTensorProgram({}, constant, 0); });
  std::vector<TensorValue> limit(
      MaxProgramNodes, {TensorOp::Constant, TensorDType::I32, {}, {}, {}, 0});
  verifyTensorProgram({}, limit, 0, TensorDType::I32);
  limit.push_back(limit.back());
  rejects([&] { buildTensorProgram({}, limit, 0, TensorDType::I32); });
  TensorProgramBuilder bounded({}, TensorDType::I32);
  for (size_t i = 0; i < MaxProgramNodes; ++i)
    bounded.constantBits(0);
  rejects([&] { bounded.constantBits(0); });
  verifyTensorProgram(bounded.build(MaxProgramNodes - 1));
  std::array<ShapedTensorArgumentSpec, 1> padded{
      {{"a", UINT32_MAX, {UINT32_MAX}}}};
  TensorProgramBuilder sumLimit(padded);
  rejects([&] { sumLimit.sum(0); });
}
} // namespace
int main(int argc, char **argv) {
  try {
    bool strict = argc == 2 && std::string_view(argv[1]) == "--require-metal";
    require(argc == 1 || strict,
            "usage: tensor_program_builder_contracts [--require-metal]");
    std::array<ShapedTensorArgumentSpec, 3> specs{
        {{"x", 6, {2, 3}}, {"w", 12, {3, 4}}, {"b", 4, {4}}}};
    TensorProgramBuilder builder(specs);
    auto m =
        builder.binary(TensorOp::Matmul, builder.input(0), builder.input(1));
    auto y = builder.binary(TensorOp::Add, m, builder.input(2));
    auto out = builder.sum(y, 1);
    auto p = builder.build(out);
    verifyTensorProgram(p);
    require(p.dump() == prepareTensorProgram(
                            "let y=matmul(x,w)+b in sum(y,axis=1)", specs)
                            .dump(),
            "source/builder graph differs");
    auto nodes = p.values();
    auto signature = specs;
    auto imported = buildTensorProgram(signature, nodes, out);
    nodes.clear();
    signature[0].shape = {99};
    builder.constantBits(0);
    require(imported.dump() == p.dump() && p.values().size() == 6,
            "program must own an independent snapshot");
    auto owned = [] {
      std::array<ShapedTensorArgumentSpec, 1> local{{{"a", 3, {3}}}};
      TensorProgramBuilder b(local, TensorDType::I32);
      return b.build(
          b.sum(b.binary(TensorOp::Add, b.input(0), b.constantBits(1))));
    }();
    std::vector<int32_t> ints{1, 2, 3};
    std::array<ShapedTensorArgument, 1> ia{{{"a", ints, {3}}}};
    require(executeTensorProgramI32CPU(owned, ia).values ==
                std::vector<int32_t>{9},
            "destroyed builder/signature must not invalidate graph");
    std::vector<float> x{1, 2, 3, 4, 5, 6},
        w{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, bias{1, 2, 3, 4};
    std::array<ShapedTensorF32Argument, 3> args{
        {{"b", bias, {4}}, {"w", w, {3, 4}}, {"x", x, {2, 3}}}};
    require(executeTensorProgramF32CPU(imported, args).values ==
                std::vector<float>{198, 432},
            "independent composed CPU result");
    auto canonical = planTensorProgramResident(imported);
    require(canonical.steps().size() == 3 && canonical.requestedBytes() == 160,
            "builder graph must use existing Metal planning/export");
    auto shared = builder.build(builder.binary(TensorOp::Multiply, y, y));
    require(shared.values().back().operands == std::vector<size_t>{y, y},
            "sharing lost");
    TensorProgramBuilder arithmetic({}, TensorDType::I32);
    auto a = arithmetic.constantBits(0x80000000u),
         b = arithmetic.constantBits(1);
    auto product = arithmetic.binary(TensorOp::Multiply, a, b);
    auto subtract =
        arithmetic.build(arithmetic.binary(TensorOp::Subtract, product, b));
    require(executeTensorProgramI32CPU(subtract, {}).values ==
                std::vector<int32_t>{INT32_MAX},
            "i32 bits/wrapping result");
    rejects([&] { arithmetic.binary(TensorOp::Matmul, a, b); });
    TensorProgramBuilder floats({});
    auto negzero = floats.build(floats.constantBits(0x80000000u));
    require(std::bit_cast<uint32_t>(
                executeTensorProgramF32CPU(negzero, {}).values[0]) ==
                0x80000000u,
            "negative zero bits lost");
    require(negzero.dump() == prepareTensorProgram("-1e-45", {}).dump(),
            "source FTZ conversion");
    std::array<ShapedTensorArgumentSpec, 2> empty{
        {{"a", 0, {0, 3}}, {"b", 3, {1, 3}}}};
    TensorProgramBuilder eb(empty);
    require(eb.build(eb.binary(TensorOp::Add, 0, 1)).values().back().shape ==
                std::vector<int64_t>{0, 3},
            "empty broadcast");
    // Import need not place inputs first or use signature order for node IDs.
    std::array<ShapedTensorArgumentSpec, 1> one{{{"a", 3, {3}}}};
    std::array<TensorValue, 3> interleaved{
        {{TensorOp::Constant, TensorDType::I32, {}, {}, {}, 1},
         {TensorOp::Input, TensorDType::I32, {3}, {}, {}, 0, 0},
         {TensorOp::Add, TensorDType::I32, {3}, {1, 0}, {}}}};
    auto unordered = buildTensorProgram(one, interleaved, 2, TensorDType::I32);
    require(executeTensorProgramI32CPU(unordered, ia).values ==
                std::vector<int32_t>{2, 3, 4},
            "import input position assumptions");
    planTensorProgramResident(unordered);
    invalidGraphs(p);
    if (residentTensorMetalIsAvailable()) {
      auto gpu = executeTensorProgramF32ResidentGPU(canonical, args);
      require(gpu.values == std::vector<float>{198, 432},
              "independent Metal result");
      auto optimized =
          optimizeTensorProgramResident(planTensorProgramResident(unordered));
      require(executeTensorProgramI32ResidentGPU(optimized, ia).values ==
                  std::vector<int32_t>{2, 3, 4},
              "imported graph optimized Metal result");
      std::cout << "Builder/import real Metal execution passed\n";
    } else {
      require(!strict, "Metal required but unavailable");
      std::cout << "SKIP: builder/import real Metal execution (no device)\n";
    }
    std::cout << "Public builder, graph verifier, ownership, source parity and "
                 "CPU/Metal planning contracts passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
