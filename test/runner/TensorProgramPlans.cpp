#include "src/tensor/TensorProgram.h"
#include <array>
#include <iostream>
#include <stdexcept>
using namespace sconeml::tensor;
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
  throw std::runtime_error("invalid program accepted");
}
int main() {
  try {
    std::array<ShapedTensorArgumentSpec, 3> args{
        {{"x", 6, {2, 3}}, {"w", 12, {3, 4}}, {"b", 4, {4}}}};
    auto p =
        prepareTensorProgram("let y = matmul(x,w) + b in sum(y, axis=1)", args);
    require(p.values().size() == 6 &&
                p.values().back().shape == std::vector<int64_t>{2},
            "composition shape");
    require(p.values()[3].operands == std::vector<size_t>{0, 1} &&
                p.values()[4].operands == std::vector<size_t>{3, 2},
            "topological dependencies");
    auto shared = prepareTensorProgram("let y = matmul(x,w) in y*y + y", args);
    require(shared.values().size() == 6 &&
                shared.values()[4].operands == std::vector<size_t>{3, 3},
            "sharing is preserved");
    auto shadow = prepareTensorProgram("(let x = b in sum(x)) + sum(x)", args);
    require(shadow.values()[3].operands == std::vector<size_t>{2} &&
                shadow.values()[4].operands == std::vector<size_t>{0},
            "lexical shadow restoration");
    auto scalar = prepareTensorProgram("sum(b) + 0.5", args);
    require(scalar.values().back().shape.empty(),
            "scalar reduction and broadcasting");
    auto literal =
        prepareTensorProgram("-2147483648 + 2*3", {}, TensorDType::I32);
    require(literal.values()[0].literal == 0x80000000u &&
                literal.values()[3].op == TensorOp::Multiply,
            "i32 literals/precedence");
    for (auto source :
         {"", "sum(b,axis=-1)", "sum(b,axis=1)", "sum(sum(b))", "matmul(x,b)",
          "matmul(x,w)+x", "let y = x in z", "let sum=x in sum", "let y=y in y",
          "matmul(x,w,transpose=true)", "x//2", "x +", "x trailing", "-", "1e+",
          "1e1000", "let x=b x"})
      rejects([&] { prepareTensorProgram(source, args); });
    rejects(
        [&] { prepareTensorProgram("matmul(x,w)", args, TensorDType::I32); });
    rejects([&] { prepareTensorProgram("1.5", {}, TensorDType::I32); });
    auto bad = args;
    bad[0].elementCount = 5;
    rejects([&] { prepareTensorProgram("b", bad); });
    bad = args;
    bad[0].name = "b";
    rejects([&] { prepareTensorProgram("b", bad); });
    bad = args;
    bad[0].shape = {0, 4294967296LL};
    bad[0].elementCount = 0;
    rejects([&] { prepareTensorProgram("b", bad); });
    std::array<ShapedTensorArgumentSpec, 2> empty{
        {{"a", 0, {0, 3}}, {"b", 3, {1, 3}}}};
    require(prepareTensorProgram("a+b", empty).values().back().shape ==
                std::vector<int64_t>({0, 3}),
            "zero with singleton broadcast");
    rejects([&] {
      prepareTensorProgram(std::string(129, '(') + "1" + std::string(129, ')'),
                           {});
    });
    std::string many = "1";
    for (size_t i = 0; i < MaxProgramNodes; ++i)
      many += "+1";
    rejects([&] { prepareTensorProgram(many, {}); });
    rejects(
        [&] { prepareTensorProgram(std::string(1024 * 1024 + 1, ' '), {}); });
    require(p.dump().find("matmul : f32[2,4] %0 %1") != std::string::npos,
            "observable graph");
    std::cout << "Tensor program shape, sharing, grammar, type and capacity "
                 "contracts passed\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
