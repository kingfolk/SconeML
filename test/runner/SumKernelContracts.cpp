// The reductions of tensor programs as kernels. `launches` checks which kernels
// they take and runs them in the interpreter, which needs no GPU. `proofs`
// shows with z3 that none of these kernels has a data race or an index outside
// a buffer, whatever the sizes of the launch, and `refutations` that this fails
// for wrong ones.
#include "src/kernel/KernelRuntime.h"
#include "src/kernel/KernelVerifier.h"
#include "src/tensor/Half.h"
#include "src/tensor/SumGPU.h"
#include "test/runner/SumTree.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
using namespace sconeml::tensor;
using sconeml::runtime::DeviceBuffer;
using sconeml::test::treeSum;
namespace kernel = sconeml::kernel;
namespace {
void require(bool ok, const std::string &message) {
  if (!ok)
    throw std::runtime_error(message);
}
constexpr std::array Types{MetalElementType::I32, MetalElementType::F32,
                           MetalElementType::F16};
constexpr std::array Reductions{Reduction::Sum, Reduction::Minimum,
                                Reduction::Maximum};
std::string describe(const SumKernelShape &s) {
  return "type " + std::to_string(int(s.type)) + ", reduction " +
         std::to_string(int(s.reduction)) + ", layout " +
         std::to_string(int(s.layout)) + ", first " + std::to_string(s.first) +
         ", last " + std::to_string(s.last) + ", " + std::to_string(s.threads) +
         " threads of " + std::to_string(s.leaves) + " leaves, length " +
         std::to_string(s.length);
}
// Every kernel that a reduction can take, whatever its shape.
std::vector<SumKernelShape> allKernels() {
  std::vector<SumKernelShape> result;
  for (auto type : Types)
    for (auto reduction : Reductions)
      for (auto layout :
           {SumLayout::Rows, SumLayout::Columns, SumLayout::Between}) {
        SumKernelShape s{type, reduction, true, true, layout};
        s.leaves = layout == SumLayout::Rows ? 4 : 8;
        for (s.threads = 2; s.threads * s.leaves <= 256; s.threads *= 2)
          result.push_back(s);
        s.threads /= 2;
        // Only f16 has kernels of its own for the first and later dispatches.
        if (type == MetalElementType::F16) {
          s.last = false;
          result.push_back(s);
          if (layout == SumLayout::Rows)
            for (s.first = false; bool last : {false, true})
              s.last = last, result.push_back(s);
          s.first = s.last = true;
        }
        s.threads = 1, s.leaves = 0;
        for (s.length = 1; s.length <= 256; ++s.length)
          result.push_back(s);
      }
  return result;
}

// All that a proof depends on: the launch, the accesses with their indices, and
// the conditions and barriers around them. Kernels with the same outline have
// the same proof, whatever they compute.
class Outline {
public:
  std::string run(const kernel::Kernel &k) {
    const auto word = [](size_t n) { return " " + std::to_string(n); };
    out = "group" + word(k.group[0]) + word(k.group[1]) + word(k.group[2]) +
          word(k.subgroup);
    for (const auto &array : k.arrays)
      out += "\narray" + word(size_t(array.space)) + word(array.count);
    for (const auto &parameter : k.parameters)
      out += "\nparameter" + word(size_t(parameter.type.element));
    values.assign(k.variables.size(), Unknown);
    counters = 0;
    for (const auto &r : k.requirements)
      out += "\nrequires" + word(needed(r.condition));
    list(k.body);
    return std::move(out);
  }

private:
  using Kind = kernel::Statement::Kind;
  static constexpr size_t Unknown = 0;
  std::string out;
  std::vector<size_t> values; // of the variables of the kernel
  size_t counters = 0;
  // Numbers of equal values, the same in all kernels.
  static size_t number(const std::string &value) {
    static std::map<std::string, size_t> known;
    return known.emplace(value, known.size() + 1).first->second;
  }
  size_t needed(const kernel::Expression &e) {
    const auto result = value(e);
    require(result != Unknown, "an index or a condition depends on data");
    return result;
  }
  // Writes the accesses of an expression, in order, and returns its number.
  size_t value(const kernel::Expression &e) {
    using kernel::Op;
    require(e.op < Op::AtomicAdd, "unexpected effect in a reduction");
    if (e.op == Op::Variable)
      return values[e.reference];
    if (e.op == Op::Load) {
      const auto index = needed(e.operands[0]);
      out +=
          "\nload " + std::to_string(e.reference) + " " + std::to_string(index);
      return Unknown;
    }
    std::vector<size_t> operands;
    const bool lazy =
        e.op == Op::Select ||
        (e.type == kernel::Type::Bool && (e.op == Op::And || e.op == Op::Or));
    for (size_t i = 0; i < e.operands.size(); ++i) {
      const auto size = out.size();
      operands.push_back(value(e.operands[i]));
      if (lazy && i && out.size() > size) {
        require(operands[0] != Unknown, "an access depends on data");
        out.insert(size, "\nwhere " + std::to_string(size_t(e.op)) + " " +
                             std::to_string(i) + " " +
                             std::to_string(operands[0]));
        out += "\nend";
      }
    }
    // Only integers and conditions take part in indices.
    if (e.type.isFloat() || e.type.width > 1 ||
        std::ranges::count(operands, Unknown))
      return Unknown;
    auto key = std::to_string(size_t(e.op)) + " " +
               std::to_string(size_t(e.type.element)) + " " +
               std::to_string(e.literal) + " " + std::to_string(e.reference);
    for (size_t i = 0; i < operands.size(); ++i)
      key += " " + std::to_string(operands[i]) + ":" +
             std::to_string(size_t(e.operands[i].type.element));
    return number(key);
  }
  void list(const std::vector<kernel::Statement> &statements) {
    for (const auto &s : statements)
      statement(s);
  }
  void statement(const kernel::Statement &s) {
    switch (s.kind) {
    case Kind::Let:
      values[s.reference] = value(s.values[0]);
      break;
    case Kind::Set: // variables that change are not used in indices
      value(s.values[0]);
      values[s.reference] = Unknown;
      break;
    case Kind::Store: {
      const auto index = needed(s.values[0]);
      value(s.values[1]);
      out += "\nstore " + std::to_string(s.reference) + " " +
             std::to_string(index);
      break;
    }
    case Kind::If: {
      const auto condition = value(s.values[0]);
      const auto size = out.size();
      list(s.body);
      const auto middle = out.size();
      list(s.otherwise);
      if (out.size() == size)
        break; // nothing to protect
      require(condition != Unknown, "an access depends on data");
      out.insert(middle, "\nelse");
      out.insert(size, "\nif " + std::to_string(condition));
      out += "\nend";
      break;
    }
    case Kind::For: {
      const auto first = needed(s.values[0]), last = needed(s.values[1]);
      values[s.reference] = number("counter " + std::to_string(counters++));
      out += "\nfor " + std::to_string(first) + " " + std::to_string(last);
      list(s.body);
      out += "\nend";
      break;
    }
    case Kind::GroupBarrier:
      out += "\nbarrier";
      break;
    default:
      require(false, "unexpected statement in a reduction");
    }
  }
};

// The proofs notice a missing barrier, pair and requirement.
void refutations() {
  const auto changed = [](SumKernelShape shape, const std::string &from,
                          const std::string &to) {
    auto text = sumKernelText(shape);
    const auto at = text.find(from);
    require(at != std::string::npos, "nothing to change: " + from);
    // The time limit leaves room for other tests at the same time.
    return kernel::verifyKernel(
        kernel::parseKernel(text.replace(at, from.size(), to)), 20000);
  };
  SumKernelShape shared, alone;
  shared.threads = 8;
  shared.layout = SumLayout::Between, shared.leaves = 8;
  alone.leaves = 0, alone.length = 20;
  require(changed(shared, "(barrier)", "").races == kernel::Verdict::Refuted,
          "no race without a barrier");
  require(changed(shared, "(u32 2)) (u32 0))", "(u32 1)) (u32 0))").races ==
              kernel::Verdict::Refuted,
          "no race between pairs that overlap");
  require(changed(shared, "(lt k length)", "(le k length)").bounds ==
              kernel::Verdict::Refuted,
          "no outer index behind the last element");
  require(
      changed(alone, "(requires (le (mul rows (u32 20)) (length input)))", "")
              .bounds == kernel::Verdict::Refuted,
      "no outer index in a short input");
}
// Each process proves its part of the kernels. The verifier itself uses several
// threads.
void proofs(size_t part, size_t parts) {
  const auto begin = std::chrono::steady_clock::now();
  const auto all = allKernels();
  std::map<std::string, std::string> outlines; // the text of one of the kernels
  std::map<std::string, SumKernelShape> shapes;
  Outline outline;
  for (const auto &shape : all) {
    auto text = sumKernelText(shape);
    const auto key = outline.run(kernel::parseKernel(text));
    if (outlines.emplace(key, std::move(text)).second)
      shapes.emplace(key, shape);
  }
  require(outlines.size() < all.size() / 6,
          "types and reductions differ in more than arithmetic");
  size_t i = 0, proven = 0;
  std::string open;
  for (const auto &[key, text] : outlines) {
    if (i++ % parts != part)
      continue;
    const auto v = kernel::verifyKernel(kernel::parseKernel(text), 20000);
    if (v.races == kernel::Verdict::Proven &&
        v.bounds == kernel::Verdict::Proven)
      ++proven;
    else
      open += "\n" + describe(shapes.at(key)) + ": " + v.raceDetail + " " +
              v.boundsDetail;
  }
  require(open.empty(), "not proven:" + open);
  std::cout << all.size() << " reduction kernels have " << outlines.size()
            << " outlines; " << proven << " of them proven in "
            << std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                             begin)
                   .count()
            << " s\n";
}

SumPlan planOf(size_t length, size_t rows, SumLayout layout, Reduction kind) {
  const auto n = int64_t(length), r = int64_t(rows);
  const auto shape = layout == SumLayout::Rows ? std::vector<int64_t>{r, n}
                     : layout == SumLayout::Columns
                         ? std::vector<int64_t>{n, r}
                         : std::vector<int64_t>{r / 3, n, 3};
  return makeSumPlan(shape, layout == SumLayout::Rows ? 1 : int(layout) - 1,
                     kind);
}
// Runs all dispatches in the interpreter, which also reports data races, outer
// indices and reads of undefined memory.
void run(const SumPlan &plan, MetalElementType type, std::mt19937 &random) {
  const auto program = exportSumMetal(plan, type);
  const bool half = type == MetalElementType::F16,
             isFloat = type != MetalElementType::I32;
  std::vector<uint32_t> elements(plan.inputCount); // f16 as f32
  auto input = std::make_unique<DeviceBuffer>(plan.inputCount * (half ? 2 : 4));
  for (size_t i = 0; i < elements.size(); ++i) {
    uint32_t bits = random();
    if (half) {
      // Magnitudes near one, and sometimes any number, infinity or NaN.
      const auto h = uint16_t(bits % 19 ? (bits & 0x83ff) | 0x3800 : bits);
      reinterpret_cast<uint16_t *>(input->contents().data())[i] = h;
      elements[i] = std::bit_cast<uint32_t>(widenHalf(h));
    } else {
      if (isFloat && bits % 61 < 4)
        bits = std::array{0x7f800000u, 0xff800000u, 0x7fa00001u,
                          0x80000001u}[bits % 61];
      else if (isFloat)
        bits = (bits & 0x83ffffff) | 0x3c000000;
      reinterpret_cast<uint32_t *>(input->contents().data())[i] = bits;
      elements[i] = bits;
    }
  }
  for (size_t i = 0; i < program.dispatches.size(); ++i) {
    const auto &d = program.dispatches[i];
    const auto k = kernel::parseKernel(program.kernels[d.kernel].text);
    auto output =
        std::make_unique<DeviceBuffer>(d.groupCount * k.arrays[1].type.bytes());
    require(d.arguments[0] == input->size() / k.arrays[0].type.bytes() &&
                d.arguments[1] == d.groupCount && d.threads == k.groupThreads(),
            "a dispatch misstates its buffers or threads");
    const std::array buffers{input.get(), output.get()};
    kernel::InterpreterOptions options;
    options.reportBounds = true;
    runKernelCPU(k,
                 {buffers,
                  std::span(d.arguments).subspan(2),
                  {uint32_t(d.groups), 1, 1}},
                 options);
    input = std::move(output);
  }
  std::vector<uint32_t> expected(plan.outputCount);
  if (plan.reduction == Reduction::Sum)
    for (size_t row = 0; row < plan.outputCount; ++row) {
      std::vector<uint32_t> leaves(plan.length);
      for (size_t k = 0; k < plan.length; ++k)
        leaves[k] = elements[row / plan.inputStride * plan.baseStride +
                             row % plan.inputStride + k * plan.inputStride];
      expected[row] = treeSum(std::move(leaves), isFloat);
    }
  else
    reduceExtremumCPU(plan, isFloat, elements, expected);
  for (size_t i = 0; i < expected.size(); ++i) {
    const auto *bytes = input->contents().data();
    const uint32_t actual = half ? reinterpret_cast<const uint16_t *>(bytes)[i]
                                 : reinterpret_cast<const uint32_t *>(bytes)[i];
    const auto wanted = std::bit_cast<float>(expected[i]);
    const bool same = !isFloat || !std::isnan(wanted)
                          ? actual == (half ? roundHalf(wanted) : expected[i])
                      : half ? std::isnan(widenHalf(uint16_t(actual)))
                             : std::isnan(std::bit_cast<float>(actual));
    require(same, "result " + std::to_string(i) + " differs from the tree: " +
                      describe(program.kernels[0].shape));
  }
}
void launches() {
  const auto all = allKernels();
  std::set<std::string> known;
  for (const auto &shape : all)
    known.insert(describe(shape));
  // The kernels of many shapes are among those of the proofs. The exporter
  // checks the requirements of each launch.
  std::set<std::string> used;
  std::vector<size_t> lengths(300);
  for (size_t i = 0; i < lengths.size(); ++i)
    lengths[i] = i + 1;
  for (size_t length : {511, 512, 513, 65535, 65536, 65537, 1 << 20})
    lengths.push_back(length);
  for (auto type : Types)
    for (size_t rows : {3, 2047, 2049})
      for (auto layout :
           {SumLayout::Rows, SumLayout::Columns, SumLayout::Between})
        for (auto length : lengths)
          for (const auto &k :
               exportSumMetal(planOf(length, rows, layout, Reduction::Sum),
                              type)
                   .kernels) {
            require(known.count(describe(k.shape)),
                    "a kernel without a proof: " + describe(k.shape));
            used.insert(describe(k.shape));
          }
  require(used.size() * 3 == all.size(),
          "proofs of kernels that no reduction uses");
  std::mt19937 random(42);
  size_t programs = 0;
  for (auto type : Types)
    for (auto reduction : Reductions)
      for (auto layout :
           {SumLayout::Rows, SumLayout::Columns, SumLayout::Between}) {
        for (size_t length : {1, 2, 5, 8, 13, 64, 200, 256, 257, 600})
          run(planOf(length, 3, layout, reduction), type, random), ++programs;
        for (size_t length : {1, 7, 8, 29, 64, 100})
          run(planOf(length, 2049, layout, reduction), type, random),
              ++programs;
      }
  // More than two dispatches.
  for (auto type : Types)
    run(planOf(65537, 1, SumLayout::Rows, Reduction::Sum), type, random),
        ++programs;
  std::cout << programs << " reductions agree with the documented tree in the "
            << "interpreter\n";
}
} // namespace
int main(int argc, char **argv) {
  try {
    const std::string mode = argc > 1 ? argv[1] : "launches";
    if (mode == "launches")
      launches();
    else if (mode == "refutations")
      refutations();
    else if (mode == "proofs")
      proofs(argc > 2 ? std::stoul(argv[2]) : 0,
             argc > 3 ? std::stoul(argv[3]) : 1);
    else
      throw std::runtime_error("expected launches, proofs or refutations");
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
