// The self-test must find a wrong number in every group, name it, and ignore
// the bits of NaNs. CLIChecks.py runs it without wrong numbers.
#include "src/tensor/MatmulGPU.h"
#include "src/tensor/TensorProgramSession.h"
#include "src/tools/SelfTest.h"
#include <cstdint>
#include <cstring>
#include <iostream>
#include <map>
#include <stdexcept>
using namespace sconeml;
namespace {
void require(bool ok, const std::string &message) {
  if (!ok)
    throw std::runtime_error(message);
}
// A program of each group, a target, and what the report says about it.
struct Fault {
  std::string group, program, target;
  size_t byte; // whose lowest bit changes
  std::string report;
  bool fast = false;
  bool changed = false;
};
} // namespace
int main(int argc, char **argv) {
  try {
    const bool strict =
        argc == 2 && std::string_view(argv[1]) == "--require-metal";
    require(argc == 1 || strict, "self-test contracts [--require-metal]");
    const bool metal = tensor::residentTensorMetalIsAvailable();
    require(metal || !strict, "real Metal required");
    std::vector<Fault> faults{
        {"elementwise operations", "casts of i32", "CPU", 0,
         "casts of i32 on the CPU: the digest is 0x"},
        {"elementary functions", "f16 functions of all numbers", "CPU", 0,
         "f16 functions of all numbers on the CPU: the digest is 0x"},
        {"compute kernels", "atomic operations", "interpreter", 0,
         "atomic operations on the interpreter: the digest is 0x"}};
    if (metal)
      faults = {
          {"elementwise operations", "i32 arithmetic", "backend optimized", 8,
           "i32 arithmetic with backend optimized: result 0 has 1 wrong of "
           "65536 numbers, first [2] = "},
          {"elementary functions", "f16 functions of all numbers",
           "backend metal", 2,
           "f16 functions of all numbers with backend metal: result 0 has 1 "
           "wrong of 65536 numbers, first [1] = 0x"},
          {"sums and extrema", "f32 reductions of long rows",
           "backend resident", 16,
           "f32 reductions of long rows with backend resident: result 0 has 1 "
           "wrong of 5 numbers, first [4] = 0x"},
          {"movements", "movements by index", "CPU", 0,
           "movements by index on the CPU: the digest is 0x"},
          {"products of matrices", "f32 33x65x31", "kernel tiled16", 4,
           "f32 33x65x31 with kernel tiled16: result 0 has 1 wrong of 1023 "
           "numbers, first [1] = 0x"},
          {"larger programs", "attention", "backend optimized", 0,
           "attention with backend optimized: result 0 has 1 wrong"},
          {"training", "training", "backend optimized", 0,
           "training with backend optimized: result 0 has 1 wrong of 48"},
          {"compute kernels", "SIMD groups", "Metal", 0,
           "SIMD groups with Metal: result 0 has 1 wrong of 24576 numbers"},
          {"fast matmul", "f32 200x300x264", "kernel fast", 2,
           "errors exceed the bound", true}};
    std::map<std::string, size_t> nans; // changed ones, of each target
    std::string report;
    llvm::raw_string_ostream out(report);
    const bool passed = tools::selfTest(out, [&](const std::string &program,
                                                 const std::string &target,
                                                 std::span<std::byte> result) {
      for (auto &fault : faults)
        if (!fault.changed && fault.program == program &&
            fault.target == target) {
          result[fault.byte] ^= std::byte{1};
          fault.changed = true;
        }
      // Not wrong: other signs and payloads.
      if (program != "f32 arithmetic of special values")
        return;
      for (size_t i = 0; i < result.size(); i += 4) {
        uint32_t bits;
        std::memcpy(&bits, &result[i], 4);
        if ((bits & 0x7fffffff) <= 0x7f800000)
          continue;
        bits ^= 0x80000000 | uint32_t(1 + i % 1000);
        std::memcpy(&result[i], &bits, 4);
        ++nans[target];
      }
    });
    std::cout << report;
    require(!passed, "wrong results passed");
    require(report.find("does not work correctly") != std::string::npos,
            "the verdict is missing");
    size_t wrong = 0;
    for (size_t at = 0; (at = report.find("WRONG", at)) != std::string::npos;
         ++at)
      ++wrong;
    size_t expected = 0, lines = 0;
    for (const auto &fault : faults) {
      if (fault.fast && !tensor::metalHasMatrixInstructions())
        continue;
      ++expected;
      require(fault.changed, "never ran: " + fault.program);
      require(report.find("\n  " + fault.report) != std::string::npos,
              "not reported: " + fault.report);
      // The line of the group is the last one that is not indented.
      auto at = report.find("\n  " + fault.report);
      while (report[at + 1] == ' ')
        at = report.rfind('\n', at - 1);
      require(report.compare(at + 1, fault.group.size(), fault.group) == 0,
              "in another group: " + fault.report);
    }
    for (size_t at = 0; (at = report.find("\n  ", at)) != std::string::npos;
         ++at)
      ++lines;
    require(wrong == expected && lines == expected,
            "something else is reported as wrong");
    require(nans.size() == (metal ? 4 : 1) && nans["CPU"] > 100,
            "NaNs were not changed");
    std::cout << "self-test contracts passed\n";
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
