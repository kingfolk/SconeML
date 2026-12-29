// The matmuls of tensor programs as kernels. `launches` checks which kernels
// they take and runs them in the interpreter, which needs no GPU. `proofs`
// shows with z3 that no kernel but the fast one has a data race or an index
// outside a buffer, whatever the sizes of the launch, `family` that these are
// the proofs of all kernels, and `refutations` that they fail for wrong ones.
#include "src/kernel/KernelRuntime.h"
#include "src/kernel/KernelVerifier.h"
#include "src/tensor/Half.h"
#include "src/tensor/MatmulGPU.h"
#include "test/runner/KernelOutline.h"
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <map>
#include <mutex>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <thread>
using namespace sconeml::tensor;
using sconeml::runtime::DeviceBuffer;
using sconeml::test::KernelOutline;
namespace kernel = sconeml::kernel;
namespace {
void require(bool ok, const std::string &message) {
  if (!ok)
    throw std::runtime_error(message);
}
std::string describe(const MatmulKernelShape &s) {
  const auto operand = [](const MatmulOperandShape &o) {
    return std::string(o.half ? "f16" : "f32") + " layout " +
           std::to_string(int(o.layout)) + " with " +
           std::to_string(o.batchTerms) + " batch terms";
  };
  return "kernel " + std::to_string(int(s.kernel)) + ", left " +
         operand(s.left) + ", right " + operand(s.right) + ", " +
         (s.halfResult ? "f16" : "f32") + " result, " +
         std::to_string(s.block.rows) + "x" + std::to_string(s.block.columns) +
         " outputs" + (s.held ? ", held" : "");
}
constexpr std::array<size_t, 5> Extents{1, 2, 3, 4, 8};
constexpr size_t MaxBatchTerms = 6; // rank eight, less the matrix axes
std::vector<MatmulOperandShape> operands(bool blocked) {
  std::vector<MatmulOperandShape> result;
  for (bool half : {false, true})
    for (size_t terms = 0; terms <= MaxBatchTerms; ++terms) {
      if (blocked)
        for (auto layout : {MatmulLayout::Terms, MatmulLayout::Lines})
          result.push_back({half, layout, terms});
      result.push_back({half, MatmulLayout::Strided, terms});
    }
  return result;
}
// Every kernel that a matmul can take, whatever its shape, if the batches of
// an operand have at most six terms.
std::vector<MatmulKernelShape> allKernels() {
  std::vector<MatmulKernelShape> result;
  for (bool half : {false, true}) {
    for (auto kernel : {MatmulKernel::Baseline, MatmulKernel::Tiled16})
      for (const auto &left : operands(false))
        for (const auto &right : operands(false))
          result.push_back({kernel, left, right, half});
    for (const auto &left : operands(true))
      for (const auto &right : operands(true))
        for (auto rows : Extents)
          for (auto columns : Extents)
            for (bool held : {false, true})
              result.push_back({MatmulKernel::Blocked,
                                left,
                                right,
                                half,
                                {rows, columns},
                                held});
  }
  return result;
}
// Some of them, in which not all parts vary at once.
std::vector<MatmulKernelShape> someKernels() {
  std::vector<MatmulKernelShape> result;
  for (auto kernel : {MatmulKernel::Baseline, MatmulKernel::Tiled16})
    for (const auto &operand : operands(false))
      result.push_back({kernel, operand, operand});
  for (const auto &operand : operands(true))
    for (bool half : {false, true})
      for (bool held : {false, true})
        for (auto extent : Extents) {
          const MatmulOperandShape other{half};
          result.push_back({MatmulKernel::Blocked,
                            operand,
                            other,
                            false,
                            {extent, 1},
                            held});
          result.push_back({MatmulKernel::Blocked,
                            other,
                            operand,
                            false,
                            {1, extent},
                            held});
        }
  for (auto rows : Extents)
    for (auto columns : Extents)
      for (bool half : {false, true})
        result.push_back(
            {MatmulKernel::Blocked, {half}, {half}, false, {rows, columns}});
  return result;
}
// The outlines of the accesses to the two operands, the output and the shared
// arrays. An index into an operand needs only its strides and the extents of
// its matrices, and one into the output only its shape.
std::vector<std::string> outlines(const MatmulKernelShape &s) {
  const auto k = kernel::parseKernel(matmulKernelText(s));
  std::vector<std::string> result;
  for (size_t array = 0; array < k.arrays.size(); ++array) {
    const std::string other = array == 0 ? "right" : "left";
    const auto relevant = [&](const std::string &name) {
      if (name == "rows" || name == "columns" || name == "matrix")
        return s.kernel == MatmulKernel::Baseline || array >= 2 ||
               name == (array ? "columns" : "rows");
      return !name.starts_with(other) &&
             (array < 2 || !name.starts_with("right"));
    };
    result.push_back(KernelOutline(k, array, relevant).kernel());
  }
  return result;
}
std::map<std::string, std::string> provenOutlines() { // and a kernel of each
  std::map<std::string, std::string> result;
  for (const auto &shape : someKernels()) {
    size_t array = 0;
    for (auto &outline : outlines(shape))
      result.emplace(std::move(outline), "array " + std::to_string(array++) +
                                             " of " + describe(shape));
  }
  return result;
}
double since(std::chrono::steady_clock::time_point begin) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - begin)
      .count();
}
// Each process proves its part of the outlines. The verifier itself uses
// several threads.
void proofs(size_t part, size_t parts) {
  const auto begin = std::chrono::steady_clock::now();
  const auto all = provenOutlines();
  size_t i = 0, proven = 0;
  std::string open;
  for (const auto &[text, name] : all) {
    if (i++ % parts != part)
      continue;
    const auto v = kernel::verifyKernel(kernel::parseKernel(text), 20000);
    if (v.proven())
      ++proven;
    else
      open += "\n" + name + ": " + v.raceDetail + " " + v.boundsDetail + " " +
              v.readDetail + " " + v.loopDetail + "\n" +
              text;
  }
  require(open.empty(), "not proven:" + open);
  std::cout << proven << " of " << all.size()
            << " outlines of matmul kernels proven in " << since(begin)
            << " s\n";
}
// Every kernel has only outlines that the proofs cover. A step above one checks
// a sample of the blocked kernels, nearly all of the list: one of each `step`
// that follow each other, and not always the one at the same place, since the
// shapes in the list repeat.
void family(size_t step) {
  require(step > 0, "the step of a sample is zero");
  const auto begin = std::chrono::steady_clock::now();
  const auto proven = provenOutlines();
  auto all = allKernels();
  const size_t total = all.size();
  size_t kept = 0;
  for (size_t i = 0; i < total; ++i)
    if (all[i].kernel != MatmulKernel::Blocked || i % step == i / step % step)
      all[kept++] = all[i];
  all.resize(kept);
  std::atomic<size_t> next = 0;
  std::mutex mutex;
  std::string problem;
  std::vector<std::thread> threads;
  for (size_t t = 0;
       t < std::clamp(std::thread::hardware_concurrency(), 1u, 4u); ++t)
    threads.emplace_back([&] {
      try {
        for (size_t i; (i = next++) < all.size();)
          for (const auto &outline : outlines(all[i]))
            require(proven.contains(outline),
                    "no proof for " + describe(all[i]) + ":\n" + outline);
      } catch (const std::exception &e) {
        const std::lock_guard lock(mutex);
        problem = e.what();
        next = all.size();
      }
    });
  for (auto &thread : threads)
    thread.join();
  require(problem.empty(), problem);
  std::cout << all.size() << " of " << total << " matmul kernels have only the "
            << proven.size() << " proven outlines, found in " << since(begin)
            << " s\n";
}
// The proofs notice wrong indices, blocks that overlap, and missing
// requirements and barriers.
void refutations() {
  using kernel::Verdict;
  const auto changed = [](const MatmulKernelShape &shape, size_t array,
                          const std::string &from, const std::string &to) {
    auto text = matmulKernelText(shape);
    const auto at = text.find(from);
    require(at != std::string::npos, "nothing to change: " + from);
    const auto k = kernel::parseKernel(text.replace(at, from.size(), to));
    return kernel::verifyKernel(
        kernel::parseKernel(
            KernelOutline(k, array, [](const std::string &) { return true; })
                .kernel()),
        20000);
  };
  const MatmulKernelShape baseline, tiled{MatmulKernel::Tiled16, {}, {}},
      blocked{MatmulKernel::Blocked,
              {false, MatmulLayout::Terms},
              {false, MatmulLayout::Lines},
              false,
              {2, 2}},
      exact{MatmulKernel::Blocked,
            {true, MatmulLayout::Terms},
            {true, MatmulLayout::Lines}};
  require(changed(baseline, 2, "(lt cell (mul batches matrix))", "(bool true)")
                  .bounds == Verdict::Refuted,
          "no outer index of a thread without an output");
  require(changed(tiled, 3, "(barrier)", "").races == Verdict::Refuted,
          "no race without a barrier");
  require(changed(blocked, 2, "(le firstRow row)", "(bool true)").races ==
              Verdict::Refuted,
          "no race between blocks that overlap");
  require(changed(exact, 0, "(sub fours (u32 1))", "fours").bounds ==
              Verdict::Refuted,
          "no outer index behind the last term");
  require(changed(blocked, 1, "(requires (le (u32 2) columns))", "").bounds ==
              Verdict::Refuted,
          "no outer index in a result smaller than the block");
}

// A matmul of [batch..., m, k] and [batch..., k, n]. Strides are those of the
// buffer of each operand, whose axes may have another order.
struct Problem {
  MatmulPlan plan;
  std::array<std::vector<int64_t>, 2> shapes;
};
std::vector<int64_t> strides(const std::vector<int64_t> &shape,
                             const std::vector<size_t> &order) {
  std::vector<int64_t> result(shape.size());
  int64_t stride = 1;
  for (size_t i = order.size(); i-- > 0; stride *= shape[order[i]])
    result[order[i]] = stride;
  return result;
}
Problem randomProblem(std::mt19937 &random) {
  const auto pick = [&](std::initializer_list<int64_t> values) {
    return values.begin()[random() % values.size()];
  };
  const int64_t m = pick({1, 2, 3, 4, 5, 7, 9, 16, 17, 33}),
                n = pick({1, 2, 3, 4, 6, 8, 11, 16, 18, 35}),
                k = pick({1, 2, 3, 4, 6, 15, 17, 31, 32, 33, 37, 66});
  Problem result;
  auto &[left, right] = result.shapes;
  for (size_t axes = random() % 4; axes; --axes) {
    const int64_t extent = 1 + random() % 3;
    left.push_back(random() % 3 ? extent : 1);
    right.push_back(random() % 3 ? extent : 1);
  }
  if (random() % 4 == 0)
    left.clear();
  left.insert(left.end(), {m, k});
  right.insert(right.end(), {k, n});
  result.plan = makeMatmulPlan(left, right);
  const auto order = [&](const std::vector<int64_t> &shape) {
    std::vector<size_t> axes(shape.size());
    std::iota(axes.begin(), axes.end(), 0);
    if (const auto kind = random() % 4; kind == 1)
      std::swap(axes[axes.size() - 1], axes[axes.size() - 2]);
    else if (kind == 2)
      std::shuffle(axes.begin(), axes.end(), random);
    return strides(shape, axes);
  };
  auto &p = result.plan;
  p.leftStrides = order(left);
  p.rightStrides = order(right);
  for (auto *type : {&p.leftType, &p.rightType, &p.outputType})
    *type = random() % 2 ? TensorDType::F32 : TensorDType::F16;
  return result;
}
// Numbers whose products and sums are often tiny, near the smallest normal
// number, or neither, by chunks of terms.
std::vector<float> numbers(size_t count, bool half, bool tiny,
                           std::mt19937 &random) {
  std::vector<float> result(count);
  for (auto &x : result) {
    const uint32_t r = random();
    const uint32_t exponent = half   ? 103 + r % (tiny ? 12 : 40)
                              : tiny ? (r % 5 ? 55 + r % 50 : r % 2)
                                     : 120 + r % 14;
    // Generators may return wider numbers than they make.
    const uint32_t fraction = r % 3 ? random() & 0x7fffff : 0x7fffff;
    x = std::bit_cast<float>((r & 0x80000000) | exponent << 23 | fraction);
    if (r % 97 == 0)
      x = std::bit_cast<float>(r % 2 ? 0x7f800000u : 0xffc00000u);
    if (half)
      x = widenHalf(roundHalf(x));
  }
  return result;
}
bool isTiny(double x) { return std::fabs(x) < 0x1p-126; }
float flushed(float x) { return isTiny(x) ? std::copysign(0.0f, x) : x; }
// The documented profile, term by term.
std::vector<float> reference(const Problem &problem,
                             const std::vector<float> &a,
                             const std::vector<float> &b) {
  const auto &p = problem.plan;
  const auto axes = p.batchAxes();
  std::vector<float> result;
  for (size_t batch = 0; batch < p.batch; ++batch) {
    const auto start = [&](const std::vector<int64_t> &shape,
                           const std::vector<int64_t> &strides) {
      size_t rest = batch, at = 0;
      for (size_t i = 0; i < axes.size(); ++i) { // from the last axis
        const size_t index = rest % axes[axes.size() - 1 - i];
        rest /= axes[axes.size() - 1 - i];
        if (i + 2 < shape.size() && shape[shape.size() - 3 - i] != 1)
          at += index * strides[shape.size() - 3 - i];
      }
      return at;
    };
    const auto &x = p.leftStrides, &y = p.rightStrides;
    const auto left = start(problem.shapes[0], x),
               right = start(problem.shapes[1], y);
    for (size_t i = 0; i < p.m; ++i)
      for (size_t j = 0; j < p.n; ++j) {
        float total = 0;
        for (size_t k = 0; k < p.k; ++k) {
          const double product =
              double(flushed(
                  a[left + i * x[x.size() - 2] + k * x[x.size() - 1]])) *
              flushed(b[right + k * y[y.size() - 2] + j * y[y.size() - 1]]);
          total += isTiny(product) ? std::copysign(0.0f, float(product))
                                   : float(product);
          if (isTiny(total))
            total = 0;
        }
        result.push_back(total);
      }
  }
  return result;
}
std::unique_ptr<DeviceBuffer> buffer(const std::vector<float> &values,
                                     bool half) {
  auto result = std::make_unique<DeviceBuffer>(values.size() * (half ? 2 : 4));
  for (size_t i = 0; i < values.size(); ++i)
    if (half) {
      const auto h = roundHalf(values[i]);
      std::memcpy(result->contents().data() + 2 * i, &h, 2);
    } else
      std::memcpy(result->contents().data() + 4 * i, &values[i], 4);
  return result;
}
// Runs a kernel in the interpreter, which also reports data races, outer
// indices and reads of undefined memory.
void run(const Problem &problem, const MatmulMetalProgram &program,
         const std::vector<float> &a, const std::vector<float> &b,
         const std::vector<float> &expected, uint32_t lanes) {
  const auto &p = problem.plan;
  const auto isHalf = [](TensorDType type) { return type == TensorDType::F16; };
  const auto left = buffer(a, isHalf(p.leftType)),
             right = buffer(b, isHalf(p.rightType)),
             output = buffer(std::vector<float>(p.outputCount),
                             isHalf(p.outputType));
  auto k = kernel::parseKernel(matmulKernelText(*program.shape));
  k.subgroup = lanes;
  std::array<uint32_t, 3> groups{uint32_t(p.outputCount), 1, 1};
  if (const auto grid = planMatmulGrid(program.variant, p)) {
    require(grid->threadsX == k.group[0] && grid->threadsY == k.group[1],
            "a plan misstates the threads of a group");
    groups = {uint32_t(grid->launch.groupsX), uint32_t(grid->launch.groupsY),
              uint32_t(grid->launch.groupsZ)};
  }
  require(
      std::equal(program.arguments.begin(), program.arguments.begin() + 3,
                 std::array{p.leftCount, p.rightCount, p.outputCount}.begin()),
      "a plan misstates its buffers");
  const std::array buffers{left.get(), right.get(), output.get()};
  kernel::InterpreterOptions options;
  options.reportBounds = true;
  runKernelCPU(k, {buffers, std::span(program.arguments).subspan(3), groups},
               options);
  for (size_t i = 0; i < expected.size(); ++i) {
    const auto *bytes = output->contents().data();
    uint16_t h;
    uint32_t w;
    std::memcpy(&h, bytes + 2 * i, 2);
    bool same;
    if (isHalf(p.outputType))
      same = std::isnan(expected[i]) ? std::isnan(widenHalf(h))
                                     : h == roundHalf(expected[i]);
    else {
      std::memcpy(&w, bytes + 4 * i, 4);
      same = std::isnan(expected[i])
                 ? std::isnan(std::bit_cast<float>(w))
                 : w == std::bit_cast<uint32_t>(expected[i]);
    }
    require(same, "output " + std::to_string(i) +
                      " differs from the profile: " + describe(*program.shape));
  }
}
void launches(size_t count) {
  std::set<std::string> known, used;
  for (const auto &shape : allKernels())
    known.insert(describe(shape));
  std::mt19937 random(42);
  std::map<MatmulKernel, size_t> runs;
  for (size_t i = 0; i < count; ++i) {
    const auto problem = randomProblem(random);
    const auto &p = problem.plan;
    std::vector<MatmulVariant> variants{{MatmulKernel::Baseline},
                                        {MatmulKernel::Tiled16}};
    for (size_t j = 0; j < 2; ++j)
      variants.push_back(
          {MatmulKernel::Blocked,
           {size_t(1) << random() % 4, size_t(1) << random() % 4}});
    const bool tiny = random() % 2;
    const auto a = numbers(p.leftCount, p.leftType == TensorDType::F16, tiny,
                           random),
               b = numbers(p.rightCount, p.rightType == TensorDType::F16, tiny,
                           random);
    const auto expected = reference(problem, a, b);
    for (const auto &variant : variants) {
      // The exporter checks the requirements of the launch.
      const auto program = exportMatmulMetal(p, variant);
      if (program.shape->left.batchTerms <= MaxBatchTerms &&
          program.shape->right.batchTerms <= MaxBatchTerms)
        require(known.contains(describe(*program.shape)),
                "a kernel without a proof: " + describe(*program.shape));
      used.insert(describe(*program.shape));
      // The threads of a group share a SIMD group of 32 lanes, or they do not.
      run(problem, program, a, b, expected, random() % 3 ? 32 : 8);
      ++runs[variant.kernel];
    }
  }
  std::cout << runs[MatmulKernel::Baseline] << " baseline, "
            << runs[MatmulKernel::Tiled16] << " tiled and "
            << runs[MatmulKernel::Blocked]
            << " blocked matmuls agree with the documented profile in the "
            << "interpreter, with " << used.size() << " kernels\n";
}
} // namespace
int main(int argc, char **argv) {
  try {
    const std::string mode = argc > 1 ? argv[1] : "launches";
    const auto number = [&](int i, size_t otherwise) {
      return argc > i ? std::stoul(argv[i]) : otherwise;
    };
    if (mode == "launches")
      launches(number(2, 150));
    else if (mode == "refutations")
      refutations();
    else if (mode == "family")
      family(number(2, 1));
    else if (mode == "proofs")
      proofs(number(2, 0), number(3, 1));
    else
      throw std::runtime_error(
          "expected launches, family, proofs or refutations");
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
