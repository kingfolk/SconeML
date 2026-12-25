#include "src/tools/KernelMutants.h"
#include <algorithm>
#include <atomic>
#include <exception>
#include <mutex>
#include <numeric>
#include <optional>
#include <random>
#include <thread>
namespace sconeml::tools {
namespace {
using kernel::Kernel;
using kernel::Verdict;
using Case = KernelSpecification::Case;
class Mutants {
public:
  Mutants(const KernelSpecification &specification,
          const std::vector<Case> &cases, uint32_t timeoutMs)
      : specification(specification), timeoutMs(timeoutMs) {
    for (const auto &c : cases)
      known.push_back(&c);
    // Small ones are the fastest to reject something.
    std::stable_sort(known.begin(), known.end(), [](auto *a, auto *b) {
      return elements(*a) < elements(*b);
    });
  }
  // Other sizes, unless the kernel itself is wrong there.
  void findOthers(const Kernel &kernel, uint32_t seed) {
    for (auto &c : specification.sample(seed, 16, {}, true))
      if (compare(kernel, c, 0).verdict != Verdict::Refuted)
        others.push_back(std::move(c));
  }
  // The first difference of a changed kernel that the specification accepts,
  // or nothing if it is as good as the kernel. Whether it was rejected is in
  // `rejected`.
  std::optional<std::pair<const Case *, equality::EqualityResult>>
  examine(const Kernel &mutant, bool &rejected) const {
    std::vector<const Case *> open;
    rejected = true;
    for (const auto *c : known) {
      const auto verdict = compare(mutant, *c, 0).verdict;
      if (verdict == Verdict::Refuted)
        return {};
      if (verdict == Verdict::Unproven)
        open.push_back(c);
    }
    for (const auto *c : open)
      if (compare(mutant, *c, timeoutMs).verdict != Verdict::Proven)
        return {};
    for (const auto &c : others) {
      auto result = compare(mutant, c, 0);
      if (!result.difference)
        continue;
      // It is wrong, and only the other properties can still reject it.
      rejected = !kernel::verifyKernel(mutant, timeoutMs).proven() ||
                 (specification.general &&
                  !equality::verifyGeneralResult(
                       mutant, specification.generalCase(mutant), timeoutMs)
                       .proven);
      if (rejected)
        return {};
      return std::pair{&c, std::move(result)};
    }
    rejected = false;
    return {};
  }

private:
  const KernelSpecification &specification;
  const uint32_t timeoutMs;
  std::vector<const Case *> known;
  std::vector<Case> others;

  static uint64_t elements(const Case &c) {
    uint64_t n = 0;
    for (const auto &v : c.program.values())
      n += uint64_t(std::accumulate(v.shape.begin(), v.shape.end(), int64_t(1),
                                    std::multiplies<>()));
    return n;
  }
  equality::EqualityResult compare(const Kernel &k, const Case &c,
                                   uint32_t limitMs) const {
    return equality::verifyKernelResult(
        k, specification.launch(k, c),
        {.timeoutMs = limitMs, .ignoreTiny = specification.ignoreTiny});
  }
};
} // namespace
MutantReport tryMutants(const std::string &text,
                        const KernelSpecification &specification,
                        const std::vector<Case> &cases,
                        std::pair<uint32_t, uint32_t> seed, size_t count,
                        uint32_t timeoutMs) {
  auto mutations = kernel::mutateKernel(text);
  // The first one, without statements, is always among them.
  std::mt19937 random(seed.first);
  for (size_t i = 1; i < mutations.size(); ++i)
    std::swap(mutations[i], mutations[i + random() % (mutations.size() - i)]);
  if (mutations.size() > count)
    mutations.resize(count);
  Mutants mutants(specification, cases, timeoutMs);
  mutants.findOthers(kernel::parseKernel(text), seed.second);

  std::vector<std::optional<MutantReport::Weak>> weak(mutations.size());
  std::atomic<size_t> next = 0, rejected = 0, equal = 0;
  std::exception_ptr error;
  std::mutex guard;
  const auto work = [&] {
    try {
      for (size_t i; (i = next++) < mutations.size();) {
        auto mutant = kernel::parseKernel(mutations[i].text);
        bool isRejected = false;
        auto found = mutants.examine(mutant, isRejected);
        if (found)
          weak[i] = {mutations[i], std::move(mutant), *found->first,
                     std::move(found->second)};
        else
          ++(isRejected ? rejected : equal);
      }
    } catch (...) {
      next = mutations.size();
      std::lock_guard lock(guard);
      error = std::current_exception();
    }
  };
  // Each needs memory for all values of a launch.
  std::vector<std::thread> threads;
  for (unsigned i = 1;
       i < std::clamp(std::thread::hardware_concurrency() / 2, 1u, 4u); ++i)
    threads.emplace_back(work);
  work();
  for (auto &thread : threads)
    thread.join();
  if (error)
    std::rethrow_exception(error);
  MutantReport report{mutations.size(), rejected, equal, {}};
  for (auto &w : weak)
    if (w)
      report.weak.push_back(std::move(*w));
  return report;
}
} // namespace sconeml::tools
