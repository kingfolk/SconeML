#include "src/equality/ValueProver.h"
#include "src/equality/ProgramValues.h"
#include "src/kernel/KernelArithmetic.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <set>
#include <tuple>
#include <unordered_map>
namespace sconeml::equality {
namespace {
using namespace kernel;
constexpr uint32_t Sign = 0x80000000, Magnitude = 0x7fffffff,
                   LeastNormal = 0x00800000, Infinity = 0x7f800000;
constexpr size_t MaxTrials = 40, MaxEvaluated = 20'000'000;
// Of a question about parts, and how many may fail or need how long for it.
constexpr size_t MaxPart = 250, MaxFailures = 40;
constexpr uint32_t PartTimeoutMs = 1000, MaxFailedMs = 10000;

bool isFloat(Element e) { return e == Element::F32 || e == Element::F16; }
bool isNaN(Element e, uint32_t bits) {
  return e == Element::F32   ? (bits & Magnitude) > Infinity
         : e == Element::F16 ? (bits & 0x7fff) > 0x7c00
                             : false;
}
// Operations on integers of which the order does not matter.
bool isSet(const ValueNode &n) {
  switch (n.op) {
  case ValueOp::And:
  case ValueOp::Or:
  case ValueOp::Xor:
    return true;
  case ValueOp::Add:
    return n.element == Element::U32;
  case ValueOp::Minimum:
  case ValueOp::Maximum:
    return n.element != Element::F32;
  default:
    return false;
  }
}
bool isSameSet(const ValueNode &a, const ValueNode &b) {
  return isSet(a) && a.op == b.op && a.element == b.element;
}
bool isCommutative(const ValueNode &n) {
  return n.op == ValueOp::Add || n.op == ValueOp::Multiply ||
         n.op == ValueOp::Equal || n.op == ValueOp::FlushProduct ||
         n.op == ValueOp::FusedMultiplyAdd;
}

class Prover {
public:
  Prover(Values &values, const Trials &trials, uint32_t timeoutMs)
      : v(values), trials(trials), timeoutMs(timeoutMs) {}

  std::vector<std::optional<OpenPart>> prove(std::vector<ValuePair> pairs) {
    const auto original = pairs;
    merge(pairs);
    // The smallest open parts of each pair.
    std::vector<ValuePair> parts;
    std::map<Part, size_t> known;
    std::map<Part, bool> extrema;
    struct Use {
      size_t part;
      const OpenPart *step; // to which it belongs
    };
    std::vector<std::vector<Use>> of(pairs.size());
    for (size_t i = 0; i < pairs.size(); ++i)
      for (const auto &[part, step] : split(pairs[i], extrema)) {
        const auto [found, isNew] =
            known.try_emplace(Part(part.a, part.b, part.element), parts.size());
        if (isNew)
          parts.push_back(part);
        of[i].push_back({found->second, step});
      }
    std::vector<bool> proven(parts.size());
    const auto isProven = [&](size_t i) {
      return std::all_of(of[i].begin(), of[i].end(),
                         [&](const Use &use) { return proven[use.part]; });
    };
    // The others, with any numbers in place of what is common, and as they are.
    std::vector<ValuePair> questions;
    std::vector<size_t> partOf, pairOf;
    for (size_t i = 0; i < parts.size(); ++i) {
      if (proven[i])
        continue;
      if (auto leaves = commonParts(v, parts[i].a, parts[i].b, MaxPart)) {
        questions.push_back(parts[i]);
        questions.back().leaves = std::move(*leaves);
        partOf.push_back(i);
      }
      questions.push_back(parts[i]);
      partOf.push_back(i);
    }
    for (size_t i = 0; i < pairs.size(); ++i)
      if (!isProven(i)) {
        questions.push_back(original[i]);
        pairOf.push_back(i);
      }
    // They get more time than the small ones before.
    std::erase_if(answered, [](const auto &x) { return !x.second; });
    const auto answers = proveEqual(v, questions, timeoutMs, &answered);
    std::vector<bool> asWhole(pairs.size());
    for (size_t i = 0; i < partOf.size(); ++i)
      if (answers[i])
        proven[partOf[i]] = true;
    for (size_t i = 0; i < pairOf.size(); ++i)
      asWhole[pairOf[i]] = answers[partOf.size() + i];
    std::vector<std::optional<OpenPart>> result(pairs.size());
    for (size_t i = 0; i < pairs.size(); ++i)
      if (!asWhole[i])
        for (const auto &[part, step] : of[i])
          if (!proven[part]) {
            result[i] = step ? *step : OpenPart{parts[part].a, parts[part].b};
            break;
          }
    return result;
  }

private:
  using Part = std::tuple<ValueId, ValueId, Element>;
  Values &v;
  const Trials &trials;
  const uint32_t timeoutMs;
  KnownPairs answered;
  size_t failures = 0;
  std::chrono::steady_clock::duration failed{};
  std::map<Part, OpenPart> steps; // that are open, of extrema
  // Of the values that the last sample needed, by trial.
  std::vector<std::vector<uint32_t>> bits;

  void sample(std::span<const ValuePair> pairs) {
    std::vector<ValueId> roots;
    for (const auto &pair : pairs)
      if (pair.a != pair.b)
        roots.push_back(pair.a), roots.push_back(pair.b);
    bits.clear();
    const auto count =
        std::clamp<size_t>(MaxEvaluated / v.size(), 2, MaxTrials);
    std::vector<uint32_t> spare;
    for (size_t trial = 0; bits.size() < count && trial < 3 * count; ++trial) {
      // Numbers must be equal on devices of both kinds, unless tiny numbers do
      // not count.
      const bool flushes = v.tiny() == Tiny::Exact && trial % 2;
      auto e = v.evaluate(roots, trials(trial), flushes);
      if (v.tiny() == Tiny::Never && !e.ordinary)
        spare = std::move(e.bits);
      else
        bits.push_back(std::move(e.bits));
    }
    if (bits.empty())
      bits.push_back(std::move(spare));
  }
  bool seemsEqual(ValueId a, ValueId b, Element element) const {
    return a == b || std::all_of(bits.begin(), bits.end(), [&](const auto &x) {
             return x[a] == x[b] ||
                    (isNaN(element, x[a]) && isNaN(element, x[b]));
           });
  }
  bool ask(ValuePair pair) {
    if (failures >= MaxFailures ||
        failed > std::chrono::milliseconds(MaxFailedMs))
      return false;
    const auto before = answered.size();
    const auto start = std::chrono::steady_clock::now();
    const bool result = proveEqual(
        v, {&pair, 1}, std::min(timeoutMs, PartTimeoutMs), &answered)[0];
    if (!result && answered.size() != before) {
      ++failures;
      failed += std::chrono::steady_clock::now() - start;
    }
    return result;
  }

  // Makes parts one that are equal.
  void merge(std::vector<ValuePair> &pairs) {
    for (int round = 0; round < 3; ++round) {
      sample(pairs);
      const bool changed = sweep(pairs);
      if (!changed)
        return;
      std::vector<ValueId> roots;
      for (const auto &pair : pairs)
        roots.push_back(pair.a), roots.push_back(pair.b);
      roots = v.canonical(roots);
      bool isDone = true;
      for (size_t i = 0; i < pairs.size(); ++i) {
        pairs[i].a = roots[2 * i], pairs[i].b = roots[2 * i + 1];
        isDone = isDone && pairs[i].a == pairs[i].b;
      }
      if (isDone)
        return;
    }
    sample(pairs);
  }
  bool sweep(std::vector<ValuePair> &pairs) {
    const auto end = ValueId(v.size());
    // Bits: a program needs the value, a kernel does, and it is part of a sum
    // or the like.
    enum : uint8_t { OfProgram = 1, OfKernel = 2, Inner = 4 };
    std::vector<uint8_t> use(end);
    for (const auto &pair : pairs)
      if (pair.a != pair.b)
        use[pair.a] |= OfProgram, use[pair.b] |= OfKernel;
    for (auto x = end; x-- > 1;)
      if (use[x])
        for (auto operand : v[x].operands)
          if (operand)
            use[operand] |= (use[x] & (OfProgram | OfKernel)) |
                            (isSameSet(v[x], v[operand]) ? Inner : 0);
    // Values that may be equal have the same bits and use the same inputs, as
    // far as the first and the last one tell.
    std::vector<std::array<ValueId, 2>> inputs(end, {end, 0});
    const auto form = [&](ValueId x) {
      uint64_t h = uint64_t(inputs[x][0]) << 32 | inputs[x][1];
      for (const auto &trial : bits)
        h = (h ^ (h >> 29) ^ trial[x]) * 0x9e3779b97f4a7c15u;
      return h ^ (h >> 32);
    };
    const auto isCandidate = [&](ValueId x) {
      const auto &n = v[x];
      return n.op != ValueOp::Constant && n.op != ValueOp::Input &&
             n.op != ValueOp::Unknown && !isCondition(v, x) &&
             !(use[x] & Inner) &&
             std::any_of(bits.begin(), bits.end(), [&](const auto &trial) {
               return trial[x] != bits[0][x];
             });
    };
    std::unordered_map<uint64_t, std::vector<ValueId>> found;
    for (ValueId x = 1; x < end; ++x) {
      if (!use[x])
        continue;
      const auto &n = v[x];
      if (n.op == ValueOp::Input || n.op == ValueOp::Unknown)
        inputs[x] = {x, x};
      for (auto operand : n.operands)
        if (operand) {
          inputs[x][0] = std::min(inputs[x][0], inputs[operand][0]);
          inputs[x][1] = std::max(inputs[x][1], inputs[operand][1]);
        }
      if ((use[x] & OfProgram) && isCandidate(x))
        if (auto &same = found[form(x)]; same.size() < 3)
          same.push_back(x);
    }
    std::vector<ValueId> image(end);
    bool changed = false;
    for (ValueId x = 1; x < end; ++x) {
      if (!(use[x] & OfKernel))
        continue;
      image[x] = x;
      if (use[x] & OfProgram)
        continue;
      const auto operands = v[x].operands;
      const auto y = v.rebuild(
          x, {image[operands[0]], image[operands[1]], image[operands[2]]});
      image[x] = y;
      if ((y < end && (use[y] & OfProgram)) || !isCandidate(x))
        continue;
      const auto same = found.find(form(x));
      if (same == found.end())
        continue;
      for (auto other : same->second)
        if (auto leaves = commonParts(v, other, y, MaxPart);
            leaves && ask({other, y, Element::U32, std::move(*leaves)})) {
          image[x] = other;
          changed = true;
          break;
        }
    }
    for (auto &pair : pairs)
      if (pair.a != pair.b) {
        changed = changed || image[pair.b] != pair.b;
        pair.b = image[pair.b];
      }
    return changed;
  }

  // The parts from which a pair is made by the same operations, or nothing if
  // they differ in a trial.
  std::optional<std::vector<ValuePair>> operands(const ValuePair &pair) const {
    const auto &a = v[pair.a], &b = v[pair.b];
    if (a.op != b.op || a.element != b.element || a.to != b.to ||
        a.op == ValueOp::Constant || a.op == ValueOp::Input ||
        a.op == ValueOp::Unknown)
      return {};
    // The bits of a NaN do not matter to operations on numbers. Others may pass
    // them on.
    const auto typeOf = [&](size_t i) {
      switch (a.op) {
      case ValueOp::Select:
        return i ? pair.element : Element::U32;
      case ValueOp::Negate:
      case ValueOp::Absolute:
      case ValueOp::Flush:
      case ValueOp::Positive:
      case ValueOp::Minimum:
      case ValueOp::Maximum:
        return a.element == pair.element ? pair.element : Element::U32;
      default:
        return isFloat(a.element) ? a.element : Element::U32;
      }
    };
    std::vector<ValuePair> result;
    const auto match = [&](ValueId x, ValueId y, Element element) {
      if (!seemsEqual(x, y, element))
        return false;
      if (x != y)
        result.push_back({x, y, element});
      return true;
    };
    if (isSet(a)) {
      auto x = members(pair.a), y = members(pair.b);
      if (x.size() != y.size())
        return {};
      std::vector<ValueId> onlyX, onlyY;
      std::set_difference(x.begin(), x.end(), y.begin(), y.end(),
                          std::back_inserter(onlyX));
      std::set_difference(y.begin(), y.end(), x.begin(), x.end(),
                          std::back_inserter(onlyY));
      for (auto member : onlyX) {
        const auto found =
            std::find_if(onlyY.begin(), onlyY.end(), [&](ValueId other) {
              return seemsEqual(member, other, Element::U32);
            });
        if (found == onlyY.end())
          return {};
        result.push_back({member, *found, Element::U32});
        onlyY.erase(found);
      }
      return result;
    }
    const auto all = [&](bool swapped) {
      result.clear();
      for (size_t i = 0; i < 3; ++i)
        if (!match(a.operands[i], b.operands[swapped && i < 2 ? 1 - i : i],
                   typeOf(i)))
          return false;
      return true;
    };
    if (all(false) || (isCommutative(a) && all(true)))
      return result;
    return {};
  }
  // Of an operation without order.
  std::vector<ValueId> members(ValueId root) const {
    std::vector<ValueId> open{root}, result;
    while (!open.empty()) {
      const auto x = open.back();
      open.pop_back();
      if (result.size() + open.size() > 100'000)
        return {root};
      if (isSameSet(v[root], v[x]))
        open.insert(open.end(), {v[x].operands[0], v[x].operands[1]});
      else
        result.push_back(x);
    }
    std::sort(result.begin(), result.end());
    return result;
  }
  // The smallest parts that must be equal for the pair to be, without extrema
  // that are proven, and for parts of others the step that is open.
  using OpenValues = std::pair<ValuePair, const OpenPart *>;
  std::vector<OpenValues> split(const ValuePair &pair,
                                std::map<Part, bool> &extrema) {
    if (pair.a == pair.b)
      return {};
    std::vector<OpenValues> open{{pair, nullptr}}, result;
    std::set<Part> seen;
    while (!open.empty()) {
      auto [part, step] = open.back();
      open.pop_back();
      if (!seen.insert({part.a, part.b, part.element}).second)
        continue;
      if (seen.size() > 100'000 || result.size() > 1000)
        return {{pair, nullptr}};
      const auto [known, isNew] =
          extrema.try_emplace(Part(part.a, part.b, part.element), false);
      if (isNew)
        known->second = isExtremum(part);
      if (known->second)
        continue;
      if (const auto own = steps.find(known->first);
          !step && own != steps.end())
        step = &own->second;
      const auto smaller = operands(part);
      if (!smaller)
        result.push_back({part, step});
      else
        for (auto next = smaller->rbegin(); next != smaller->rend(); ++next)
          open.push_back({*next, step});
    }
    return result;
  }

  // Whether both are the greatest or the least number of the same ones.
  bool isExtremum(const ValuePair &pair) {
    if (!isFloat(pair.element))
      return false;
    for (const auto &[key, maximum] : keys(pair.a)) {
      if (fromOrderKey(v, pair.element, key, maximum) != pair.a)
        continue;
      // An f32 number that is rounded at the end has the same order.
      const auto &n = v[pair.b];
      const bool isRounded = pair.element == Element::F16 &&
                             n.op == ValueOp::Convert &&
                             n.element == Element::F32;
      std::optional<OpenPart> open;
      const auto found =
          isRounded ? follow(n.operands[0], Element::F32, maximum, open)
                    : follow(pair.b, pair.element, maximum, open);
      if (open)
        steps.emplace(Part(pair.a, pair.b, pair.element), std::move(*open));
      if (!found)
        return false;
      std::vector<ValuePair> same{
          {pair.a, fromOrderKey(v, pair.element, *found, maximum),
           pair.element}};
      const std::array roots{same[0].a, same[0].b};
      const auto ordered = v.canonical(roots);
      same[0].a = ordered[0], same[0].b = ordered[1];
      auto own = std::move(bits);
      if (same[0].a != same[0].b)
        merge(same);
      bits = std::move(own);
      if (same[0].a == same[0].b)
        return true;
      if (auto other = differentNumber(same[0], maximum))
        steps.emplace(Part(pair.a, pair.b, pair.element), std::move(*other));
      return false;
    }
    return false;
  }
  // A number that only the program and one that only the kernel has in a row.
  std::optional<OpenPart> differentNumber(const ValuePair &pair,
                                          bool maximum) const {
    const auto a = keys(pair.a), b = keys(pair.b);
    if (a.empty() || b.empty())
      return {};
    const auto x = members(a[0].first), y = members(b[0].first);
    const auto only = [&](const auto &from, const auto &other) -> ValueId {
      for (auto key : from)
        if (!std::binary_search(other.begin(), other.end(), key))
          return numberOf(key);
      return 0;
    };
    const auto own = only(x, y), others = only(y, x);
    if (!own || !others)
      return {};
    return OpenPart{own, others,
                    maximum ? OpenPart::Kind::Greatest : OpenPart::Kind::Least};
  }
  // From the form that orderKey gives a key.
  ValueId numberOf(ValueId key) const {
    const auto &n = v[key], &isNaN = v[n.operands[0]],
               &magnitude = v[isNaN.operands[1]];
    return n.op == ValueOp::Select && isNaN.op == ValueOp::Less &&
                   magnitude.op == ValueOp::And
               ? magnitude.operands[0]
               : key;
  }
  // Integer extrema near a value, and whether they are maxima.
  std::vector<std::pair<ValueId, bool>> keys(ValueId root) const {
    std::vector<ValueId> open{root};
    std::vector<std::pair<ValueId, bool>> result;
    for (size_t i = 0; i < open.size() && i < 30; ++i) {
      const auto &n = v[open[i]];
      if (n.element == Element::I32 &&
          (n.op == ValueOp::Maximum || n.op == ValueOp::Minimum))
        result.push_back({open[i], n.op == ValueOp::Maximum});
      if (numberOf(open[i]) != open[i]) // a row of one number
        result.push_back({open[i], v[n.operands[1]].literal == Magnitude});
      for (auto operand : n.operands)
        if (operand)
          open.push_back(operand);
    }
    return result;
  }
  // One or two values, the smaller one first, and 0 for none.
  using Cut = std::array<ValueId, 2>;
  static constexpr size_t MaxCuts = 8;
  struct Cuts {
    std::array<Cut, MaxCuts> cuts{};
    uint8_t size = 0;
    // Keeps those of which all values are far down.
    void add(Cut cut) {
      const auto before = [](const Cut &x, const Cut &y) {
        return std::pair(x[1] ? x[1] : x[0], x[0]) <
               std::pair(y[1] ? y[1] : y[0], y[0]);
      };
      size_t at = 0;
      while (at < size && before(cuts[at], cut))
        ++at;
      if (at == MaxCuts || (at < size && cuts[at] == cut))
        return;
      if (size < MaxCuts)
        ++size;
      for (size_t i = size - 1; i > at; --i)
        cuts[i] = cuts[i - 1];
      cuts[at] = cut;
    }
  };
  static std::optional<Cut> join(const Cut &x, const Cut &y) {
    Cut result{};
    size_t count = 0;
    for (auto value : {x[0], x[1], y[0], y[1]}) {
      if (!value || (count && result[0] == value) ||
          (count == 2 && result[1] == value))
        continue;
      if (count == 2)
        return {};
      result[count++] = value;
    }
    if (count == 2 && result[1] < result[0])
      std::swap(result[0], result[1]);
    return result;
  }
  static uint32_t keyOf(Element element, uint32_t x, bool maximum) {
    if (element == Element::F16)
      x = arithmetic::apply(Op::Convert, Element::F16, Element::F32, x, 0, 0);
    if (isNaN(Element::F32, x))
      return maximum ? Magnitude : Sign;
    if ((x & Magnitude) < LeastNormal)
      x &= Sign;
    return x & Sign ? x ^ Magnitude : x;
  }
  // The key of a number that is computed step by step, where each step gives
  // the extremum of two numbers. Steps are found by their operands: a value
  // that depends on others only through one or two of them is a function of
  // these, and the solver tells whether it is the right one. By induction, a
  // number then has the greatest or least of the keys of all operands.
  // Otherwise `open` is the first step that seems right but is not proven.
  std::optional<ValueId> follow(ValueId root, Element element, bool maximum,
                                std::optional<OpenPart> &open) {
    std::vector<uint8_t> used(root + 1);
    used[root] = 1;
    size_t count = 0;
    for (auto x = root + 1; x-- > 1;)
      if (used[x]) {
        ++count;
        for (auto operand : v[x].operands)
          used[operand] = 1;
      }
    if (count > 1'000'000 || root >= bits[0].size())
      return {};
    std::vector<Cuts> all(root + 1);
    std::unordered_map<ValueId, ValueId> found; // the keys of extrema
    std::unordered_map<ValueId, Cut> unproven;
    const auto key = [&](ValueId x) {
      const auto known = found.find(x);
      return known == found.end() ? orderKey(v, element, x, maximum)
                                  : known->second;
    };
    const auto larger = [&](ValueId x, ValueId y) {
      return v.apply(maximum ? Op::Maximum : Op::Minimum, Element::I32,
                     Element::I32, x, y);
    };
    const auto isStep = [&](ValueId x, const Cut &cut) {
      for (const auto &trial : bits) {
        if (element == Element::F16 &&
            (trial[x] | trial[cut[0]] | trial[cut[1]]) > 0xffff)
          return false; // it is no f16 number
        auto expected = keyOf(element, trial[cut[0]], maximum);
        if (cut[1]) {
          const auto other = int32_t(keyOf(element, trial[cut[1]], maximum));
          expected = uint32_t(maximum ? std::max(int32_t(expected), other)
                                      : std::min(int32_t(expected), other));
        }
        if (keyOf(element, trial[x], maximum) != expected)
          return false;
      }
      auto wanted = orderKey(v, element, cut[0], maximum);
      if (cut[1])
        wanted = larger(wanted, orderKey(v, element, cut[1], maximum));
      // Every f16 number has the key of one number only, but the solver does
      // not know this of conversions. An f32 number may be tiny.
      ValuePair pair =
          element == Element::F16
              ? ValuePair{wanted, orderKey(v, element, x, maximum),
                          Element::U32}
              : ValuePair{fromOrderKey(v, element, wanted, maximum), x,
                          element};
      for (auto leaf : cut)
        if (leaf)
          pair.leaves.push_back(
              {leaf, v[leaf].normal ||
                         (element == Element::F32 && found.contains(leaf))});
      if (pair.a == pair.b || ask(std::move(pair)))
        return true;
      unproven.try_emplace(x, cut);
      return false;
    };
    for (ValueId x = 1; x <= root; ++x) {
      if (!used[x])
        continue;
      const auto n = v[x];
      auto &own = all[x];
      if (n.op == ValueOp::Constant) {
        own.add({});
        continue;
      }
      if (n.op != ValueOp::Input && n.op != ValueOp::Unknown) {
        Cuts joined;
        joined.add({});
        for (auto operand : n.operands) {
          if (!operand)
            continue;
          Cuts next;
          for (size_t i = 0; i < joined.size; ++i)
            for (size_t k = 0; k < all[operand].size; ++k)
              if (const auto cut = join(joined.cuts[i], all[operand].cuts[k]))
                next.add(*cut);
          joined = next;
        }
        own = joined;
        if (!isCondition(v, x))
          for (size_t i = 0; i < joined.size; ++i)
            if (const auto &cut = joined.cuts[i]; cut[0] && isStep(x, cut)) {
              found[x] =
                  cut[1] ? larger(key(cut[0]), key(cut[1])) : key(cut[0]);
              // Later steps use this one, or repeat a part of it.
              if (cut[1]) {
                own = {};
                own.add(cut);
              }
              break;
            }
      }
      if (!isCondition(v, x)) {
        own.size = uint8_t(std::min<size_t>(own.size, MaxCuts - 1));
        own.add({x, 0});
      }
    }
    if (const auto result = found.find(root); result != found.end())
      return result->second;
    // The only number of a row.
    if (v[root].op != ValueOp::Select &&
        (element == Element::F16 || v[root].normal))
      return key(root);
    for (auto x = root; unproven.contains(x);) {
      const auto cut = unproven.at(x);
      open =
          OpenPart{0,
                   x,
                   maximum ? OpenPart::Kind::Greatest : OpenPart::Kind::Least,
                   {cut[0]}};
      if (cut[1])
        open->of.push_back(cut[1]);
      x = 0;
      for (auto operand : cut)
        if (operand && !found.contains(operand) && unproven.contains(operand))
          x = operand;
    }
    return {};
  }
};
} // namespace
std::vector<std::optional<OpenPart>> proveInSteps(Values &values,
                                                  std::vector<ValuePair> pairs,
                                                  const Trials &trials,
                                                  uint32_t timeoutMs) {
  return Prover(values, trials, timeoutMs).prove(std::move(pairs));
}
} // namespace sconeml::equality
