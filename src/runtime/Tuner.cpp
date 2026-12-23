#include "src/runtime/Tuner.h"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <utility>
namespace sconeml::runtime {
namespace {
constexpr double TurnMs = 1, BudgetMs = 100, Similar = 1.03;
constexpr size_t MaxRepeat = 32, MinRounds = 3, MaxRounds = 8;
constexpr const char *Header = "sconeml-tuning 1";
struct Choices {
  std::mutex mutex;
  std::map<std::pair<std::string, std::string>, std::string> known;
};
Choices &choices() {
  static Choices *instance = new Choices;
  return *instance;
}
void checkText(const std::string &text) {
  if (text.empty() || std::any_of(text.begin(), text.end(), [](char c) {
        return static_cast<unsigned char>(c) < 32;
      }))
    throw std::invalid_argument(
        "tuning keys and names must be nonempty, without control characters");
}
} // namespace
Tuner::Tuner(std::string k, std::vector<std::string> names)
    : key(std::move(k)) {
  checkText(key);
  if (names.empty())
    throw std::invalid_argument("tuning needs a candidate");
  for (auto &name : names) {
    checkText(name);
    for (const auto &other : candidates)
      if (other.name == name)
        throw std::invalid_argument("tuning candidates need distinct names");
    candidates.push_back(
        {std::move(name), std::numeric_limits<double>::infinity()});
  }
  auto &c = choices();
  std::lock_guard lock(c.mutex);
  if (auto known = c.known.find({deviceName(), key}); known != c.known.end())
    for (size_t i = 0; i < candidates.size(); ++i)
      if (candidates[i].name == known->second)
        chosen = i;
}
std::optional<size_t> Tuner::next() {
  if (chosen)
    return std::nullopt;
  if (launched == candidates[current].repeat) {
    measure();
    advance();
    if (chosen)
      return std::nullopt;
  }
  if (!launched) {
    // Earlier work must not share the device with the measured work.
    waitForDevice();
    timer.emplace();
    begin = std::chrono::steady_clock::now();
  }
  ++launched;
  return current;
}
void Tuner::measure() {
  auto &c = candidates[current];
  // The turn starts again if its work failed and the caller goes on.
  const auto launches = std::exchange(launched, 0);
  auto ms = timer->finish();
  if (!ms)
    ms = std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - begin)
             .count();
  spent += *ms;
  c.milliseconds = std::min(c.milliseconds, *ms / double(launches));
  c.repeat = size_t(
      std::clamp(std::ceil(TurnMs / c.milliseconds), 1.0, double(MaxRepeat)));
}
void Tuner::reject() {
  if (chosen || !launched)
    throw std::logic_error("no tuning candidate to reject");
  candidates[current].active = false;
  launched = 0;
  advance();
}
void Tuner::advance() {
  auto isActive = [](const auto &c) { return c.active; };
  if (std::none_of(candidates.begin(), candidates.end(), isActive))
    throw std::runtime_error("no tuning candidate can run");
  do
    if (++current == candidates.size()) {
      current = 0;
      ++round;
      double fastest = std::numeric_limits<double>::infinity();
      for (const auto &c : candidates)
        fastest = std::min(fastest, c.milliseconds);
      // First launches include one-time costs.
      const double limit = fastest * (round == 1 ? 3 : 1.25);
      for (auto &c : candidates)
        c.active &= c.milliseconds <= limit;
      if (std::count_if(candidates.begin(), candidates.end(), isActive) == 1 ||
          round == MaxRounds || (round >= MinRounds && spent > BudgetMs))
        return decide();
    }
  while (!candidates[current].active);
}
void Tuner::decide() {
  double fastest = std::numeric_limits<double>::infinity();
  for (const auto &c : candidates)
    fastest = std::min(fastest, c.milliseconds);
  chosen =
      std::find_if(candidates.begin(), candidates.end(),
                   [&](const auto &c) {
                     return c.active && c.milliseconds <= fastest * Similar;
                   }) -
      candidates.begin();
  auto &c = choices();
  std::lock_guard lock(c.mutex);
  c.known[{deviceName(), key}] = candidates[*chosen].name;
}
size_t Tuner::choice() const {
  if (!chosen)
    throw std::logic_error("tuning has not finished");
  return *chosen;
}
bool loadTuning(const std::string &path) {
  std::ifstream in(path);
  if (!in) {
    if (std::filesystem::exists(path))
      throw std::runtime_error("cannot read tuning file " + path);
    return false;
  }
  std::string line;
  if (!std::getline(in, line) || line != Header)
    throw std::invalid_argument("not a tuning file: " + path);
  std::map<std::pair<std::string, std::string>, std::string> loaded;
  while (std::getline(in, line)) {
    const auto first = line.find('\t'),
               second =
                   first == line.npos ? line.npos : line.find('\t', first + 1);
    if (second == line.npos)
      throw std::invalid_argument("malformed tuning file: " + path);
    const auto device = line.substr(0, first),
               key = line.substr(first + 1, second - first - 1),
               name = line.substr(second + 1);
    for (const auto &text : {device, key, name})
      checkText(text);
    loaded[{device, key}] = name;
  }
  auto &c = choices();
  std::lock_guard lock(c.mutex);
  for (auto &[key, name] : loaded)
    c.known[key] = name;
  return true;
}
void saveTuning(const std::string &path) {
  // Readers never see a partial file.
  const auto temporary = path + ".tmp";
  {
    std::ofstream out(temporary, std::ios::trunc);
    out << Header << '\n';
    auto &c = choices();
    std::lock_guard lock(c.mutex);
    for (const auto &[key, name] : c.known)
      out << key.first << '\t' << key.second << '\t' << name << '\n';
    if (!out.flush())
      throw std::runtime_error("cannot write tuning file " + temporary);
  }
  std::filesystem::rename(temporary, path);
}
} // namespace sconeml::runtime
