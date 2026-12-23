#ifndef SCONEML_TUNER_H
#define SCONEML_TUNER_H
#include "src/runtime/DeviceBuffer.h"
#include <chrono>
#include <vector>
namespace sconeml::runtime {
// Finds the fastest of several implementations of the same computation:
//
//   Tuner tuner("blur 1024", {"tile8", "tile16"});
//   while (auto candidate = tuner.next())
//     launch(*candidate);
//   use(tuner.choice());
//
// The choice is remembered by key and device for the process, so the loop does
// not run for a known key. Candidates take turns, so changes of the device
// clock affect all of them, and slow ones drop out early. Device time counts,
// or host time for a candidate that submits no device work. All calls and
// launches belong to one thread. Measure while the device is otherwise idle.
class Tuner {
public:
  // Names identify candidates in the remembered choices; list the preferred one
  // first, because it wins when others are not clearly faster.
  Tuner(std::string key, std::vector<std::string> names);
  // The candidate to launch now, or nothing once the choice is made. Throws if
  // measured work failed.
  std::optional<size_t> next();
  // The candidate just returned by next cannot run here.
  void reject();
  size_t choice() const;

private:
  struct Candidate {
    std::string name;
    double milliseconds; // fastest launch so far
    size_t repeat = 1;   // launches per turn
    bool active = true;
  };
  std::string key;
  std::vector<Candidate> candidates;
  std::optional<size_t> chosen;
  size_t current = 0, launched = 0, round = 0;
  double spent = 0;
  std::optional<DeviceTimer> timer;
  std::chrono::steady_clock::time_point begin;
  void measure();
  void advance();
  void decide();
};
// Remembered choices as a text file: a header, then a line per choice with
// device, key and candidate separated by tabs. A choice only affects speed.
// Loading adds to the known choices and returns false if there is no file.
bool loadTuning(const std::string &path);
void saveTuning(const std::string &path);
} // namespace sconeml::runtime
#endif
