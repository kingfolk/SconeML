// The solver z3 with a memory, for tests: name this program in SCONEML_Z3. It
// answers a script from the folder SCONEML_Z3_CACHE if the same version of z3
// has answered the same script with the same arguments before. Otherwise it
// runs z3, or the program that SCONEML_Z3_PROGRAM names, and keeps what it
// said, but only if it decided every question: a time limit or an error may not
// happen again. With SCONEML_Z3_CACHE_REFRESH it always runs z3 and keeps new
// answers.
#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <sys/wait.h>
#include <system_error>
#include <unistd.h>
#include <vector>
namespace {
namespace fs = std::filesystem;
// SHA-256 as in FIPS 180-4. Its constants are the first 32 bits of the
// fractions of the cube roots and square roots of the first primes.
std::string sha256(std::string data) {
  std::array<uint32_t, 64> k;
  std::array<uint32_t, 8> h;
  const auto root = [](unsigned __int128 n, int power) { // floor of the root
    unsigned __int128 low = 0, high = (unsigned __int128)1 << 36;
    while (high - low > 1) {
      const auto middle = (low + high) / 2;
      (power == 2 ? middle * middle : middle * middle * middle) <= n
          ? low = middle
          : high = middle;
    }
    return uint32_t(low);
  };
  for (unsigned n = 2, found = 0; found < 64; ++n) {
    bool prime = true;
    for (unsigned d = 2; d * d <= n; ++d)
      prime &= n % d != 0;
    if (!prime)
      continue;
    if (found < 8)
      h[found] = root((unsigned __int128)n << 64, 2);
    k[found++] = root((unsigned __int128)n << 96, 3);
  }
  const uint64_t bits = uint64_t(data.size()) * 8;
  data += char(0x80);
  data.append((120 - data.size() % 64) % 64, '\0');
  for (int i = 56; i >= 0; i -= 8)
    data += char(bits >> i);
  for (size_t at = 0; at < data.size(); at += 64) {
    std::array<uint32_t, 64> w;
    for (size_t i = 0; i < 16; ++i)
      w[i] = uint32_t(uint8_t(data[at + 4 * i])) << 24 |
             uint32_t(uint8_t(data[at + 4 * i + 1])) << 16 |
             uint32_t(uint8_t(data[at + 4 * i + 2])) << 8 |
             uint8_t(data[at + 4 * i + 3]);
    for (size_t i = 16; i < 64; ++i)
      w[i] =
          w[i - 16] + w[i - 7] +
          (std::rotr(w[i - 15], 7) ^ std::rotr(w[i - 15], 18) ^
           w[i - 15] >> 3) +
          (std::rotr(w[i - 2], 17) ^ std::rotr(w[i - 2], 19) ^ w[i - 2] >> 10);
    auto v = h;
    for (size_t i = 0; i < 64; ++i) {
      const auto s1 = std::rotr(v[4], 6) ^ std::rotr(v[4], 11) ^
                      std::rotr(v[4], 25),
                 s0 = std::rotr(v[0], 2) ^ std::rotr(v[0], 13) ^
                      std::rotr(v[0], 22);
      const auto t1 =
          v[7] + s1 + ((v[4] & v[5]) ^ (~v[4] & v[6])) + k[i] + w[i];
      const auto t2 = s0 + ((v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]));
      std::shift_right(v.begin(), v.end(), 1);
      v[4] += t1;
      v[0] = t1 + t2;
    }
    for (size_t i = 0; i < 8; ++i)
      h[i] += v[i];
  }
  std::string result;
  for (auto word : h)
    for (int i = 28; i >= 0; i -= 4)
      result += "0123456789abcdef"[word >> i & 15];
  return result;
}

[[noreturn]] void fail(const std::string &message, int status = 1) {
  std::cerr << "(error \"solver_cache: " << message << "\")\n";
  std::exit(status);
}
std::string variable(const char *name) {
  const char *value = std::getenv(name);
  return value ? value : "";
}
std::optional<std::string> readFile(const fs::path &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    return {};
  std::string text{std::istreambuf_iterator<char>(in), {}};
  if (in.bad())
    return {};
  return text;
}
// Other processes see all of a file or nothing. Nothing depends on it, so a
// full disk is no error.
void keep(const fs::path &path, const std::string &text) {
  auto partial = path;
  partial += "." + std::to_string(getpid()) + ".partial";
  std::ofstream out(partial, std::ios::binary);
  out << text;
  out.close();
  std::error_code ignored;
  if (out)
    fs::rename(partial, path, ignored);
  if (!out || ignored)
    fs::remove(partial, ignored);
}

struct Answer {
  int status;
  std::string text; // output and errors together
};
Answer run(const std::string &program, std::vector<std::string> arguments,
           const std::string &input) {
  std::FILE *in = std::tmpfile(), *out = std::tmpfile();
  if (!in || !out ||
      std::fwrite(input.data(), 1, input.size(), in) != input.size() ||
      std::fflush(in))
    fail("no temporary file");
  std::rewind(in);
  const auto child = fork();
  if (child < 0)
    fail("no new process");
  if (!child) {
    dup2(fileno(in), 0);
    dup2(fileno(out), 1);
    dup2(fileno(out), 2);
    std::vector<char *> list{const_cast<char *>(program.c_str())};
    for (auto &a : arguments)
      list.push_back(a.data());
    list.push_back(nullptr);
    execv(program.c_str(), list.data());
    _exit(127);
  }
  int status = 0;
  while (waitpid(child, &status, 0) < 0 && errno == EINTR) {
  }
  Answer result{WIFEXITED(status) ? WEXITSTATUS(status) : 1, {}};
  std::rewind(out);
  std::array<char, 65536> part;
  while (const auto n = std::fread(part.data(), 1, part.size(), out))
    result.text.append(part.data(), n);
  return result;
}
// Whether every question has an answer that z3 would give again.
bool decided(const std::string &text) {
  std::istringstream lines(text);
  bool any = false;
  for (std::string line; std::getline(lines, line);) {
    any |= line == "sat" || line == "unsat";
    if (line == "unknown" || line == "timeout" || line == "unsupported" ||
        line.find("(error") != std::string::npos)
      return false;
  }
  return any && text.back() == '\n';
}
fs::path findProgram(const std::string &name) {
  if (name.find('/') != std::string::npos)
    return name;
  std::istringstream folders(variable("PATH"));
  for (std::string folder; std::getline(folders, folder, ':');)
    if (const auto path = fs::path(folder.empty() ? "." : folder) / name;
        !access(path.c_str(), X_OK) && !fs::is_directory(path))
      return path;
  return {};
}
// What `z3 --version` says, which is asked once for each file.
std::string versionOf(const fs::path &program, const fs::path &folder) {
  struct stat s;
  if (stat(program.c_str(), &s))
    fail("no solver " + program.string(), 127);
#ifdef __APPLE__
  const auto time = s.st_mtimespec;
#else
  const auto time = s.st_mtim;
#endif
  std::ostringstream file;
  file << fs::canonical(program).string() << '\0' << s.st_size << ' '
       << s.st_ino << ' ' << time.tv_sec << ' ' << time.tv_nsec;
  const auto path = folder / ("version-" + sha256(file.str()));
  if (auto known = readFile(path); known && !known->empty())
    return *known;
  const auto answer = run(program, {"--version"}, "");
  if (answer.status || answer.text.empty())
    fail(program.string() + " does not say its version", answer.status);
  keep(path, answer.text);
  return answer.text;
}
int solve(const std::vector<std::string> &arguments) {
  const auto chosen = variable("SCONEML_Z3_PROGRAM");
  const auto program = findProgram(chosen.empty() ? "z3" : chosen);
  if (program.empty())
    fail("no solver z3", 127);
  const std::string script{std::istreambuf_iterator<char>(std::cin), {}};
  const fs::path folder = variable("SCONEML_Z3_CACHE");
  if (folder.empty())
    fail("SCONEML_Z3_CACHE names no folder");
  fs::create_directories(folder);
  // Lengths keep the parts apart.
  std::string key = "1\n";
  auto parts = arguments;
  parts.push_back(versionOf(program, folder));
  parts.push_back(script);
  for (const auto &part : parts)
    key += std::to_string(part.size()) + "\n" + part;
  const auto path = folder / sha256(key);
  if (variable("SCONEML_Z3_CACHE_REFRESH").empty())
    if (const auto known = readFile(path); known && decided(*known)) {
      // So that answers without any use can be found and removed.
      const auto now = fs::file_time_type::clock::now();
      std::error_code ignored;
      if (now - fs::last_write_time(path, ignored) > std::chrono::hours(24))
        fs::last_write_time(path, now, ignored);
      std::cout << *known << std::flush;
      return std::cout ? 0 : 1;
    }
  const auto answer = run(program, arguments, script);
  if (!answer.status && decided(answer.text))
    keep(path, answer.text);
  std::cout << answer.text << std::flush;
  return std::cout ? answer.status : 1;
}
} // namespace
int main(int argc, char **argv) {
  std::vector<std::string> arguments(argv + 1, argv + argc);
  if (arguments.size() == 1 && arguments[0] == "--sha256") { // for its test
    std::cout << sha256({std::istreambuf_iterator<char>(std::cin), {}}) << '\n';
    return 0;
  }
  try {
    return solve(arguments);
  } catch (const std::exception &e) {
    fail(e.what());
  }
}
