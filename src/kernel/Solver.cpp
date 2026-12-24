#include "src/kernel/Solver.h"
#include <array>
#include <cerrno>
#include <cstdlib>
#include <fcntl.h>
#include <spawn.h>
#include <stdexcept>
#include <sys/wait.h>
#include <system_error>
#include <unistd.h>
extern char **environ;
namespace sconeml::kernel::smt {
namespace {
[[noreturn]] void fail() {
  throw std::system_error(errno, std::generic_category(),
                          "kernel verification: temporary file");
}
// Unlinked files, not pipes: a solver that stops early cannot signal the
// writer, and no other child of the process can keep the reader waiting.
class TemporaryFile {
public:
  TemporaryFile() {
    const char *directory = std::getenv("TMPDIR");
    std::string path =
        std::string(directory && *directory ? directory : "/tmp") +
        "/sconeml-XXXXXX";
    id = mkostemp(path.data(), O_CLOEXEC);
    if (id < 0)
      fail();
    unlink(path.c_str());
  }
  ~TemporaryFile() { close(id); }
  TemporaryFile(const TemporaryFile &) = delete;
  TemporaryFile &operator=(const TemporaryFile &) = delete;
  void write(const std::string &text) {
    for (size_t done = 0; done < text.size();) {
      const auto n = pwrite(id, text.data() + done, text.size() - done,
                            static_cast<off_t>(done));
      if (n < 0 && errno != EINTR)
        fail();
      done += n > 0 ? size_t(n) : 0;
    }
  }
  std::string read() const {
    std::string result;
    std::array<char, 4096> block;
    while (true) {
      const auto n = pread(id, block.data(), block.size(),
                           static_cast<off_t>(result.size()));
      if (n < 0 && errno != EINTR)
        fail();
      if (n == 0)
        return result;
      result.append(block.data(), n > 0 ? size_t(n) : 0);
    }
  }
  int descriptor() const { return id; }

private:
  int id;
};
[[noreturn]] void missing(const std::string &program,
                          const std::string &reason) {
  throw std::runtime_error("kernel verification runs the solver z3, but " +
                           program + " did not start" + reason +
                           "; install z3 or name it in SCONEML_Z3");
}
} // namespace
std::string solve(const std::string &script, uint32_t timeoutMs,
                  size_t queries) {
  TemporaryFile input, output;
  input.write("(set-option :timeout " + std::to_string(timeoutMs) + ")\n" +
              script);
  const char *chosen = std::getenv("SCONEML_Z3");
  std::string program = chosen && *chosen ? chosen : "z3", in = "-in",
              // Seconds for the whole process, should it ignore the option.
      limit = "-T:" + std::to_string(uint64_t(timeoutMs) * queries / 1000 + 5);
  char *arguments[] = {program.data(), in.data(), limit.data(), nullptr};
  posix_spawn_file_actions_t actions;
  posix_spawn_file_actions_init(&actions);
  posix_spawn_file_actions_adddup2(&actions, input.descriptor(), 0);
  posix_spawn_file_actions_adddup2(&actions, output.descriptor(), 1);
  posix_spawn_file_actions_adddup2(&actions, output.descriptor(), 2);
  pid_t id = 0;
  const int status =
      posix_spawnp(&id, program.c_str(), &actions, nullptr, arguments, environ);
  posix_spawn_file_actions_destroy(&actions);
  if (status)
    missing(program, ": " + std::generic_category().message(status));
  int code = 0;
  while (waitpid(id, &code, 0) < 0 && errno == EINTR) {
  }
  // Some systems report a missing program only here.
  if (WIFEXITED(code) && WEXITSTATUS(code) == 127)
    missing(program, "");
  return output.read();
}
} // namespace sconeml::kernel::smt
