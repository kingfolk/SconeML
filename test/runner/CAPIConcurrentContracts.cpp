#include <array>
#include <barrier>
#include <bit>
#include <exception>
#include <iostream>
#include <memory>
#include <sconeml.h>
#include <stdexcept>
#include <thread>
using Builder =
    std::unique_ptr<sconeml_builder, decltype(&sconeml_builder_release)>;
using Program =
    std::unique_ptr<sconeml_program, decltype(&sconeml_program_release)>;
using Result =
    std::unique_ptr<sconeml_result, decltype(&sconeml_result_release)>;
int main() {
  std::barrier<> gate(3);
  std::array<std::exception_ptr, 3> errors{};
  std::array<std::thread, 3> threads;
  for (size_t kind = 0; kind < 3; ++kind)
    threads[kind] = std::thread([&, kind] {
      bool arrived = false;
      try {
        sconeml_error error{};
        auto check = [&](sconeml_status s) {
          if (s != SCONEML_OK)
            throw std::runtime_error(error.message);
        };
        int64_t shape[] = {2, 2};
        sconeml_argument arg{"x", shape, 2, 4};
        sconeml_builder *raw = nullptr;
        check(sconeml_builder_create(kind == 2 ? SCONEML_F32 : SCONEML_I32,
                                     &arg, 1, &raw, &error));
        Builder builder(raw, sconeml_builder_release);
        size_t input, out, one;
        check(sconeml_builder_input(raw, 0, &input, &error));
        if (kind == 0) {
          check(sconeml_builder_constant(raw, 1, &one, &error));
          check(sconeml_builder_binary(raw, SCONEML_ADD, input, one, &out,
                                       &error));
        } else if (kind == 1)
          check(sconeml_builder_sum(raw, input, 0, 0, &out, &error));
        else
          check(sconeml_builder_binary(raw, SCONEML_MATMUL, input, input, &out,
                                       &error));
        sconeml_program *p = nullptr;
        check(sconeml_builder_finish(raw, out, &p, &error));
        Program program(p, sconeml_program_release);
        std::array<uint32_t, 4> values{1, 2, 3, 4};
        if (kind == 2)
          for (size_t i = 0; i < values.size(); ++i)
            values[i] = std::bit_cast<uint32_t>(float(i + 1));
        sconeml_tensor tensor{arg, values.data()};
        arrived = true;
        gate.arrive_and_wait();
        // This process has done no CPU execution before the barrier: each
        // operator family first reaches native initialization concurrently.
        for (int iteration = 0; iteration < 8; ++iteration) {
          sconeml_result *r = nullptr;
          check(sconeml_program_execute(p, &tensor, 1, nullptr, &r, &error));
          Result result(r, sconeml_result_release);
          sconeml_result_view view{};
          check(sconeml_result_get_view(r, &view, &error));
          bool correct;
          if (kind == 0)
            correct = view.count == 4 && view.bits[0] == 2 && view.bits[3] == 5;
          else if (kind == 1)
            correct = view.count == 1 && view.bits[0] == 10;
          else
            correct = view.count == 4 &&
                      std::bit_cast<float>(view.bits[0]) == 7 &&
                      std::bit_cast<float>(view.bits[3]) == 22;
          if (!correct)
            throw std::runtime_error("independent concurrent result mismatch");
        }
      } catch (...) {
        errors[kind] = std::current_exception();
        if (!arrived)
          gate.arrive_and_drop();
      }
    });
  for (auto &thread : threads)
    thread.join();
  for (auto error : errors)
    if (error) {
      try {
        std::rethrow_exception(error);
      } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
      }
      return 1;
    }
  std::cout << "Concurrent cold-start map/sum/matmul C ABI execution passed\n";
}
