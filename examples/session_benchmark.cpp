// Observational warm-session measurements; no timing gate. Every sample is
// checked against the first execution's bits.
#include "src/tensor/TensorProgramSession.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
using namespace sconeml::tensor;
namespace {
double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
const char *selected = nullptr;
void run(const char *name, const std::string &source,
         std::vector<std::pair<std::string, std::vector<int64_t>>> inputs,
         TensorProgramRunOptions options, size_t samples) {
  if (selected && std::strcmp(selected, name))
    return;
  std::mt19937 random(7);
  std::normal_distribution<float> normal;
  std::vector<std::vector<float>> storage;
  std::vector<ShapedTensorF32Argument> args;
  std::vector<ShapedTensorArgumentSpec> specs;
  for (const auto &[_, shape] : inputs) {
    auto &v = storage.emplace_back(tensorProgramElements(shape));
    for (auto &x : v)
      x = normal(random);
  }
  for (size_t i = 0; i < inputs.size(); ++i) {
    args.push_back({inputs[i].first, storage[i], inputs[i].second});
    specs.push_back({inputs[i].first, storage[i].size(), inputs[i].second});
  }
  auto session =
      compileTensorProgramMetal(prepareTensorProgram(source, specs), options);
  auto first = session.executeF32(args);
  std::vector<double> total, allocation, upload, encode, wait, gpu, readback;
  TensorProgramResidentStatistics s;
  for (size_t i = 0; i < samples; ++i) {
    auto begin = std::chrono::steady_clock::now();
    auto result = session.executeF32(args, &s);
    total.push_back(std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - begin)
                        .count());
    if (result.values.size() != first.values.size() ||
        std::memcmp(result.values.data(), first.values.data(),
                    first.values.size() * 4))
      std::abort();
    allocation.push_back(s.metal.allocationMs);
    upload.push_back(s.metal.uploadMs);
    encode.push_back(s.metal.encodeMs);
    wait.push_back(s.metal.waitMs);
    gpu.push_back(s.metal.gpuMs);
    readback.push_back(s.metal.readbackMs);
  }
  std::printf("%s,%zu,%zu,%zu,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n", name,
              samples, s.metal.dispatches, s.metal.bufferAllocations,
              median(total), median(allocation), median(upload), median(encode),
              median(wait), median(gpu), median(readback));
}
} // namespace
int main(int argc, char **argv) {
  if (!residentTensorMetalIsAvailable()) {
    std::fprintf(stderr, "session benchmark requires a Metal device\n");
    return 1;
  }
  size_t samples = argc > 1 ? std::strtoul(argv[1], nullptr, 10) : 21;
  selected = argc > 2 ? argv[2] : nullptr;
  if (!samples)
    return 2;
  std::puts("workload,samples,dispatches,allocations,total_ms,allocation_ms,"
            "upload_ms,encode_ms,wait_ms,gpu_ms,readback_ms");
  TensorProgramRunOptions o{TensorProgramBackend::MetalOptimized};
  run("matmul_64", "matmul(a,b)", {{"a", {64, 64}}, {"b", {64, 64}}}, o,
      samples);
  run("matmul_512", "matmul(a,b)", {{"a", {512, 512}}, {"b", {512, 512}}}, o,
      samples);
  run("matmul_1024", "matmul(a,b)", {{"a", {1024, 1024}}, {"b", {1024, 1024}}},
      o, samples);
  run("matmul_batch64x64", "matmul(a,b)",
      {{"a", {64, 64, 64}}, {"b", {64, 64, 64}}}, o, samples);
  run("transpose_1m", "transpose(a)", {{"a", {1024, 1024}}}, o, samples);
  run("map_add_transpose_1m", "a+transpose(b)",
      {{"a", {1024, 1024}}, {"b", {1024, 1024}}}, o, samples);
  run("map_add_1m", "a+b", {{"a", {1024, 1024}}, {"b", {1024, 1024}}}, o,
      samples);
  run("map_poly_1m", "a*b+a*a-b", {{"a", {1024, 1024}}, {"b", {1024, 1024}}}, o,
      samples);
  run("map_grouped_1m", "(a+b)*(a-b)*(a+0.5)",
      {{"a", {1024, 1024}}, {"b", {1024, 1024}}}, o, samples);
  run("exp_1m", "exp(a)", {{"a", {1024, 1024}}}, o, samples);
  run("log_1m", "log(a*a)", {{"a", {1024, 1024}}}, o, samples);
  run("tanh_1m", "tanh(a)", {{"a", {1024, 1024}}}, o, samples);
  run("softmax_1m", "let e=exp(a) in e/reshape(sum(e,axis=1),shape=[1024,1])",
      {{"a", {1024, 1024}}}, o, samples);
  run("sum_1m", "sum(a)", {{"a", {1024, 1024}}}, o, samples);
  run("mlp_256",
      "let h = matmul(x,w)+b in let g = h*h in sum(matmul(g,v)+c, axis=1)",
      {{"x", {256, 256}},
       {"w", {256, 256}},
       {"b", {256}},
       {"v", {256, 64}},
       {"c", {64}}},
      o, samples);
  run("tiny", "sum(matmul(x,w)+b)", {{"x", {2, 3}}, {"w", {3, 4}}, {"b", {4}}},
      o, samples);
}
