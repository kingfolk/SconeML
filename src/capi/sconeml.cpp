#include "sconeml.h"
#include "src/kernel/KernelRuntime.h"
#include "src/kernel/KernelVerifier.h"
#include "src/tensor/ScalarProgram.h"
#include "src/tools/KernelSpecification.h"
#include "src/runtime/Tuner.h"
#include "src/tensor/TensorProgramSession.h"
#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <type_traits>
using namespace sconeml::tensor;
struct sconeml_builder {
  TensorProgramBuilder value;
};
struct sconeml_program {
  TensorProgram value;
};
struct sconeml_session {
  TensorProgramMetalSession value;
};
struct sconeml_result {
  uint32_t dtype;
  std::vector<int64_t> shape;
  std::unique_ptr<uint32_t[]> bits;
  size_t count;
};
struct sconeml_profile {
  TensorProgramProfile value;
  struct Step {
    TensorDType dtype;
    std::vector<int64_t> shape;
    std::vector<const char *> labels;
  };
  std::vector<Step> steps;
};
struct sconeml_buffer {
  sconeml::runtime::DeviceBuffer value;
};
struct sconeml_queue_trace {
  std::shared_ptr<sconeml::runtime::QueueTrace> value;
  std::string events;
};
struct sconeml_tuner {
  sconeml::runtime::Tuner value;
};
struct VerifiedLaunch {
  std::array<uint32_t, 3> groups;
  std::vector<uint32_t> parameters;
  std::vector<size_t> bytes;

  bool matches(const sconeml::kernel::KernelLaunch &launch) const {
    if (groups != launch.groups || bytes.size() != launch.buffers.size() ||
        !std::ranges::equal(parameters, launch.parameters))
      return false;
    for (size_t i = 0; i < bytes.size(); ++i)
      if (bytes[i] != launch.buffers[i]->size())
        return false;
    return true;
  }
};
struct sconeml_kernel {
  sconeml::kernel::Kernel program;
  std::string source;
  std::optional<sconeml::kernel::KernelMetal> metal;
  sconeml::kernel::KernelVerification verification{};
  // Independent of the mutable diagnostic cache. No public operation can
  // promote a previously created handle or change the underlying program.
  bool verified = false;
  std::vector<VerifiedLaunch> approved{};
};
namespace {
void require(bool b, const char *s) {
  if (!b)
    throw std::invalid_argument(s);
}
sconeml_status error(sconeml_error *e, sconeml_status code,
                     const char *message) noexcept {
  if (e) {
    e->code = code;
    std::snprintf(e->message, sizeof(e->message), "%s", message);
  }
  return code;
}
template <class F> sconeml_status call(sconeml_error *e, F f) noexcept {
  error(e, SCONEML_OK, "");
  try {
    f();
    return SCONEML_OK;
  } catch (const std::bad_alloc &) {
    return error(e, SCONEML_OUT_OF_MEMORY, "allocation failed");
  } catch (const std::invalid_argument &x) {
    return error(e, SCONEML_INVALID_ARGUMENT, x.what());
  } catch (const std::exception &x) {
    return error(e, SCONEML_EXECUTION_ERROR, x.what());
  } catch (...) {
    return error(e, SCONEML_INTERNAL_ERROR, "unknown internal failure");
  }
}
template <class T> void checkArray(const T *p, size_t n) {
  require(n == 0 || p, "nonempty array requires nonnull pointer");
}
template <class T> std::vector<T> copyArray(const T *p, size_t n) {
  checkArray(p, n);
  return n ? std::vector<T>(p, p + n) : std::vector<T>{};
}
TensorDType dtype(uint32_t t) {
  require(t <= SCONEML_F16, "unknown dtype");
  return static_cast<TensorDType>(t);
}
TensorOp operation(uint32_t op) {
  require(op <= SCONEML_CAST, "unknown operation");
  return static_cast<TensorOp>(op);
}
std::optional<int64_t> axis(int32_t has, int64_t value) {
  require(has == 0 || has == 1, "has_axis must be 0 or 1");
  require(has || value == 0, "absent axis must be zero");
  return has ? std::optional<int64_t>(value) : std::nullopt;
}
ShapedTensorArgumentSpec spec(const sconeml_argument &a) {
  require(a.name, "argument name requires nonnull pointer");
  require(a.rank <= SCONEML_MAX_RANK, "tensor rank must be at most 8");
  return {a.name, a.count, copyArray(a.shape, a.rank)};
}
// Without `dtypes`, arguments have the type of the program.
std::vector<ShapedTensorArgumentSpec> specs(const sconeml_argument *a, size_t n,
                                            const uint32_t *dtypes = nullptr) {
  require(n <= MaxProgramInputs, "input limit exceeded");
  checkArray(a, n);
  std::vector<ShapedTensorArgumentSpec> out;
  for (size_t i = 0; i < n; ++i)
    out.push_back(spec(a[i]));
  for (size_t i = 0; dtypes && i < n; ++i)
    out[i].dtype = dtype(dtypes[i]);
  return out;
}
TensorProgramRunOptions options(const sconeml_run_options *o) {
  TensorProgramRunOptions r;
  if (!o)
    return r;
  require(o->backend <= SCONEML_OPTIMIZED && o->kernel <= SCONEML_FAST,
          "unknown backend or kernel");
  require(o->fuse_maps <= 1 && o->reuse_temporaries <= 1,
          "optimization flags must be 0 or 1");
  r.backend = static_cast<TensorProgramBackend>(o->backend);
  r.kernel = static_cast<MatmulKernel>(o->kernel);
  r.optimizations = {o->fuse_maps != 0, o->reuse_temporaries != 0};
  return r;
}
// Returns the caller's binding index for each signature entry.
template <class Tensor>
std::vector<size_t> validateBindings(const TensorProgram &program,
                                     const Tensor *a, size_t n) {
  require(n == program.arguments().size(), "input binding count mismatch");
  checkArray(a, n);
  std::map<std::string_view, size_t> names;
  for (size_t i = 0; i < n; ++i)
    names.emplace(program.arguments()[i].name, i);
  std::vector<size_t> order(n, SIZE_MAX);
  for (size_t i = 0; i < n; ++i) {
    auto s = spec(a[i].spec);
    if constexpr (std::is_same_v<Tensor, sconeml_tensor>)
      checkArray(a[i].bits, s.elementCount);
    else
      require(a[i].buffer, "buffer handle is null");
    const auto found = names.find(s.name);
    require(found != names.end(), "unknown input binding");
    const auto index = found->second;
    const auto &expected = program.arguments()[index];
    require(order[index] == SIZE_MAX && expected.shape == s.shape &&
                expected.elementCount == s.elementCount,
            "input binding signature mismatch");
    order[index] = i;
  }
  return order;
}
const TensorValue &resultValue(const TensorProgram &p, size_t index) {
  return p.values()[p.results()[index]];
}
// Uninitialized storage for one result.
std::unique_ptr<sconeml_result> makeResult(const TensorProgram &p,
                                           size_t index) {
  const auto &value = resultValue(p, index);
  const auto count = tensorProgramElements(value.shape);
  const auto words = (count * elementBytes(value.dtype) + 3) / 4;
  return std::make_unique<sconeml_result>(
      sconeml_result{uint32_t(value.dtype), value.shape,
                     std::make_unique_for_overwrite<uint32_t[]>(words), count});
}
std::span<std::byte> resultBytes(sconeml_result &r) {
  return {reinterpret_cast<std::byte *>(r.bits.get()),
          r.count * elementBytes(TensorDType(r.dtype))};
}
// The caller's storage in the order of the signature.
std::vector<std::span<const std::byte>>
inputBytes(const TensorProgram &p, const sconeml_tensor *a,
           std::span<const size_t> order) {
  std::vector<std::span<const std::byte>> inputs;
  for (auto index : order)
    inputs.push_back(
        {reinterpret_cast<const std::byte *>(a[index].bits),
         a[index].spec.count * elementBytes(p.argumentType(inputs.size()))});
  return inputs;
}
// Hands over complete results only.
void release(std::vector<std::unique_ptr<sconeml_result>> &from,
             sconeml_result **to) {
  for (size_t i = 0; i < from.size(); ++i)
    to[i] = from[i].release();
}
void clearHandles(sconeml_result **out, size_t count) {
  for (size_t i = 0; out && i < count; ++i)
    out[i] = nullptr;
}
sconeml_session_run_statistics
runStatistics(const TensorProgramResidentStatistics &s) {
  return {s.compilation.libraryCompilations,
          s.compilation.pipelineCreations,
          s.compilation.commandQueueCreations,
          uint64_t(s.metal.bufferAllocations),
          uint64_t(s.metal.allocatedBytes),
          uint64_t(s.metal.retainedBufferBytes),
          uint64_t(s.metal.uploadedBytes),
          uint64_t(s.metal.readbackBytes),
          uint64_t(s.metal.commandBuffers),
          uint64_t(s.metal.dispatches)};
}
// Bits cross this boundary unchanged, so bound storage is used directly.
sconeml_session_run_statistics
executeInto(const TensorProgramMetalSession &session, const sconeml_tensor *a,
            std::span<const size_t> order,
            std::span<const std::span<std::byte>> outputs) {
  TensorProgramResidentStatistics stats;
  session.executeBytes(inputBytes(session.program(), a, order), outputs,
                       &stats);
  return runStatistics(stats);
}
sconeml_compilation_statistics
compilationStatistics(const TensorProgramMetalCompilationStatistics &s) {
  return {s.events.libraryCompilations, s.events.pipelineCreations,
          s.events.commandQueueCreations, s.prepareMs};
}
template <class F>
sconeml_status node(sconeml_builder *b, size_t *out, sconeml_error *e,
                    F f) noexcept {
  if (out)
    *out = SIZE_MAX;
  return call(e, [&] {
    require(b && out, "builder and output are required");
    *out = f(b->value);
  });
}
std::vector<std::unique_ptr<sconeml_result>>
execute(const TensorProgram &p, const sconeml_tensor *a, size_t n,
        TensorProgramRunOptions o) {
  const auto order = validateBindings(p, a, n);
  std::vector<std::unique_ptr<sconeml_result>> results;
  std::vector<std::span<std::byte>> outputs;
  for (size_t i = 0; i < p.results().size(); ++i) {
    results.push_back(makeResult(p, i));
    outputs.push_back(resultBytes(*results[i]));
  }
  executeTensorProgramBytes(p, inputBytes(p, a, order), outputs, o);
  return results;
}
void requireOneResult(const TensorProgram &p) {
  require(p.results().size() == 1,
          "the program has several results; use the function with _many");
}
} // namespace
extern "C" {
uint32_t sconeml_abi_version(void) noexcept { return SCONEML_ABI_VERSION; }
int32_t sconeml_metal_available(void) noexcept {
  try {
    return residentTensorMetalIsAvailable();
  } catch (...) {
    return 0;
  }
}
void sconeml_run_options_default(sconeml_run_options *o) noexcept {
  if (o)
    *o = {SCONEML_CPU, SCONEML_AUTO, 1, 1};
}
sconeml_status sconeml_builder_create(uint32_t t, const sconeml_argument *a,
                                      size_t n, sconeml_builder **out,
                                      sconeml_error *e) noexcept {
  return sconeml_builder_create_typed(t, a, nullptr, n, out, e);
}
sconeml_status sconeml_builder_create_typed(uint32_t t,
                                            const sconeml_argument *a,
                                            const uint32_t *dtypes, size_t n,
                                            sconeml_builder **out,
                                            sconeml_error *e) noexcept {
  if (out)
    *out = nullptr;
  return call(e, [&] {
    require(out, "output is required");
    auto type = dtype(t);
    auto signature = specs(a, n, dtypes);
    *out = new sconeml_builder{TensorProgramBuilder(signature, type)};
  });
}
sconeml_status sconeml_builder_input(sconeml_builder *b, size_t i, size_t *out,
                                     sconeml_error *e) noexcept {
  return node(b, out, e, [&](auto &v) { return v.input(i); });
}
sconeml_status sconeml_builder_constant(sconeml_builder *b, uint32_t bits,
                                        size_t *out,
                                        sconeml_error *e) noexcept {
  return node(b, out, e, [&](auto &v) { return v.constantBits(bits); });
}
sconeml_status sconeml_builder_constant_typed(sconeml_builder *b, uint32_t t,
                                              uint32_t bits, size_t *out,
                                              sconeml_error *e) noexcept {
  return node(b, out, e,
              [&](auto &v) { return v.constantBits(bits, dtype(t)); });
}
sconeml_status sconeml_builder_cast(sconeml_builder *b, size_t a, uint32_t t,
                                    size_t *out, sconeml_error *e) noexcept {
  return node(b, out, e, [&](auto &v) { return v.cast(a, dtype(t)); });
}
sconeml_status sconeml_builder_range_typed(sconeml_builder *b, uint32_t t,
                                           int64_t count, size_t *out,
                                           sconeml_error *e) noexcept {
  return node(b, out, e, [&](auto &v) { return v.range(count, dtype(t)); });
}
sconeml_status sconeml_builder_dtype(const sconeml_builder *b, size_t id,
                                     uint32_t *out, sconeml_error *e) noexcept {
  if (out)
    *out = 0;
  return call(e, [&] {
    require(b && out, "builder and output are required");
    *out = uint32_t(b->value.dtype(id));
  });
}
sconeml_status sconeml_builder_binary(sconeml_builder *b, uint32_t op, size_t a,
                                      size_t c, size_t *out,
                                      sconeml_error *e) noexcept {
  return node(b, out, e,
              [&](auto &v) { return v.binary(operation(op), a, c); });
}
sconeml_status sconeml_builder_unary(sconeml_builder *b, uint32_t op, size_t a,
                                     size_t *out, sconeml_error *e) noexcept {
  return node(b, out, e, [&](auto &v) { return v.unary(operation(op), a); });
}
sconeml_status sconeml_builder_select(sconeml_builder *b, size_t condition,
                                      size_t yes, size_t no, size_t *out,
                                      sconeml_error *e) noexcept {
  return node(b, out, e, [&](auto &v) { return v.select(condition, yes, no); });
}
sconeml_status sconeml_builder_sum(sconeml_builder *b, size_t a, int32_t has,
                                   int64_t ax, size_t *out,
                                   sconeml_error *e) noexcept {
  return node(b, out, e, [&](auto &v) { return v.sum(a, axis(has, ax)); });
}
sconeml_status sconeml_builder_transpose(sconeml_builder *b, size_t a,
                                         const int64_t *axes, size_t rank,
                                         size_t *out,
                                         sconeml_error *e) noexcept {
  return node(b, out, e, [&](auto &v) {
    require(rank <= SCONEML_MAX_RANK, "tensor rank must be at most 8");
    checkArray(axes, rank);
    return axes ? v.transpose(a, std::span(axes, rank)) : v.transpose(a);
  });
}
sconeml_status sconeml_builder_reshape(sconeml_builder *b, size_t a,
                                       const int64_t *shape, size_t rank,
                                       size_t *out, sconeml_error *e) noexcept {
  return node(b, out, e, [&](auto &v) {
    require(rank <= SCONEML_MAX_RANK, "tensor rank must be at most 8");
    checkArray(shape, rank);
    return v.reshape(a, std::span(shape, rank));
  });
}
sconeml_status sconeml_builder_reduce(sconeml_builder *b, uint32_t op, size_t a,
                                      int32_t has, int64_t ax, size_t *out,
                                      sconeml_error *e) noexcept {
  return node(b, out, e, [&](auto &v) {
    switch (op) {
    case SCONEML_SUM:
      return v.sum(a, axis(has, ax));
    case SCONEML_REDUCE_MIN:
      return v.minimum(a, axis(has, ax));
    case SCONEML_REDUCE_MAX:
      return v.maximum(a, axis(has, ax));
    }
    throw std::invalid_argument("unknown reduction");
  });
}
sconeml_status sconeml_builder_slice(sconeml_builder *b, size_t a, int64_t axis,
                                     int64_t start, int64_t stop, size_t *out,
                                     sconeml_error *e) noexcept {
  return node(b, out, e,
              [&](auto &v) { return v.slice(a, axis, start, stop); });
}
sconeml_status sconeml_builder_concat(sconeml_builder *b,
                                      const size_t *operands, size_t count,
                                      int64_t axis, size_t *out,
                                      sconeml_error *e) noexcept {
  return node(b, out, e, [&](auto &v) {
    checkArray(operands, count);
    return v.concatenate(std::span(operands, count), axis);
  });
}
sconeml_status sconeml_builder_gather(sconeml_builder *b, size_t a,
                                      size_t indices, int64_t axis, size_t *out,
                                      sconeml_error *e) noexcept {
  return node(b, out, e, [&](auto &v) { return v.gather(a, indices, axis); });
}
sconeml_status sconeml_builder_scatter_add(sconeml_builder *b, size_t a,
                                           size_t indices, int64_t axis,
                                           int64_t size, size_t *out,
                                           sconeml_error *e) noexcept {
  return node(b, out, e,
              [&](auto &v) { return v.scatterAdd(a, indices, axis, size); });
}
sconeml_status sconeml_builder_range(sconeml_builder *b, int64_t count,
                                     size_t *out, sconeml_error *e) noexcept {
  return node(b, out, e, [&](auto &v) { return v.range(count); });
}
sconeml_status sconeml_builder_broadcast(sconeml_builder *b, size_t a,
                                         const int64_t *shape, size_t rank,
                                         size_t *out,
                                         sconeml_error *e) noexcept {
  return node(b, out, e, [&](auto &v) {
    require(rank <= SCONEML_MAX_RANK, "tensor rank must be at most 8");
    checkArray(shape, rank);
    return v.broadcast(a, std::span(shape, rank));
  });
}
sconeml_status sconeml_builder_gradients(sconeml_builder *b, size_t scalar,
                                         const size_t *wrt, size_t count,
                                         size_t *out,
                                         sconeml_error *e) noexcept {
  if (out)
    std::fill_n(out, count, SIZE_MAX);
  return call(e, [&] {
    require(b && (!count || (wrt && out)),
            "builder, nodes and output are required");
    const auto result = b->value.gradients(scalar, {wrt, count});
    std::copy(result.begin(), result.end(), out);
  });
}
sconeml_status sconeml_builder_shape(const sconeml_builder *b, size_t id,
                                     int64_t *shape, size_t *rank,
                                     sconeml_error *e) noexcept {
  if (rank)
    *rank = 0;
  return call(e, [&] {
    require(b && shape && rank, "builder, shape and rank are required");
    const auto &extents = b->value.shape(id);
    std::copy(extents.begin(), extents.end(), shape);
    *rank = extents.size();
  });
}
sconeml_status sconeml_builder_finish(sconeml_builder *b, size_t result,
                                      sconeml_program **out,
                                      sconeml_error *e) noexcept {
  return sconeml_builder_finish_many(b, &result, 1, out, e);
}
sconeml_status sconeml_builder_finish_many(sconeml_builder *b,
                                           const size_t *results, size_t count,
                                           sconeml_program **out,
                                           sconeml_error *e) noexcept {
  if (out)
    *out = nullptr;
  return call(e, [&] {
    require(b && out, "builder and output are required");
    checkArray(results, count);
    *out = new sconeml_program{b->value.build(std::span(results, count))};
  });
}
void sconeml_builder_release(sconeml_builder *b) noexcept { delete b; }
sconeml_status sconeml_program_import(uint32_t t, const sconeml_argument *a,
                                      size_t n, const sconeml_node *nodes,
                                      size_t count, size_t result,
                                      sconeml_program **out,
                                      sconeml_error *e) noexcept {
  return sconeml_program_import_many(t, a, n, nodes, count, &result, 1, out, e);
}
sconeml_status
sconeml_program_import_many(uint32_t t, const sconeml_argument *a, size_t n,
                            const sconeml_node *nodes, size_t count,
                            const size_t *results, size_t resultCount,
                            sconeml_program **out, sconeml_error *e) noexcept {
  return sconeml_program_import_typed(t, a, nullptr, n, nodes, count, results,
                                      resultCount, out, e);
}
sconeml_status sconeml_program_import_typed(
    uint32_t t, const sconeml_argument *a, const uint32_t *dtypes, size_t n,
    const sconeml_node *nodes, size_t count, const size_t *results,
    size_t resultCount, sconeml_program **out, sconeml_error *e) noexcept {
  if (out)
    *out = nullptr;
  return call(e, [&] {
    require(out, "output is required");
    auto type = dtype(t);
    auto signature = specs(a, n, dtypes);
    require(count > 0 && count <= MaxProgramNodes,
            "graph requires 1..16384 nodes");
    checkArray(nodes, count);
    checkArray(results, resultCount);
    std::vector<TensorValue> graph;
    for (size_t i = 0; i < count; ++i) {
      const auto &v = nodes[i];
      require(v.rank <= SCONEML_MAX_RANK && v.operand_count <= MaxMapInputs,
              "invalid node rank or arity");
      graph.push_back({operation(v.op), dtype(v.dtype),
                       copyArray(v.shape, v.rank),
                       copyArray(v.operands, v.operand_count),
                       axis(v.has_axis, v.axis), v.literal, v.input});
    }
    *out = new sconeml_program{buildTensorProgram(
        signature, graph, std::span(results, resultCount), type)};
  });
}
sconeml_status sconeml_program_result_count(const sconeml_program *p,
                                            size_t *out,
                                            sconeml_error *e) noexcept {
  if (out)
    *out = 0;
  return call(e, [&] {
    require(p && out, "program and output are required");
    *out = p->value.results().size();
  });
}
sconeml_status sconeml_program_affine_i32(const sconeml_program *p,
                                          uint32_t *count, uint32_t *factor,
                                          uint32_t *bias, int32_t *reduce,
                                          sconeml_error *e) noexcept {
  return call(e, [&] {
    require(p && count && factor && bias && reduce,
            "missing program or output");
    const auto &g = p->value;
    verifyTensorProgram(g);
    const char *unsupported =
        "expected one dense i32 vector x * a + b or sum(x * a + b)";
    require(g.arguments().size() == 1 && g.arguments()[0].shape.size() == 1 &&
                g.arguments()[0].elementCount <= UINT32_MAX &&
                g.results().size() == 1 && g.dtype() == TensorDType::I32,
            unsupported);
    const auto &v = g.values();
    const auto &last = v[g.result()];
    const bool sum = last.op == TensorOp::Sum;
    require(v.size() == (sum ? 6u : 5u) &&
                std::all_of(v.begin(), v.end(),
                            [](const auto &x) {
                              return x.dtype == TensorDType::I32;
                            }) &&
                (!sum || last.shape.empty()),
            unsupported);
    const auto &add = sum ? v[last.operands[0]] : last;
    require(add.op == TensorOp::Add, unsupported);
    const auto &mul = v[add.operands[0]], &b = v[add.operands[1]];
    require(mul.op == TensorOp::Multiply && b.op == TensorOp::Constant,
            unsupported);
    const auto &x = v[mul.operands[0]], &a = v[mul.operands[1]];
    require(x.op == TensorOp::Input && a.op == TensorOp::Constant && &a != &b &&
                a.shape.empty() && b.shape.empty(),
            unsupported);
    *count = uint32_t(g.arguments()[0].elementCount);
    *factor = a.literal;
    *bias = b.literal;
    *reduce = sum;
  });
}
// Serialize nodes in storage order. The independent checker derives the result
// from these edges alone.
static sconeml_status graphText(TensorDType dtype, const sconeml_program *p,
                                char *out, size_t capacity,
                                sconeml_error *e) noexcept {
  if (out && capacity)
    *out = 0;
  return call(e, [&] {
    require(p && out, "missing program or graph buffer");
    const auto &g = p->value;
    verifyTensorProgram(g);
    require(g.results().size() <= 64 && g.arguments().size() <= 64 &&
                g.values().size() <= 256,
            "expected a graph with at most 64 results, 64 inputs and 256 "
            "nodes");
    std::string graph;
    const auto extents = [&](const std::vector<int64_t> &shape) {
      for (auto extent : shape)
        graph += ":" + std::to_string(extent);
    };
    for (const auto &input : g.arguments()) {
      require(input.elementCount <= UINT32_MAX,
              "expected inputs with fewer than 2^32 elements");
      if (&input != &g.arguments().front())
        graph += ",";
      if (input.shape.empty())
        graph += "s";
      for (size_t i = 0; i < input.shape.size(); ++i)
        graph += (i ? "x" : "") + std::to_string(input.shape[i]);
    }
    graph += ";";
    for (auto id : g.results()) {
      require(g.values()[id].dtype == dtype,
              "expected results of the type of the graph");
      graph += std::to_string(id) + ",";
    }
    graph.back() = ';';
    for (const auto &node : g.values()) {
      // An f32 graph can have f16 nodes between two conversions. The checker
      // derives their types from the conversions alone.
      const bool between = dtype == TensorDType::F32 &&
                           node.dtype == TensorDType::F16 &&
                           (node.op == TensorOp::Cast ||
                            node.op == TensorOp::Transpose ||
                            node.op == TensorOp::Reshape ||
                            node.op == TensorOp::Broadcast ||
                            node.op == TensorOp::Matmul);
      require(node.dtype == dtype || between,
              dtype == TensorDType::I32 ? "expected only i32 nodes"
                                        : "expected only f32 nodes");
      if (&node != &g.values().front())
        graph += ",";
      graph += std::to_string(uint32_t(node.op));
      switch (node.op) {
      case TensorOp::Input:
        graph += ":" + std::to_string(node.input);
        break;
      case TensorOp::Constant:
        graph += ":" + std::to_string(node.literal);
        break;
      case TensorOp::Sum:
        // The sum along the only axis of a vector is that of all its elements.
        graph += ":" + std::to_string(node.operands[0]);
        if (node.axis && g.values()[node.operands[0]].shape.size() != 1)
          graph += ":" + std::to_string(*node.axis);
        break;
      case TensorOp::Add:
      case TensorOp::Subtract:
      case TensorOp::Multiply:
      case TensorOp::Minimum:
      case TensorOp::Maximum:
      case TensorOp::Matmul:
        for (auto id : node.operands)
          graph += ":" + std::to_string(id);
        // A product of f16 operands rounds each of its sums to f16.
        if (between)
          graph += ":" + std::to_string(uint32_t(node.dtype));
        break;
      case TensorOp::Transpose:
        graph += ":" + std::to_string(node.operands[0]);
        for (size_t i = 0; i < node.shape.size(); ++i)
          graph += ":" + std::to_string(node.literal >> (4 * i) & 15);
        break;
      case TensorOp::Reshape:
      case TensorOp::Broadcast:
        graph += ":" + std::to_string(node.operands[0]);
        extents(node.shape);
        break;
      case TensorOp::Cast:
        graph += ":" + std::to_string(node.operands[0]) + ":" +
                 std::to_string(uint32_t(node.dtype));
        break;
      default:
        throw std::invalid_argument("unsupported operation in checked graph");
      }
    }
    require(capacity > graph.size(), "graph buffer too small");
    std::memcpy(out, graph.c_str(), graph.size() + 1);
  });
}
sconeml_status sconeml_program_i32_graph(const sconeml_program *p, char *out,
                                         size_t capacity,
                                         sconeml_error *e) noexcept {
  return graphText(TensorDType::I32, p, out, capacity, e);
}
sconeml_status sconeml_program_f32_graph(const sconeml_program *p, char *out,
                                         size_t capacity,
                                         sconeml_error *e) noexcept {
  return graphText(TensorDType::F32, p, out, capacity, e);
}
sconeml_status sconeml_program_verify(const sconeml_program *p,
                                      sconeml_error *e) noexcept {
  return call(e, [&] {
    require(p, "program is required");
    verifyTensorProgram(p->value);
  });
}
sconeml_status sconeml_program_execute(const sconeml_program *p,
                                       const sconeml_tensor *a, size_t n,
                                       const sconeml_run_options *o,
                                       sconeml_result **out,
                                       sconeml_error *e) noexcept {
  if (out)
    *out = nullptr;
  return call(e, [&] {
    require(p && out, "program and output are required");
    requireOneResult(p->value);
    auto opts = options(o);
    auto results = execute(p->value, a, n, opts);
    release(results, out);
  });
}
sconeml_status sconeml_program_execute_many(const sconeml_program *p,
                                            const sconeml_tensor *a, size_t n,
                                            const sconeml_run_options *o,
                                            sconeml_result **out,
                                            size_t resultCount,
                                            sconeml_error *e) noexcept {
  clearHandles(out, resultCount);
  return call(e, [&] {
    require(p && out, "program and output are required");
    require(resultCount == p->value.results().size(), "result count mismatch");
    auto opts = options(o);
    auto results = execute(p->value, a, n, opts);
    release(results, out);
  });
}
void sconeml_program_release(sconeml_program *p) noexcept { delete p; }
sconeml_status sconeml_session_create(const sconeml_program *p,
                                      const sconeml_run_options *o,
                                      sconeml_session **out,
                                      sconeml_compilation_statistics *stats,
                                      sconeml_error *e) noexcept {
  if (out)
    *out = nullptr;
  if (stats)
    *stats = {};
  return call(e, [&] {
    require(p && out, "program and session output are required");
    auto opts =
        o ? options(o)
          : TensorProgramRunOptions{TensorProgramBackend::MetalResident};
    auto session = std::make_unique<sconeml_session>(
        sconeml_session{compileTensorProgramMetal(p->value, opts)});
    auto created =
        compilationStatistics(session->value.compilationStatistics());
    *out = session.release();
    if (stats)
      *stats = created;
  });
}
sconeml_status
sconeml_session_compilation_statistics(const sconeml_session *session,
                                       sconeml_compilation_statistics *out,
                                       sconeml_error *e) noexcept {
  if (out)
    *out = {};
  return call(e, [&] {
    require(session && out, "session and statistics output are required");
    *out = compilationStatistics(session->value.compilationStatistics());
  });
}
sconeml_status sconeml_session_execute(const sconeml_session *session,
                                       const sconeml_tensor *a, size_t n,
                                       sconeml_result **out,
                                       sconeml_session_run_statistics *stats,
                                       sconeml_error *e) noexcept {
  return sconeml_session_execute_many(session, a, n, out, 1, stats, e);
}
sconeml_status sconeml_session_execute_many(
    const sconeml_session *session, const sconeml_tensor *a, size_t n,
    sconeml_result **out, size_t resultCount,
    sconeml_session_run_statistics *stats, sconeml_error *e) noexcept {
  clearHandles(out, resultCount);
  if (stats)
    *stats = {};
  return call(e, [&] {
    require(session && out, "session and result output are required");
    const auto &p = session->value.program();
    require(resultCount == p.results().size(), "result count mismatch");
    auto order = validateBindings(p, a, n);
    std::vector<std::unique_ptr<sconeml_result>> results;
    std::vector<std::span<std::byte>> outputs;
    for (size_t i = 0; i < resultCount; ++i) {
      results.push_back(makeResult(p, i));
      outputs.push_back(resultBytes(*results[i]));
    }
    const auto measured = executeInto(session->value, a, order, outputs);
    release(results, out);
    if (stats)
      *stats = measured;
  });
}
sconeml_status sconeml_session_result_count(const sconeml_session *session,
                                            size_t *out,
                                            sconeml_error *e) noexcept {
  if (out)
    *out = 0;
  return call(e, [&] {
    require(session && out, "session and output are required");
    *out = session->value.program().results().size();
  });
}
sconeml_status sconeml_session_result_signature(const sconeml_session *session,
                                                sconeml_result_view *out,
                                                sconeml_error *e) noexcept {
  if (out)
    *out = {};
  return call(e, [&] {
    require(session && out, "session and signature output are required");
    requireOneResult(session->value.program());
    const auto status = sconeml_session_result_signature_at(session, 0, out, e);
    if (status != SCONEML_OK)
      throw std::logic_error("the only result has no signature");
  });
}
sconeml_status
sconeml_session_result_signature_at(const sconeml_session *session,
                                    size_t index, sconeml_result_view *out,
                                    sconeml_error *e) noexcept {
  if (out)
    *out = {};
  return call(e, [&] {
    require(session && out, "session and signature output are required");
    const auto &p = session->value.program();
    require(index < p.results().size(), "result index is out of range");
    const auto &value = resultValue(p, index);
    *out = {uint32_t(value.dtype), value.shape.data(), value.shape.size(),
            nullptr, tensorProgramElements(value.shape)};
  });
}
sconeml_status sconeml_session_execute_into(
    const sconeml_session *session, const sconeml_tensor *a, size_t n,
    uint32_t *output, size_t count, sconeml_session_run_statistics *stats,
    sconeml_error *e) noexcept {
  if (stats)
    *stats = {};
  return call(e, [&] {
    require(session, "session is required");
    const auto &p = session->value.program();
    requireOneResult(p);
    auto order = validateBindings(p, a, n);
    const auto &result = resultValue(p, 0);
    require(count == tensorProgramElements(result.shape),
            "output count does not match result");
    checkArray(output, count);
    const std::span bytes(reinterpret_cast<std::byte *>(output),
                          count * elementBytes(result.dtype));
    const auto measured = executeInto(session->value, a, order, {{bytes}});
    if (stats)
      *stats = measured;
  });
}
void sconeml_session_release(sconeml_session *session) noexcept {
  delete session;
}
sconeml_status sconeml_result_get_view(const sconeml_result *r,
                                       sconeml_result_view *out,
                                       sconeml_error *e) noexcept {
  if (out)
    *out = {};
  return call(e, [&] {
    require(r && out, "result and view output are required");
    *out = {r->dtype, r->shape.data(), r->shape.size(), r->bits.get(),
            r->count};
  });
}
void sconeml_result_release(sconeml_result *r) noexcept { delete r; }
} // extern C

namespace {
// A range of a buffer, in units of its elements.
template <typename T>
std::span<T> checkRange(const sconeml_buffer *buffer, size_t offset, T *data,
                        size_t count) {
  require(buffer, "buffer handle is null");
  checkArray(data, count);
  const auto size = buffer->value.size() / sizeof(T);
  require(offset <= size && count <= size - offset,
          "range is outside the buffer");
  return {data, count};
}
void createBuffer(size_t bytes, sconeml_buffer **out) {
  require(out, "output pointer is null");
  *out = new sconeml_buffer{sconeml::runtime::DeviceBuffer(bytes)};
}
} // namespace
extern "C" {
sconeml_status sconeml_buffer_create(size_t count, sconeml_buffer **out,
                                     sconeml_error *e) noexcept {
  if (out)
    *out = nullptr;
  return call(e, [&] {
    require(count <= UINT32_MAX, "buffer exceeds 2^32 - 1 elements");
    createBuffer(count * 4, out);
  });
}
sconeml_status sconeml_buffer_create_bytes(size_t size, sconeml_buffer **out,
                                           sconeml_error *e) noexcept {
  if (out)
    *out = nullptr;
  return call(e, [&] {
    require(size / 16 <= UINT32_MAX, "buffer exceeds 64 GiB");
    createBuffer(size, out);
  });
}
sconeml_status sconeml_buffer_count(const sconeml_buffer *buffer, size_t *out,
                                    sconeml_error *e) noexcept {
  return call(e, [&] {
    require(buffer && out, "buffer handle or output pointer is null");
    *out = buffer->value.size() / 4;
  });
}
sconeml_status sconeml_buffer_write(sconeml_buffer *buffer, size_t offset,
                                    const uint32_t *bits, size_t count,
                                    sconeml_error *e) noexcept {
  return call(e, [&] {
    const auto data = checkRange(buffer, offset, bits, count);
    buffer->value.write(offset * 4, std::as_bytes(data));
  });
}
sconeml_status sconeml_buffer_read(const sconeml_buffer *buffer, size_t offset,
                                   uint32_t *bits, size_t count,
                                   sconeml_error *e) noexcept {
  return call(e, [&] {
    const auto data = checkRange(buffer, offset, bits, count);
    buffer->value.read(offset * 4, std::as_writable_bytes(data));
  });
}
sconeml_status sconeml_buffer_write_bytes(sconeml_buffer *buffer, size_t offset,
                                          const void *data, size_t size,
                                          sconeml_error *e) noexcept {
  return call(e, [&] {
    buffer->value.write(
        offset,
        checkRange(buffer, offset, static_cast<const std::byte *>(data), size));
  });
}
sconeml_status sconeml_buffer_read_bytes(const sconeml_buffer *buffer,
                                         size_t offset, void *data, size_t size,
                                         sconeml_error *e) noexcept {
  return call(e, [&] {
    buffer->value.read(
        offset,
        checkRange(buffer, offset, static_cast<std::byte *>(data), size));
  });
}
void sconeml_buffer_release(sconeml_buffer *buffer) noexcept { delete buffer; }
static std::vector<sconeml::runtime::DeviceBuffer *>
queueSlots(sconeml_buffer *const *buffers, size_t count) {
  require(buffers && count && count <= 65, "invalid queue slots");
  std::vector<sconeml::runtime::DeviceBuffer *> slots;
  for (size_t i = 0; i < count; ++i) {
    require(buffers[i], "null queue slot");
    slots.push_back(&buffers[i]->value);
  }
  return slots;
}
sconeml_status sconeml_queue_trace_create(sconeml_buffer *const *buffers,
                                          size_t count,
                                          sconeml_queue_trace **out,
                                          sconeml_error *e) noexcept {
  if (out)
    *out = nullptr;
  return call(e, [&] {
    require(out, "invalid queue slots");
    const auto slots = queueSlots(buffers, count);
    *out = new sconeml_queue_trace{sconeml::runtime::traceQueue(slots), {}};
  });
}
sconeml_status sconeml_queue_trace_finish(sconeml_queue_trace *trace,
                                          sconeml_error *e) noexcept {
  return call(e, [&] {
    require(trace, "queue trace is required");
    sconeml::runtime::finishQueue(*trace->value);
  });
}
sconeml_status sconeml_queue_trace_overlap(sconeml_queue_trace *trace,
                                           int enabled,
                                           sconeml_error *e) noexcept {
  return call(e, [&] {
    require(trace, "queue trace is required");
    sconeml::runtime::allowOverlap(*trace->value, enabled != 0);
  });
}
sconeml_status sconeml_queue_trace_keep(sconeml_queue_trace *trace,
                                        sconeml_buffer *const *buffers,
                                        size_t count,
                                        sconeml_error *e) noexcept {
  return call(e, [&] {
    require(trace, "queue trace is required");
    sconeml::runtime::keepBuffers(*trace->value, queueSlots(buffers, count));
  });
}
sconeml_status sconeml_queue_trace_events(sconeml_queue_trace *trace,
                                          const char **out,
                                          sconeml_error *e) noexcept {
  if (out)
    *out = nullptr;
  return call(e, [&] {
    require(trace && out, "queue trace and output are required");
    if (trace->events.empty())
      trace->events = sconeml::runtime::queueEvents(*trace->value);
    *out = trace->events.c_str();
  });
}
void sconeml_queue_trace_release(sconeml_queue_trace *trace) noexcept {
  delete trace;
}
sconeml_status sconeml_builder_label(sconeml_builder *b, const char *label,
                                     sconeml_error *e) noexcept {
  return call(e, [&] {
    require(b, "builder handle is null");
    b->value.label(label ? label : "");
  });
}
sconeml_status sconeml_session_profile(const sconeml_session *session,
                                       const sconeml_device_tensor *inputs,
                                       size_t count, uint32_t runs,
                                       sconeml_profile **out,
                                       sconeml_error *e) noexcept {
  if (out)
    *out = nullptr;
  return call(e, [&] {
    require(session && out, "session and profile output are required");
    const auto &program = session->value.program();
    const auto &nodes = program.values();
    std::vector<sconeml::runtime::DeviceBuffer *> bound, results;
    for (auto index : validateBindings(program, inputs, count))
      bound.push_back(&inputs[index].buffer->value);
    std::vector<std::unique_ptr<sconeml::runtime::DeviceBuffer>> storage;
    for (auto id : program.results()) {
      storage.push_back(std::make_unique<sconeml::runtime::DeviceBuffer>(
          tensorProgramElements(nodes[id].shape) *
          elementBytes(nodes[id].dtype)));
      results.push_back(storage.back().get());
    }
    auto profile = std::make_unique<sconeml_profile>();
    profile->value = session->value.profile(bound, results, runs);
    for (const auto &step : profile->value.steps) {
      const auto &result = nodes[step.value];
      auto &entry = profile->steps.emplace_back(
          sconeml_profile::Step{result.dtype, result.shape, {}});
      for (const auto &label : step.labels)
        entry.labels.push_back(label.c_str());
    }
    *out = profile.release();
  });
}
sconeml_status sconeml_profile_get_run(const sconeml_profile *profile,
                                       double *ms, size_t *steps,
                                       sconeml_error *e) noexcept {
  return call(e, [&] {
    require(profile, "profile handle is null");
    if (ms)
      *ms = profile->value.runMs;
    if (steps)
      *steps = profile->steps.size();
  });
}
sconeml_status sconeml_profile_get_step(const sconeml_profile *profile,
                                        size_t index, sconeml_profile_step *out,
                                        sconeml_error *e) noexcept {
  if (out)
    *out = {};
  return call(e, [&] {
    require(profile && out, "profile handle or step output is null");
    require(index < profile->steps.size(), "step index outside the profile");
    const auto &step = profile->value.steps[index];
    const auto &more = profile->steps[index];
    *out = {step.operation.c_str(),
            static_cast<uint32_t>(more.dtype),
            more.shape.size(),
            more.shape.data(),
            step.values.data(),
            step.values.size(),
            more.labels.data(),
            more.labels.size(),
            step.gpuMs};
  });
}
void sconeml_profile_release(sconeml_profile *profile) noexcept {
  delete profile;
}
sconeml_status sconeml_session_launch(const sconeml_session *session,
                                      const sconeml_device_tensor *inputs,
                                      size_t count, sconeml_buffer *output,
                                      sconeml_session_run_statistics *stats,
                                      sconeml_error *e) noexcept {
  return sconeml_session_launch_many(session, inputs, count, &output, 1, stats,
                                     e);
}
sconeml_status sconeml_session_launch_many(
    const sconeml_session *session, const sconeml_device_tensor *inputs,
    size_t count, sconeml_buffer *const *outputs, size_t resultCount,
    sconeml_session_run_statistics *stats, sconeml_error *e) noexcept {
  if (stats)
    *stats = {};
  return call(e, [&] {
    require(session && outputs, "session or output handle is null");
    require(resultCount == session->value.program().results().size(),
            "result count mismatch");
    std::vector<sconeml::runtime::DeviceBuffer *> bound, results;
    for (size_t i = 0; i < resultCount; ++i) {
      require(outputs[i], "session or output handle is null");
      results.push_back(&outputs[i]->value);
    }
    for (auto index : validateBindings(session->value.program(), inputs, count))
      bound.push_back(&inputs[index].buffer->value);
    TensorProgramResidentStatistics measured;
    session->value.launch(bound, results, &measured);
    if (stats)
      *stats = runStatistics(measured);
  });
}
sconeml_status sconeml_synchronize(sconeml_error *e) noexcept {
  return call(e, [] { sconeml::runtime::synchronize(); });
}
void sconeml_memory_get_statistics(sconeml_memory_statistics *out) noexcept {
  if (!out)
    return;
  const auto s = sconeml::runtime::memoryStatistics();
  *out = {s.allocations, s.liveBytes, s.pooledBytes};
}
void sconeml_memory_trim(void) noexcept {
  sconeml::runtime::releasePooledMemory();
}
sconeml_status sconeml_tuner_create(const char *key, const char *const *names,
                                    size_t count, sconeml_tuner **out,
                                    sconeml_error *e) noexcept {
  if (out)
    *out = nullptr;
  return call(e, [&] {
    require(out && key, "tuner key or output is null");
    checkArray(names, count);
    std::vector<std::string> candidates;
    for (size_t i = 0; i < count; ++i) {
      require(names[i], "tuner candidate name is null");
      candidates.emplace_back(names[i]);
    }
    *out = new sconeml_tuner{{key, std::move(candidates)}};
  });
}
sconeml_status sconeml_tuner_next(sconeml_tuner *tuner, size_t *candidate,
                                  int32_t *done, sconeml_error *e) noexcept {
  if (candidate)
    *candidate = SIZE_MAX;
  if (done)
    *done = 0;
  return call(e, [&] {
    require(tuner && candidate && done, "tuner handle or output is null");
    const auto next = tuner->value.next();
    *candidate = next ? *next : tuner->value.choice();
    *done = !next;
  });
}
void sconeml_tuner_release(sconeml_tuner *tuner) noexcept { delete tuner; }
sconeml_status sconeml_tuning_load(const char *path, int32_t *found,
                                   sconeml_error *e) noexcept {
  if (found)
    *found = 0;
  return call(e, [&] {
    require(path, "tuning path is null");
    const bool loaded = sconeml::runtime::loadTuning(path);
    if (found)
      *found = loaded;
  });
}
sconeml_status sconeml_tuning_save(const char *path,
                                   sconeml_error *e) noexcept {
  return call(e, [&] {
    require(path, "tuning path is null");
    sconeml::runtime::saveTuning(path);
  });
}
sconeml_status sconeml_kernel_create(const char *text, uint32_t backend,
                                     int32_t checked, sconeml_kernel **out,
                                     sconeml_error *e) noexcept {
  if (out)
    *out = nullptr;
  return call(e, [&] {
    using namespace sconeml::kernel;
    require(text && out, "kernel text or output pointer is null");
    require(backend <= SCONEML_METAL, "kernels run on CPU or METAL");
    require(checked == 0 || checked == 1, "checked must be 0 or 1");
    auto result = std::make_unique<sconeml_kernel>();
    result->program = parseKernel(text);
    if (backend == SCONEML_METAL)
      result->metal.emplace(result->program, checked);
    else
      result->source = exportKernelMetal(result->program, checked).source;
    *out = result.release();
  });
}
sconeml_status sconeml_kernel_create_verified(
    const char *text, uint32_t backend, const char *specification,
    uint32_t timeoutMs, sconeml_kernel **out, sconeml_error *e) noexcept {
  if (out)
    *out = nullptr;
  return call(e, [&] {
    using namespace sconeml;
    using kernel::Verdict;
    require(text && out, "kernel text or output pointer is null");
    require(backend <= SCONEML_METAL, "kernels run on CPU or METAL");
    auto handle = std::make_unique<sconeml_kernel>();
    auto &program = handle->program;
    program = kernel::parseKernel(text);
    const auto timeout = timeoutMs ? timeoutMs : 5000;
    const auto proof = kernel::verifyKernel(program, timeout);
    if (!proof.proven())
      throw std::invalid_argument(
          "kernel safety not proven: " + proof.raceDetail + proof.boundsDetail +
          proof.readDetail + proof.loopDetail + proof.laneDetail);
    if (specification) {
      const tools::KernelSpecification spec(specification);
      require(!spec.ignoreTiny,
              "verified execution requires exact tiny numbers");
      if (const auto issue = spec.mismatch(program); !issue.empty())
        throw std::invalid_argument(issue);
      if (!spec.supports.empty()) {
        const auto support = kernel::verifyKernelLaunches(
            program, spec.family(program), timeout);
        if (support.verdict != Verdict::Proven)
          throw std::invalid_argument("launch support not proven: " +
                                      support.message);
      }
      for (const auto &c : spec.cases) {
        const auto launch = spec.launch(program, c);
        const auto result =
            equality::verifyKernelResult(program, launch, {timeout, false});
        if (result.verdict != Verdict::Proven)
          throw std::invalid_argument("kernel results not proven: " +
                                      result.message);
        VerifiedLaunch key{launch.groups, launch.parameters,
                           std::vector<size_t>(program.bufferCount())};
        for (size_t i = 0; i < launch.arguments.size(); ++i)
          if (const auto binding = launch.arguments[i])
            key.bytes[*binding] = c.program.arguments()[i].elementCount *
                                  elementBytes(c.program.argumentType(i));
        for (size_t i = 0; i < launch.results.size(); ++i) {
          const auto &r = c.program.values()[c.program.results()[i]];
          key.bytes[launch.results[i]] =
              tensorProgramElements(r.shape) * elementBytes(r.dtype);
        }
        handle->approved.push_back(std::move(key));
      }
      require(!handle->approved.empty(), "no proven launch");
      if (spec.general) {
        const auto general = equality::verifyGeneralResult(
            program, spec.generalCase(program), timeout);
        if (!general.proven)
          throw std::invalid_argument("general result not proven: " +
                                      general.message);
      }
    }
    handle->verified = true;
    if (backend == SCONEML_METAL)
      handle->metal.emplace(program, false);
    else
      handle->source = kernel::exportKernelMetal(program, false).source;
    *out = handle.release();
  });
}
sconeml_status sconeml_kernel_launch_verified(
    const sconeml_kernel *kernel, int32_t requireResults,
    sconeml_buffer *const *buffers, size_t bufferCount,
    const uint32_t *parameters, size_t parameterCount, const uint32_t groups[3],
    sconeml_error *e) noexcept {
  if (!kernel || !kernel->verified ||
      (requireResults && kernel->approved.empty()))
    return error(e, SCONEML_INVALID_ARGUMENT, "missing required kernel proof");
  return sconeml_kernel_launch(kernel, buffers, bufferCount, parameters,
                               parameterCount, groups, e);
}
sconeml_status sconeml_kernel_source(const sconeml_kernel *kernel,
                                     const char **out,
                                     sconeml_error *e) noexcept {
  if (out)
    *out = nullptr;
  return call(e, [&] {
    require(kernel && out, "kernel handle or output pointer is null");
    *out = (kernel->metal ? kernel->metal->source() : kernel->source).c_str();
  });
}
sconeml_status
sconeml_kernel_launch(const sconeml_kernel *kernel,
                      sconeml_buffer *const *buffers, size_t bufferCount,
                      const uint32_t *parameters, size_t parameterCount,
                      const uint32_t groups[3], sconeml_error *e) noexcept {
  return call(e, [&] {
    using namespace sconeml::kernel;
    require(kernel && groups, "kernel handle or group count is null");
    require(bufferCount <= MaxKernelBuffers &&
                parameterCount <= MaxKernelParameters,
            "too many kernel arguments");
    checkArray(buffers, bufferCount);
    checkArray(parameters, parameterCount);
    std::vector<sconeml::runtime::DeviceBuffer *> bound;
    for (size_t i = 0; i < bufferCount; ++i) {
      require(buffers[i], "buffer handle is null");
      bound.push_back(&buffers[i]->value);
    }
    const KernelLaunch launch{
        bound, {parameters, parameterCount}, {groups[0], groups[1], groups[2]}};
    if (!kernel->approved.empty())
      require(std::any_of(kernel->approved.begin(), kernel->approved.end(),
                          [&](const auto &key) { return key.matches(launch); }),
              "launch outside the proven specification");
    if (kernel->metal)
      kernel->metal->launch(launch);
    else
      runKernelCPU(kernel->program, launch);
  });
}
sconeml_status
sconeml_kernel_verify(sconeml_kernel *kernel, uint32_t timeoutMs,
                      uint32_t *races, const char **raceDetail,
                      uint32_t *bounds, const char **boundsDetail,
                      sconeml_error *e) noexcept {
  using sconeml::kernel::Verdict;
  static_assert(uint32_t(Verdict::Unproven) == SCONEML_UNPROVEN &&
                uint32_t(Verdict::Proven) == SCONEML_PROVEN &&
                uint32_t(Verdict::Refuted) == SCONEML_REFUTED);
  for (auto *out : {races, bounds})
    if (out)
      *out = SCONEML_UNPROVEN;
  for (auto **out : {raceDetail, boundsDetail})
    if (out)
      *out = nullptr;
  return call(e, [&] {
    require(kernel && races && raceDetail && bounds && boundsDetail,
            "kernel handle or output pointer is null");
    kernel->verification = sconeml::kernel::verifyKernel(kernel->program,
                                        timeoutMs ? timeoutMs : 5000);
    *races = uint32_t(kernel->verification.races);
    *raceDetail = kernel->verification.raceDetail.c_str();
    *bounds = uint32_t(kernel->verification.bounds);
    *boundsDetail = kernel->verification.boundsDetail.c_str();
  });
}
sconeml_status
sconeml_kernel_verify_properties(sconeml_kernel *kernel, uint32_t timeoutMs,
                                 size_t count, uint32_t *verdicts,
                                 const char **details,
                                 sconeml_error *e) noexcept {
  for (size_t i = 0; i < count; ++i) {
    if (verdicts)
      verdicts[i] = SCONEML_UNPROVEN;
    if (details)
      details[i] = nullptr;
  }
  return call(e, [&] {
    require(kernel && verdicts && details,
            "kernel handle or output pointer is null");
    require(count > 0 && count <= SCONEML_PROPERTY_COUNT,
            "unknown kernel properties");
    auto &v = kernel->verification;
    v = sconeml::kernel::verifyKernel(kernel->program,
                                      timeoutMs ? timeoutMs : 5000);
    const sconeml::kernel::Verdict all[] = {v.races, v.bounds, v.reads,
                                            v.loops, v.lanes};
    const std::string *texts[] = {&v.raceDetail, &v.boundsDetail, &v.readDetail,
                                  &v.loopDetail, &v.laneDetail};
    for (size_t i = 0; i < count; ++i) {
      verdicts[i] = uint32_t(all[i]);
      details[i] = texts[i]->c_str();
    }
  });
}
void sconeml_kernel_release(sconeml_kernel *kernel) noexcept { delete kernel; }
}
