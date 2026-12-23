#include "sconeml.h"
#include "src/kernel/KernelRuntime.h"
#include "src/runtime/Tuner.h"
#include "src/tensor/TensorProgramSession.h"
#include <algorithm>
#include <bit>
#include <cstdio>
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
struct sconeml_buffer {
  sconeml::runtime::DeviceBuffer value;
};
struct sconeml_tuner {
  sconeml::runtime::Tuner value;
};
struct sconeml_kernel {
  sconeml::kernel::Kernel program;
  std::string source;
  std::optional<sconeml::kernel::KernelMetal> metal;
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
  require(t <= SCONEML_F32, "unknown dtype");
  return t == SCONEML_I32 ? TensorDType::I32 : TensorDType::F32;
}
TensorOp operation(uint32_t op) {
  require(op <= SCONEML_TANH, "unknown operation");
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
std::vector<ShapedTensorArgumentSpec> specs(const sconeml_argument *a,
                                            size_t n) {
  require(n <= 64, "input limit exceeded");
  checkArray(a, n);
  std::vector<ShapedTensorArgumentSpec> out;
  for (size_t i = 0; i < n; ++i)
    out.push_back(spec(a[i]));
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
  std::vector<size_t> order(n, SIZE_MAX);
  for (size_t i = 0; i < n; ++i) {
    auto s = spec(a[i].spec);
    if constexpr (std::is_same_v<Tensor, sconeml_tensor>)
      checkArray(a[i].bits, s.elementCount);
    else
      require(a[i].buffer, "buffer handle is null");
    auto found =
        std::find_if(program.arguments().begin(), program.arguments().end(),
                     [&](const auto &v) { return v.name == s.name; });
    require(found != program.arguments().end(), "unknown input binding");
    auto index = size_t(found - program.arguments().begin());
    require(order[index] == SIZE_MAX && found->shape == s.shape &&
                found->elementCount == s.elementCount,
            "input binding signature mismatch");
    order[index] = i;
  }
  return order;
}
size_t resultCount(const TensorProgram &p) {
  return tensorProgramElements(p.values()[p.result()].shape);
}
// Bits cross this boundary unchanged, so bound storage is used directly.
void executeInto(const TensorProgramMetalSession &session,
                 const sconeml_tensor *a, std::span<const size_t> order,
                 std::span<uint32_t> output,
                 TensorProgramResidentStatistics &stats) {
  std::vector<std::span<const std::byte>> inputs;
  for (auto index : order)
    inputs.push_back(
        std::as_bytes(std::span(a[index].bits, a[index].spec.count)));
  session.executeBytes(inputs, std::as_writable_bytes(output), &stats);
}
sconeml_compilation_statistics
compilationStatistics(const TensorProgramMetalCompilationStatistics &s) {
  return {s.events.libraryCompilations, s.events.pipelineCreations,
          s.events.commandQueueCreations, s.prepareMs};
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
template <class T, class Arg, class Result>
sconeml_result execute(const TensorProgram &p, const sconeml_tensor *a,
                       size_t n, TensorProgramRunOptions o) {
  std::vector<std::vector<T>> storage(n);
  std::vector<Arg> args;
  args.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    auto &v = storage[i];
    v.reserve(a[i].spec.count);
    for (size_t j = 0; j < a[i].spec.count; ++j)
      v.push_back(std::bit_cast<T>(a[i].bits[j]));
    args.push_back(
        {a[i].spec.name, v, copyArray(a[i].spec.shape, a[i].spec.rank)});
  }
  Result result;
  if constexpr (std::is_same_v<T, float>)
    result = executeTensorProgramF32(p, args, o);
  else
    result = executeTensorProgramI32(p, args, o);
  sconeml_result out{std::is_same_v<T, float> ? SCONEML_F32 : SCONEML_I32,
                     std::move(result.shape),
                     std::make_unique<uint32_t[]>(result.values.size()),
                     result.values.size()};
  for (size_t i = 0; i < out.count; ++i)
    out.bits[i] = std::bit_cast<uint32_t>(result.values[i]);
  return out;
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
  if (out)
    *out = nullptr;
  return call(e, [&] {
    require(out, "output is required");
    auto type = dtype(t);
    auto signature = specs(a, n);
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
sconeml_status sconeml_builder_finish(sconeml_builder *b, size_t result,
                                      sconeml_program **out,
                                      sconeml_error *e) noexcept {
  if (out)
    *out = nullptr;
  return call(e, [&] {
    require(b && out, "builder and output are required");
    *out = new sconeml_program{b->value.build(result)};
  });
}
void sconeml_builder_release(sconeml_builder *b) noexcept { delete b; }
sconeml_status sconeml_program_import(uint32_t t, const sconeml_argument *a,
                                      size_t n, const sconeml_node *nodes,
                                      size_t count, size_t result,
                                      sconeml_program **out,
                                      sconeml_error *e) noexcept {
  if (out)
    *out = nullptr;
  return call(e, [&] {
    require(out, "output is required");
    auto type = dtype(t);
    auto signature = specs(a, n);
    require(count > 0 && count <= 4096, "graph requires 1..4096 nodes");
    checkArray(nodes, count);
    std::vector<TensorValue> graph;
    for (size_t i = 0; i < count; ++i) {
      const auto &v = nodes[i];
      require(v.rank <= SCONEML_MAX_RANK && v.operand_count <= 3,
              "invalid node rank or arity");
      graph.push_back({operation(v.op), dtype(v.dtype),
                       copyArray(v.shape, v.rank),
                       copyArray(v.operands, v.operand_count),
                       axis(v.has_axis, v.axis), v.literal, v.input});
    }
    *out =
        new sconeml_program{buildTensorProgram(signature, graph, result, type)};
  });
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
    auto opts = options(o);
    verifyTensorProgram(p->value);
    validateBindings(p->value, a, n);
    auto value =
        p->value.dtype() == TensorDType::F32
            ? execute<float, ShapedTensorF32Argument, ShapedTensorF32Result>(
                  p->value, a, n, opts)
            : execute<int32_t, ShapedTensorArgument, ShapedTensorResult>(
                  p->value, a, n, opts);
    *out = new sconeml_result(std::move(value));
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
  if (out)
    *out = nullptr;
  if (stats)
    *stats = {};
  return call(e, [&] {
    require(session && out, "session and result output are required");
    const auto &p = session->value.program();
    auto order = validateBindings(p, a, n);
    TensorProgramResidentStatistics measured;
    auto count = resultCount(p);
    auto value = std::make_unique<sconeml_result>(sconeml_result{
        p.dtype() == TensorDType::F32 ? SCONEML_F32 : SCONEML_I32,
        p.values()[p.result()].shape,
        std::make_unique_for_overwrite<uint32_t[]>(count), count});
    executeInto(session->value, a, order, {value->bits.get(), count}, measured);
    *out = value.release();
    if (stats)
      *stats = runStatistics(measured);
  });
}
sconeml_status sconeml_session_result_signature(const sconeml_session *session,
                                                sconeml_result_view *out,
                                                sconeml_error *e) noexcept {
  if (out)
    *out = {};
  return call(e, [&] {
    require(session && out, "session and signature output are required");
    const auto &p = session->value.program();
    const auto &shape = p.values()[p.result()].shape;
    *out = {p.dtype() == TensorDType::F32 ? SCONEML_F32 : SCONEML_I32,
            shape.data(), shape.size(), nullptr, resultCount(p)};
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
    auto order = validateBindings(p, a, n);
    require(count == resultCount(p), "output count does not match result");
    checkArray(output, count);
    TensorProgramResidentStatistics measured;
    executeInto(session->value, a, order, {output, count}, measured);
    if (stats)
      *stats = runStatistics(measured);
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
sconeml_status sconeml_session_launch(const sconeml_session *session,
                                      const sconeml_device_tensor *inputs,
                                      size_t count, sconeml_buffer *output,
                                      sconeml_session_run_statistics *stats,
                                      sconeml_error *e) noexcept {
  if (stats)
    *stats = {};
  return call(e, [&] {
    require(session && output, "session or output handle is null");
    std::vector<sconeml::runtime::DeviceBuffer *> bound;
    for (auto index : validateBindings(session->value.program(), inputs, count))
      bound.push_back(&inputs[index].buffer->value);
    TensorProgramResidentStatistics measured;
    session->value.launch(bound, output->value, &measured);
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
    result->source = exportKernelMetal(result->program, checked).source;
    if (backend == SCONEML_METAL)
      result->metal.emplace(result->program, checked);
    *out = result.release();
  });
}
sconeml_status sconeml_kernel_source(const sconeml_kernel *kernel,
                                     const char **out,
                                     sconeml_error *e) noexcept {
  if (out)
    *out = nullptr;
  return call(e, [&] {
    require(kernel && out, "kernel handle or output pointer is null");
    *out = kernel->source.c_str();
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
    if (kernel->metal)
      kernel->metal->launch(launch);
    else
      runKernelCPU(kernel->program, launch);
  });
}
void sconeml_kernel_release(sconeml_kernel *kernel) noexcept { delete kernel; }
}
