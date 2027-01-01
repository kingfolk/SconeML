#ifndef SCONEML_H
#define SCONEML_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#define SCONEML_NOEXCEPT noexcept
#else
#define SCONEML_NOEXCEPT
#endif
/* ABI 1: dense tensors of rank 0 to SCONEML_MAX_RANK. Numeric
 * values cross the ABI as IEEE binary32 / two's-complement i32 bits, never
 * implicitly converted. Counts describe accessible storage; pointers must be
 * valid for those counts. Handles must be live owners returned by this library;
 * release(NULL) is safe. Serialize operations on the same builder/owner and its
 * release. Independent owners may be used independently. No C++ exception
 * crosses this boundary. */
#define SCONEML_ABI_VERSION 1u
#define SCONEML_I32 0u
#define SCONEML_F32 1u
/* Additive to ABI 1. IEEE binary16. Storage of F16 elements is packed, 2 bytes
 * each: the bits pointers of this interface then point to it, and counts are
 * still in elements. A constant has its bits in the lower half of the word. */
#define SCONEML_F16 2u
#define SCONEML_INPUT 0u
#define SCONEML_CONSTANT 1u
#define SCONEML_ADD 2u
#define SCONEML_SUBTRACT 3u
#define SCONEML_MULTIPLY 4u
#define SCONEML_MATMUL 5u
#define SCONEML_SUM 6u
/* Additive to ABI 1. Broadcasting elementwise operations: DIVIDE is for F32
 * and F16; LESS/EQUAL give 1 or 0 in the operand dtype; SELECT has three
 * operands and takes the second where the first is nonzero or NaN, else the
 * third. */
#define SCONEML_DIVIDE 7u
#define SCONEML_MINIMUM 8u
#define SCONEML_MAXIMUM 9u
#define SCONEML_LESS 10u
#define SCONEML_EQUAL 11u
#define SCONEML_SELECT 12u
/* Additive to ABI 1. Data movement that keeps every bit pattern. In an imported
 * TRANSPOSE node, literal holds the operand axis of result axis i in bits
 * 4i..4i+3. MATMUL multiplies the last two axes and broadcasts the others. */
#define SCONEML_TRANSPOSE 13u
#define SCONEML_RESHAPE 14u
#define SCONEML_MAX_RANK 8u
/* Additive to ABI 1. F32 and F16, with one operand. The square root is
 * correctly rounded. The others have bounded error and the same bits on every
 * backend. */
#define SCONEML_SQRT 15u
#define SCONEML_EXP 16u
#define SCONEML_LOG 17u
#define SCONEML_TANH 18u
/* Additive to ABI 1. REDUCE_MIN and REDUCE_MAX take an optional axis as SUM
 * does. SLICE, CONCAT and GATHER require one. An imported SLICE node has its
 * first index in literal and its extent in the shape. RANGE has no operand: its
 * shape {n} means the numbers 0 to n-1. */
#define SCONEML_REDUCE_MIN 19u
#define SCONEML_REDUCE_MAX 20u
#define SCONEML_SLICE 21u
#define SCONEML_CONCAT 22u
#define SCONEML_GATHER 23u
#define SCONEML_RANGE 24u
#define SCONEML_BROADCAST 25u
/* Additive to ABI 1. Requires an axis; its extent is in the shape. */
#define SCONEML_SCATTER_ADD 26u
/* Additive to ABI 1. One operand of another dtype; the node has the new one. */
#define SCONEML_CAST 27u
#define SCONEML_CPU 0u
#define SCONEML_METAL 1u
#define SCONEML_RESIDENT 2u
#define SCONEML_OPTIMIZED 3u
#define SCONEML_BASELINE 0u
#define SCONEML_TILED16 1u
/* Additive to ABI 1. All matmul kernels but FAST produce identical bits; AUTO
 * selects one from the shape and is valid for every backend and dtype.
 * MEASURED, for sessions only, times the kernels on the device when the session
 * is created and selects the fastest. FAST is valid wherever AUTO is. It
 * permits f32 matmuls on Metal to round differently from the CPU, which makes
 * most of them faster. */
#define SCONEML_BLOCKED 2u
#define SCONEML_AUTO 3u
#define SCONEML_MEASURED 4u
#define SCONEML_FAST 5u
#define SCONEML_OK 0
#define SCONEML_INVALID_ARGUMENT 1
#define SCONEML_OUT_OF_MEMORY 2
#define SCONEML_EXECUTION_ERROR 3
#define SCONEML_INTERNAL_ERROR 4
typedef int32_t sconeml_status;
typedef struct sconeml_builder sconeml_builder;
typedef struct sconeml_program sconeml_program;
typedef struct sconeml_result sconeml_result;
typedef struct sconeml_session sconeml_session;
typedef struct sconeml_buffer sconeml_buffer;
typedef struct sconeml_queue_trace sconeml_queue_trace;
typedef struct sconeml_kernel sconeml_kernel;
/* Optional per-call error destination. Reset on success; messages are UTF-8
 * byte strings, NUL-terminated and possibly truncated to fit this fixed buffer.
 */
typedef struct {
  sconeml_status code;
  char message[512];
} sconeml_error;
typedef struct {
  const char *name;
  const int64_t *shape;
  size_t rank;
  size_t count;
} sconeml_argument;
typedef struct {
  sconeml_argument spec;
  const uint32_t *bits;
} sconeml_tensor;
typedef struct {
  uint32_t op, dtype;
  const int64_t *shape;
  size_t rank;
  const size_t *operands;
  size_t operand_count;
  int32_t has_axis;
  int64_t axis;
  uint32_t literal;
  size_t input;
} sconeml_node;
typedef struct {
  uint32_t backend, kernel;
  uint32_t fuse_maps, reuse_temporaries; /* each 0 or 1 */
} sconeml_run_options;
/* Borrowed until result_release. Shape and bits may be NULL for empty arrays.
 */
typedef struct {
  uint32_t dtype;
  const int64_t *shape;
  size_t rank;
  const uint32_t *bits;
  size_t count;
} sconeml_result_view;
/* Additive ABI 1 session API. Creation retains compiled resources, never input
 * pointers. The first execution allocates device buffers; sessions keep them
 * for later calls when their total size is at most 1 GiB (reported as
 * retained_buffer_bytes). Counts measure actual native API invocations. The
 * process shares one command queue, which its first session or buffer creates.
 */
typedef struct {
  uint64_t library_compilations, pipeline_creations, command_queue_creations;
  double prepare_ms;
} sconeml_compilation_statistics;
typedef struct {
  uint64_t library_compilations, pipeline_creations, command_queue_creations;
  uint64_t buffer_allocations, allocated_bytes, retained_buffer_bytes;
  uint64_t uploaded_bytes, readback_bytes, command_buffers, dispatches;
} sconeml_session_run_statistics;
uint32_t sconeml_abi_version(void) SCONEML_NOEXCEPT;
int32_t sconeml_metal_available(void) SCONEML_NOEXCEPT;
void sconeml_run_options_default(sconeml_run_options *) SCONEML_NOEXCEPT;
/* All owned out-handles are set to NULL on failure, node IDs to SIZE_MAX.
 * Out-slots must not contain an unreleased owner. Inputs are borrowed only for
 * the call; builders/programs/results retain independent owning copies. */
sconeml_status sconeml_builder_create(uint32_t dtype, const sconeml_argument *,
                                      size_t count, sconeml_builder **out,
                                      sconeml_error *) SCONEML_NOEXCEPT;
/* Additive to ABI 1. Arguments with a dtype of their own; dtypes has count
 * entries, or is NULL. The program's dtype is that of constants and ranges
 * without one. Operands of one operation have the same dtype, except that
 * indices may have any. */
sconeml_status sconeml_builder_create_typed(uint32_t dtype,
                                            const sconeml_argument *,
                                            const uint32_t *dtypes,
                                            size_t count, sconeml_builder **out,
                                            sconeml_error *) SCONEML_NOEXCEPT;
sconeml_status sconeml_builder_input(sconeml_builder *, size_t index,
                                     size_t *out,
                                     sconeml_error *) SCONEML_NOEXCEPT;
sconeml_status sconeml_builder_constant(sconeml_builder *, uint32_t bits,
                                        size_t *out,
                                        sconeml_error *) SCONEML_NOEXCEPT;
sconeml_status sconeml_builder_constant_typed(sconeml_builder *, uint32_t dtype,
                                              uint32_t bits, size_t *out,
                                              sconeml_error *) SCONEML_NOEXCEPT;
/* Rounds to nearest even; F16 is infinite from 65520 on. To I32, rounds toward
 * zero and saturates, and NaN gives 0. */
sconeml_status sconeml_builder_cast(sconeml_builder *, size_t operand,
                                    uint32_t dtype, size_t *out,
                                    sconeml_error *) SCONEML_NOEXCEPT;
sconeml_status sconeml_builder_dtype(const sconeml_builder *, size_t node,
                                     uint32_t *out,
                                     sconeml_error *) SCONEML_NOEXCEPT;
sconeml_status sconeml_builder_binary(sconeml_builder *, uint32_t op,
                                      size_t left, size_t right, size_t *out,
                                      sconeml_error *) SCONEML_NOEXCEPT;
sconeml_status sconeml_builder_select(sconeml_builder *, size_t condition,
                                      size_t if_nonzero, size_t if_zero,
                                      size_t *out,
                                      sconeml_error *) SCONEML_NOEXCEPT;
sconeml_status sconeml_builder_sum(sconeml_builder *, size_t operand,
                                   int32_t has_axis, int64_t axis, size_t *out,
                                   sconeml_error *) SCONEML_NOEXCEPT;
/* SQRT, EXP, LOG or TANH. */
sconeml_status sconeml_builder_unary(sconeml_builder *, uint32_t op,
                                     size_t operand, size_t *out,
                                     sconeml_error *) SCONEML_NOEXCEPT;
/* Result axis i is operand axis axes[i]; rank must equal the operand's. NULL
 * axes with zero rank reverse all axes. */
sconeml_status sconeml_builder_transpose(sconeml_builder *, size_t operand,
                                         const int64_t *axes, size_t rank,
                                         size_t *out,
                                         sconeml_error *) SCONEML_NOEXCEPT;
/* Row-major reinterpretation; one extent may be -1 and is inferred. */
sconeml_status sconeml_builder_reshape(sconeml_builder *, size_t operand,
                                       const int64_t *shape, size_t rank,
                                       size_t *out,
                                       sconeml_error *) SCONEML_NOEXCEPT;
/* SUM, REDUCE_MIN or REDUCE_MAX. Extrema order elements as MINIMUM and MAXIMUM
 * do, give the NaN 0x7fc00000 for any NaN, and need at least one element. */
sconeml_status sconeml_builder_reduce(sconeml_builder *, uint32_t op,
                                      size_t operand, int32_t has_axis,
                                      int64_t axis, size_t *out,
                                      sconeml_error *) SCONEML_NOEXCEPT;
/* Elements start <= index < stop of one axis. */
sconeml_status sconeml_builder_slice(sconeml_builder *, size_t operand,
                                     int64_t axis, int64_t start, int64_t stop,
                                     size_t *out,
                                     sconeml_error *) SCONEML_NOEXCEPT;
/* 1 to 8 operands that differ at most in the extent of the axis. */
sconeml_status sconeml_builder_concat(sconeml_builder *, const size_t *operands,
                                      size_t count, int64_t axis, size_t *out,
                                      sconeml_error *) SCONEML_NOEXCEPT;
/* Selects elements of one axis, which the shape of indices replaces. Indices
 * of any dtype truncate toward zero and are clamped to the axis; NaN selects
 * element 0. */
sconeml_status sconeml_builder_gather(sconeml_builder *, size_t operand,
                                      size_t indices, int64_t axis, size_t *out,
                                      sconeml_error *) SCONEML_NOEXCEPT;
/* Additive to ABI 1. The reverse of gather: the shape of operand holds the
 * shape of indices from axis on, which one axis of the given size replaces.
 * Each element is added where gather would select it, in ascending order from
 * zero and with the rounding of SUM. */
sconeml_status sconeml_builder_scatter_add(sconeml_builder *, size_t operand,
                                           size_t indices, int64_t axis,
                                           int64_t size, size_t *out,
                                           sconeml_error *) SCONEML_NOEXCEPT;
/* The numbers 0 to count-1; at most 2^24 of them for f32 and 2^11 for f16. */
sconeml_status sconeml_builder_range(sconeml_builder *, int64_t count,
                                     size_t *out,
                                     sconeml_error *) SCONEML_NOEXCEPT;
sconeml_status sconeml_builder_range_typed(sconeml_builder *, uint32_t dtype,
                                           int64_t count, size_t *out,
                                           sconeml_error *) SCONEML_NOEXCEPT;
/* Repeats elements along new leading axes and axes of extent 1. */
sconeml_status sconeml_builder_broadcast(sconeml_builder *, size_t operand,
                                         const int64_t *shape, size_t rank,
                                         size_t *out,
                                         sconeml_error *) SCONEML_NOEXCEPT;
/* Additive to ABI 1. Derivatives of a value of one element with respect to
 * count nodes, as new nodes of their shapes and dtypes; not I32. The arrays
 * must not overlap. A failure adds no nodes. */
sconeml_status sconeml_builder_gradients(sconeml_builder *, size_t scalar,
                                         const size_t *wrt, size_t count,
                                         size_t *out,
                                         sconeml_error *) SCONEML_NOEXCEPT;
/* Writes the rank and the extents of a node, at most SCONEML_MAX_RANK. */
sconeml_status sconeml_builder_shape(const sconeml_builder *, size_t node,
                                     int64_t *shape, size_t *rank,
                                     sconeml_error *) SCONEML_NOEXCEPT;
sconeml_status sconeml_builder_finish(sconeml_builder *, size_t result,
                                      sconeml_program **out,
                                      sconeml_error *) SCONEML_NOEXCEPT;
/* Additive to ABI 1: programs with several results, up to 1024 and possibly
 * repeated. Functions without _many reject them, and the _many functions accept
 * a program with one result. Every result_count must be the program's; on
 * failure all out-handles are NULL. */
sconeml_status sconeml_builder_finish_many(sconeml_builder *,
                                           const size_t *results,
                                           size_t result_count,
                                           sconeml_program **out,
                                           sconeml_error *) SCONEML_NOEXCEPT;
void sconeml_builder_release(sconeml_builder *) SCONEML_NOEXCEPT;
/* Import preserves all IDs/order and validates unused nodes too. Fields unused
 * by an operation must be zero (has_axis=0 requires axis=0). */
sconeml_status sconeml_program_import(uint32_t dtype, const sconeml_argument *,
                                      size_t argument_count,
                                      const sconeml_node *, size_t node_count,
                                      size_t result, sconeml_program **out,
                                      sconeml_error *) SCONEML_NOEXCEPT;
sconeml_status
sconeml_program_import_many(uint32_t dtype, const sconeml_argument *,
                            size_t argument_count, const sconeml_node *,
                            size_t node_count, const size_t *results,
                            size_t result_count, sconeml_program **out,
                            sconeml_error *) SCONEML_NOEXCEPT;
/* Additive to ABI 1. As sconeml_builder_create_typed. */
sconeml_status sconeml_program_import_typed(
    uint32_t dtype, const sconeml_argument *, const uint32_t *dtypes,
    size_t argument_count, const sconeml_node *, size_t node_count,
    const size_t *results, size_t result_count, sconeml_program **out,
    sconeml_error *) SCONEML_NOEXCEPT;
sconeml_status sconeml_program_result_count(const sconeml_program *,
                                            size_t *out,
                                            sconeml_error *) SCONEML_NOEXCEPT;
sconeml_status
sconeml_program_execute_many(const sconeml_program *, const sconeml_tensor *,
                             size_t count, const sconeml_run_options *,
                             sconeml_result **out, size_t result_count,
                             sconeml_error *) SCONEML_NOEXCEPT;
/* Extract exactly one rank-one i32 input times a scalar plus a scalar,
 * optionally followed by a sum. Reject additional graph operations. */
sconeml_status sconeml_program_affine_i32(
    const sconeml_program *, uint32_t *count, uint32_t *factor, uint32_t *bias,
    int32_t *reduce, sconeml_error *) SCONEML_NOEXCEPT;
/* Snapshot a graph for the independent checker. All its nodes have the type
 * that the function names, but an F32 graph can convert numbers to F16, move,
 * repeat or multiply them with MATMUL and convert them back. It has at most 64
 * inputs, 64 results and 256 nodes.
 * ASCII: shape,...;result id,...;op:operand:...,... with the extents of each
 * input as in 2x3, or s for a scalar. INPUT stores its argument index, CONSTANT
 * its bits, ADD/SUB/MUL/MATMUL and MINIMUM/MAXIMUM two operand ids, a MATMUL of
 * F16 operands also its dtype, and SUM its operand and the axis, unless it adds
 * all elements. TRANSPOSE stores its operand and the axes of the result, RESHAPE
 * and BROADCAST their operand and shape, and CAST its operand and dtype. The
 * buffer includes a final NUL. */
#define SCONEML_I32_GRAPH_CAPACITY 32768u
#define SCONEML_F32_GRAPH_CAPACITY SCONEML_I32_GRAPH_CAPACITY
sconeml_status sconeml_program_i32_graph(const sconeml_program *, char *out,
                                         size_t capacity,
                                         sconeml_error *) SCONEML_NOEXCEPT;
sconeml_status sconeml_program_f32_graph(const sconeml_program *, char *out,
                                         size_t capacity,
                                         sconeml_error *) SCONEML_NOEXCEPT;
sconeml_status sconeml_program_verify(const sconeml_program *,
                                      sconeml_error *) SCONEML_NOEXCEPT;
sconeml_status sconeml_program_execute(const sconeml_program *,
                                       const sconeml_tensor *, size_t count,
                                       const sconeml_run_options *,
                                       sconeml_result **out,
                                       sconeml_error *) SCONEML_NOEXCEPT;
void sconeml_program_release(sconeml_program *) SCONEML_NOEXCEPT;
/* NULL options select Resident with AUTO kernels. Only Resident/Optimized
 * policies are accepted. The session owns a graph snapshot and survives
 * program_release. Outputs and optional statistics are cleared on failure;
 * serialize use and release. */
sconeml_status sconeml_session_create(const sconeml_program *,
                                      const sconeml_run_options *,
                                      sconeml_session **out,
                                      sconeml_compilation_statistics *,
                                      sconeml_error *) SCONEML_NOEXCEPT;
sconeml_status
sconeml_session_compilation_statistics(const sconeml_session *,
                                       sconeml_compilation_statistics *,
                                       sconeml_error *) SCONEML_NOEXCEPT;
sconeml_status sconeml_session_execute(const sconeml_session *,
                                       const sconeml_tensor *, size_t count,
                                       sconeml_result **out,
                                       sconeml_session_run_statistics *,
                                       sconeml_error *) SCONEML_NOEXCEPT;
/* Result dtype/shape/count fixed by the session; bits is always NULL. The
 * shape pointer is borrowed until session_release. */
sconeml_status
sconeml_session_result_signature(const sconeml_session *, sconeml_result_view *,
                                 sconeml_error *) SCONEML_NOEXCEPT;
/* Execute directly into caller-owned storage of exactly the signature's count,
 * without an intermediate result owner. Output must not overlap any input; it
 * may be NULL only for a zero count. Its contents are unspecified on failure
 * after validation. */
sconeml_status sconeml_session_execute_into(const sconeml_session *,
                                            const sconeml_tensor *,
                                            size_t count, uint32_t *output,
                                            size_t output_count,
                                            sconeml_session_run_statistics *,
                                            sconeml_error *) SCONEML_NOEXCEPT;
/* Additive to ABI 1. The index is that of a result. */
sconeml_status sconeml_session_result_count(const sconeml_session *,
                                            size_t *out,
                                            sconeml_error *) SCONEML_NOEXCEPT;
sconeml_status
sconeml_session_result_signature_at(const sconeml_session *, size_t index,
                                    sconeml_result_view *,
                                    sconeml_error *) SCONEML_NOEXCEPT;
sconeml_status sconeml_session_execute_many(const sconeml_session *,
                                            const sconeml_tensor *,
                                            size_t count, sconeml_result **out,
                                            size_t result_count,
                                            sconeml_session_run_statistics *,
                                            sconeml_error *) SCONEML_NOEXCEPT;
void sconeml_session_release(sconeml_session *) SCONEML_NOEXCEPT;
sconeml_status sconeml_result_get_view(const sconeml_result *,
                                       sconeml_result_view *,
                                       sconeml_error *) SCONEML_NOEXCEPT;
void sconeml_result_release(sconeml_result *) SCONEML_NOEXCEPT;
/* Additive to ABI 1. Compute kernels over explicit threads and groups.
 * docs/kernels.md defines the text form and its semantics. Buffers start as
 * zero and are reached only by copies; offsets and counts are in 32-bit
 * elements, and in bytes for the _bytes functions. Launches return after
 * submission and those of one thread take effect in order: reads, writes and
 * later launches see earlier results, and reads wait for them. A failure of the
 * device is reported by reads of the results that depend on it, or that were
 * computed in the same command. */
sconeml_status sconeml_buffer_create(size_t count, sconeml_buffer **out,
                                     sconeml_error *) SCONEML_NOEXCEPT;
sconeml_status sconeml_buffer_count(const sconeml_buffer *, size_t *out,
                                    sconeml_error *) SCONEML_NOEXCEPT;
sconeml_status sconeml_buffer_write(sconeml_buffer *, size_t offset,
                                    const uint32_t *bits, size_t count,
                                    sconeml_error *) SCONEML_NOEXCEPT;
sconeml_status sconeml_buffer_read(const sconeml_buffer *, size_t offset,
                                   uint32_t *bits, size_t count,
                                   sconeml_error *) SCONEML_NOEXCEPT;
/* For elements of another size, such as f16 and vectors. sconeml_buffer_count
 * rounds down. */
sconeml_status sconeml_buffer_create_bytes(size_t size, sconeml_buffer **out,
                                           sconeml_error *) SCONEML_NOEXCEPT;
sconeml_status sconeml_buffer_write_bytes(sconeml_buffer *, size_t offset,
                                          const void *data, size_t size,
                                          sconeml_error *) SCONEML_NOEXCEPT;
sconeml_status sconeml_buffer_read_bytes(const sconeml_buffer *, size_t offset,
                                         void *data, size_t size,
                                         sconeml_error *) SCONEML_NOEXCEPT;
void sconeml_buffer_release(sconeml_buffer *) SCONEML_NOEXCEPT;

/* Additive to ABI 1. Verified plans only. Serialize all calls on a trace
   and its 1..65 distinct buffers, each fresh or kept from an earlier run.
   Finish the run before releasing those buffers. Events are available only
   after successful finish, when each buffer is released or kept.
   The returned string belongs to the trace until release. */
sconeml_status sconeml_queue_trace_create(sconeml_buffer *const *buffers,
                                          size_t count,
                                          sconeml_queue_trace **out,
                                          sconeml_error *) SCONEML_NOEXCEPT;
sconeml_status sconeml_queue_trace_finish(sconeml_queue_trace *,
                                          sconeml_error *) SCONEML_NOEXCEPT;
/* Host reads and writes of the buffers wait for all launches of the run. With
   enabled != 0, a read waits only for the launches up to the last one that
   stores to the buffer, and a write for those up to the last one that uses it.
   The host can then compute one stage while the device runs another. Set it
   back to 0 before the results are read, which requires that all work of the
   run has completed. */
sconeml_status sconeml_queue_trace_overlap(sconeml_queue_trace *, int enabled,
                                           sconeml_error *) SCONEML_NOEXCEPT;
/* Takes buffers out of the trace, so that they can stay and enter a later one.
   After successful finish, the contents of each have a number in the events,
   which every later write takes away. A run that did not finish gives its
   buffers back without new numbers, and has no events. */
sconeml_status sconeml_queue_trace_keep(sconeml_queue_trace *,
                                        sconeml_buffer *const *buffers,
                                        size_t count,
                                        sconeml_error *) SCONEML_NOEXCEPT;
sconeml_status sconeml_queue_trace_events(sconeml_queue_trace *,
                                          const char **out,
                                          sconeml_error *) SCONEML_NOEXCEPT;
void sconeml_queue_trace_release(sconeml_queue_trace *) SCONEML_NOEXCEPT;
/* Additive to ABI 1. Sessions over device memory, without host copies. The call
 * returns after submission and orders like a kernel launch. The output has the
 * element count of the result and is not an input; its previous contents are
 * replaced. Statistics count the work of the call itself: command_buffers is 0
 * if the launch joined the command of earlier ones. */
typedef struct {
  sconeml_argument spec;
  sconeml_buffer *buffer;
} sconeml_device_tensor;
sconeml_status sconeml_session_launch(const sconeml_session *,
                                      const sconeml_device_tensor *,
                                      size_t count, sconeml_buffer *output,
                                      sconeml_session_run_statistics *,
                                      sconeml_error *) SCONEML_NOEXCEPT;
/* One distinct output for each result. */
sconeml_status sconeml_session_launch_many(
    const sconeml_session *, const sconeml_device_tensor *, size_t count,
    sconeml_buffer *const *outputs, size_t result_count,
    sconeml_session_run_statistics *, sconeml_error *) SCONEML_NOEXCEPT;
/* Additive to ABI 1. The device time of each step of a program. Labels the
 * nodes that the builder creates from now on, such as with a place in the
 * caller's source; NULL or empty text ends that. A gradient has the label of
 * the node that it goes through, with " (gradient)" added. */
sconeml_status sconeml_builder_label(sconeml_builder *, const char *label,
                                     sconeml_error *) SCONEML_NOEXCEPT;
typedef struct sconeml_profile sconeml_profile;
/* Pointers are borrowed until profile_release. */
typedef struct {
  /* The operation, such as "matmul", "sum" or "tanh"; "map" for several
   * elementwise operations; "zero" for the result of an empty sum or product.
   */
  const char *operation;
  /* Of the result, or of the first of several. */
  uint32_t dtype;
  size_t rank;
  const int64_t *shape;
  /* All nodes that the step computes, ascending. A large reduction takes
   * several steps with the same nodes. */
  const size_t *nodes;
  size_t node_count;
  /* The different labels of these nodes. */
  const char *const *labels;
  size_t label_count;
  double gpu_ms;
} sconeml_profile_step;
/* Runs the program 2 * (runs + 1) times and waits: in turn as session_launch
 * does and with the steps strictly one after another. Times are medians and
 * leave out the first round. Measure while the device is otherwise idle.
 * Results are discarded. A program that needs no device has no steps. */
sconeml_status sconeml_session_profile(const sconeml_session *,
                                       const sconeml_device_tensor *,
                                       size_t count, uint32_t runs,
                                       sconeml_profile **out,
                                       sconeml_error *) SCONEML_NOEXCEPT;
/* The device time of an ordinary run, in which steps may overlap, and the
 * number of steps. Either pointer may be NULL. */
sconeml_status sconeml_profile_get_run(const sconeml_profile *, double *gpu_ms,
                                       size_t *step_count,
                                       sconeml_error *) SCONEML_NOEXCEPT;
sconeml_status sconeml_profile_get_step(const sconeml_profile *, size_t index,
                                        sconeml_profile_step *,
                                        sconeml_error *) SCONEML_NOEXCEPT;
void sconeml_profile_release(sconeml_profile *) SCONEML_NOEXCEPT;
/* Waits for all submitted work and reports a failure of any since the last
 * call. Buffer reads wait by themselves. */
sconeml_status sconeml_synchronize(sconeml_error *) SCONEML_NOEXCEPT;
/* Buffers take memory from one pool of the process at their first use. Released
 * memory stays there, up to 1 GiB, until reused or trimmed. */
typedef struct {
  uint64_t allocations; /* from the device since the process started */
  uint64_t live_bytes, pooled_bytes;
} sconeml_memory_statistics;
void sconeml_memory_get_statistics(sconeml_memory_statistics *)
    SCONEML_NOEXCEPT;
void sconeml_memory_trim(void) SCONEML_NOEXCEPT;
/* Additive to ABI 1. Selects the fastest of several implementations of one
 * computation, each launched by the caller:
 *
 *   while (sconeml_tuner_next(tuner, &candidate, &done, &error) == SCONEML_OK
 *          && !done)
 *     launch(candidate);
 *
 * Once done, candidate is the fastest one by device time, or by host time if it
 * launches nothing on the device. The process remembers it under the key and
 * the device, so a later tuner with that key and an equally named candidate is
 * done at once. Names are distinct and nonempty; the first wins unless others
 * are clearly faster. Use a tuner on one thread. */
typedef struct sconeml_tuner sconeml_tuner;
sconeml_status sconeml_tuner_create(const char *key, const char *const *names,
                                    size_t count, sconeml_tuner **out,
                                    sconeml_error *) SCONEML_NOEXCEPT;
sconeml_status sconeml_tuner_next(sconeml_tuner *, size_t *candidate,
                                  int32_t *done,
                                  sconeml_error *) SCONEML_NOEXCEPT;
void sconeml_tuner_release(sconeml_tuner *) SCONEML_NOEXCEPT;
/* Remembered choices, also of MEASURED sessions, as a text file. Loading adds
 * them; found, which may be NULL, tells whether the file exists. A choice only
 * affects speed. */
sconeml_status sconeml_tuning_load(const char *path, int32_t *found,
                                   sconeml_error *) SCONEML_NOEXCEPT;
sconeml_status sconeml_tuning_save(const char *path,
                                   sconeml_error *) SCONEML_NOEXCEPT;
/* The backend is CPU, a reference interpreter that reports data races, or
 * METAL. With checked=1 loads outside an array give 0 and stores do nothing;
 * with 0 they are undefined on METAL. */
sconeml_status sconeml_kernel_create(const char *text, uint32_t backend,
                                     int32_t checked, sconeml_kernel **out,
                                     sconeml_error *) SCONEML_NOEXCEPT;
/* Verify before creating a pipeline. A null specification requires safety
 * alone. With JSON, also require exact results at every explicitly listed
 * launch and restrict execution to these launches. timeout_ms=0 means 5000.
 * On failure *out is null. Release with sconeml_kernel_release. */
sconeml_status sconeml_kernel_create_verified(
    const char *text, uint32_t backend, const char *specification,
    uint32_t timeout_ms, sconeml_kernel **out, sconeml_error *) SCONEML_NOEXCEPT;
/* Accept only handles returned by create_verified. A nonzero require_results
 * requires a specification too. Both launch functions enforce its scope. */
sconeml_status sconeml_kernel_launch_verified(
    const sconeml_kernel *, int32_t require_results,
    sconeml_buffer *const *buffers, size_t buffer_count,
    const uint32_t *parameters, size_t parameter_count, const uint32_t groups[3],
    sconeml_error *) SCONEML_NOEXCEPT;
/* The Metal source: what Metal compiled, or for the CPU backend what it would
 * get. Borrowed until kernel_release. */
sconeml_status sconeml_kernel_source(const sconeml_kernel *, const char **out,
                                     sconeml_error *) SCONEML_NOEXCEPT;
/* Buffers and parameter bits follow the kernel's declarations. A buffer bound
 * as an output must not be bound twice. */
sconeml_status
sconeml_kernel_launch(const sconeml_kernel *, sconeml_buffer *const *buffers,
                      size_t buffer_count, const uint32_t *parameters,
                      size_t parameter_count, const uint32_t groups[3],
                      sconeml_error *) SCONEML_NOEXCEPT;
/* Additive to ABI 1. Decides for all launches at once whether two threads may race and whether an
 * index may lie outside its array, with the solver z3, which must be installed.
 * Each result is UNPROVEN, PROVEN or REFUTED. Its detail names a failing launch or the open
 * questions, and is empty if proven; it is borrowed until the next call for this
 * kernel, which must not run at the same time, or kernel_release. A query of the
 * solver takes at most timeout_ms, or 5000 for 0. */
#define SCONEML_UNPROVEN 0u
#define SCONEML_PROVEN 1u
#define SCONEML_REFUTED 2u
sconeml_status sconeml_kernel_verify(sconeml_kernel *, uint32_t timeout_ms,
                                     uint32_t *races, const char **race_detail,
                                     uint32_t *bounds,
                                     const char **bounds_detail,
                                     sconeml_error *) SCONEML_NOEXCEPT;
/* Additive to ABI 1. The same for the first `count` of these properties, of which later
 * versions may have more: no races, no outer indices, no reads of shared memory that no
 * thread has written, no endless loops and no inactive source lanes. */
#define SCONEML_PROPERTY_RACES 0u
#define SCONEML_PROPERTY_BOUNDS 1u
#define SCONEML_PROPERTY_READS 2u
#define SCONEML_PROPERTY_LOOPS 3u
#define SCONEML_PROPERTY_LANES 4u
#define SCONEML_PROPERTY_COUNT 5u
sconeml_status sconeml_kernel_verify_properties(sconeml_kernel *,
                                                uint32_t timeout_ms,
                                                size_t count,
                                                uint32_t *verdicts,
                                                const char **details,
                                                sconeml_error *) SCONEML_NOEXCEPT;
void sconeml_kernel_release(sconeml_kernel *) SCONEML_NOEXCEPT;
#ifdef __cplusplus
}
#endif
#undef SCONEML_NOEXCEPT
#endif
