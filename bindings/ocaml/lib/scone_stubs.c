#include <caml/alloc.h>
#include <caml/bigarray.h>
#include <caml/callback.h>
#include <caml/custom.h>
#include <caml/fail.h>
#include <caml/memory.h>
#include <caml/mlvalues.h>
#include <caml/signals.h>
#include <sconeml.h>
#include <caml/unixsupport.h>
#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#define MAX_VALUES 1024 /* inputs, or results, of a program */
#define OWNER(v) (*(void **)Data_custom_val(v))
static void builder_final(value v) {
  sconeml_builder_release(OWNER(v));
  OWNER(v) = NULL;
}
static void program_final(value v) {
  sconeml_program_release(OWNER(v));
  OWNER(v) = NULL;
}
static void session_final(value v) {
  sconeml_session_release(OWNER(v));
  OWNER(v) = NULL;
}
static void result_final(value v) {
  sconeml_result_release(OWNER(v));
  OWNER(v) = NULL;
}
static void kernel_final(value v) {
  sconeml_kernel_release(OWNER(v));
  OWNER(v) = NULL;
}
static void buffer_final(value v) {
  sconeml_buffer_release(OWNER(v));
  OWNER(v) = NULL;
}
static void trace_final(value v) {
  sconeml_queue_trace_release(OWNER(v));
  OWNER(v) = NULL;
}
static void tuner_final(value v) {
  sconeml_tuner_release(OWNER(v));
  OWNER(v) = NULL;
}
#define OPS(name, final)                                                       \
  static struct custom_operations name = {                                     \
      "sconeml." #name ".v1",     final,                                       \
      custom_compare_default,     custom_hash_default,                         \
      custom_serialize_default,   custom_deserialize_default,                  \
      custom_compare_ext_default, custom_fixed_length_default}
OPS(builder_ops, builder_final);
OPS(program_ops, program_final);
OPS(result_ops, result_final);
OPS(session_ops, session_final);
OPS(kernel_ops, kernel_final);
OPS(buffer_ops, buffer_final);
OPS(trace_ops, trace_final);
OPS(tuner_ops, tuner_final);
static value new_owner(struct custom_operations *ops) {
  value v = caml_alloc_custom_mem(ops, sizeof(void *), 1024);
  OWNER(v) = NULL;
  return v;
}
static void *owner(value v, struct custom_operations *ops) {
  if (!Is_block(v) || Tag_val(v) != Custom_tag || Custom_ops_val(v) != ops)
    caml_invalid_argument("SconeML invalid owner");
  if (!OWNER(v))
    caml_invalid_argument("SconeML owner is closed");
  return OWNER(v);
}
static void check(sconeml_status status, const sconeml_error *e) {
  CAMLparam0();
  CAMLlocal1(message);
  if (status != SCONEML_OK) {
    const value *exception = caml_named_value("sconeml.error");
    if (!exception)
      caml_failwith(e->message);
    message = caml_copy_string(e->message);
    value args[] = {Val_int(status), message};
    caml_raise_with_args(*exception, 2, args);
  }
  CAMLreturn0;
}
static const char *name(value v) {
  if (memchr(String_val(v), 0, caml_string_length(v)))
    caml_invalid_argument("SconeML name contains NUL");
  return String_val(v);
}
static size_t dimensions(value v, int64_t shape[SCONEML_MAX_RANK]) {
  mlsize_t rank = Wosize_val(v);
  if (rank > SCONEML_MAX_RANK)
    caml_invalid_argument("tensor rank must be at most 8");
  for (mlsize_t i = 0; i < rank; ++i) {
    intnat d = Long_val(Field(v, i));
    if (d < 0 || (uint64_t)d > UINT32_MAX)
      caml_invalid_argument("invalid tensor extent");
    shape[i] = (int64_t)d;
  }
  size_t count = 1;
  for (size_t i = rank; i-- > 0;) {
    if (shape[i] && count > UINT32_MAX / (uint64_t)shape[i])
      caml_invalid_argument("tensor count exceeds u32");
    count *= (size_t)shape[i];
  }
  return count;
}
static sconeml_argument argument(value n, value s,
                                 int64_t shape[SCONEML_MAX_RANK]) {
  size_t count = dimensions(s, shape);
  return (sconeml_argument){name(n), shape, Wosize_val(s), count};
}
/* Counts are checked before anything of that size goes to the stack. */
static size_t values(value array) {
  if (Wosize_val(array) > MAX_VALUES)
    caml_invalid_argument("SconeML input or result limit exceeded");
  return Wosize_val(array);
}
static void nodes(value array, size_t *out) {
  for (size_t i = 0; i < Wosize_val(array); ++i)
    out[i] = (size_t)Long_val(Field(array, i));
}
CAMLprim value scone_abi_version(value unit) {
  (void)unit;
  return Val_int(sconeml_abi_version());
}
CAMLprim value scone_metal_available(value unit) {
  (void)unit;
  return Val_bool(sconeml_metal_available());
}
CAMLprim value scone_create(value type, value signature) {
  CAMLparam2(type, signature);
  CAMLlocal1(out);
  size_t count = values(signature);
  out = new_owner(&builder_ops);
  sconeml_argument args[count + 1];
  int64_t shapes[count + 1][SCONEML_MAX_RANK];
  uint32_t types[count + 1];
  for (size_t i = 0; i < count; ++i) {
    value a = Field(signature, i);
    args[i] = argument(Field(a, 0), Field(a, 1), shapes[i]);
    types[i] = (uint32_t)Long_val(Field(a, 2));
  }
  sconeml_error e;
  sconeml_builder *raw = NULL;
  sconeml_status s =
      sconeml_builder_create_typed(Int_val(type), args, types, count, &raw, &e);
  OWNER(out) = raw;
  check(s, &e);
  CAMLreturn(out);
}
CAMLprim value scone_close_builder(value v) {
  CAMLparam1(v);
  if (OWNER(v))
    builder_final(v);
  CAMLreturn(Val_unit);
}
CAMLprim value scone_close_program(value v) {
  CAMLparam1(v);
  if (OWNER(v))
    program_final(v);
  CAMLreturn(Val_unit);
}
CAMLprim value scone_close_result(value v) {
  CAMLparam1(v);
  if (OWNER(v))
    result_final(v);
  CAMLreturn(Val_unit);
}
CAMLprim value scone_input(value v, value index) {
  CAMLparam2(v, index);
  size_t id;
  sconeml_error e;
  sconeml_status s = sconeml_builder_input(owner(v, &builder_ops),
                                           (size_t)Long_val(index), &id, &e);
  check(s, &e);
  CAMLreturn(Val_long(id));
}
CAMLprim value scone_constant(value v, value type, value bits) {
  CAMLparam3(v, type, bits);
  size_t id;
  sconeml_error e;
  sconeml_status s = sconeml_builder_constant_typed(
      owner(v, &builder_ops), (uint32_t)Long_val(type),
      (uint32_t)Int32_val(bits), &id, &e);
  check(s, &e);
  CAMLreturn(Val_long(id));
}
CAMLprim value scone_cast(value v, value a, value type) {
  CAMLparam3(v, a, type);
  size_t id;
  sconeml_error e;
  sconeml_status s =
      sconeml_builder_cast(owner(v, &builder_ops), (size_t)Long_val(a),
                           (uint32_t)Long_val(type), &id, &e);
  check(s, &e);
  CAMLreturn(Val_long(id));
}
CAMLprim value scone_binary(value v, value op, value a, value b) {
  CAMLparam4(v, op, a, b);
  size_t id;
  sconeml_error e;
  sconeml_status s =
      sconeml_builder_binary(owner(v, &builder_ops), Int_val(op),
                             (size_t)Long_val(a), (size_t)Long_val(b), &id, &e);
  check(s, &e);
  CAMLreturn(Val_long(id));
}
CAMLprim value scone_unary(value v, value op, value a) {
  CAMLparam3(v, op, a);
  size_t id;
  sconeml_error e;
  sconeml_status s =
      sconeml_builder_unary(owner(v, &builder_ops), (uint32_t)Long_val(op),
                            (size_t)Long_val(a), &id, &e);
  check(s, &e);
  CAMLreturn(Val_long(id));
}
CAMLprim value scone_select(value v, value condition, value yes, value no) {
  CAMLparam4(v, condition, yes, no);
  size_t id;
  sconeml_error e;
  sconeml_status s = sconeml_builder_select(
      owner(v, &builder_ops), (size_t)Long_val(condition),
      (size_t)Long_val(yes), (size_t)Long_val(no), &id, &e);
  check(s, &e);
  CAMLreturn(Val_long(id));
}
CAMLprim value scone_reduce(value v, value op, value a, value axis) {
  CAMLparam4(v, op, a, axis);
  size_t id;
  sconeml_error e;
  int has = Is_block(axis);
  int64_t dim = has ? Long_val(Field(axis, 0)) : 0;
  sconeml_status s =
      sconeml_builder_reduce(owner(v, &builder_ops), (uint32_t)Long_val(op),
                             (size_t)Long_val(a), has, dim, &id, &e);
  check(s, &e);
  CAMLreturn(Val_long(id));
}
static size_t extents(value v, int64_t out[SCONEML_MAX_RANK]) {
  size_t rank = Wosize_val(v);
  if (rank > SCONEML_MAX_RANK)
    caml_invalid_argument("tensor rank must be at most 8");
  for (size_t i = 0; i < rank; ++i)
    out[i] = (int64_t)Long_val(Field(v, i));
  return rank;
}
CAMLprim value scone_transpose(value v, value a, value axes) {
  CAMLparam3(v, a, axes);
  size_t id;
  sconeml_error e;
  int64_t order[SCONEML_MAX_RANK];
  int has = Is_block(axes);
  size_t rank = has ? extents(Field(axes, 0), order) : 0;
  sconeml_status s =
      sconeml_builder_transpose(owner(v, &builder_ops), (size_t)Long_val(a),
                                has ? order : NULL, rank, &id, &e);
  check(s, &e);
  CAMLreturn(Val_long(id));
}
CAMLprim value scone_reshape(value v, value a, value shape) {
  CAMLparam3(v, a, shape);
  size_t id;
  sconeml_error e;
  int64_t to[SCONEML_MAX_RANK];
  size_t rank = extents(shape, to);
  sconeml_status s = sconeml_builder_reshape(
      owner(v, &builder_ops), (size_t)Long_val(a), to, rank, &id, &e);
  check(s, &e);
  CAMLreturn(Val_long(id));
}
CAMLprim value scone_broadcast(value v, value a, value shape) {
  CAMLparam3(v, a, shape);
  size_t id;
  sconeml_error e;
  int64_t to[SCONEML_MAX_RANK];
  size_t rank = extents(shape, to);
  sconeml_status s = sconeml_builder_broadcast(
      owner(v, &builder_ops), (size_t)Long_val(a), to, rank, &id, &e);
  check(s, &e);
  CAMLreturn(Val_long(id));
}
CAMLprim value scone_slice(value v, value a, value axis, value start,
                           value stop) {
  CAMLparam5(v, a, axis, start, stop);
  size_t id;
  sconeml_error e;
  sconeml_status s = sconeml_builder_slice(
      owner(v, &builder_ops), (size_t)Long_val(a), Long_val(axis),
      Long_val(start), Long_val(stop), &id, &e);
  check(s, &e);
  CAMLreturn(Val_long(id));
}
CAMLprim value scone_concat(value v, value operands, value axis) {
  CAMLparam3(v, operands, axis);
  size_t id, count = values(operands);
  sconeml_error e;
  size_t ids[count + 1];
  nodes(operands, ids);
  sconeml_status s = sconeml_builder_concat(owner(v, &builder_ops), ids, count,
                                            Long_val(axis), &id, &e);
  check(s, &e);
  CAMLreturn(Val_long(id));
}
CAMLprim value scone_gather(value v, value a, value indices, value axis) {
  CAMLparam4(v, a, indices, axis);
  size_t id;
  sconeml_error e;
  sconeml_status s = sconeml_builder_gather(
      owner(v, &builder_ops), (size_t)Long_val(a), (size_t)Long_val(indices),
      Long_val(axis), &id, &e);
  check(s, &e);
  CAMLreturn(Val_long(id));
}
CAMLprim value scone_scatter_add(value v, value a, value indices, value axis,
                                 value size) {
  CAMLparam5(v, a, indices, axis, size);
  size_t id;
  sconeml_error e;
  sconeml_status s = sconeml_builder_scatter_add(
      owner(v, &builder_ops), (size_t)Long_val(a), (size_t)Long_val(indices),
      Long_val(axis), Long_val(size), &id, &e);
  check(s, &e);
  CAMLreturn(Val_long(id));
}
CAMLprim value scone_gradients(value v, value scalar, value wrt) {
  CAMLparam3(v, scalar, wrt);
  CAMLlocal1(out);
  size_t count = values(wrt);
  sconeml_error e;
  size_t ids[count + 1], results[count + 1];
  nodes(wrt, ids);
  sconeml_status s = sconeml_builder_gradients(owner(v, &builder_ops),
                                               (size_t)Long_val(scalar), ids,
                                               count, results, &e);
  check(s, &e);
  out = caml_alloc(count, 0);
  for (size_t i = 0; i < count; ++i)
    Store_field(out, i, Val_long(results[i]));
  CAMLreturn(out);
}
CAMLprim value scone_range(value v, value type, value count) {
  CAMLparam3(v, type, count);
  size_t id;
  sconeml_error e;
  sconeml_status s = sconeml_builder_range_typed(owner(v, &builder_ops),
                                                 (uint32_t)Long_val(type),
                                                 Long_val(count), &id, &e);
  check(s, &e);
  CAMLreturn(Val_long(id));
}
static value shape_array(const int64_t *shape, size_t rank) {
  value out = caml_alloc(rank, 0);
  for (size_t i = 0; i < rank; ++i)
    Store_field(out, i, Val_long(shape[i]));
  return out;
}
CAMLprim value scone_shape(value v, value a) {
  CAMLparam2(v, a);
  size_t rank;
  int64_t shape[SCONEML_MAX_RANK];
  sconeml_error e;
  sconeml_status s = sconeml_builder_shape(
      owner(v, &builder_ops), (size_t)Long_val(a), shape, &rank, &e);
  check(s, &e);
  CAMLreturn(shape_array(shape, rank));
}
CAMLprim value scone_finish(value v, value results) {
  CAMLparam2(v, results);
  CAMLlocal1(out);
  out = new_owner(&program_ops);
  sconeml_program *raw = NULL;
  sconeml_error e;
  size_t count = values(results), ids[count + 1];
  nodes(results, ids);
  sconeml_status s =
      sconeml_builder_finish_many(owner(v, &builder_ops), ids, count, &raw, &e);
  OWNER(out) = raw;
  check(s, &e);
  CAMLreturn(out);
}
CAMLprim value scone_graph(value v, value f32) {
  CAMLparam1(v);
  char text[SCONEML_I32_GRAPH_CAPACITY];
  sconeml_error e;
  const sconeml_program *p = owner(v, &program_ops);
  check(Bool_val(f32) ? sconeml_program_f32_graph(p, text, sizeof text, &e)
                      : sconeml_program_i32_graph(p, text, sizeof text, &e), &e);
  CAMLreturn(caml_copy_string(text));
}
CAMLprim value scone_verify(value v) {
  CAMLparam1(v);
  sconeml_error e;
  sconeml_status s = sconeml_program_verify(owner(v, &program_ops), &e);
  check(s, &e);
  CAMLreturn(Val_unit);
}
static void tensor_inputs(value input, sconeml_tensor *args,
                          int64_t (*shapes)[SCONEML_MAX_RANK]) {
  size_t count = Wosize_val(input);
  for (size_t i = 0; i < count; ++i) {
    value a = Field(input, i), data = Field(a, 2);
    struct caml_ba_array *ba = Caml_ba_array_val(data);
    args[i].spec = argument(Field(a, 0), Field(a, 1), shapes[i]);
    if (caml_ba_byte_size(ba) != args[i].spec.count * Long_val(Field(a, 3)))
      caml_invalid_argument("tensor storage count does not match shape");
    args[i].bits = (const uint32_t *)ba->data;
  }
}
/* One owner for each result, which take_results fills. */
static value new_results(size_t count) {
  CAMLparam0();
  CAMLlocal1(out);
  out = caml_alloc(count, 0);
  for (size_t i = 0; i < count; ++i)
    Store_field(out, i, new_owner(&result_ops));
  CAMLreturn(out);
}
static void take_results(value out, sconeml_result **raw) {
  for (size_t i = 0; i < Wosize_val(out); ++i)
    OWNER(Field(out, i)) = raw[i];
}
CAMLprim value scone_execute(value v, value input, value backend,
                             value kernel) {
  CAMLparam4(v, input, backend, kernel);
  CAMLlocal1(out);
  size_t count = values(input), results;
  sconeml_error e;
  sconeml_status s =
      sconeml_program_result_count(owner(v, &program_ops), &results, &e);
  check(s, &e);
  out = new_results(results);
  sconeml_tensor args[count + 1];
  int64_t shapes[count + 1][SCONEML_MAX_RANK];
  tensor_inputs(input, args, shapes);
  sconeml_run_options opts;
  sconeml_run_options_default(&opts);
  opts.backend = Int_val(backend);
  opts.kernel = Int_val(kernel);
  sconeml_result *raw[results];
  /* Keep the domain lock: names borrow OCaml strings and this initial binding
     performs synchronous work without callbacks or retained OCaml pointers. */
  s = sconeml_program_execute_many(owner(v, &program_ops), args, count, &opts,
                                   raw, results, &e);
  take_results(out, raw);
  check(s, &e);
  CAMLreturn(out);
}
/* Storage for the elements of a result. */
static value result_bytes(const sconeml_result_view *view) {
  const size_t size = view->dtype == SCONEML_F16 ? 2 : 4;
  return caml_ba_alloc_dims(CAML_BA_CHAR | CAML_BA_C_LAYOUT, 1, NULL,
                            (intnat)(view->count * size));
}
CAMLprim value scone_read_result(value v) {
  CAMLparam1(v);
  CAMLlocal3(out, shape, bits);
  sconeml_result_view view;
  sconeml_error e;
  sconeml_status s = sconeml_result_get_view(owner(v, &result_ops), &view, &e);
  check(s, &e);
  shape = shape_array(view.shape, view.rank);
  bits = result_bytes(&view);
  if (view.count)
    memcpy(Caml_ba_data_val(bits), view.bits,
           caml_ba_byte_size(Caml_ba_array_val(bits)));
  out = caml_alloc_tuple(3);
  Store_field(out, 0, Val_int(view.dtype));
  Store_field(out, 1, shape);
  Store_field(out, 2, bits);
  CAMLreturn(out);
}

static value compilation_statistics(const sconeml_compilation_statistics *s) {
  CAMLparam0();
  CAMLlocal2(out, item);
  out = caml_alloc_tuple(4);
  for (int i = 0; i < 4; ++i)
    Store_field(out, i, Val_unit);
  uint64_t values[] = {s->library_compilations, s->pipeline_creations,
                       s->command_queue_creations};
  for (int i = 0; i < 3; ++i) {
    item = caml_copy_int64((int64_t)values[i]);
    Store_field(out, i, item);
  }
  item = caml_copy_double(s->prepare_ms);
  Store_field(out, 3, item);
  CAMLreturn(out);
}
static value session_run_statistics(const sconeml_session_run_statistics *s) {
  CAMLparam0();
  CAMLlocal2(out, item);
  uint64_t values[] = {s->library_compilations,    s->pipeline_creations,
                       s->command_queue_creations, s->buffer_allocations,
                       s->allocated_bytes,         s->retained_buffer_bytes,
                       s->uploaded_bytes,          s->readback_bytes,
                       s->command_buffers,         s->dispatches};
  out = caml_alloc_tuple(10);
  for (int i = 0; i < 10; ++i)
    Store_field(out, i, Val_unit);
  for (int i = 0; i < 10; ++i) {
    item = caml_copy_int64((int64_t)values[i]);
    Store_field(out, i, item);
  }
  CAMLreturn(out);
}
CAMLprim value scone_session_create(value program, value backend, value kernel,
                                    value fuse, value reuse) {
  CAMLparam5(program, backend, kernel, fuse, reuse);
  CAMLlocal1(out);
  out = new_owner(&session_ops);
  sconeml_run_options options;
  sconeml_run_options_default(&options);
  options.backend = Int_val(backend);
  options.kernel = Int_val(kernel);
  options.fuse_maps = Bool_val(fuse);
  options.reuse_temporaries = Bool_val(reuse);
  sconeml_session *raw = NULL;
  sconeml_error e;
  sconeml_status status = sconeml_session_create(owner(program, &program_ops),
                                                 &options, &raw, NULL, &e);
  OWNER(out) = raw;
  check(status, &e);
  CAMLreturn(out);
}
CAMLprim value scone_session_close(value v) {
  CAMLparam1(v);
  if (OWNER(v))
    session_final(v);
  CAMLreturn(Val_unit);
}
CAMLprim value scone_session_compilation_statistics(value v) {
  CAMLparam1(v);
  sconeml_compilation_statistics stats;
  sconeml_error e;
  sconeml_status status = sconeml_session_compilation_statistics(
      owner(v, &session_ops), &stats, &e);
  check(status, &e);
  CAMLreturn(compilation_statistics(&stats));
}
/* Results are written straight into the returned bigarray. All OCaml
   allocation precedes borrowing input names, so no pointer can move. */
CAMLprim value scone_session_execute(value v, value input) {
  CAMLparam2(v, input);
  CAMLlocal5(stats, result, tensor, shape, bits);
  sconeml_error e;
  sconeml_result_view view;
  check(sconeml_session_result_signature(owner(v, &session_ops), &view, &e),
        &e);
  uint32_t dtype = view.dtype;
  shape = shape_array(view.shape, view.rank);
  bits = result_bytes(&view);
  size_t count = values(input);
  sconeml_tensor args[count + 1];
  int64_t shapes[count + 1][SCONEML_MAX_RANK];
  tensor_inputs(input, args, shapes);
  sconeml_session_run_statistics measured;
  sconeml_status status = sconeml_session_execute_into(
      owner(v, &session_ops), args, count, (uint32_t *)Caml_ba_data_val(bits),
      view.count, &measured, &e);
  check(status, &e);
  tensor = caml_alloc_tuple(3);
  Store_field(tensor, 0, Val_int(dtype));
  Store_field(tensor, 1, shape);
  Store_field(tensor, 2, bits);
  stats = session_run_statistics(&measured);
  result = caml_alloc_tuple(2);
  Store_field(result, 0, tensor);
  Store_field(result, 1, stats);
  CAMLreturn(result);
}
CAMLprim value scone_session_execute_many(value v, value input) {
  CAMLparam2(v, input);
  CAMLlocal3(out, stats, result);
  size_t count = values(input), results;
  sconeml_error e;
  sconeml_status s =
      sconeml_session_result_count(owner(v, &session_ops), &results, &e);
  check(s, &e);
  out = new_results(results);
  sconeml_tensor args[count + 1];
  int64_t shapes[count + 1][SCONEML_MAX_RANK];
  tensor_inputs(input, args, shapes);
  sconeml_result *raw[results];
  sconeml_session_run_statistics measured;
  s = sconeml_session_execute_many(owner(v, &session_ops), args, count, raw,
                                   results, &measured, &e);
  take_results(out, raw);
  check(s, &e);
  stats = session_run_statistics(&measured);
  result = caml_alloc_tuple(2);
  Store_field(result, 0, out);
  Store_field(result, 1, stats);
  CAMLreturn(result);
}

/* Compute kernels. Sizes and parameter bits are nonnegative OCaml integers. */
CAMLprim value scone_buffer_create(value size) {
  CAMLparam1(size);
  CAMLlocal1(out);
  if (Long_val(size) < 0)
    caml_invalid_argument("invalid buffer size");
  size_t n = (size_t)Long_val(size);
  /* The collector sees the device memory, so unused buffers are reclaimed. */
  out = caml_alloc_custom_mem(&buffer_ops, sizeof(void *), n + 1024);
  OWNER(out) = NULL;
  sconeml_buffer *raw = NULL;
  sconeml_error e;
  sconeml_status s = sconeml_buffer_create_bytes(n, &raw, &e);
  OWNER(out) = raw;
  check(s, &e);
  CAMLreturn(out);
}
CAMLprim value scone_buffer_close(value v) {
  CAMLparam1(v);
  if (OWNER(v))
    buffer_final(v);
  CAMLreturn(Val_unit);
}
static size_t offset(value v) {
  if (Long_val(v) < 0)
    caml_invalid_argument("negative buffer offset");
  return (size_t)Long_val(v);
}
/* Offsets are in bytes; data is a bigarray of any element type. */
CAMLprim value scone_buffer_write(value v, value at, value data) {
  CAMLparam3(v, at, data);
  sconeml_error e;
  sconeml_status s = sconeml_buffer_write_bytes(
      owner(v, &buffer_ops), offset(at), Caml_ba_data_val(data),
      caml_ba_byte_size(Caml_ba_array_val(data)), &e);
  check(s, &e);
  CAMLreturn(Val_unit);
}
CAMLprim value scone_buffer_read(value v, value at, value data) {
  CAMLparam3(v, at, data);
  sconeml_error e;
  const sconeml_buffer *buffer = owner(v, &buffer_ops);
  void *bytes = Caml_ba_data_val(data);
  const size_t from = offset(at),
               size = caml_ba_byte_size(Caml_ba_array_val(data));
  /* May wait for the device. Both owners stay alive and in place. */
  caml_enter_blocking_section();
  sconeml_status s = sconeml_buffer_read_bytes(buffer, from, bytes, size, &e);
  caml_leave_blocking_section();
  check(s, &e);
  CAMLreturn(Val_unit);
}
static size_t queue_slots(value buffers, sconeml_buffer *slots[65]) {
  size_t count = Wosize_val(buffers);
  if (!count || count > 65)
    caml_invalid_argument("invalid queue slots");
  for (size_t i = 0; i < count; ++i)
    slots[i] = owner(Field(buffers, i), &buffer_ops);
  return count;
}
/* The owner exists before a buffer belongs to the trace. So a signal handler
   that raises cannot come between the two and lose it. */
CAMLprim value scone_trace_new(value unit) {
  (void)unit;
  return new_owner(&trace_ops);
}
CAMLprim value scone_trace_start(value v, value buffers) {
  CAMLparam2(v, buffers);
  sconeml_buffer *slots[65];
  size_t count = queue_slots(buffers, slots);
  sconeml_queue_trace *raw = NULL;
  sconeml_error e;
  sconeml_status s = sconeml_queue_trace_create(slots, count, &raw, &e);
  OWNER(v) = raw;
  check(s, &e);
  CAMLreturn(Val_unit);
}
CAMLprim value scone_trace_finish(value v) {
  CAMLparam1(v);
  sconeml_queue_trace *trace = owner(v, &trace_ops);
  sconeml_error e;
  caml_enter_blocking_section();
  sconeml_status s = sconeml_queue_trace_finish(trace, &e);
  caml_leave_blocking_section();
  check(s, &e);
  CAMLreturn(Val_unit);
}
CAMLprim value scone_trace_overlap(value v, value enabled) {
  CAMLparam2(v, enabled);
  sconeml_error e;
  check(sconeml_queue_trace_overlap(owner(v, &trace_ops), Bool_val(enabled),
                                    &e),
        &e);
  CAMLreturn(Val_unit);
}
CAMLprim value scone_trace_keep(value v, value buffers) {
  CAMLparam2(v, buffers);
  sconeml_queue_trace *trace = owner(v, &trace_ops);
  sconeml_buffer *slots[65];
  size_t count = queue_slots(buffers, slots);
  sconeml_error e;
  /* Waits for the device after a failed run. No signal handler comes first,
     since one that raises would leave the buffers in the trace. */
  caml_enter_blocking_section_no_pending();
  sconeml_status s = sconeml_queue_trace_keep(trace, slots, count, &e);
  caml_leave_blocking_section();
  check(s, &e);
  CAMLreturn(Val_unit);
}
CAMLprim value scone_trace_events(value v) {
  CAMLparam1(v);
  const char *events = NULL;
  sconeml_error e;
  check(sconeml_queue_trace_events(owner(v, &trace_ops), &events, &e), &e);
  CAMLreturn(caml_copy_string(events));
}
CAMLprim value scone_kernel_create(value text, value backend, value checked) {
  CAMLparam3(text, backend, checked);
  CAMLlocal1(out);
  out = new_owner(&kernel_ops);
  sconeml_kernel *raw = NULL;
  sconeml_error e;
  sconeml_status s = sconeml_kernel_create(
      name(text), (uint32_t)Long_val(backend), Bool_val(checked), &raw, &e);
  OWNER(out) = raw;
  check(s, &e);
  CAMLreturn(out);
}
CAMLprim value scone_kernel_verified(value text, value backend, value spec,
                                     value timeout) {
  CAMLparam4(text, backend, spec, timeout);
  CAMLlocal1(out);
  out = new_owner(&kernel_ops);
  /* OCaml strings can move when the runtime lock is released. */
  const char *src = name(text);
  const char *json = Is_block(spec) ? name(Field(spec, 0)) : NULL;
  char *code = strdup(src), *copy = json ? strdup(json) : NULL;
  if (!code || (json && !copy)) {
    free(code);
    free(copy);
    caml_raise_out_of_memory();
  }
  sconeml_kernel *raw = NULL;
  sconeml_error e;
  const uint32_t target = (uint32_t)Long_val(backend);
  const uint32_t limit = (uint32_t)Long_val(timeout);
  caml_enter_blocking_section();
  sconeml_status s = sconeml_kernel_create_verified(code, target, copy, limit, &raw, &e);
  free(code);
  free(copy);
  caml_leave_blocking_section();
  OWNER(out) = raw;
  check(s, &e);
  CAMLreturn(out);
}
CAMLprim value scone_kernel_close(value v) {
  CAMLparam1(v);
  if (OWNER(v))
    kernel_final(v);
  CAMLreturn(Val_unit);
}
CAMLprim value scone_kernel_source(value v) {
  CAMLparam1(v);
  const char *source;
  sconeml_error e;
  sconeml_status s = sconeml_kernel_source(owner(v, &kernel_ops), &source, &e);
  check(s, &e);
  CAMLreturn(caml_copy_string(source));
}
CAMLprim value scone_kernel_verify(value v, value timeout) {
  CAMLparam2(v, timeout);
  CAMLlocal3(out, answer, detail);
  sconeml_kernel *kernel = owner(v, &kernel_ops);
  const uint32_t limit = (uint32_t)Long_val(timeout);
  uint32_t verdicts[SCONEML_PROPERTY_COUNT];
  const char *details[SCONEML_PROPERTY_COUNT];
  sconeml_error e;
  caml_enter_blocking_section();
  sconeml_status s = sconeml_kernel_verify_properties(
      kernel, limit, SCONEML_PROPERTY_COUNT, verdicts, details, &e);
  caml_leave_blocking_section();
  check(s, &e);
  out = caml_alloc_tuple(SCONEML_PROPERTY_COUNT);
  for (size_t i = 0; i < SCONEML_PROPERTY_COUNT; ++i) {
    detail = caml_copy_string(details[i]);
    answer = caml_alloc_tuple(2);
    Store_field(answer, 0, Val_long(verdicts[i]));
    Store_field(answer, 1, detail);
    Store_field(out, i, answer);
  }
  CAMLreturn(out);
}
static uint32_t word(value v) {
  if (Long_val(v) < 0 || (uint64_t)Long_val(v) > UINT32_MAX)
    caml_invalid_argument("kernel argument is outside the u32 range");
  return (uint32_t)Long_val(v);
}
CAMLprim value scone_kernel_launch(value v, value buffers, value parameters,
                                   value x, value y, value z) {
  CAMLparam5(v, buffers, parameters, x, y);
  CAMLxparam1(z);
  sconeml_buffer *bound[64];
  uint32_t bits[64];
  const uint32_t groups[3] = {word(x), word(y), word(z)};
  const size_t buffer_count = Wosize_val(buffers),
               parameter_count = Wosize_val(parameters);
  if (buffer_count > 64 || parameter_count > 64)
    caml_invalid_argument("too many kernel arguments");
  for (size_t i = 0; i < buffer_count; ++i)
    bound[i] = owner(Field(buffers, i), &buffer_ops);
  for (size_t i = 0; i < parameter_count; ++i)
    bits[i] = word(Field(parameters, i));
  sconeml_error e;
  sconeml_status s =
      sconeml_kernel_launch(owner(v, &kernel_ops), bound, buffer_count, bits,
                            parameter_count, groups, &e);
  check(s, &e);
  CAMLreturn(Val_unit);
}
CAMLprim value scone_kernel_launch_bytecode(value *argv, int argc) {
  (void)argc;
  return scone_kernel_launch(argv[0], argv[1], argv[2], argv[3], argv[4],
                             argv[5]);
}

/* Device tensors. */
CAMLprim value scone_session_results(value v) {
  CAMLparam1(v);
  CAMLlocal3(out, result, shape);
  size_t count;
  sconeml_result_view view;
  sconeml_error e;
  check(sconeml_session_result_count(owner(v, &session_ops), &count, &e), &e);
  out = caml_alloc(count, 0);
  for (size_t i = 0; i < count; ++i) {
    check(sconeml_session_result_signature_at(owner(v, &session_ops), i, &view,
                                              &e),
          &e);
    shape = shape_array(view.shape, view.rank);
    result = caml_alloc_tuple(2);
    Store_field(result, 0, Val_long(view.dtype));
    Store_field(result, 1, shape);
    Store_field(out, i, result);
  }
  CAMLreturn(out);
}
CAMLprim value scone_session_launch(value v, value inputs, value outputs) {
  CAMLparam3(v, inputs, outputs);
  const size_t count = values(inputs), results = values(outputs);
  sconeml_device_tensor args[count + 1];
  int64_t shapes[count + 1][SCONEML_MAX_RANK];
  sconeml_buffer *written[results + 1];
  for (size_t i = 0; i < results; ++i)
    written[i] = owner(Field(outputs, i), &buffer_ops);
  for (size_t i = 0; i < count; ++i) {
    value a = Field(inputs, i);
    args[i].spec = argument(Field(a, 0), Field(a, 1), shapes[i]);
    args[i].buffer = owner(Field(a, 2), &buffer_ops);
  }
  sconeml_error e;
  sconeml_status s = sconeml_session_launch_many(
      owner(v, &session_ops), args, count, written, results, NULL, &e);
  check(s, &e);
  CAMLreturn(Val_unit);
}
CAMLprim value scone_label(value builder, value text) {
  CAMLparam2(builder, text);
  sconeml_error e;
  check(sconeml_builder_label(owner(builder, &builder_ops), name(text), &e),
        &e);
  CAMLreturn(Val_unit);
}
/* (run_ms, [|(operation, dtype, shape, labels, gpu_ms)|]) */
static value profile_steps(const sconeml_profile *profile) {
  CAMLparam0();
  CAMLlocal5(out, steps, step, labels, cell);
  CAMLlocal1(item);
  double run_ms = 0;
  size_t count = 0;
  sconeml_profile_get_run(profile, &run_ms, &count, NULL);
  steps = count ? caml_alloc(count, 0) : Atom(0);
  for (size_t i = 0; i < count; ++i) {
    sconeml_profile_step s;
    sconeml_profile_get_step(profile, i, &s, NULL);
    labels = Val_emptylist;
    for (size_t j = s.label_count; j-- > 0;) {
      item = caml_copy_string(s.labels[j]);
      cell = caml_alloc_small(2, 0);
      Field(cell, 0) = item;
      Field(cell, 1) = labels;
      labels = cell;
    }
    step = caml_alloc_tuple(5);
    item = caml_copy_string(s.operation);
    Store_field(step, 0, item);
    Store_field(step, 1, Val_int(s.dtype));
    item = shape_array(s.shape, s.rank);
    Store_field(step, 2, item);
    Store_field(step, 3, labels);
    item = caml_copy_double(s.gpu_ms);
    Store_field(step, 4, item);
    Store_field(steps, i, step);
  }
  out = caml_alloc_tuple(2);
  item = caml_copy_double(run_ms);
  Store_field(out, 0, item);
  Store_field(out, 1, steps);
  CAMLreturn(out);
}
CAMLprim value scone_session_profile(value v, value inputs, value runs) {
  CAMLparam3(v, inputs, runs);
  CAMLlocal1(out);
  const size_t count = values(inputs);
  sconeml_device_tensor args[count + 1];
  int64_t shapes[count + 1][SCONEML_MAX_RANK];
  for (size_t i = 0; i < count; ++i) {
    value a = Field(inputs, i);
    args[i].spec = argument(Field(a, 0), Field(a, 1), shapes[i]);
    args[i].buffer = owner(Field(a, 2), &buffer_ops);
  }
  sconeml_profile *profile = NULL;
  sconeml_error e;
  sconeml_status s =
      sconeml_session_profile(owner(v, &session_ops), args, count,
                              (uint32_t)Long_val(runs), &profile, &e);
  check(s, &e);
  out = profile_steps(profile);
  sconeml_profile_release(profile);
  CAMLreturn(out);
}
CAMLprim value scone_synchronize(value unit) {
  CAMLparam1(unit);
  sconeml_error e;
  caml_enter_blocking_section();
  sconeml_status s = sconeml_synchronize(&e);
  caml_leave_blocking_section();
  check(s, &e);
  CAMLreturn(Val_unit);
}
CAMLprim value scone_memory_statistics(value unit) {
  CAMLparam1(unit);
  CAMLlocal1(out);
  sconeml_memory_statistics s;
  sconeml_memory_get_statistics(&s);
  out = caml_alloc_tuple(3);
  Store_field(out, 0, Val_long(s.allocations));
  Store_field(out, 1, Val_long(s.live_bytes));
  Store_field(out, 2, Val_long(s.pooled_bytes));
  CAMLreturn(out);
}
CAMLprim value scone_memory_trim(value unit) {
  (void)unit;
  sconeml_memory_trim();
  return Val_unit;
}

/* Tuning. */
CAMLprim value scone_tuner_create(value key, value names) {
  CAMLparam2(key, names);
  CAMLlocal1(out);
  const size_t count = Wosize_val(names);
  if (count > 64)
    caml_invalid_argument("too many tuning candidates");
  const char *candidates[64];
  out = new_owner(&tuner_ops);
  const char *k = name(key);
  for (size_t i = 0; i < count; ++i)
    candidates[i] = name(Field(names, i));
  sconeml_tuner *raw = NULL;
  sconeml_error e;
  sconeml_status s = sconeml_tuner_create(k, candidates, count, &raw, &e);
  OWNER(out) = raw;
  check(s, &e);
  CAMLreturn(out);
}
CAMLprim value scone_tuner_next(value v) {
  CAMLparam1(v);
  CAMLlocal1(out);
  sconeml_tuner *tuner = owner(v, &tuner_ops);
  size_t candidate;
  int32_t done;
  sconeml_error e;
  /* Waits for the launches of a turn. */
  caml_enter_blocking_section();
  sconeml_status s = sconeml_tuner_next(tuner, &candidate, &done, &e);
  caml_leave_blocking_section();
  check(s, &e);
  out = caml_alloc_tuple(2);
  Store_field(out, 0, Val_long(candidate));
  Store_field(out, 1, Val_bool(done));
  CAMLreturn(out);
}
CAMLprim value scone_tuning_load(value path) {
  CAMLparam1(path);
  int32_t found;
  sconeml_error e;
  sconeml_status s = sconeml_tuning_load(name(path), &found, &e);
  check(s, &e);
  CAMLreturn(Val_bool(found));
}
CAMLprim value scone_tuning_save(value path) {
  CAMLparam1(path);
  sconeml_error e;
  sconeml_status s = sconeml_tuning_save(name(path), &e);
  check(s, &e);
  CAMLreturn(Val_unit);
}
/* Sends the whole text. If the reader is gone this is an error, and not the
   signal SIGPIPE, which would end the process. */
CAMLprim value scone_send(value socket, value text) {
  CAMLparam2(socket, text);
  int fd = Int_val(socket), flags = 0, error = 0;
  size_t size = caml_string_length(text), sent = 0;
  char *copy = caml_stat_alloc(size + 1);
  memcpy(copy, String_val(text), size);
#ifdef SO_NOSIGPIPE
  int on = 1;
  setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof on);
#else
  flags = MSG_NOSIGNAL;
#endif
  caml_enter_blocking_section();
  while (sent < size && !error) {
    ssize_t n = send(fd, copy + sent, size - sent, flags);
    if (n >= 0)
      sent += (size_t)n;
    else if (errno != EINTR)
      error = errno;
  }
  caml_leave_blocking_section();
  caml_stat_free(copy);
  if (error)
    caml_unix_error(error, "send", Nothing);
  CAMLreturn(Val_unit);
}
