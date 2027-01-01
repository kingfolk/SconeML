#include <assert.h>
#include <sconeml.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static sconeml_error e;
static void ok(sconeml_status s) {
  if (s != SCONEML_OK) {
    fprintf(stderr, "C ABI: %s\n", e.message);
    assert(0);
  }
  assert(e.code == 0 && e.message[0] == 0);
}
static void bad(sconeml_status s) {
  assert(s == SCONEML_INVALID_ARGUMENT && e.code == s && e.message[0]);
}
static void queue_trace(void) {
  sconeml_buffer *b;
  ok(sconeml_buffer_create(1, &b, &e));
  sconeml_buffer *aliases[] = {b, b};
  sconeml_queue_trace *trace;
  bad(sconeml_queue_trace_create(aliases, 2, &trace, &e));
  assert(!trace);
  ok(sconeml_queue_trace_create(&b, 1, &trace, &e));
  uint32_t x = 7, out = 0;
  bad(sconeml_queue_trace_overlap(NULL, 1, &e));
  ok(sconeml_queue_trace_overlap(trace, 1, &e));
  ok(sconeml_buffer_write(b, 0, &x, 1, &e));
  ok(sconeml_queue_trace_overlap(trace, 0, &e));
  ok(sconeml_buffer_read(b, 0, &out, 1, &e));
  assert(out == x);
  ok(sconeml_queue_trace_finish(trace, &e));
  assert(sconeml_queue_trace_overlap(trace, 1, &e) == SCONEML_EXECUTION_ERROR);
  const char *events = NULL;
  assert(sconeml_queue_trace_events(trace, &events, &e) ==
             SCONEML_EXECUTION_ERROR &&
         !events);
  sconeml_buffer_release(b);
  ok(sconeml_queue_trace_events(trace, &events, &e));
  /* The only buffer starts at 0. Its memory can be longer than the buffer. */
  unsigned long bytes = 0;
  int length = 0;
  assert(sscanf(events, "m:0:0:%lu:0,%n", &bytes, &length) == 1 && length);
  assert(bytes >= 4 && !strcmp(events + length, "w:0:4,r:0:4:0,s,d:0"));
  sconeml_queue_trace_release(trace);
  sconeml_queue_trace_release(NULL);
  /* Contents that stay have a number, which a write takes away. */
  ok(sconeml_buffer_create(1, &b, &e));
  ok(sconeml_queue_trace_create(&b, 1, &trace, &e));
  ok(sconeml_buffer_write(b, 0, &x, 1, &e));
  ok(sconeml_queue_trace_finish(trace, &e));
  bad(sconeml_queue_trace_keep(trace, aliases, 0, &e));
  bad(sconeml_queue_trace_keep(NULL, &b, 1, &e));
  ok(sconeml_queue_trace_keep(trace, &b, 1, &e));
  ok(sconeml_queue_trace_events(trace, &events, &e));
  unsigned long number = 0, same = 0;
  assert(sscanf(events, "m:0:0:%*lu:0,w:0:4,s,k:0:%lu%n", &number, &length) ==
         1);
  assert(number && !events[length]);
  sconeml_queue_trace_release(trace);
  ok(sconeml_queue_trace_create(&b, 1, &trace, &e));
  out = 0;
  ok(sconeml_buffer_read(b, 0, &out, 1, &e));
  assert(out == x);
  ok(sconeml_queue_trace_finish(trace, &e));
  ok(sconeml_queue_trace_keep(trace, &b, 1, &e));
  ok(sconeml_queue_trace_events(trace, &events, &e));
  assert(sscanf(events, "m:0:0:%*lu:0,t:0:%lu,r:0:4:0,s,k:0:%n", &same,
                &length) == 1);
  assert(same == number && strtoul(events + length, NULL, 10) == number);
  sconeml_queue_trace_release(trace);
  ok(sconeml_buffer_write(b, 0, &x, 1, &e));
  bad(sconeml_queue_trace_create(&b, 1, &trace, &e));
  sconeml_buffer_release(b);
}
static void check(const sconeml_result *r, const int64_t *shape, size_t rank,
                  const uint32_t *bits, size_t count) {
  sconeml_result_view v;
  ok(sconeml_result_get_view(r, &v, &e));
  assert(v.rank == rank && v.count == count);
  for (size_t i = 0; i < rank; ++i)
    assert(v.shape[i] == shape[i]);
  assert(!count || !memcmp(v.bits, bits, count * sizeof(*bits)));
}
/* f16 weights chosen by i32 tokens: packed storage, casts and typed nodes. */
static void types(void) {
  int64_t shape[] = {3}, two[] = {2};
  const uint16_t halves[] = {0x3c00, 0x4000, 0x4200, 0xffff}; /* 1 2 3 */
  const uint32_t tokens[] = {2, 0}, expected[] = {0x40400000, 0x3f800000};
  const uint32_t dtypes[] = {SCONEML_F16, SCONEML_I32};
  uint32_t words[2], unknown[] = {SCONEML_F16, 3}, dtype;
  memcpy(words, halves, sizeof(words));
  sconeml_argument specs[] = {{"w", shape, 1, 3}, {"i", two, 1, 2}};
  sconeml_tensor inputs[] = {{specs[0], words}, {specs[1], tokens}};
  sconeml_builder *b;
  sconeml_program *p, *q;
  sconeml_result *r[3];
  size_t rows, wide, one, next, half, range, id;
  bad(sconeml_builder_create_typed(SCONEML_F32, specs, unknown, 2, &b, &e));
  ok(sconeml_builder_create_typed(SCONEML_F32, specs, dtypes, 2, &b, &e));
  ok(sconeml_builder_gather(b, 0, 1, 0, &rows, &e));
  ok(sconeml_builder_dtype(b, rows, &dtype, &e));
  assert(dtype == SCONEML_F16);
  bad(sconeml_builder_dtype(b, 99, &dtype, &e));
  ok(sconeml_builder_cast(b, rows, SCONEML_F32, &wide, &e));
  ok(sconeml_builder_cast(b, rows, SCONEML_F16, &id, &e));
  assert(id == rows);
  bad(sconeml_builder_cast(b, rows, 3, &id, &e));
  ok(sconeml_builder_constant_typed(b, SCONEML_F16, 0x3c00, &one, &e));
  bad(sconeml_builder_constant_typed(b, SCONEML_F16, 0x3f800000, &id, &e));
  ok(sconeml_builder_binary(b, SCONEML_ADD, 0, one, &next, &e));
  bad(sconeml_builder_binary(b, SCONEML_ADD, wide, one, &id, &e));
  ok(sconeml_builder_constant_typed(b, SCONEML_F16, 0x4000, &half, &e));
  ok(sconeml_builder_binary(b, SCONEML_DIVIDE, next, half, &half, &e));
  ok(sconeml_builder_range_typed(b, SCONEML_I32, 3, &range, &e));
  ok(sconeml_builder_dtype(b, range, &dtype, &e));
  assert(dtype == SCONEML_I32);
  const size_t results[] = {wide, next, half};
  ok(sconeml_builder_finish_many(b, results, 3, &p, &e));
  sconeml_builder_release(b);
  ok(sconeml_program_execute_many(p, inputs, 2, NULL, r, 3, &e));
  check(r[0], two, 1, expected, 2);
  sconeml_result_view v;
  ok(sconeml_result_get_view(r[1], &v, &e));
  const uint16_t more[] = {0x4000, 0x4200, 0x4400}; /* 2 3 4 */
  assert(v.dtype == SCONEML_F16 && v.count == 3 &&
         !memcmp(v.bits, more, sizeof(more)));
  ok(sconeml_result_get_view(r[2], &v, &e));
  const uint16_t less[] = {0x3c00, 0x3e00, 0x4000}; /* 1 1.5 2 */
  assert(v.dtype == SCONEML_F16 && v.count == 3 &&
         !memcmp(v.bits, less, sizeof(less)));
  for (int i = 0; i < 3; ++i)
    sconeml_result_release(r[i]);
  sconeml_program_release(p);
  /* The same cast as imported nodes */
  sconeml_node nodes[] = {
      {SCONEML_INPUT, SCONEML_F16, shape, 1, NULL, 0, 0, 0, 0, 0},
      {SCONEML_INPUT, SCONEML_I32, two, 1, NULL, 0, 0, 0, 0, 1},
      {SCONEML_CAST, SCONEML_F32, two, 1, (size_t[]){1}, 1, 0, 0, 0, 0}};
  const size_t cast = 2;
  bad(sconeml_program_import(SCONEML_F32, specs, 2, nodes, 3, 2, &q, &e));
  ok(sconeml_program_import_typed(SCONEML_F32, specs, dtypes, 2, nodes, 3,
                                  &cast, 1, &q, &e));
  ok(sconeml_program_execute(q, inputs, 2, NULL, r, &e));
  check(r[0], two, 1, (uint32_t[]){0x40000000, 0}, 2);
  sconeml_result_release(r[0]);
  sconeml_program_release(q);
}
/* The gradient of sum(w * w) + sum(b), with nodes as ordinary results */
static void gradients(void) {
  int64_t shape[] = {3};
  float values[] = {1, -2, 0.5f}, twice[] = {2, -4, 1}, ones[] = {1, 1, 1};
  uint32_t data[3], bits[3];
  memcpy(data, values, sizeof(data));
  sconeml_argument specs[] = {{"w", shape, 1, 3}, {"b", shape, 1, 3}};
  sconeml_tensor inputs[] = {{specs[0], data}, {specs[1], data}};
  sconeml_builder *b;
  sconeml_program *p;
  sconeml_result *r[2];
  size_t w, x, square, one, two, loss, out[2];
  ok(sconeml_builder_create(SCONEML_F32, specs, 2, &b, &e));
  ok(sconeml_builder_input(b, 0, &w, &e));
  ok(sconeml_builder_input(b, 1, &x, &e));
  ok(sconeml_builder_binary(b, SCONEML_MULTIPLY, w, w, &square, &e));
  ok(sconeml_builder_sum(b, square, 0, 0, &one, &e));
  ok(sconeml_builder_sum(b, x, 0, 0, &two, &e));
  ok(sconeml_builder_binary(b, SCONEML_ADD, one, two, &loss, &e));
  const size_t wrt[] = {w, x}, unknown[] = {w, SIZE_MAX};
  bad(sconeml_builder_gradients(b, square, wrt, 2, out, &e));
  bad(sconeml_builder_gradients(b, loss, unknown, 2, out, &e));
  bad(sconeml_builder_gradients(b, loss, NULL, 2, out, &e));
  bad(sconeml_builder_gradients(b, loss, wrt, 2, NULL, &e));
  bad(sconeml_builder_gradients(NULL, loss, wrt, 2, out, &e));
  assert(out[0] == SIZE_MAX && out[1] == SIZE_MAX);
  ok(sconeml_builder_gradients(b, loss, NULL, 0, NULL, &e));
  ok(sconeml_builder_gradients(b, loss, wrt, 2, out, &e));
  ok(sconeml_builder_finish_many(b, out, 2, &p, &e));
  sconeml_builder_release(b);
  ok(sconeml_program_execute_many(p, inputs, 2, NULL, r, 2, &e));
  memcpy(bits, twice, sizeof(bits));
  check(r[0], shape, 1, bits, 3);
  memcpy(bits, ones, sizeof(bits));
  check(r[1], shape, 1, bits, 3);
  sconeml_result_release(r[0]);
  sconeml_result_release(r[1]);
  sconeml_program_release(p);
}
/* Movement, extrema and several results, built, imported and executed */
static void several_results(void) {
  int64_t shape[] = {2, 3}, wide[] = {2, 2, 1}, seen[SCONEML_MAX_RANK];
  uint32_t data[] = {5, (uint32_t)-1, 7, 0, 9, (uint32_t)-3};
  sconeml_argument spec = {"a", shape, 2, 6};
  sconeml_tensor input = {spec, data};
  sconeml_builder *b;
  sconeml_program *p, *imported;
  size_t a, least, part, both, count, picked, wider, added, id, rank;
  ok(sconeml_builder_create(SCONEML_I32, &spec, 1, &b, &e));
  ok(sconeml_builder_input(b, 0, &a, &e));
  bad(sconeml_builder_reduce(b, SCONEML_ADD, a, 0, 0, &id, &e));
  bad(sconeml_builder_reduce(b, SCONEML_REDUCE_MIN, a, 1, 2, &id, &e));
  bad(sconeml_builder_slice(b, a, 1, 1, 4, &id, &e));
  bad(sconeml_builder_slice(b, a, 2, 0, 1, &id, &e));
  bad(sconeml_builder_slice(b, a, 0, INT64_MAX, INT64_MIN, &id, &e));
  bad(sconeml_builder_concat(b, NULL, 1, 0, &id, &e));
  bad(sconeml_builder_concat(b, &a, 0, 0, &id, &e));
  bad(sconeml_builder_gather(b, a, SIZE_MAX, 0, &id, &e));
  bad(sconeml_builder_range(b, -1, &id, &e));
  bad(sconeml_builder_broadcast(b, a, wide, 3, &id, &e));
  bad(sconeml_builder_shape(b, SIZE_MAX, seen, &rank, &e));
  bad(sconeml_builder_shape(b, a, NULL, &rank, &e));
  assert(id == SIZE_MAX && !rank);
  ok(sconeml_builder_reduce(b, SCONEML_REDUCE_MIN, a, 1, 1, &least, &e));
  ok(sconeml_builder_slice(b, a, 1, 1, 2, &part, &e));
  const size_t joined[] = {part, a};
  ok(sconeml_builder_concat(b, joined, 2, 1, &both, &e));
  ok(sconeml_builder_range(b, 2, &count, &e));
  ok(sconeml_builder_gather(b, a, count, 1, &picked, &e));
  ok(sconeml_builder_broadcast(b, part, wide, 3, &wider, &e));
  bad(sconeml_builder_scatter_add(b, picked, count, 1, 0, &id, &e));
  ok(sconeml_builder_scatter_add(b, picked, count, 1, 3, &added, &e));
  ok(sconeml_builder_shape(b, added, seen, &rank, &e));
  assert(rank == 2 && seen[0] == 2 && seen[1] == 3);
  ok(sconeml_builder_shape(b, both, seen, &rank, &e));
  assert(rank == 2 && seen[0] == 2 && seen[1] == 4);
  const size_t results[] = {least, both, a, picked, wider, both};
  bad(sconeml_builder_finish_many(b, results, 0, &p, &e));
  bad(sconeml_builder_finish_many(b, NULL, 1, &p, &e));
  bad(sconeml_builder_finish_many(b, results, 1025, &p, &e));
  ok(sconeml_builder_finish_many(b, results, 6, &p, &e));
  sconeml_builder_release(b);
  int64_t row[] = {2}, one[] = {2, 1}, four[] = {2, 4}, square[] = {2, 2};
  const size_t from_both[] = {2, 0}, from_count[] = {0, 4};
  sconeml_node nodes[] = {
      {SCONEML_INPUT, SCONEML_I32, shape, 2, NULL, 0, 0, 0, 0, 0},
      {SCONEML_REDUCE_MIN, SCONEML_I32, row, 1, &from_both[1], 1, 1, 1, 0, 0},
      {SCONEML_SLICE, SCONEML_I32, one, 2, &from_both[1], 1, 1, 1, 1, 0},
      {SCONEML_CONCAT, SCONEML_I32, four, 2, from_both, 2, 1, 1, 0, 0},
      {SCONEML_RANGE, SCONEML_I32, row, 1, NULL, 0, 0, 0, 0, 0},
      {SCONEML_GATHER, SCONEML_I32, square, 2, from_count, 2, 1, 1, 0, 0},
      {SCONEML_BROADCAST, SCONEML_I32, wide, 3, from_both, 1, 0, 0, 0, 0}};
  const size_t ids[] = {1, 3, 0, 5, 6, 3};
  bad(sconeml_program_import_many(SCONEML_I32, &spec, 1, nodes, 7, ids, 0,
                                  &imported, &e));
  nodes[2].literal = 3;
  bad(sconeml_program_import_many(SCONEML_I32, &spec, 1, nodes, 7, ids, 6,
                                  &imported, &e));
  nodes[2].literal = 1;
  nodes[4].literal = 1;
  bad(sconeml_program_import_many(SCONEML_I32, &spec, 1, nodes, 7, ids, 6,
                                  &imported, &e));
  nodes[4].literal = 0;
  nodes[5].has_axis = 0;
  bad(sconeml_program_import_many(SCONEML_I32, &spec, 1, nodes, 7, ids, 6,
                                  &imported, &e));
  assert(!imported);
  nodes[5].has_axis = 1;
  ok(sconeml_program_import_many(SCONEML_I32, &spec, 1, nodes, 7, ids, 6,
                                 &imported, &e));
  const uint32_t minima[] = {(uint32_t)-1, (uint32_t)-3},
                 whole[] = {(uint32_t)-1, 5, (uint32_t)-1, 7, 9, 0, 9,
                            (uint32_t)-3},
                 chosen[] = {5, (uint32_t)-1, 0, 9},
                 repeated[] = {(uint32_t)-1, 9, (uint32_t)-1, 9};
  sconeml_run_options options;
  sconeml_run_options_default(&options);
  sconeml_result *r[6];
  for (int which = 0; which < 2; ++which) {
    sconeml_program *program = which ? imported : p;
    ok(sconeml_program_result_count(program, &id, &e));
    assert(id == 6);
    for (options.backend = SCONEML_CPU;
         options.backend <=
         (sconeml_metal_available() ? SCONEML_OPTIMIZED : SCONEML_CPU);
         ++options.backend) {
      ok(sconeml_program_execute_many(program, &input, 1, &options, r, 6, &e));
      check(r[0], row, 1, minima, 2);
      check(r[1], four, 2, whole, 8);
      check(r[2], shape, 2, data, 6);
      check(r[3], square, 2, chosen, 4);
      check(r[4], wide, 3, repeated, 4);
      check(r[5], four, 2, whole, 8);
      for (int i = 0; i < 6; ++i)
        sconeml_result_release(r[i]);
    }
  }
  bad(sconeml_program_execute_many(p, &input, 1, NULL, r, 5, &e));
  for (int i = 0; i < 5; ++i)
    assert(!r[i]);
  bad(sconeml_program_execute_many(p, &input, 1, NULL, NULL, 6, &e));
  bad(sconeml_program_execute(p, &input, 1, NULL, r, &e));
  bad(sconeml_program_result_count(NULL, &id, &e));
  assert(!r[0] && !id);
  sconeml_program_release(p);
  sconeml_program_release(imported);
}
/* The text for the checker names every operation, shape and view. There is none
 * for an operation that the checker does not know. */
static void checked_graph(void) {
  sconeml_builder *b = NULL;
  sconeml_program *p = NULL;
  int64_t matrix[] = {2, 3}, axes[] = {1, 0}, flat[] = {-1}, wide[] = {4, 6};
  sconeml_argument args[] = {{"m", matrix, 2, 6}, {"s", NULL, 0, 1}};
  size_t m, turned, line, wider, sum, rows, column, total;
  ok(sconeml_builder_create(SCONEML_I32, args, 2, &b, &e));
  ok(sconeml_builder_input(b, 0, &m, &e));
  ok(sconeml_builder_transpose(b, m, axes, 2, &turned, &e));
  ok(sconeml_builder_reshape(b, turned, flat, 1, &line, &e));
  ok(sconeml_builder_broadcast(b, line, wide, 2, &wider, &e));
  ok(sconeml_builder_sum(b, wider, 0, 0, &sum, &e));
  char graph[SCONEML_I32_GRAPH_CAPACITY];
  ok(sconeml_builder_finish(b, sum, &p, &e));
  ok(sconeml_program_i32_graph(p, graph, sizeof graph, &e));
  assert(strcmp(graph, "2x3,s;5;0:0,0:1,13:0:1:0,14:2:6,25:3:4:6,6:4") == 0);
  sconeml_program_release(p);
  ok(sconeml_builder_sum(b, m, 1, 0, &rows, &e));
  ok(sconeml_builder_finish(b, rows, &p, &e));
  ok(sconeml_program_i32_graph(p, graph, sizeof graph, &e));
  assert(strncmp(graph, "2x3,s;6;", 8) == 0);
  assert(strcmp(strrchr(graph, ','), ",6:0:0") == 0);
  sconeml_program_release(p);
  ok(sconeml_builder_reduce(b, SCONEML_REDUCE_MAX, m, 1, 0, &rows, &e));
  ok(sconeml_builder_finish(b, rows, &p, &e));
  bad(sconeml_program_i32_graph(p, graph, sizeof graph, &e));
  assert(graph[0] == 0);
  sconeml_program_release(p);
  sconeml_builder_release(b);
  /* The only axis of a vector is all of them. */
  ok(sconeml_builder_create(SCONEML_I32, args, 1, &b, &e));
  ok(sconeml_builder_input(b, 0, &m, &e));
  ok(sconeml_builder_reshape(b, m, flat, 1, &column, &e));
  ok(sconeml_builder_sum(b, column, 1, 0, &total, &e));
  ok(sconeml_builder_finish(b, total, &p, &e));
  ok(sconeml_program_i32_graph(p, graph, sizeof graph, &e));
  assert(strcmp(graph, "2x3;2;0:0,14:0:6,6:1") == 0);
  bad(sconeml_program_f32_graph(p, graph, sizeof graph, &e));
  assert(graph[0] == 0);
  sconeml_program_release(p);
  sconeml_builder_release(b);
  /* Constants of f32 are their bits. */
  ok(sconeml_builder_create(SCONEML_F32, args, 1, &b, &e));
  ok(sconeml_builder_input(b, 0, &m, &e));
  ok(sconeml_builder_constant(b, 0x3f000000u, &total, &e));
  ok(sconeml_builder_binary(b, SCONEML_MULTIPLY, m, total, &sum, &e));
  ok(sconeml_builder_finish(b, sum, &p, &e));
  ok(sconeml_program_f32_graph(p, graph, sizeof graph, &e));
  assert(strcmp(graph, "2x3;2;0:0,1:1056964608,4:0:1") == 0);
  bad(sconeml_program_i32_graph(p, graph, sizeof graph, &e));
  assert(graph[0] == 0);
  bad(sconeml_program_f32_graph(NULL, graph, sizeof graph, &e));
  sconeml_program_release(p);
  ok(sconeml_builder_binary(b, SCONEML_MAXIMUM, total, m, &sum, &e));
  ok(sconeml_builder_finish(b, sum, &p, &e));
  ok(sconeml_program_f32_graph(p, graph, sizeof graph, &e));
  assert(strcmp(strrchr(graph, ','), ",9:1:0") == 0);
  sconeml_program_release(p);
  sconeml_builder_release(b);
  /* f16 nodes between two conversions, whose text has the code of the type.
   * No input, result or operation is f16. */
  size_t half, moved, back;
  ok(sconeml_builder_create(SCONEML_F32, args, 1, &b, &e));
  ok(sconeml_builder_input(b, 0, &m, &e));
  ok(sconeml_builder_cast(b, m, SCONEML_F16, &half, &e));
  ok(sconeml_builder_transpose(b, half, axes, 2, &moved, &e));
  ok(sconeml_builder_cast(b, moved, SCONEML_F32, &back, &e));
  ok(sconeml_builder_finish(b, back, &p, &e));
  ok(sconeml_program_f32_graph(p, graph, sizeof graph, &e));
  assert(strcmp(graph, "2x3;3;0:0,27:0:2,13:1:1:0,27:2:1") == 0);
  bad(sconeml_program_i32_graph(p, graph, sizeof graph, &e));
  sconeml_program_release(p);
  ok(sconeml_builder_finish(b, moved, &p, &e));
  bad(sconeml_program_f32_graph(p, graph, sizeof graph, &e));
  assert(graph[0] == 0);
  sconeml_program_release(p);
  ok(sconeml_builder_binary(b, SCONEML_ADD, half, half, &sum, &e));
  ok(sconeml_builder_cast(b, sum, SCONEML_F32, &back, &e));
  ok(sconeml_builder_finish(b, back, &p, &e));
  bad(sconeml_program_f32_graph(p, graph, sizeof graph, &e));
  assert(graph[0] == 0);
  sconeml_program_release(p);
  sconeml_builder_release(b);
  /* A product of f16 operands is f16, and its text has the code of the type. */
  ok(sconeml_builder_create(SCONEML_F32, args, 1, &b, &e));
  ok(sconeml_builder_input(b, 0, &m, &e));
  ok(sconeml_builder_cast(b, m, SCONEML_F16, &half, &e));
  ok(sconeml_builder_transpose(b, half, axes, 2, &moved, &e));
  ok(sconeml_builder_binary(b, SCONEML_MATMUL, half, moved, &sum, &e));
  ok(sconeml_builder_cast(b, sum, SCONEML_F32, &back, &e));
  ok(sconeml_builder_finish(b, back, &p, &e));
  ok(sconeml_program_f32_graph(p, graph, sizeof graph, &e));
  assert(strcmp(graph, "2x3;4;0:0,27:0:2,13:1:1:0,5:1:2:2,27:3:1") == 0);
  sconeml_program_release(p);
  ok(sconeml_builder_finish(b, sum, &p, &e));
  bad(sconeml_program_f32_graph(p, graph, sizeof graph, &e));
  assert(graph[0] == 0);
  sconeml_program_release(p);
  sconeml_builder_release(b);
  /* The operands of a product have an order. */
  ok(sconeml_builder_create(SCONEML_F32, args, 1, &b, &e));
  ok(sconeml_builder_input(b, 0, &m, &e));
  ok(sconeml_builder_transpose(b, m, axes, 2, &turned, &e));
  ok(sconeml_builder_binary(b, SCONEML_MATMUL, turned, m, &sum, &e));
  ok(sconeml_builder_finish(b, sum, &p, &e));
  ok(sconeml_program_f32_graph(p, graph, sizeof graph, &e));
  assert(strcmp(graph, "2x3;2;0:0,13:0:1:0,5:1:0") == 0);
  sconeml_program_release(p);
  /* Several results have their order, and one node can be several of them. */
  size_t results[65] = {sum, m, sum};
  ok(sconeml_builder_finish_many(b, results, 3, &p, &e));
  ok(sconeml_program_f32_graph(p, graph, sizeof graph, &e));
  assert(strcmp(graph, "2x3;2,0,2;0:0,13:0:1:0,5:1:0") == 0);
  sconeml_program_release(p);
  for (size_t i = 0; i < 65; ++i)
    results[i] = m;
  ok(sconeml_builder_finish_many(b, results, 64, &p, &e));
  ok(sconeml_program_f32_graph(p, graph, sizeof graph, &e));
  sconeml_program_release(p);
  ok(sconeml_builder_finish_many(b, results, 65, &p, &e));
  bad(sconeml_program_f32_graph(p, graph, sizeof graph, &e));
  sconeml_program_release(p);
  sconeml_builder_release(b);
}

int main(int argc, char **argv) {
  int strict = argc == 2 && strcmp(argv[1], "--require-metal") == 0;
  assert(argc == 1 || strict);
  assert(sconeml_abi_version() == 1);
  queue_trace();
  types();
  gradients();
  several_results();
  checked_graph();
  sconeml_builder *b = NULL;
  sconeml_program *p = NULL;
  sconeml_result *r = NULL;
  size_t a, one, add, sum, id;
  int64_t shape[] = {3};
  sconeml_argument arg = {"a", shape, 1, 3};
  bad(sconeml_builder_create(99, &arg, 1, &b, &e));
  assert(b == NULL);
  bad(sconeml_builder_create(SCONEML_I32, NULL, 1, &b, &e));
  bad(sconeml_builder_create(SCONEML_I32, &arg, 1025, &b, &e));
  sconeml_argument invalid = arg;
  invalid.rank = SCONEML_MAX_RANK + 1;
  bad(sconeml_builder_create(SCONEML_I32, &invalid, 1, &b, &e));
  invalid = arg;
  invalid.count = 2;
  bad(sconeml_builder_create(SCONEML_I32, &invalid, 1, &b, &e));
  invalid = arg;
  invalid.name = NULL;
  bad(sconeml_builder_create(SCONEML_I32, &invalid, 1, &b, &e));
  invalid = arg;
  invalid.shape = NULL;
  bad(sconeml_builder_create(SCONEML_I32, &invalid, 1, &b, &e));
  ok(sconeml_builder_create(SCONEML_I32, &arg, 1, &b, &e));
  bad(sconeml_builder_input(b, 1, &id, &e));
  assert(id == SIZE_MAX);
  bad(sconeml_builder_input(NULL, 0, &id, &e));
  ok(sconeml_builder_input(b, 0, &a, &e));
  ok(sconeml_builder_constant(b, 1, &one, &e));
  bad(sconeml_builder_binary(b, 99, a, one, &id, &e));
  bad(sconeml_builder_binary(b, SCONEML_ADD, a, SIZE_MAX, &id, &e));
  bad(sconeml_builder_sum(b, a, 2, 0, &id, &e));
  bad(sconeml_builder_sum(b, a, 0, 1, &id, &e));
  bad(sconeml_builder_sum(b, a, 1, -1, &id, &e));
  ok(sconeml_builder_binary(b, SCONEML_ADD, a, one, &add, &e));
  assert(add == 2); /* failed additions do not change the builder */
  ok(sconeml_builder_sum(b, add, 0, 0, &sum, &e));
  bad(sconeml_builder_finish(b, SIZE_MAX, &p, &e));
  assert(p == NULL);
  ok(sconeml_builder_finish(b, sum, &p, &e));
  sconeml_builder_release(b);
  b = NULL;
  ok(sconeml_program_verify(p, &e));
  char graph[SCONEML_I32_GRAPH_CAPACITY];
  ok(sconeml_program_i32_graph(p, graph, sizeof graph, &e));
  assert(strcmp(graph, "3;3;0:0,1:1,2:0:1,6:2") == 0);
  bad(sconeml_program_i32_graph(p, graph, strlen(graph), &e));
  assert(graph[0] == 0);
  bad(sconeml_program_i32_graph(p, NULL, 0, &e));
  bad(sconeml_program_i32_graph(NULL, graph, sizeof graph, &e));
  uint32_t bits[] = {1, 2, 3};
  sconeml_tensor input = {arg, bits};
  sconeml_run_options opts;
  sconeml_run_options_default(&opts);
  assert(opts.backend == SCONEML_CPU && opts.fuse_maps == 1);
  opts.backend = 99;
  bad(sconeml_program_execute(p, &input, 1, &opts, &r, &e));
  assert(r == NULL);
  sconeml_run_options_default(&opts);
  opts.fuse_maps = 2;
  bad(sconeml_program_execute(p, &input, 1, &opts, &r, &e));
  bad(sconeml_program_execute(p, NULL, 1, NULL, &r, &e));
  input.bits = NULL;
  bad(sconeml_program_execute(p, &input, 1, NULL, &r, &e));
  input.bits = bits;
  input.spec.count = SIZE_MAX;
  bad(sconeml_program_execute(p, &input, 1, NULL, &r,
                              &e)); /* check metadata before copying */
  input.spec = arg;
  ok(sconeml_program_execute(p, &input, 1, NULL, &r, &e));
  sconeml_result_view view;
  ok(sconeml_result_get_view(r, &view, &e));
  assert(view.dtype == SCONEML_I32 && view.rank == 0 && view.count == 1 &&
         view.bits[0] == 9);
  bits[0] = 10;
  sconeml_result *changed = NULL;
  ok(sconeml_program_execute(p, &input, 1, NULL, &changed, &e));
  sconeml_result_view cv;
  ok(sconeml_result_get_view(changed, &cv, &e));
  assert(cv.bits[0] == 18 && view.bits[0] == 9);
  sconeml_program_release(p);
  p = NULL;
  assert(view.bits[0] == 9); /* output outlives graph and later executions */
  sconeml_result_release(changed);
  sconeml_result_release(r);
  r = NULL;
  bad(sconeml_result_get_view(NULL, &view, &e));
  assert(view.count == 0 && view.bits == NULL);
  bad(sconeml_program_verify(NULL, &e));
  assert(sconeml_program_verify(NULL, NULL) == SCONEML_INVALID_ARGUMENT);
  size_t operands[] = {0, 1};
  sconeml_node nodes[] = {
      {SCONEML_INPUT, SCONEML_I32, shape, 1, NULL, 0, 0, 0, 0, 0},
      {SCONEML_CONSTANT, SCONEML_I32, NULL, 0, NULL, 0, 0, 0, 1, 0},
      {SCONEML_ADD, SCONEML_I32, shape, 1, operands, 2, 0, 0, 0, 0}};
  ok(sconeml_program_import(SCONEML_I32, &arg, 1, nodes, 3, 2, &p, &e));
  sconeml_program_release(p);
  p = NULL;
  nodes[2].operands = NULL;
  bad(sconeml_program_import(SCONEML_I32, &arg, 1, nodes, 3, 2, &p, &e));
  assert(p == NULL);
  nodes[2].operands = operands;
  operands[0] = 2;
  bad(sconeml_program_import(SCONEML_I32, &arg, 1, nodes, 3, 2, &p, &e));
  operands[0] = 0;
  nodes[2].literal = 1;
  bad(sconeml_program_import(SCONEML_I32, &arg, 1, nodes, 3, 2, &p, &e));
  nodes[2].literal = 0;
  nodes[2].dtype = 99;
  bad(sconeml_program_import(SCONEML_I32, &arg, 1, nodes, 3, 2, &p, &e));
  bad(sconeml_program_import(SCONEML_I32, &arg, 1, nodes, 16385, 2, &p, &e));
  /* select(less(a, 5), 1, a), imported and built */
  size_t compared[] = {0, 1}, chosen[] = {2, 1, 0, 0};
  sconeml_node selection[] = {
      {SCONEML_INPUT, SCONEML_I32, shape, 1, NULL, 0, 0, 0, 0, 0},
      {SCONEML_CONSTANT, SCONEML_I32, NULL, 0, NULL, 0, 0, 0, 5, 0},
      {SCONEML_LESS, SCONEML_I32, shape, 1, compared, 2, 0, 0, 0, 0},
      {SCONEML_SELECT, SCONEML_I32, shape, 1, chosen, 3, 0, 0, 0, 0}};
  ok(sconeml_program_import(SCONEML_I32, &arg, 1, selection, 4, 3, &p, &e));
  sconeml_program_release(p);
  p = NULL;
  selection[3].operand_count = 2;
  bad(sconeml_program_import(SCONEML_I32, &arg, 1, selection, 4, 3, &p, &e));
  selection[3].operand_count = 4;
  bad(sconeml_program_import(SCONEML_I32, &arg, 1, selection, 4, 3, &p, &e));
  selection[3].operand_count = 3;
  selection[3].op = SCONEML_TANH + 1;
  bad(sconeml_program_import(SCONEML_I32, &arg, 1, selection, 4, 3, &p, &e));
  ok(sconeml_builder_create(SCONEML_I32, &arg, 1, &b, &e));
  ok(sconeml_builder_input(b, 0, &a, &e));
  ok(sconeml_builder_constant(b, 5, &one, &e));
  bad(sconeml_builder_binary(b, SCONEML_DIVIDE, a, one, &id, &e));
  bad(sconeml_builder_binary(b, SCONEML_SELECT, a, one, &id, &e));
  bad(sconeml_builder_select(b, a, one, SIZE_MAX, &id, &e));
  assert(id == SIZE_MAX);
  ok(sconeml_builder_binary(b, SCONEML_LESS, a, one, &id, &e));
  ok(sconeml_builder_select(b, id, one, a, &id, &e));
  sconeml_builder_release(b);
  b = NULL;
  /* Rank-3 transpose and reshape, built and imported */
  int64_t cube[] = {2, 1, 3}, turned[] = {3, 2, 1}, flat[] = {-1},
          axes[] = {2, 0, 1}, repeated[] = {2, 2, 1};
  sconeml_argument volume = {"a", cube, 3, 6};
  ok(sconeml_builder_create(SCONEML_I32, &volume, 1, &b, &e));
  ok(sconeml_builder_input(b, 0, &a, &e));
  bad(sconeml_builder_transpose(b, a, repeated, 3, &id, &e));
  bad(sconeml_builder_transpose(b, a, axes, 2, &id, &e));
  bad(sconeml_builder_transpose(b, a, NULL, 3, &id, &e));
  bad(sconeml_builder_transpose(b, SIZE_MAX, NULL, 0, &id, &e));
  bad(sconeml_builder_reshape(b, a, NULL, 0, &id, &e));
  bad(sconeml_builder_reshape(b, a, axes, 3, &id, &e));
  bad(sconeml_builder_reshape(b, a, turned, SCONEML_MAX_RANK + 1, &id, &e));
  assert(id == SIZE_MAX);
  ok(sconeml_builder_transpose(b, a, NULL, 0, &id, &e));
  ok(sconeml_builder_transpose(b, a, axes, 3, &id, &e));
  ok(sconeml_builder_reshape(b, id, flat, 1, &id, &e));
  ok(sconeml_builder_finish(b, id, &p, &e));
  sconeml_builder_release(b);
  b = NULL;
  uint32_t cells[] = {1, 2, 3, 4, 5, 6}, moved[] = {1, 4, 2, 5, 3, 6};
  sconeml_tensor cell = {volume, cells};
  ok(sconeml_program_execute(p, &cell, 1, NULL, &r, &e));
  ok(sconeml_result_get_view(r, &view, &e));
  assert(view.rank == 1 && view.count == 6 &&
         memcmp(view.bits, moved, sizeof(moved)) == 0);
  sconeml_result_release(r);
  r = NULL;
  sconeml_program_release(p);
  p = NULL;
  size_t source[] = {0};
  sconeml_node turn[] = {
      {SCONEML_INPUT, SCONEML_I32, cube, 3, NULL, 0, 0, 0, 0, 0},
      {SCONEML_TRANSPOSE, SCONEML_I32, turned, 3, source, 1, 0, 0, 0x102, 0}};
  ok(sconeml_program_import(SCONEML_I32, &volume, 1, turn, 2, 1, &p, &e));
  sconeml_program_release(p);
  p = NULL;
  turn[1].literal = 0x012;
  bad(sconeml_program_import(SCONEML_I32, &volume, 1, turn, 2, 1, &p, &e));
  /* Elementary functions: tanh(log(exp(a))), and rejected uses */
  sconeml_argument scalar = {"a", NULL, 0, 1};
  ok(sconeml_builder_create(SCONEML_F32, &scalar, 1, &b, &e));
  ok(sconeml_builder_input(b, 0, &a, &e));
  bad(sconeml_builder_unary(b, SCONEML_ADD, a, &id, &e));
  bad(sconeml_builder_unary(b, SCONEML_TANH + 1, a, &id, &e));
  bad(sconeml_builder_binary(b, SCONEML_EXP, a, a, &id, &e));
  ok(sconeml_builder_unary(b, SCONEML_EXP, a, &id, &e));
  ok(sconeml_builder_unary(b, SCONEML_LOG, id, &id, &e));
  ok(sconeml_builder_unary(b, SCONEML_TANH, id, &id, &e));
  ok(sconeml_builder_finish(b, id, &p, &e));
  sconeml_builder_release(b);
  b = NULL;
  uint32_t one_bits = 0x3f800000u;
  sconeml_tensor one_tensor = {scalar, &one_bits};
  ok(sconeml_program_execute(p, &one_tensor, 1, NULL, &r, &e));
  ok(sconeml_result_get_view(r, &view, &e));
  assert(view.rank == 0 && view.count == 1 && view.bits[0] == 0x3f42f7d5u);
  sconeml_result_release(r);
  r = NULL;
  sconeml_program_release(p);
  p = NULL;
  sconeml_node root[] = {
      {SCONEML_INPUT, SCONEML_F32, shape, 1, NULL, 0, 0, 0, 0, 0},
      {SCONEML_SQRT, SCONEML_F32, shape, 1, source, 1, 0, 0, 0, 0}};
  ok(sconeml_program_import(SCONEML_F32, &arg, 1, root, 2, 1, &p, &e));
  sconeml_program_release(p);
  p = NULL;
  root[0].dtype = root[1].dtype = SCONEML_I32;
  bad(sconeml_program_import(SCONEML_I32, &arg, 1, root, 2, 1, &p, &e));
  /* f32 composed graph, reordered inputs, source-independent execution */
  int64_t xs[] = {2, 3}, ws[] = {3, 4}, bs[] = {4};
  sconeml_argument signature[] = {
      {"x", xs, 2, 6}, {"w", ws, 2, 12}, {"b", bs, 1, 4}};
  size_t x, w, bias, m, y, out;
  ok(sconeml_builder_create(SCONEML_F32, signature, 3, &b, &e));
  bad(sconeml_builder_constant(b, 1, &id, &e)); /* unnormalized subnormal */
  bad(sconeml_builder_constant(b, 0x7f800000u, &id, &e));
  ok(sconeml_builder_input(b, 0, &x, &e));
  ok(sconeml_builder_input(b, 1, &w, &e));
  ok(sconeml_builder_input(b, 2, &bias, &e));
  ok(sconeml_builder_binary(b, SCONEML_MATMUL, x, w, &m, &e));
  ok(sconeml_builder_binary(b, SCONEML_ADD, m, bias, &y, &e));
  ok(sconeml_builder_sum(b, y, 1, 1, &out, &e));
  ok(sconeml_builder_finish(b, out, &p, &e));
  sconeml_builder_release(b);
  float xf[] = {1, 2, 3, 4, 5, 6},
        wf[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, bf[] = {1, 2, 3, 4};
  uint32_t xb[6], wb[12], bb[4];
  memcpy(xb, xf, sizeof(xb));
  memcpy(wb, wf, sizeof(wb));
  memcpy(bb, bf, sizeof(bb));
  sconeml_tensor inputs[] = {
      {signature[2], bb}, {signature[0], xb}, {signature[1], wb}};
  int available = sconeml_metal_available();
  assert(!strict || available);
  for (uint32_t backend = 0; backend < 4; ++backend) {
    sconeml_run_options_default(&opts);
    opts.backend = backend;
    if (backend && !available) {
      assert(sconeml_program_execute(p, inputs, 3, &opts, &r, &e) ==
                 SCONEML_EXECUTION_ERROR &&
             r == NULL);
      continue;
    }
    ok(sconeml_program_execute(p, inputs, 3, &opts, &r, &e));
    ok(sconeml_result_get_view(r, &view, &e));
    assert(view.dtype == SCONEML_F32 && view.rank == 1 && view.shape[0] == 2 &&
           view.count == 2);
    float values[2];
    memcpy(values, view.bits, sizeof(values));
    assert(values[0] == 198 && values[1] == 432);
    sconeml_result_release(r);
    r = NULL;
  }
  sconeml_program_release(p);
  sconeml_builder_release(NULL);
  sconeml_program_release(NULL);
  sconeml_result_release(NULL);
  puts(available
           ? "C ABI ownership, errors, import and all CPU/Metal backends passed"
           : "C ABI CPU/contracts passed; SKIP real Metal (unavailable)");
  return 0;
}
