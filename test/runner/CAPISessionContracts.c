#include <assert.h>
#include <sconeml.h>
#include <stdio.h>
#include <string.h>
static sconeml_error error;
static void ok(sconeml_status status) {
  if (status != SCONEML_OK) {
    fprintf(stderr, "%s\n", error.message);
    assert(0);
  }
  assert(error.code == 0);
}
static void bad(sconeml_status status) {
  assert(status == SCONEML_INVALID_ARGUMENT && error.message[0]);
}
static sconeml_program *program(int compute) {
  int64_t shape[] = {3};
  sconeml_argument spec = {"a", shape, 1, 3};
  sconeml_builder *b = NULL;
  sconeml_program *p = NULL;
  size_t a, one, add, sum;
  ok(sconeml_builder_create(SCONEML_I32, &spec, 1, &b, &error));
  ok(sconeml_builder_input(b, 0, &a, &error));
  sum = a;
  if (compute) {
    ok(sconeml_builder_constant(b, 1, &one, &error));
    ok(sconeml_builder_binary(b, SCONEML_ADD, a, one, &add, &error));
    ok(sconeml_builder_sum(b, add, 0, 0, &sum, &error));
  }
  ok(sconeml_builder_finish(b, sum, &p, &error));
  sconeml_builder_release(b);
  return p;
}
static sconeml_buffer *buffer(const uint32_t *bits, size_t count) {
  sconeml_buffer *b = NULL;
  ok(sconeml_buffer_create(count, &b, &error));
  ok(sconeml_buffer_write(b, 0, bits, bits ? count : 0, &error));
  return b;
}
/* A program without computation needs no device, and its profile has no steps.
 */
static void identity_profile(const sconeml_session *session) {
  int64_t shape[] = {3};
  sconeml_buffer *a = buffer(NULL, 3);
  sconeml_device_tensor input = {{"a", shape, 1, 3}, a};
  sconeml_profile *profile = NULL;
  sconeml_profile_step step;
  double ms = 1;
  size_t steps = 1;
  ok(sconeml_session_profile(session, &input, 1, 3, &profile, &error));
  ok(sconeml_profile_get_run(profile, &ms, &steps, &error));
  assert(ms == 0 && !steps);
  memset(&step, 99, sizeof(step));
  bad(sconeml_profile_get_step(profile, 0, &step, &error));
  assert(!step.operation && !step.node_count);
  bad(sconeml_profile_get_step(NULL, 0, &step, &error));
  bad(sconeml_profile_get_step(profile, 0, NULL, &error));
  bad(sconeml_profile_get_run(NULL, &ms, &steps, &error));
  ok(sconeml_profile_get_run(profile, NULL, NULL, &error));
  sconeml_profile_release(profile);
  bad(sconeml_session_profile(session, &input, 1, 0, &profile, &error));
  assert(!profile);
  bad(sconeml_session_profile(session, &input, 0, 1, &profile, &error));
  bad(sconeml_session_profile(NULL, &input, 1, 1, &profile, &error));
  bad(sconeml_session_profile(session, &input, 1, 1, NULL, &error));
  input.buffer = NULL;
  bad(sconeml_session_profile(session, &input, 1, 1, &profile, &error));
  sconeml_profile_release(NULL);
  sconeml_buffer_release(a);
}
/* tanh(x w) and its sum, with labels on the first two of three nodes. */
static void labelled_profile(uint32_t backend) {
  int64_t shapes[][2] = {{2, 3}, {3, 4}};
  sconeml_argument specs[] = {{"x", shapes[0], 2, 6}, {"w", shapes[1], 2, 12}};
  sconeml_builder *b = NULL;
  sconeml_program *p = NULL;
  sconeml_session *session = NULL;
  sconeml_run_options options;
  size_t product, activation, sum;
  char label[] = "model.c:1";
  ok(sconeml_builder_create(SCONEML_F32, specs, 2, &b, &error));
  ok(sconeml_builder_label(b, label, &error));
  ok(sconeml_builder_binary(b, SCONEML_MATMUL, 0, 1, &product, &error));
  label[8] = '2'; /* copied */
  ok(sconeml_builder_label(b, label, &error));
  ok(sconeml_builder_unary(b, SCONEML_TANH, product, &activation, &error));
  ok(sconeml_builder_label(b, NULL, &error));
  bad(sconeml_builder_label(NULL, label, &error));
  ok(sconeml_builder_sum(b, activation, 1, 1, &sum, &error));
  ok(sconeml_builder_finish(b, sum, &p, &error));
  sconeml_builder_release(b);
  sconeml_run_options_default(&options);
  options.backend = backend;
  ok(sconeml_session_create(p, &options, &session, NULL, &error));
  sconeml_program_release(p);
  sconeml_buffer *x = buffer(NULL, 6), *w = buffer(NULL, 12);
  sconeml_device_tensor inputs[] = {{specs[1], w}, {specs[0], x}};
  sconeml_profile *profile = NULL;
  ok(sconeml_session_profile(session, inputs, 2, 2, &profile, &error));
  sconeml_session_release(session); /* the profile stays */
  double ms = 0;
  size_t steps = 0;
  ok(sconeml_profile_get_run(profile, &ms, &steps, &error));
  /* The optimized plan computes tanh within the sum. */
  const int fused = backend == SCONEML_OPTIMIZED;
  assert(ms > 0 && steps == (fused ? 2u : 3u));
  sconeml_profile_step step;
  ok(sconeml_profile_get_step(profile, 0, &step, &error));
  assert(!strcmp(step.operation, "matmul") && step.dtype == SCONEML_F32);
  assert(step.rank == 2 && step.shape[0] == 2 && step.shape[1] == 4);
  assert(step.node_count == 1 && step.nodes[0] == product);
  assert(step.label_count == 1 && !strcmp(step.labels[0], "model.c:1"));
  assert(step.gpu_ms > 0);
  ok(sconeml_profile_get_step(profile, 1, &step, &error));
  assert(!strcmp(step.operation, fused ? "sum" : "tanh"));
  assert(step.label_count == 1 && !strcmp(step.labels[0], "model.c:2"));
  assert(step.rank == (fused ? 1u : 2u) && step.nodes[0] == activation);
  if (fused)
    assert(step.node_count == 2 && step.nodes[1] == sum);
  else {
    ok(sconeml_profile_get_step(profile, 2, &step, &error));
    assert(!strcmp(step.operation, "sum") && !step.label_count);
  }
  bad(sconeml_profile_get_step(profile, steps, &step, &error));
  sconeml_profile_release(profile);
  sconeml_buffer_release(x);
  sconeml_buffer_release(w);
}
/* A program without computation needs no device. */
static void device_identity(const sconeml_session *session) {
  int64_t shape[] = {3};
  const uint32_t data[] = {0x80000000u, 1, 2};
  uint32_t out[3];
  sconeml_buffer *a = buffer(data, 3), *b = buffer(NULL, 3),
                 *small = buffer(NULL, 2);
  sconeml_device_tensor input = {{"a", shape, 1, 3}, a};
  sconeml_session_run_statistics run;
  memset(&run, 99, sizeof(run));
  ok(sconeml_session_launch(session, &input, 1, b, &run, &error));
  assert(!run.dispatches && !run.uploaded_bytes && !run.readback_bytes);
  ok(sconeml_buffer_read(b, 0, out, 3, &error));
  assert(!memcmp(out, data, sizeof(data)));
  memset(&run, 99, sizeof(run));
  bad(sconeml_session_launch(session, &input, 1, a, &run, &error));
  assert(!run.dispatches && !run.buffer_allocations);
  bad(sconeml_session_launch(session, &input, 1, small, NULL, &error));
  bad(sconeml_session_launch(session, &input, 0, b, NULL, &error));
  bad(sconeml_session_launch(session, &input, 1, NULL, NULL, &error));
  bad(sconeml_session_launch(NULL, &input, 1, b, NULL, &error));
  input.buffer = small;
  bad(sconeml_session_launch(session, &input, 1, b, NULL, &error));
  input.buffer = NULL;
  bad(sconeml_session_launch(session, &input, 1, b, NULL, &error));
  input.buffer = a;
  input.spec.name = "b";
  bad(sconeml_session_launch(session, &input, 1, b, NULL, &error));
  ok(sconeml_synchronize(&error));
  sconeml_memory_statistics memory;
  sconeml_memory_get_statistics(&memory);
  assert(memory.allocations && memory.live_bytes);
  sconeml_buffer_release(a);
  sconeml_buffer_release(b);
  sconeml_buffer_release(small);
  sconeml_memory_get_statistics(&memory);
  assert(!memory.live_bytes && memory.pooled_bytes);
  sconeml_memory_trim();
  sconeml_memory_get_statistics(&memory);
  assert(!memory.pooled_bytes);
  sconeml_memory_get_statistics(NULL);
}
/* total <- sum(a + 1), then a <- a + total by a kernel, without host copies. */
static void device_chain(const sconeml_session *session, uint64_t steps) {
  static const char text[] =
      "(kernel add (group 3 1 1) (input total i32) (output a i32) "
      "(let i (local_index)) (store a i (add (load a i) (load total (u32 "
      "0)))))";
  sconeml_kernel *kernel = NULL;
  ok(sconeml_kernel_create(text, SCONEML_METAL, 1, &kernel, &error));
  int64_t shape[] = {3};
  uint32_t expected[] = {1, 2, 3}, out[3];
  sconeml_buffer *a = buffer(expected, 3), *total = buffer(NULL, 1);
  const sconeml_device_tensor input = {{"a", shape, 1, 3}, a};
  sconeml_buffer *bound[] = {total, a};
  const uint32_t groups[] = {1, 1, 1};
  sconeml_session_run_statistics run;
  for (int i = 0; i < 100; ++i) {
    ok(sconeml_session_launch(session, &input, 1, total, &run, &error));
    /* The constant 1 is uploaded once. */
    assert(run.dispatches == steps && !run.readback_bytes &&
           run.uploaded_bytes == (i ? 0 : 4) &&
           (i == 0 || !run.buffer_allocations) && !run.pipeline_creations);
    ok(sconeml_kernel_launch(kernel, bound, 2, NULL, 0, groups, &error));
    const uint32_t sum = expected[0] + expected[1] + expected[2] + 3;
    for (int j = 0; j < 3; ++j)
      expected[j] += sum;
  }
  sconeml_buffer_release(total); /* Still in use by the device. */
  ok(sconeml_buffer_read(a, 0, out, 3, &error));
  assert(!memcmp(out, expected, sizeof(out)));
  sconeml_buffer_release(a);
  sconeml_kernel_release(kernel);
}
/* {a + 1, a, sum(a + 1)}, read back and written to device memory */
static void several_results(uint32_t backend) {
  int64_t shape[] = {3};
  uint32_t data[] = {4, 5, 6}, out[3];
  const uint32_t next[] = {5, 6, 7};
  sconeml_argument spec = {"a", shape, 1, 3};
  sconeml_tensor input = {spec, data};
  sconeml_builder *b;
  sconeml_program *p;
  sconeml_session *session;
  sconeml_result *r[3], *single;
  sconeml_result_view view;
  sconeml_session_run_statistics run;
  size_t id[4], count;
  ok(sconeml_builder_create(SCONEML_I32, &spec, 1, &b, &error));
  ok(sconeml_builder_input(b, 0, &id[1], &error));
  ok(sconeml_builder_constant(b, 1, &id[3], &error));
  ok(sconeml_builder_binary(b, SCONEML_ADD, id[1], id[3], &id[0], &error));
  ok(sconeml_builder_sum(b, id[0], 0, 0, &id[2], &error));
  ok(sconeml_builder_finish_many(b, id, 3, &p, &error));
  sconeml_builder_release(b);
  sconeml_run_options options;
  sconeml_run_options_default(&options);
  options.backend = backend;
  ok(sconeml_session_create(p, &options, &session, NULL, &error));
  sconeml_program_release(p);
  ok(sconeml_session_result_count(session, &count, &error));
  assert(count == 3);
  ok(sconeml_session_result_signature_at(session, 1, &view, &error));
  assert(view.rank == 1 && view.count == 3 && !view.bits);
  bad(sconeml_session_result_signature_at(session, 3, &view, &error));
  bad(sconeml_session_result_signature(session, &view, &error));
  bad(sconeml_session_result_count(NULL, &count, &error));
  bad(sconeml_session_execute(session, &input, 1, &single, NULL, &error));
  bad(sconeml_session_execute_into(session, &input, 1, out, 3, NULL, &error));
  bad(sconeml_session_execute_many(session, &input, 1, r, 2, &run, &error));
  assert(!single && !r[0] && !r[1] && !run.dispatches);
  for (int i = 0; i < 2; ++i) {
    ok(sconeml_session_execute_many(session, &input, 1, r, 3, &run, &error));
    assert(run.dispatches == 2 && run.readback_bytes == 16);
    ok(sconeml_result_get_view(r[0], &view, &error));
    assert(!memcmp(view.bits, next, sizeof(next)));
    ok(sconeml_result_get_view(r[1], &view, &error));
    assert(!memcmp(view.bits, data, sizeof(data)));
    ok(sconeml_result_get_view(r[2], &view, &error));
    assert(!view.rank && view.bits[0] == 18);
    for (int j = 0; j < 3; ++j)
      sconeml_result_release(r[j]);
  }
  sconeml_buffer *a, *outputs[3], *repeated[3];
  ok(sconeml_buffer_create(3, &a, &error));
  ok(sconeml_buffer_write(a, 0, data, 3, &error));
  for (int i = 0; i < 3; ++i)
    ok(sconeml_buffer_create(i == 2 ? 1 : 3, &outputs[i], &error));
  const sconeml_device_tensor device = {spec, a};
  ok(sconeml_session_launch_many(session, &device, 1, outputs, 3, &run,
                                 &error));
  assert(run.dispatches == 2 && !run.readback_bytes);
  ok(sconeml_buffer_read(outputs[0], 0, out, 3, &error));
  assert(!memcmp(out, next, sizeof(out)));
  ok(sconeml_buffer_read(outputs[1], 0, out, 3, &error));
  assert(!memcmp(out, data, sizeof(out)));
  ok(sconeml_buffer_read(outputs[2], 0, out, 1, &error));
  assert(out[0] == 18);
  memcpy(repeated, outputs, sizeof(repeated));
  repeated[1] = repeated[0];
  bad(sconeml_session_launch_many(session, &device, 1, repeated, 3, NULL,
                                  &error));
  repeated[1] = a;
  bad(sconeml_session_launch_many(session, &device, 1, repeated, 3, NULL,
                                  &error));
  repeated[1] = NULL;
  bad(sconeml_session_launch_many(session, &device, 1, repeated, 3, NULL,
                                  &error));
  bad(sconeml_session_launch_many(session, &device, 1, outputs, 2, NULL,
                                  &error));
  bad(sconeml_session_launch(session, &device, 1, outputs[0], NULL, &error));
  sconeml_buffer_release(a);
  for (int i = 0; i < 3; ++i)
    sconeml_buffer_release(outputs[i]);
  sconeml_session_release(session);
}
int main(int argc, char **argv) {
  int strict = argc == 2 && strcmp(argv[1], "--require-metal") == 0;
  assert(argc == 1 || strict);
  sconeml_program *p = program(0);
  sconeml_session *session = NULL;
  sconeml_compilation_statistics created, queried;
  memset(&created, 99, sizeof(created));
  bad(sconeml_session_create(NULL, NULL, &session, &created, &error));
  assert(!session && created.pipeline_creations == 0 &&
         created.prepare_ms == 0);
  sconeml_run_options options;
  sconeml_run_options_default(&options);
  bad(sconeml_session_create(p, &options, &session, &created, &error));
  options.backend = SCONEML_RESIDENT;
  options.kernel = SCONEML_TILED16;
  bad(sconeml_session_create(p, &options, &session, &created, &error));
  options.kernel = SCONEML_BLOCKED;
  bad(sconeml_session_create(p, &options, &session, &created, &error));
  options.kernel = SCONEML_FAST + 1;
  bad(sconeml_session_create(p, &options, &session, &created, &error));
  options.kernel = SCONEML_FAST;
  ok(sconeml_session_create(p, &options, &session, &created, &error));
  sconeml_session_release(session);
  options.kernel = SCONEML_MEASURED;
  sconeml_result *unmeasured = NULL;
  bad(sconeml_program_execute(p, NULL, 0, &options, &unmeasured, &error));
  ok(sconeml_session_create(p, &options, &session, &created, &error));
  sconeml_session_release(session);
  ok(sconeml_session_create(p, NULL, &session, &created, &error));
  sconeml_program_release(p);
  ok(sconeml_session_compilation_statistics(session, &queried, &error));
  assert(created.library_compilations == 0 && queried.pipeline_creations == 0 &&
         queried.command_queue_creations == 0);
  int64_t shape[] = {3};
  uint32_t data[] = {0x80000000u, 1, 2};
  sconeml_tensor input = {{"a", shape, 1, 3}, data};
  sconeml_result *r = NULL;
  sconeml_session_run_statistics run;
  ok(sconeml_session_execute(session, &input, 1, &r, &run, &error));
  sconeml_result_view view;
  ok(sconeml_result_get_view(r, &view, &error));
  assert(view.count == 3 && view.bits[0] == 0x80000000u &&
         run.buffer_allocations == 0 && run.pipeline_creations == 0);
  identity_profile(session);
  device_identity(session);
  sconeml_session_release(session);
  session = NULL;
  assert(view.bits[0] == 0x80000000u);
  sconeml_result_release(r);
  r = NULL;
  bad(sconeml_session_execute(NULL, &input, 1, &r, &run, &error));
  assert(!r && run.buffer_allocations == 0);
  bad(sconeml_session_compilation_statistics(NULL, &queried, &error));
  assert(queried.pipeline_creations == 0);
  p = program(1);
  int available = sconeml_metal_available();
  assert(!strict || available);
  if (!available) {
    assert(sconeml_session_create(p, NULL, &session, &created, &error) ==
               SCONEML_EXECUTION_ERROR &&
           !session);
    sconeml_program_release(p);
    sconeml_session_release(NULL);
    puts("C session identities and unavailable-device contracts passed; SKIP "
         "real Metal");
    return 0;
  }
  for (uint32_t backend = SCONEML_RESIDENT; backend <= SCONEML_OPTIMIZED;
       ++backend) {
    sconeml_run_options_default(&options);
    options.backend = backend;
    ok(sconeml_session_create(p, &options, &session, &created, &error));
    /* The optimized sum computes a + 1 itself. */
    const uint64_t steps = backend == SCONEML_OPTIMIZED ? 1 : 2;
    assert(created.library_compilations == steps &&
           created.pipeline_creations == steps &&
           /* The buffers of device_identity created the shared queue. */
           created.command_queue_creations == 0);
    sconeml_result *saved = NULL;
    for (uint32_t i = 0; i < 32; ++i) {
      data[0] = i;
      data[1] = 2;
      data[2] = 3;
      ok(sconeml_session_execute(session, &input, 1, &r, &run, &error));
      ok(sconeml_result_get_view(r, &view, &error));
      assert(view.count == 1 && view.bits[0] == i + 8);
      assert(!run.library_compilations && !run.pipeline_creations &&
             !run.command_queue_creations);
      assert((run.buffer_allocations > 0) == !i && run.retained_buffer_bytes &&
             run.dispatches == steps && run.command_buffers == 1);
      if (!i)
        saved = r;
      else
        sconeml_result_release(r);
      r = NULL;
    }
    sconeml_session *chained = NULL;
    ok(sconeml_session_create(p, &options, &chained, NULL, &error));
    device_chain(chained, steps);
    several_results(backend);
    labelled_profile(backend);
    sconeml_session_release(chained);
    input.spec.count = SIZE_MAX;
    memset(&run, 99, sizeof(run));
    bad(sconeml_session_execute(session, &input, 1, &r, &run, &error));
    assert(!r && !run.buffer_allocations && !run.pipeline_creations);
    input.spec.count = 3;
    input.bits = NULL;
    bad(sconeml_session_execute(session, &input, 1, &r, &run, &error));
    input.bits = data;
    ok(sconeml_session_execute(session, &input, 1, &r, &run, &error));
    sconeml_result_release(r);
    r = NULL;
    uint32_t direct = 99;
    ok(sconeml_session_result_signature(session, &view, &error));
    assert(view.dtype == SCONEML_I32 && !view.rank && view.count == 1 &&
           !view.bits);
    ok(sconeml_session_execute_into(session, &input, 1, &direct, 1, &run,
                                    &error));
    assert(direct == 39 && !run.buffer_allocations && run.dispatches == steps);
    direct = 7;
    bad(sconeml_session_execute_into(session, &input, 1, &direct, 2, &run,
                                     &error));
    assert(direct == 7 && !run.dispatches);
    bad(sconeml_session_execute_into(session, &input, 1, NULL, 1, &run,
                                     &error));
    bad(sconeml_session_execute_into(session, &input, 0, &direct, 1, NULL,
                                     &error));
    bad(sconeml_session_execute_into(NULL, &input, 1, &direct, 1, NULL,
                                     &error));
    bad(sconeml_session_result_signature(session, NULL, &error));
    bad(sconeml_session_result_signature(NULL, &view, &error));
    assert(!view.shape && !view.count);
    ok(sconeml_session_compilation_statistics(session, &queried, &error));
    assert(queried.pipeline_creations == created.pipeline_creations &&
           queried.library_compilations == steps);
    sconeml_session_release(session);
    session = NULL;
    ok(sconeml_result_get_view(saved, &view, &error));
    assert(view.bits[0] == 8);
    sconeml_result_release(saved);
  }
  // Native resources and graph outlive the source program owner.
  ok(sconeml_session_create(p, NULL, &session, NULL, &error));
  sconeml_program_release(p);
  ok(sconeml_session_execute(session, &input, 1, &r, NULL, &error));
  sconeml_session_release(session);
  ok(sconeml_result_get_view(r, &view, &error));
  assert(view.bits[0] == 39);
  sconeml_result_release(r);
  sconeml_session_release(NULL);
  puts("C sessions: creation counts, 64 zero-compilation repeats, device "
       "chains, ownership and recovery passed");
  return 0;
}
