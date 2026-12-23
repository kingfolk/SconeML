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
static void device_chain(const sconeml_session *session) {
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
    assert(run.dispatches == 2 && !run.readback_bytes &&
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
    assert(created.library_compilations == 2 &&
           created.pipeline_creations == 2 &&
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
             run.dispatches == 2 && run.command_buffers == 1);
      if (!i)
        saved = r;
      else
        sconeml_result_release(r);
      r = NULL;
    }
    sconeml_session *chained = NULL;
    ok(sconeml_session_create(p, &options, &chained, NULL, &error));
    device_chain(chained);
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
    assert(direct == 39 && !run.buffer_allocations && run.dispatches == 2);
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
           queried.library_compilations == 2);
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
