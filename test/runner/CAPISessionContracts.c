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
  options.kernel = SCONEML_AUTO + 1;
  bad(sconeml_session_create(p, &options, &session, &created, &error));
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
           created.command_queue_creations == 1);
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
  puts("C sessions: creation counts, 64 zero-compilation repeats, ownership "
       "and recovery passed");
  return 0;
}
