#include <sconeml.h>
#include <stdio.h>
#include <stdlib.h>
static sconeml_error err;
static void check(sconeml_status s) {
  if (s != SCONEML_OK) {
    fprintf(stderr, "%s\n", err.message);
    exit(1);
  }
}
int main(void) {
  if (sconeml_abi_version() != SCONEML_ABI_VERSION)
    return 1;
  int64_t shape[] = {3};
  sconeml_argument arg = {"a", shape, 1, 3};
  sconeml_builder *b = NULL;
  sconeml_program *p = NULL;
  sconeml_program *identity = NULL;
  sconeml_result *r = NULL;
  size_t a, one, added, total;
  check(sconeml_builder_create(SCONEML_I32, &arg, 1, &b, &err));
  check(sconeml_builder_input(b, 0, &a, &err));
  check(sconeml_builder_finish(b, a, &identity, &err));
  check(sconeml_builder_constant(b, 1, &one, &err));
  check(sconeml_builder_binary(b, SCONEML_ADD, a, one, &added, &err));
  check(sconeml_builder_sum(b, added, 0, 0, &total, &err));
  check(sconeml_builder_finish(b, total, &p, &err));
  sconeml_builder_release(b);
  uint32_t bits[] = {1, 2, 3};
  sconeml_tensor input = {arg, bits};
  check(sconeml_program_execute(p, &input, 1, NULL, &r, &err));
  sconeml_program_release(p);
  sconeml_result_view view;
  check(sconeml_result_get_view(r, &view, &err));
  int ok = view.dtype == SCONEML_I32 && view.rank == 0 && view.count == 1 &&
           view.bits[0] == 9;
  sconeml_result_release(r);
  sconeml_session *session = NULL;
  sconeml_compilation_statistics created;
  check(sconeml_session_create(identity, NULL, &session, &created, &err));
  sconeml_program_release(identity);
  sconeml_session_run_statistics run;
  check(sconeml_session_execute(session, &input, 1, &r, &run, &err));
  sconeml_session_release(session);
  check(sconeml_result_get_view(r, &view, &err));
  ok = ok && view.count == 3 && view.bits[0] == 1 && view.bits[2] == 3 &&
       created.pipeline_creations == 0 && run.pipeline_creations == 0 &&
       run.buffer_allocations == 0;
  sconeml_result_release(r);
  if (!ok)
    return 1;
  puts("Pure C ABI consumer: sum(a+1) = 9");
  return 0;
}
