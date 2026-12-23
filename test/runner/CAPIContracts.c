#include <assert.h>
#include <sconeml.h>
#include <stdio.h>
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
int main(int argc, char **argv) {
  int strict = argc == 2 && strcmp(argv[1], "--require-metal") == 0;
  assert(argc == 1 || strict);
  assert(sconeml_abi_version() == 1);
  sconeml_builder *b = NULL;
  sconeml_program *p = NULL;
  sconeml_result *r = NULL;
  size_t a, one, add, sum, id;
  int64_t shape[] = {3};
  sconeml_argument arg = {"a", shape, 1, 3};
  bad(sconeml_builder_create(99, &arg, 1, &b, &e));
  assert(b == NULL);
  bad(sconeml_builder_create(SCONEML_I32, NULL, 1, &b, &e));
  bad(sconeml_builder_create(SCONEML_I32, &arg, 65, &b, &e));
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
  bad(sconeml_program_import(SCONEML_I32, &arg, 1, nodes, 4097, 2, &p, &e));
  /* select(less(a, 5), 1, a), imported and built */
  size_t compared[] = {0, 1}, chosen[] = {2, 1, 0};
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
