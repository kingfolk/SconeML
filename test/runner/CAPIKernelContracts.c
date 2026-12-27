/* Compute kernels and device buffers through the C ABI. */
#include <assert.h>
#include <sconeml.h>
#include <stdio.h>
#include <string.h>
static const char *text =
    "(kernel scale (group 4 1 1) (input x u32) (output y u32)\n"
    " (parameter k u32) (let i (global_id 0))\n"
    " (if (lt i (length y)) (then (store y i (mul k (load x i))))))";
static void run(uint32_t backend) {
  sconeml_error e;
  sconeml_kernel *kernel;
  sconeml_buffer *x, *y;
  const uint32_t values[6] = {1, 2, 3, 4, 5, 6}, k = 7, groups[3] = {2, 1, 1};
  uint32_t out[6];
  size_t count;
  const char *source;
  assert(!sconeml_kernel_create(text, backend, 1, &kernel, &e));
  assert(!sconeml_kernel_source(kernel, &source, &e));
  assert(strstr(source, "kernel void compute_kernel"));
  assert(!sconeml_buffer_create(6, &x, &e) &&
         !sconeml_buffer_create(6, &y, &e));
  assert(!sconeml_buffer_count(x, &count, &e) && count == 6);
  assert(!sconeml_buffer_write(x, 0, values, 6, &e));
  sconeml_buffer *bound[2] = {x, y};
  assert(!sconeml_kernel_launch(kernel, bound, 2, &k, 1, groups, &e));
  bound[0] = y, bound[1] = x;
  assert(!sconeml_kernel_launch(kernel, bound, 2, &k, 1, groups, &e));
  assert(!sconeml_buffer_read(x, 0, out, 6, &e));
  for (uint32_t i = 0; i < 6; ++i)
    assert(out[i] == 49 * (i + 1));
  assert(!sconeml_buffer_read(y, 5, out, 1, &e) && out[0] == 42);
  /* Misuse leaves the handles usable. */
  assert(sconeml_buffer_read(y, 5, out, 2, &e) == SCONEML_INVALID_ARGUMENT);
  assert(sconeml_buffer_write(y, 7, NULL, 0, &e) == SCONEML_INVALID_ARGUMENT);
  assert(sconeml_buffer_write(y, 0, NULL, 1, &e) == SCONEML_INVALID_ARGUMENT);
  bound[1] = y;
  assert(sconeml_kernel_launch(kernel, bound, 2, &k, 1, groups, &e) ==
         SCONEML_INVALID_ARGUMENT);
  assert(strstr(e.message, "output y"));
  assert(sconeml_kernel_launch(kernel, bound, 1, &k, 1, groups, &e) ==
         SCONEML_INVALID_ARGUMENT);
  assert(sconeml_kernel_launch(kernel, bound, 2, NULL, 1, groups, &e) ==
         SCONEML_INVALID_ARGUMENT);
  bound[1] = NULL;
  assert(sconeml_kernel_launch(kernel, bound, 2, &k, 1, groups, &e) ==
         SCONEML_INVALID_ARGUMENT);
  sconeml_buffer_release(x);
  sconeml_buffer_release(y);
  sconeml_kernel_release(kernel);
}
/* Elements that are not 32 bits wide. */
static void elements(uint32_t backend) {
  static const char *const text =
      "(kernel half (group 3 1 1) (input x f16) (output y f16x2)"
      " (output z f32x4) (parameter k f16) (let i (local_index))"
      " (let v (vector f16x2 (load x i) k)) (store y i (add v v))"
      " (store z i (vector f32x4 (convert f32 (load x i)))))";
  const uint16_t x[3] = {0x3c00, 0x4000, 0xc200};   /* 1, 2, -3 */
  const uint32_t k = 0x3800, groups[3] = {1, 1, 1}; /* 0.5 */
  uint16_t y[6];
  float z[12];
  sconeml_error e;
  sconeml_kernel *kernel;
  sconeml_buffer *bound[3];
  size_t count;
  assert(!sconeml_kernel_create(text, backend, 1, &kernel, &e));
  assert(!sconeml_buffer_create_bytes(sizeof x, &bound[0], &e) &&
         !sconeml_buffer_create_bytes(sizeof y, &bound[1], &e) &&
         !sconeml_buffer_create_bytes(sizeof z, &bound[2], &e));
  assert(!sconeml_buffer_count(bound[0], &count, &e) && count == 1);
  assert(!sconeml_buffer_write_bytes(bound[0], 0, x, 2, &e) &&
         !sconeml_buffer_write_bytes(bound[0], 2, x + 1, 4, &e));
  assert(!sconeml_kernel_launch(kernel, bound, 3, &k, 1, groups, &e));
  assert(!sconeml_buffer_read_bytes(bound[1], 0, y, sizeof y, &e) &&
         !sconeml_buffer_read_bytes(bound[2], 0, z, sizeof z, &e));
  assert(y[0] == 0x4000 && y[1] == 0x3c00 && y[4] == 0xc600 && y[5] == 0x3c00);
  for (int i = 0; i < 12; ++i)
    assert(z[i] == (i < 4 ? 1 : i < 8 ? 2 : -3));
  assert(sconeml_buffer_read_bytes(bound[0], 5, y, 2, &e) ==
         SCONEML_INVALID_ARGUMENT);
  assert(sconeml_buffer_write_bytes(NULL, 0, x, 2, &e) ==
         SCONEML_INVALID_ARGUMENT);
  assert(sconeml_buffer_write_bytes(bound[0], 0, NULL, 2, &e) ==
         SCONEML_INVALID_ARGUMENT);
  assert(sconeml_buffer_create_bytes(4, NULL, &e) == SCONEML_INVALID_ARGUMENT);
  /* The buffer of y has no whole number of f32x4 elements. */
  sconeml_buffer *const wrong[3] = {bound[0], bound[2], bound[1]};
  assert(sconeml_kernel_launch(kernel, wrong, 3, &k, 1, groups, &e) ==
         SCONEML_INVALID_ARGUMENT);
  for (int i = 0; i < 3; ++i)
    sconeml_buffer_release(bound[i]);
  sconeml_kernel_release(kernel);
}
/* Two groupings of one computation. */
static void tuning(uint32_t backend) {
  static const char *const names[] = {"one", "many"};
  static const char *const text[] = {
      "(kernel one (group 1 1 1) (output y u32) (let n (sub (length y) (u32 "
      "1))) "
      "(for i (u32 0) n (store y i (add (load y i) (u32 1)))))",
      "(kernel many (group 32 1 1) (output y u32) (let i (global_id 0)) "
      "(store y i (add (load y i) (u32 1))))"};
  sconeml_kernel *kernels[2];
  sconeml_buffer *y;
  sconeml_error e;
  assert(!sconeml_buffer_create(4096, &y, &e));
  const uint32_t groups[2][3] = {{1, 1, 1}, {128, 1, 1}};
  for (int i = 0; i < 2; ++i)
    if (sconeml_kernel_create(text[i], backend, 1, &kernels[i], &e)) {
      fprintf(stderr, "%s\n", e.message);
      assert(0);
    }
  char key[32];
  snprintf(key, sizeof(key), "c kernels %u", backend);
  sconeml_tuner *tuner;
  size_t candidate, first = 2, launches = 0;
  int32_t done = 0;
  for (int repeat = 0; repeat < 2; ++repeat) {
    assert(!sconeml_tuner_create(key, names, 2, &tuner, &e));
    while (!sconeml_tuner_next(tuner, &candidate, &done, &e) && !done) {
      assert(!repeat && candidate < 2);
      assert(!sconeml_kernel_launch(kernels[candidate], &y, 1, NULL, 0,
                                    groups[candidate], &e));
      ++launches;
    }
    assert(done && candidate < 2 && (!repeat || candidate == first));
    first = candidate;
    assert(!sconeml_tuner_next(tuner, &candidate, &done, &e) && done);
    sconeml_tuner_release(tuner);
  }
  /* A single device thread cannot win against 4096. */
  assert(backend == SCONEML_CPU || first == 1);
  uint32_t value;
  assert(!sconeml_buffer_read(y, 4095, &value, 1, &e) && value == launches);
  sconeml_buffer_release(y);
  for (int i = 0; i < 2; ++i)
    sconeml_kernel_release(kernels[i]);
  tuner = (sconeml_tuner *)&e;
  assert(sconeml_tuner_create(NULL, names, 2, &tuner, &e) ==
             SCONEML_INVALID_ARGUMENT &&
         !tuner);
  assert(sconeml_tuner_create("k", names, 0, &tuner, &e) ==
         SCONEML_INVALID_ARGUMENT);
  assert(sconeml_tuner_next(NULL, &candidate, &done, &e) ==
             SCONEML_INVALID_ARGUMENT &&
         candidate == SIZE_MAX);
  assert(sconeml_tuning_load(NULL, NULL, &e) == SCONEML_INVALID_ARGUMENT);
  int32_t found = 1;
  assert(!sconeml_tuning_load("/nonexistent/tuning", &found, &e) && !found);
  assert(sconeml_tuning_save("/nonexistent/tuning", &e) && e.message[0]);
  sconeml_tuner_release(NULL);
}
static void verification(void) {
  sconeml_error e;
  sconeml_kernel *kernel;
  uint32_t races = 9, bounds = 9;
  const char *race_detail, *bounds_detail;
  assert(!sconeml_kernel_create(
      "(kernel k (group 8 1 1) (output y u32) (parameter stride u32)\n"
      "(requires (and (eq (group_count 1) (u32 1)) (eq (group_count 2) (u32 "
      "1))))\n(store y (mul (global_id 0) stride) (u32 1)))",
      SCONEML_CPU, 1, &kernel, &e));
  assert(!sconeml_kernel_verify(kernel, 20000, &races, &race_detail, &bounds,
                                &bounds_detail, &e));
  assert(races == SCONEML_REFUTED && strstr(race_detail, "data race on y["));
  assert(bounds == SCONEML_REFUTED && strstr(bounds_detail, "is outside y of"));
  assert(sconeml_kernel_verify(kernel, 0, &races, NULL, &bounds, &bounds_detail,
                               &e) == SCONEML_INVALID_ARGUMENT);
  assert(races == SCONEML_UNPROVEN && !bounds_detail);
  /* A launch that does not meet the requirement. */
  const uint32_t groups[3] = {1, 2, 1}, stride = 1;
  sconeml_buffer *y;
  assert(!sconeml_buffer_create(32, &y, &e));
  assert(sconeml_kernel_launch(kernel, &y, 1, &stride, 1, groups, &e) ==
         SCONEML_INVALID_ARGUMENT);
  assert(strstr(e.message, "does not meet the requirement"));
  sconeml_buffer_release(y);
  sconeml_kernel_release(kernel);
  assert(!sconeml_kernel_create(
      "(kernel k (group 8 1 1) (output y u32) (parameter stride u32)\n"
      "(requires (and (eq (group_count 1) (u32 1)) (eq (group_count 2) (u32 "
      "1))))\n(requires (and (lt (u32 0) stride) (le (mul (global_count 0) "
      "stride) (length y))))\n(store y (mul (global_id 0) stride) (u32 1)))",
      SCONEML_CPU, 1, &kernel, &e));
  assert(!sconeml_kernel_verify(kernel, 0, &races, &race_detail, &bounds,
                                &bounds_detail, &e));
  assert(races == SCONEML_PROVEN && !*race_detail);
  assert(bounds == SCONEML_PROVEN && !*bounds_detail);
  sconeml_kernel_release(kernel);
  assert(!sconeml_kernel_create(
      "(kernel k (group 8 1 1) (output y u32) (shared s u32 8)\n"
      "(let r (load s (local_index))) (while (test (bool true))))",
      SCONEML_CPU, 1, &kernel, &e));
  uint32_t verdicts[SCONEML_PROPERTY_COUNT + 1];
  const char *details[SCONEML_PROPERTY_COUNT + 1];
  assert(!sconeml_kernel_verify_properties(kernel, 0, SCONEML_PROPERTY_COUNT,
                                           verdicts, details, &e));
  assert(verdicts[SCONEML_PROPERTY_RACES] == SCONEML_PROVEN &&
         verdicts[SCONEML_PROPERTY_BOUNDS] == SCONEML_PROVEN);
  assert(verdicts[SCONEML_PROPERTY_READS] == SCONEML_REFUTED &&
         strstr(details[SCONEML_PROPERTY_READS], "read of undefined s[0]"));
  assert(verdicts[SCONEML_PROPERTY_LOOPS] == SCONEML_REFUTED &&
         strstr(details[SCONEML_PROPERTY_LOOPS], "the loop never ends"));
  assert(verdicts[SCONEML_PROPERTY_LANES] == SCONEML_PROVEN);
  /* A caller that knows fewer of them, and one that expects more. */
  verdicts[1] = 9;
  assert(!sconeml_kernel_verify_properties(kernel, 0, 1, verdicts, details, &e));
  assert(verdicts[0] == SCONEML_PROVEN && verdicts[1] == 9);
  assert(sconeml_kernel_verify_properties(kernel, 0, SCONEML_PROPERTY_COUNT + 1,
                                          verdicts, details, &e) ==
         SCONEML_INVALID_ARGUMENT);
  assert(verdicts[SCONEML_PROPERTY_COUNT] == SCONEML_UNPROVEN &&
         !details[SCONEML_PROPERTY_COUNT]);
  sconeml_kernel_release(kernel);
}
int main(int argc, char **argv) {
  const int strict = argc == 2 && !strcmp(argv[1], "--require-metal");
  const int metal = sconeml_metal_available();
  sconeml_error e;
  sconeml_kernel *kernel = (sconeml_kernel *)&e;
  assert(metal || !strict);
  run(SCONEML_CPU);
  elements(SCONEML_CPU);
  tuning(SCONEML_CPU);
  verification();
  const char *safe = "(kernel clear (group 1 1 1) (output y u32) "
                     "(requires (eq (global_count 0) (length y))) "
                     "(requires (eq (global_count 1) (u32 1))) "
                     "(requires (eq (global_count 2) (u32 1))) "
                     "(store y (global_id 0) (u32 0)))";
  const uint32_t one[] = {1, 1, 1};
  sconeml_buffer *target;
  assert(!sconeml_buffer_create(1, &target, &e));
  assert(!sconeml_kernel_create(safe, SCONEML_CPU, 1, &kernel, &e));
  assert(sconeml_kernel_launch_verified(kernel, 0, &target, 1, NULL, 0, one, &e));
  sconeml_kernel_release(kernel);
  assert(sconeml_kernel_create_verified(text, SCONEML_CPU, NULL, 0, &kernel, &e) && !kernel);
  assert(!sconeml_kernel_create_verified(safe, SCONEML_CPU, NULL, 0, &kernel, &e));
  assert(sconeml_kernel_launch_verified(kernel, 1, &target, 1, NULL, 0, one, &e));
  assert(!sconeml_kernel_launch_verified(kernel, 0, &target, 1, NULL, 0, one, &e));
  sconeml_kernel_release(kernel);
  sconeml_buffer_release(target);
  if (metal) {
    /* The text that Metal compiled is the one that a CPU handle shows. */
    for (int32_t verified = 0; verified < 2; ++verified) {
      sconeml_kernel *pair[2];
      const char *sources[2];
      for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t backend = i ? SCONEML_METAL : SCONEML_CPU;
        assert(!(verified ? sconeml_kernel_create_verified(safe, backend, NULL,
                                                           0, &pair[i], &e)
                          : sconeml_kernel_create(safe, backend, 0, &pair[i],
                                                  &e)));
        assert(!sconeml_kernel_source(pair[i], &sources[i], &e));
      }
      assert(!strcmp(sources[0], sources[1]));
      sconeml_kernel_release(pair[0]);
      sconeml_kernel_release(pair[1]);
    }
    run(SCONEML_METAL);
    elements(SCONEML_METAL);
    tuning(SCONEML_METAL);
  }
  assert(sconeml_kernel_create("(kernel k (group 1 1 1) (let a b))",
                               SCONEML_CPU, 1, &kernel,
                               &e) == SCONEML_INVALID_ARGUMENT);
  assert(!kernel && !strcmp(e.message, "kernel 1:32: unknown name b"));
  assert(sconeml_kernel_create(text, SCONEML_RESIDENT, 1, &kernel, &e) ==
         SCONEML_INVALID_ARGUMENT);
  assert(sconeml_kernel_create(NULL, SCONEML_CPU, 1, &kernel, &e) ==
         SCONEML_INVALID_ARGUMENT);
  assert(sconeml_kernel_create(text, SCONEML_CPU, 2, &kernel, &e) ==
         SCONEML_INVALID_ARGUMENT);
  sconeml_kernel_release(NULL);
  sconeml_buffer_release(NULL);
  /* The CPU backend reports programs that depend on the schedule. */
  const uint32_t groups[3] = {1, 1, 1};
  sconeml_buffer *y;
  assert(!sconeml_buffer_create(1, &y, &e));
  assert(!sconeml_kernel_create("(kernel k (group 2 1 1) (output y u32) "
                                "(store y (u32 0) (lane)))",
                                SCONEML_CPU, 1, &kernel, &e));
  assert(sconeml_kernel_launch(kernel, &y, 1, NULL, 0, groups, &e) ==
         SCONEML_EXECUTION_ERROR);
  assert(strstr(e.message, "data race on y[0]"));
  sconeml_kernel_release(kernel);
  sconeml_buffer_release(y);
  printf("C kernels passed; Metal=%d\n", metal);
  return 0;
}
