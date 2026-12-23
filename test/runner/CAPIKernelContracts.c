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
int main(int argc, char **argv) {
  const int strict = argc == 2 && !strcmp(argv[1], "--require-metal");
  const int metal = sconeml_metal_available();
  sconeml_error e;
  sconeml_kernel *kernel = (sconeml_kernel *)&e;
  assert(metal || !strict);
  run(SCONEML_CPU);
  if (metal)
    run(SCONEML_METAL);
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
