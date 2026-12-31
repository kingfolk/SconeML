#define _GNU_SOURCE
#include <caml/mlvalues.h>
#include <dlfcn.h>
#include <fenv.h>
#include <sconeml.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef __x86_64__
#include <xmmintrin.h>
#endif
/* 0 is the usual mode. The others round up, down and towards zero. */
CAMLprim value trust_set_rounding(value mode) {
  static const int modes[] = {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};
  fesetround(modes[Long_val(mode)]);
  return Val_unit;
}
/* Whether the processor takes numbers below the smallest normal one as zeros. Code
   that was compiled with fast math can switch this on for a thread. */
CAMLprim value trust_set_flushing(value on) {
#if defined(__aarch64__)
  uint64_t control, flag = (uint64_t)1 << 24;
  __asm__ volatile("mrs %0, fpcr" : "=r"(control));
  control = Bool_val(on) ? control | flag : control & ~flag;
  __asm__ volatile("msr fpcr, %0" : : "r"(control));
#elif defined(__x86_64__)
  _mm_setcsr(Bool_val(on) ? _mm_getcsr() | 0x8040 : _mm_getcsr() & ~0x8040u);
#endif
  return Val_unit;
}
/* A plan of either device leaves its result in a buffer, and the binding reads it with this
   function. The test has it in the place of the one of the library, which it calls. It can
   change one word of the reads of a given length, which come from the host and the device in
   turn, and says whether both read the same before. */
static struct { size_t size; int devices, reads, differ; uint32_t *last; } answers;
static int same_numbers(const uint32_t *a, const uint32_t *b, size_t count) {
  for (size_t i = 0; i < count; ++i)
    if (a[i] != b[i] && ((a[i] & 0x7fffffff) <= 0x7f800000 || (b[i] & 0x7fffffff) <= 0x7f800000))
      return 0;
  return 1;
}
sconeml_status sconeml_buffer_read_bytes(const sconeml_buffer *buffer, size_t offset, void *out,
                                         size_t size, sconeml_error *error) {
  static sconeml_status (*library)(const sconeml_buffer *, size_t, void *, size_t, sconeml_error *);
  if (!library)
    *(void **)&library = dlsym(RTLD_NEXT, "sconeml_buffer_read_bytes");
  sconeml_status status = library(buffer, offset, out, size, error);
  if (size && size == answers.size) {
    uint32_t *words = out;
    int device = answers.reads++ % 2;
    if (device)
      answers.differ |= !same_numbers(answers.last, words, size / 4);
    else
      memcpy(answers.last, words, size);
    words[size / 8] ^= answers.devices >> device & 1;
  }
  return status;
}
/* From now on reads of this many words are changed: 1 for the host, 2 for the device, 3 for
   both and 0 for none of them. */
CAMLprim value trust_change_answers(value words, value devices) {
  free(answers.last);
  memset(&answers, 0, sizeof answers);
  answers.size = 4 * (size_t)Long_val(words);
  answers.devices = Int_val(devices);
  answers.last = malloc(answers.size + 1);
  return Val_unit;
}
/* The number of these reads, or -1 if the host and the device had different numbers. */
CAMLprim value trust_answers(value unit) {
  (void)unit;
  return Val_int(answers.differ ? -1 : answers.reads);
}
