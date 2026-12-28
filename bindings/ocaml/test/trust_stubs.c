#include <caml/mlvalues.h>
#include <fenv.h>
#include <stdint.h>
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
