#include <caml/mlvalues.h>
#include <fenv.h>
/* 0 is the usual mode. The others round up, down and towards zero. */
CAMLprim value trust_set_rounding(value mode) {
  static const int modes[] = {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};
  fesetround(modes[Long_val(mode)]);
  return Val_unit;
}
