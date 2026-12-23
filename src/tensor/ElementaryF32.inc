// Elementary binary32 functions, compiled both as C++ and as Metal source, so
// the CPU and every GPU kernel return the same bits. Only correctly rounded
// operations are used: +, -, *, / and fma without contraction. An intermediate
// value that a GPU may flush is always negligible in the sum that reads it.
//
// Arguments are normalized to signed FTZ, and so are results. Coefficients come
// from test/reference/fit_elementary.py. See docs/elementary-functions.md.
//
// The including code provides elementary_bits, elementary_float and fma.

inline float elementary_sqrt(float x) {
  return x < 0.0f ? elementary_float(0x7fc00000u) : sqrt(x);
}

// x = n log(2) + r with |r| <= log(2)/2; e^r = 1 + r + r^2 q(r).
inline float elementary_exp(float x) {
  if (x != x)
    return x;
  if (x > 88.7228317f)
    return elementary_float(0x7f800000u);
  if (x < -87.5f)
    return 0.0f;
  // The sum leaves n in the low bits of its significand.
  const float shifted = fma(x, 1.44269504f, 12582912.0f);
  const float n = shifted - 12582912.0f;
  const float high = fma(n, -0.693138123f, x);
  const float low = n * -9.05800061e-06f;
  const float r = high + low;
  float q = fma(0.00138637528f, r, 0.00836749934f);
  q = fma(q, r, 0.0416672379f);
  q = fma(q, r, 0.166665345f);
  q = fma(q, r, 0.5f);
  // Both high and the rounding error of 1 + high are exact.
  const float sum = 1.0f + high;
  const float scaled = sum + (((1.0f - sum) + high) + fma(r * r, q, low));
  const uint bits = elementary_bits(scaled) + (elementary_bits(shifted) << 23);
  return elementary_float(bits < 0x00800000u ? 0u : bits);
}

// x = 2^n (1 + f) with sqrt(1/2) <= 1 + f < sqrt(2).
inline float elementary_log(float x) {
  if (!(x > 0.0f))
    return elementary_float(x == 0.0f ? 0xff800000u : 0x7fc00000u);
  if (x == elementary_float(0x7f800000u))
    return x;
  const int exponent = int(elementary_bits(x) - 0x3f3504f3u) >> 23;
  const float f =
      elementary_float(elementary_bits(x) - (uint(exponent) << 23)) - 1.0f;
  const float n = float(exponent);
  float p = fma(0.0674837157f, f, -0.116778761f);
  p = fma(p, f, 0.118886158f);
  p = fma(p, f, -0.124052778f);
  p = fma(p, f, 0.142194554f);
  p = fma(p, f, -0.166680083f);
  p = fma(p, f, 0.200021237f);
  p = fma(p, f, -0.250000089f);
  p = fma(p, f, 0.333333135f);
  const float square = f * f;
  const float tail =
      fma(n, 9.05800061e-06f, fma(f * square, p, -0.5f * square));
  // n * 0.693138123 is exact and either zero or larger than f.
  const float high = n * 0.693138123f;
  const float sum = high + f;
  return sum + (((high - sum) + f) + tail);
}

// Odd: the magnitude is computed for |x|.
inline float elementary_tanh(float x) {
  if (x != x)
    return x;
  const uint sign = elementary_bits(x) & 0x80000000u;
  const float a = elementary_float(elementary_bits(x) ^ sign);
  float magnitude = 1.0f;
  if (a < 0.55f) {
    const float s = a * a;
    float p = fma(-0.00623164698f, s, 0.0210437272f);
    p = fma(p, s, -0.0538461059f);
    p = fma(p, s, 0.133325338f);
    p = fma(p, s, -0.333333164f);
    magnitude = fma(a * s, p, a);
  } else if (a <= 9.02f)
    magnitude = 1.0f - 2.0f / (elementary_exp(a + a) + 1.0f);
  return elementary_float(elementary_bits(magnitude) | sign);
}
