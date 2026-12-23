(* @case full-shader *)
(* @test
version: 1
input: source
runs:
  - name: msl
    pipeline: matmul-f32-msl
    profile: f32-matmul-korder-ftz
    arguments:
      - name: a
        dtype: f32
        shape: [2, 3]
        values: [0x3f800000, 0x40000000, 0x40400000, 0x40800000, 0x40a00000, 0x40c00000]
      - name: b
        dtype: f32
        shape: [3, 2]
        values: [0x3f800000, 0x40000000, 0x40400000, 0x40800000, 0x40a00000, 0x40c00000]
*)
(* @assert:msl:text-equal
#include <metal_stdlib>
using namespace metal;
#pragma STDC FP_CONTRACT OFF
inline float matmul_input(float v) {
  uint bits = as_type<uint>(v);
  return as_type<float>((bits & 0x7fffffffu) < 0x00800000u ? (bits & 0x80000000u) : bits);
}
inline float matmul_accumulator(float v) {
  uint bits = as_type<uint>(v);
  return as_type<float>((bits & 0x7fffffffu) < 0x00800000u ? 0u : bits);
}
inline float matmul_product(float a, float b) {
  float raw = a * b;
  uint x = as_type<uint>(a), y = as_type<uint>(b);
  uint exponents = ((x & 0x7f800000u) >> 23u) + ((y & 0x7f800000u) >> 23u);
  ulong significands = ulong((x & 0x007fffffu) | 0x00800000u) * ulong((y & 0x007fffffu) | 0x00800000u);
  bool tiny = exponents < 127u || (exponents == 127u && significands < (ulong(1) << 47u));
  return matmul_input(as_type<float>(tiny ? (as_type<uint>(raw) & 0x80000000u) : as_type<uint>(raw)));
}
kernel void matmul_korder(device const float *a [[buffer(0)]],
                          device const float *b [[buffer(1)]],
                          device float *output [[buffer(2)]],
                          constant uint &count [[buffer(3)]],
                          uint group [[threadgroup_position_in_grid]],
                          uint lane [[thread_position_in_threadgroup]],
                          uint width [[threads_per_threadgroup]]) {
  const uint tid = group * width + lane;
  if (tid >= count) return;
  const uint columns = 2u;
  const uint inner = 3u;
  const uint batch = tid / 4u;
  const uint leftBase = 0u, rightBase = 0u, outputBase = 0u;
  const uint row = (tid - outputBase) / columns, column = tid % columns;
  float acc = 0.0f;
  for (uint k = 0u; k < inner; ++k) {
    float left = matmul_input(a[leftBase + row * inner + k]);
    float right = matmul_input(b[rightBase + k * columns + column]);
    float product = matmul_product(left, right);
    acc = matmul_accumulator(acc + product);
  }
  output[tid] = acc;
}
*)
(* @assert:msl:entrypoint
matmul_korder
*)
matmul(a,b)
