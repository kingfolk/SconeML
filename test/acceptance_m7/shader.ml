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
inline int k_int(uint x) { return as_type<int>(x); }
inline uint k_uint(int x) { return as_type<uint>(x); }
// The Metal compiler divides before it tests a condition and then assumes that
// the divisor was valid. So the division never gets an invalid one, and masks
// instead of conditions correct its result.
inline uint k_div(uint a, uint b) {
  const uint zero = uint(b == 0u);
  return a / (b | zero) & (zero - 1u);
}
inline uint k_rem(uint a, uint b) { return a % (b | uint(b == 0u)); }
inline int k_divisor(int b) { // 1 in place of 0 and -1
  const uint one = uint(b == 0 || b == -1);
  return k_int(k_uint(b) & (one - 1u) | one);
}
inline int k_div(int a, int b) {
  const uint zero = uint(b == 0), minus = uint(b == -1);
  const uint result = k_uint(a / k_divisor(b));
  return k_int(((result ^ (0u - minus)) + minus) & (zero - 1u));
}
inline int k_rem(int a, int b) { return a % k_divisor(b); }
kernel void compute_kernel(
    device const float *a0 [[buffer(0)]],
    device const float *a1 [[buffer(1)]],
    device float *a2 [[buffer(2)]],
    uint3 global_id [[thread_position_in_grid]],
    uint3 local_id [[thread_position_in_threadgroup]],
    uint3 group_id [[threadgroup_position_in_grid]],
    uint3 group_count [[threadgroups_per_grid]],
    uint local_index [[thread_index_in_threadgroup]]) {
  const uint v0 = global_id.x;
  if ((v0 < (1u * 4u))) {
    const uint v1 = k_div(v0, 4u);
    const uint v2 = k_rem(v0, 4u);
    const uint v3 = k_div(v2, 2u);
    const uint v4 = k_rem(v2, 2u);
    const uint v5 = ((v1 * 0u) + (v3 * 3u));
    const uint v6 = ((v1 * 0u) + (v4 * 1u));
    const uint v7 = 2147483647u;
    const uint v8 = 8388608u;
    const uint v9 = 2147483648u;
    const uint v10 = 8388607u;
    const float v11 = as_type<float>(0u);
    float v12 = as_type<float>(0u);
    const uint v13_end = 3u;
    for (uint v13 = 0u; v13 < v13_end; ++v13) {
      const float v14 = a0[(v5 + (v13 * 1u))];
      const float v15 = a1[(v6 + (v13 * 2u))];
      const uint v16 = as_type<uint>(v14);
      const float v17 = (((v16 & v7) < v8) ? as_type<float>((v16 & v9)) : v14);
      const uint v18 = as_type<uint>(v15);
      const float v19 = (((v18 & v7) < v8) ? as_type<float>((v18 & v9)) : v15);
      const uint v20 = ((as_type<uint>(v17) & v10) | v8);
      const uint v21 = ((as_type<uint>(v19) & v10) | v8);
      const float v22 = (v17 * v19);
      const uint v23 = as_type<uint>(v22);
      const float v24 = (v12 + ((((v23 & v7) + as_type<uint>((as_type<int>((v20 * v21)) >> (31u & 31u)))) < v8) ? as_type<float>((v23 & v9)) : v22));
      v12 = (((as_type<uint>(v24) & v7) < v8) ? v11 : v24);
    }
    a2[v0] = v12;
  }
}
*)
(* @assert:msl:entrypoint
compute_kernel
*)
matmul(a,b)
