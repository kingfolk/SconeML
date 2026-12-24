(* @case full-i32-shader *)
(* @test
version: 1
input: source
runs:
  - name: shader
    pipeline: sum-i32-msl
    arguments:
      - name: a
        dtype: i32
        values: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        shape: [2,5]
*)
(* @assert:shader:text-equal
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
    device const uint *a0 [[buffer(0)]],
    device uint *a1 [[buffer(1)]],
    constant uint *arguments [[buffer(2)]],
    uint3 global_id [[thread_position_in_grid]],
    uint3 local_id [[thread_position_in_threadgroup]],
    uint3 group_id [[threadgroup_position_in_grid]],
    uint3 group_count [[threadgroups_per_grid]],
    uint local_index [[thread_index_in_threadgroup]]) {
  threadgroup uint a2[2];
  const uint v0 = k_div(group_id.x, arguments[4]);
  const uint v1 = ((k_rem(group_id.x, arguments[4]) * 256u) + (local_index * 4u));
  const uint v2 = (v0 * arguments[3]);
  const uint v3 = ((v1 < arguments[3]) ? a0[(v2 + v1)] : 0u);
  const uint v4 = (v1 + 1u);
  const uint v5 = ((v4 < arguments[3]) ? a0[(v2 + v4)] : 0u);
  const uint v6 = (v3 + v5);
  const uint v7 = (v1 + 2u);
  const uint v8 = ((v7 < arguments[3]) ? a0[(v2 + v7)] : 0u);
  const uint v9 = (v1 + 3u);
  const uint v10 = ((v9 < arguments[3]) ? a0[(v2 + v9)] : 0u);
  const uint v11 = (v8 + v10);
  const uint v12 = (v6 + v11);
  a2[local_index] = v12;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if ((k_rem(local_index, 2u) == 0u)) {
    const uint v13 = a2[local_index];
    const uint v14 = a2[(local_index + 1u)];
    const uint v15 = (v13 + v14);
    a2[local_index] = v15;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if ((local_index == 0u)) {
    const uint v16 = a2[0u];
    a1[group_id.x] = v16;
  }
}
*)
(* @assert:shader:entrypoint
compute_kernel
*)
sum(a, axis=1)

(* @case full-f32-shader *)
(* @test
version: 1
input: source
runs:
  - name: shader
    pipeline: sum-f32-msl
    profile: f32-sum-tree256-ftz
    arguments:
      - name: a
        dtype: f32
        values: [1, 2, 3, 4, 5, 6]
        shape: [2,3]
*)
(* @assert:shader:text-equal
#include <metal_stdlib>
using namespace metal;
#pragma STDC FP_CONTRACT OFF
kernel void compute_kernel(
    device const float *a0 [[buffer(0)]],
    device float *a1 [[buffer(1)]],
    constant uint *arguments [[buffer(2)]],
    uint3 global_id [[thread_position_in_grid]],
    uint3 local_id [[thread_position_in_threadgroup]],
    uint3 group_id [[threadgroup_position_in_grid]],
    uint3 group_count [[threadgroups_per_grid]],
    uint local_index [[thread_index_in_threadgroup]]) {
  const uint v0 = global_id.x;
  if ((v0 < arguments[2])) {
    const uint v1 = (v0 * 3u);
    const uint v2 = v1;
    const float v3 = a0[v2];
    const uint v4 = (as_type<uint>(v3) & 2147483647u);
    const float v5 = ((v4 < 8388608u) ? as_type<float>(0u) : v3);
    const float v6 = a0[(v2 + 1u)];
    const uint v7 = (as_type<uint>(v6) & 2147483647u);
    const float v8 = ((v7 < 8388608u) ? as_type<float>(0u) : v6);
    const float v9 = (v5 + v8);
    const uint v10 = (as_type<uint>(v9) & 2147483647u);
    const float v11 = ((v10 < 8388608u) ? as_type<float>(0u) : v9);
    const float v12 = a0[(v2 + 2u)];
    const uint v13 = (as_type<uint>(v12) & 2147483647u);
    const float v14 = ((v13 < 8388608u) ? as_type<float>(0u) : v12);
    const float v15 = (v11 + v14);
    const uint v16 = (as_type<uint>(v15) & 2147483647u);
    const float v17 = ((v16 < 8388608u) ? as_type<float>(0u) : v15);
    a1[v0] = v17;
  }
}
*)
(* @assert:shader:entrypoint
compute_kernel
*)
sum(a, axis=1)

