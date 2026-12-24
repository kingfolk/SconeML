(* @case f32-add-golden *)
(* @test
version: 1
input: source
runs:
  - name: cpu
    pipeline: shaped-f32-cpu
    profile: f32-ftz
    arguments:
      - name: a
        dtype: f32
        shape: [3]
        values: [0x3f800000, 0x3f000000, 0x80000000]
  - name: metal
    pipeline: shaped-f32-metal
    profile: f32-ftz
    threads-per-group: 4
    arguments:
      - name: a
        dtype: f32
        shape: [3]
        values: [0x3f800000, 0x3f000000, 0x80000000]
  - name: device
    pipeline: shaped-f32-msl
    profile: f32-ftz
    arguments:
      - name: a
        dtype: f32
        shape: [3]
        values: [1.0, 0.5, -0.0]
*)
(* @assert:cpu:result
[0x3fc00000, 0x3f800000, 0x3f000000]
*)
(* @assert:cpu:shape
[3]
*)
(* @assert:metal:result
[0x3fc00000, 0x3f800000, 0x3f000000]
*)
(* @assert:metal:shape
[3]
*)
(* @assert:metal:compare
cpu
*)
(* @assert:device:text-equal
#include <metal_stdlib>
using namespace metal;
#pragma STDC FP_CONTRACT OFF
kernel void compute_kernel(
    device const float *a0 [[buffer(0)]],
    device float *a1 [[buffer(1)]],
    uint3 global_id [[thread_position_in_grid]],
    uint3 local_id [[thread_position_in_threadgroup]],
    uint3 group_id [[threadgroup_position_in_grid]],
    uint3 group_count [[threadgroups_per_grid]],
    uint local_index [[thread_index_in_threadgroup]]) {
  const uint v0 = global_id.x;
  if ((v0 < 3u)) {
    const float v1 = a0[v0];
    const uint v2 = as_type<uint>(v1);
    const uint v3 = (v2 & 2147483647u);
    const bool v4 = (v3 < 8388608u);
    const uint v5 = (v2 & 2147483648u);
    const uint v6 = (v4 ? v5 : v2);
    const float v7 = as_type<float>(v6);
    const float v8 = (v7 + as_type<float>(1056964608u));
    const uint v9 = as_type<uint>(v8);
    const uint v10 = (v9 & 2147483647u);
    const bool v11 = (v10 < 8388608u);
    const uint v12 = (v9 & 2147483648u);
    const uint v13 = (v11 ? v12 : v9);
    const float v14 = as_type<float>(v13);
    a1[v0] = v14;
  }
}
*)
(* @assert:device:source-unchanged
true
*)
(* @assert:device:entrypoint
compute_kernel
*)
a + 0.5

