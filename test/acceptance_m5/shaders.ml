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
using Element = uint;
using Partial = uint;
inline uint sum_normalize(uint v) { return v; }
inline uint sum_element(uint v) { return v; }
inline uint sum_add(uint a, uint b) { return a + b; }
constant uint identity = 0u;
kernel void sum_tree(device const Element *input [[buffer(0)]],
                     device Element *output [[buffer(1)]],
                     constant uint &length [[buffer(2)]],
                     constant uint &parts [[buffer(3)]],
                     constant uint &base_stride [[buffer(4)]],
                     constant uint &input_stride [[buffer(5)]],
                     constant uint &results [[buffer(6)]],
                     uint group [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_threadgroup]]) {
  threadgroup Partial scratch[2u];
  const uint row = group / parts;
  const uint k = (group % parts) * 256u + lane * 4u;
#define leaf(at) ((at) < length ? sum_normalize(input[row * base_stride + (at) * input_stride]) : identity)
  scratch[lane] = sum_add(sum_add(leaf(k + 0u), leaf(k + 1u)), sum_add(leaf(k + 2u), leaf(k + 3u)));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = 1u; stride < 2u; stride *= 2u) {
    if (lane % (2u * stride) == 0u)
      scratch[lane] = sum_add(scratch[lane], scratch[lane + stride]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (lane == 0u) output[group] = sum_element(scratch[0]);
}
*)
(* @assert:shader:entrypoint
sum_tree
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
using Element = float;
using Partial = float;
inline float sum_normalize(float v) {
  uint bits = as_type<uint>(v);
  return as_type<float>((bits & 0x7fffffffu) < 0x00800000u ? 0u : bits);
}
inline float sum_element(float v) { return v; }
inline float sum_add(float a, float b) { return sum_normalize(a + b); }
constant float identity = 0.0f;
kernel void sum_tree(device const Element *input [[buffer(0)]],
                     device Element *output [[buffer(1)]],
                     constant uint &length [[buffer(2)]],
                     constant uint &parts [[buffer(3)]],
                     constant uint &base_stride [[buffer(4)]],
                     constant uint &input_stride [[buffer(5)]],
                     constant uint &results [[buffer(6)]],
                     uint row [[thread_position_in_grid]]) {
  if (row >= results)
    return;
  device const Element *from = input + row * 3u;
#define leaf(at) sum_normalize(from[(at) * 1u])
  const uint k = 0u;
  Partial x = sum_add(sum_add(leaf(k + 0u), leaf(k + 1u)), leaf(k + 2u));
  output[row] = sum_element(x);
}
*)
(* @assert:shader:entrypoint
sum_tree
*)
sum(a, axis=1)

