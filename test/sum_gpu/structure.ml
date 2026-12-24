(* @test
version: 1
input: source
runs:
  - name: ir
    pipeline: sum-i32-msl
    arguments:
      - name: a
        values: [1,2,3,4,5,6,7,8,9,10]
        shape: [2,5]
*)
(* @assert:ir:text-check
CHECK: threadgroup uint a2[2]
CHECK: < arguments[3]) ? a0[
CHECK: a2[local_index] =
CHECK: threadgroup_barrier(mem_flags::mem_threadgroup)
CHECK: k_rem(local_index, 2u) == 0u
CHECK: = a2[(local_index + 1u)]
CHECK: a2[local_index] =
CHECK: threadgroup_barrier(mem_flags::mem_threadgroup)
CHECK: a1[group_id.x] =
*)
sum(a, axis=1)
