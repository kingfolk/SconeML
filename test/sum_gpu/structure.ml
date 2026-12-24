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
CHECK: threadgroup Partial scratch[2u]
CHECK: (at) < length ?
CHECK: scratch[lane] = sum_add(sum_add(leaf(k + 0u), leaf(k + 1u)), sum_add(leaf(k + 2u), leaf(k + 3u)))
CHECK: threadgroup_barrier(mem_flags::mem_threadgroup)
CHECK: stride *= 2u
CHECK: scratch[lane] = sum_add(scratch[lane], scratch[lane + stride])
CHECK: threadgroup_barrier(mem_flags::mem_threadgroup)
CHECK: output[group] = sum_element(scratch[0])
*)
sum(a, axis=1)
