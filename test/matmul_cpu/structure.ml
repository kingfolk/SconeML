(* @test
version: 1
input: source
runs:
  - name: ir
    pipeline: matmul-f32-ir
    profile: f32-matmul-korder-ftz
    arguments:
      - name: a
        dtype: f32
        shape: [1,2]
        values: [1,2]
      - name: b
        dtype: f32
        shape: [2,1]
        values: [3,4]
*)
(* @assert:ir:ir-check
CHECK: sconeml.float_profile = "f32-matmul-korder-ftz"
CHECK: linalg.fill
CHECK: iterator_types = ["parallel", "parallel", "reduction"]
CHECK: arith.mulf
CHECK: arith.addf
*)
matmul(a,b)
