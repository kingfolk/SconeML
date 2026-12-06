(* @test
version: 1
input: source
runs:
  - name: cpu
    pipeline: matmul-f32-cpu
    profile: f32-matmul-korder-ftz
    arguments:
      - name: a
        dtype: f32
        shape: [2,3]
        values: [1,2,3,4,5,6]
      - name: b
        dtype: f32
        shape: [3,2]
        values: [1,2,3,4,5,6]
  - name: tiled
    pipeline: matmul-f32-tiled-metal
    profile: f32-matmul-korder-ftz
    threads-per-group: 256
    arguments:
      - name: a
        dtype: f32
        shape: [2,3]
        values: [1,2,3,4,5,6]
      - name: b
        dtype: f32
        shape: [3,2]
        values: [1,2,3,4,5,6]
*)
(* @assert:cpu:result
[22,28,49,64]
*)
(* @assert:cpu:shape
[2,2]
*)
(* @assert:tiled:result
[22,28,49,64]
*)
(* @assert:tiled:shape
[2,2]
*)
matmul(a,b)
