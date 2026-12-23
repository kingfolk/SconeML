(* @case output-overflow *)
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
        shape: [65536, 0]
        values: []
      - name: b
        dtype: f32
        shape: [0, 65536]
        values: []
  - name: metal
    pipeline: matmul-f32-tiled-metal
    profile: f32-matmul-korder-ftz
    arguments:
      - name: a
        dtype: f32
        shape: [65536, 0]
        values: []
      - name: b
        dtype: f32
        shape: [0, 65536]
        values: []
*)
(* @assert:cpu:error
stage: frontend
message: "supported range"
*)
(* @assert:metal:error
stage: frontend
message: "supported range"
*)
matmul(a,b)

(* @case hidden-invalid-extent *)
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
        shape: [0, 4294967296]
        values: []
      - name: b
        dtype: f32
        shape: [4294967296, 0]
        values: []
  - name: metal
    pipeline: matmul-f32-tiled-metal
    profile: f32-matmul-korder-ftz
    arguments:
      - name: a
        dtype: f32
        shape: [0, 4294967296]
        values: []
      - name: b
        dtype: f32
        shape: [4294967296, 0]
        values: []
*)
(* @assert:cpu:error
stage: frontend
message: "nonnegative u32"
*)
(* @assert:metal:error
stage: frontend
message: "nonnegative u32"
*)
matmul(a,b)

(* @case rank-nine-empty *)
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
        shape: [0, 1, 1, 1, 1, 1, 1, 1, 1]
        values: []
      - name: b
        dtype: f32
        shape: [1, 1]
        values: []
  - name: metal
    pipeline: matmul-f32-tiled-metal
    profile: f32-matmul-korder-ftz
    arguments:
      - name: a
        dtype: f32
        shape: [0, 1, 1, 1, 1, 1, 1, 1, 1]
        values: []
      - name: b
        dtype: f32
        shape: [1, 1]
        values: []
*)
(* @assert:cpu:error
stage: frontend
message: "input rank"
*)
(* @assert:metal:error
stage: frontend
message: "input rank"
*)
matmul(a,b)
