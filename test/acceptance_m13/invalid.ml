(* @case forward-reference *)
(* @test
version: 1
input: source
runs:
  - name: cpu
    pipeline: program-f32-cpu
    profile: f32-composed-materialized-v1
    arguments:
      - name: a
        dtype: f32
        shape: [2,3]
        values: [1,2,3,4,5,6]
  - name: metal
    pipeline: program-f32-optimized-metal
    profile: f32-composed-materialized-v1
    arguments:
      - name: a
        dtype: f32
        shape: [2,3]
        values: [1,2,3,4,5,6]
  - name: tiled-metal
    pipeline: program-f32-tiled-optimized-metal
    profile: f32-composed-materialized-v1
    arguments:
      - name: a
        dtype: f32
        shape: [2,3]
        values: [1,2,3,4,5,6]
*)
(* @assert:cpu:error
stage: frontend
message: "unknown value"
*)
(* @assert:metal:error
stage: frontend
message: "unknown value"
*)
(* @assert:tiled-metal:error
stage: frontend
message: "unknown value"
*)
let y=y in y

(* @case unknown *)
(* @test
version: 1
input: source
runs:
  - name: cpu
    pipeline: program-f32-cpu
    profile: f32-composed-materialized-v1
    arguments:
      - name: a
        dtype: f32
        shape: [2,3]
        values: [1,2,3,4,5,6]
  - name: metal
    pipeline: program-f32-optimized-metal
    profile: f32-composed-materialized-v1
    arguments:
      - name: a
        dtype: f32
        shape: [2,3]
        values: [1,2,3,4,5,6]
  - name: tiled-metal
    pipeline: program-f32-tiled-optimized-metal
    profile: f32-composed-materialized-v1
    arguments:
      - name: a
        dtype: f32
        shape: [2,3]
        values: [1,2,3,4,5,6]
*)
(* @assert:cpu:error
stage: frontend
message: "unknown value"
*)
(* @assert:metal:error
stage: frontend
message: "unknown value"
*)
(* @assert:tiled-metal:error
stage: frontend
message: "unknown value"
*)
sum(z)

(* @case negative-axis *)
(* @test
version: 1
input: source
runs:
  - name: cpu
    pipeline: program-f32-cpu
    profile: f32-composed-materialized-v1
    arguments:
      - name: a
        dtype: f32
        shape: [2,3]
        values: [1,2,3,4,5,6]
  - name: metal
    pipeline: program-f32-optimized-metal
    profile: f32-composed-materialized-v1
    arguments:
      - name: a
        dtype: f32
        shape: [2,3]
        values: [1,2,3,4,5,6]
  - name: tiled-metal
    pipeline: program-f32-tiled-optimized-metal
    profile: f32-composed-materialized-v1
    arguments:
      - name: a
        dtype: f32
        shape: [2,3]
        values: [1,2,3,4,5,6]
*)
(* @assert:cpu:error
stage: frontend
message: "outside input rank"
*)
(* @assert:metal:error
stage: frontend
message: "outside input rank"
*)
(* @assert:tiled-metal:error
stage: frontend
message: "outside input rank"
*)
sum(a,axis=-1)

(* @case axis-rank *)
(* @test
version: 1
input: source
runs:
  - name: cpu
    pipeline: program-f32-cpu
    profile: f32-composed-materialized-v1
    arguments:
      - name: a
        dtype: f32
        shape: [2,3]
        values: [1,2,3,4,5,6]
  - name: metal
    pipeline: program-f32-optimized-metal
    profile: f32-composed-materialized-v1
    arguments:
      - name: a
        dtype: f32
        shape: [2,3]
        values: [1,2,3,4,5,6]
  - name: tiled-metal
    pipeline: program-f32-tiled-optimized-metal
    profile: f32-composed-materialized-v1
    arguments:
      - name: a
        dtype: f32
        shape: [2,3]
        values: [1,2,3,4,5,6]
*)
(* @assert:cpu:error
stage: frontend
message: "outside input rank"
*)
(* @assert:metal:error
stage: frontend
message: "outside input rank"
*)
(* @assert:tiled-metal:error
stage: frontend
message: "outside input rank"
*)
sum(a,axis=2)

(* @case scalar-sum *)
(* @test
version: 1
input: source
runs:
  - name: cpu
    pipeline: program-f32-cpu
    profile: f32-composed-materialized-v1
    arguments:
      - name: a
        dtype: f32
        shape: [2,3]
        values: [1,2,3,4,5,6]
  - name: metal
    pipeline: program-f32-optimized-metal
    profile: f32-composed-materialized-v1
    arguments:
      - name: a
        dtype: f32
        shape: [2,3]
        values: [1,2,3,4,5,6]
  - name: tiled-metal
    pipeline: program-f32-tiled-optimized-metal
    profile: f32-composed-materialized-v1
    arguments:
      - name: a
        dtype: f32
        shape: [2,3]
        values: [1,2,3,4,5,6]
*)
(* @assert:cpu:error
stage: frontend
message: "input rank"
*)
(* @assert:metal:error
stage: frontend
message: "input rank"
*)
(* @assert:tiled-metal:error
stage: frontend
message: "input rank"
*)
sum(sum(a))

(* @case matmul-rank *)
(* @test
version: 1
input: source
runs:
  - name: cpu
    pipeline: program-f32-cpu
    profile: f32-composed-materialized-v1
    arguments:
      - name: a
        dtype: f32
        shape: [2,3]
        values: [1,2,3,4,5,6]
  - name: metal
    pipeline: program-f32-optimized-metal
    profile: f32-composed-materialized-v1
    arguments:
      - name: a
        dtype: f32
        shape: [2,3]
        values: [1,2,3,4,5,6]
  - name: tiled-metal
    pipeline: program-f32-tiled-optimized-metal
    profile: f32-composed-materialized-v1
    arguments:
      - name: a
        dtype: f32
        shape: [2,3]
        values: [1,2,3,4,5,6]
*)
(* @assert:cpu:error
stage: frontend
message: "input rank"
*)
(* @assert:metal:error
stage: frontend
message: "input rank"
*)
(* @assert:tiled-metal:error
stage: frontend
message: "input rank"
*)
matmul(sum(a),a)

(* @case broadcast *)
(* @test
version: 1
input: source
runs:
  - name: cpu
    pipeline: program-f32-cpu
    profile: f32-composed-materialized-v1
    arguments:
      - name: a
        dtype: f32
        shape: [2,3]
        values: [1,2,3,4,5,6]
  - name: metal
    pipeline: program-f32-optimized-metal
    profile: f32-composed-materialized-v1
    arguments:
      - name: a
        dtype: f32
        shape: [2,3]
        values: [1,2,3,4,5,6]
  - name: tiled-metal
    pipeline: program-f32-tiled-optimized-metal
    profile: f32-composed-materialized-v1
    arguments:
      - name: a
        dtype: f32
        shape: [2,3]
        values: [1,2,3,4,5,6]
*)
(* @assert:cpu:error
stage: frontend
message: "broadcast"
*)
(* @assert:metal:error
stage: frontend
message: "broadcast"
*)
(* @assert:tiled-metal:error
stage: frontend
message: "broadcast"
*)
sum(a,axis=1)+a

(* @case missing-in *)
(* @test
version: 1
input: source
runs:
  - name: cpu
    pipeline: program-f32-cpu
    profile: f32-composed-materialized-v1
    arguments:
      - name: a
        dtype: f32
        shape: [2,3]
        values: [1,2,3,4,5,6]
  - name: metal
    pipeline: program-f32-optimized-metal
    profile: f32-composed-materialized-v1
    arguments:
      - name: a
        dtype: f32
        shape: [2,3]
        values: [1,2,3,4,5,6]
  - name: tiled-metal
    pipeline: program-f32-tiled-optimized-metal
    profile: f32-composed-materialized-v1
    arguments:
      - name: a
        dtype: f32
        shape: [2,3]
        values: [1,2,3,4,5,6]
*)
(* @assert:cpu:error
stage: frontend
message: "expected in"
*)
(* @assert:metal:error
stage: frontend
message: "expected in"
*)
(* @assert:tiled-metal:error
stage: frontend
message: "expected in"
*)
let y=a y

(* @case trailing *)
(* @test
version: 1
input: source
runs:
  - name: cpu
    pipeline: program-f32-cpu
    profile: f32-composed-materialized-v1
    arguments:
      - name: a
        dtype: f32
        shape: [2,3]
        values: [1,2,3,4,5,6]
  - name: metal
    pipeline: program-f32-optimized-metal
    profile: f32-composed-materialized-v1
    arguments:
      - name: a
        dtype: f32
        shape: [2,3]
        values: [1,2,3,4,5,6]
  - name: tiled-metal
    pipeline: program-f32-tiled-optimized-metal
    profile: f32-composed-materialized-v1
    arguments:
      - name: a
        dtype: f32
        shape: [2,3]
        values: [1,2,3,4,5,6]
*)
(* @assert:cpu:error
stage: frontend
message: "trailing syntax"
*)
(* @assert:metal:error
stage: frontend
message: "trailing syntax"
*)
(* @assert:tiled-metal:error
stage: frontend
message: "trailing syntax"
*)
a garbage

(* @case unsupported-layout *)
(* @test
version: 1
input: source
runs:
  - name: cpu
    pipeline: program-f32-cpu
    profile: f32-composed-materialized-v1
    arguments:
      - name: a
        dtype: f32
        shape: [2,3]
        values: [1,2,3,4,5,6]
  - name: metal
    pipeline: program-f32-optimized-metal
    profile: f32-composed-materialized-v1
    arguments:
      - name: a
        dtype: f32
        shape: [2,3]
        values: [1,2,3,4,5,6]
  - name: tiled-metal
    pipeline: program-f32-tiled-optimized-metal
    profile: f32-composed-materialized-v1
    arguments:
      - name: a
        dtype: f32
        shape: [2,3]
        values: [1,2,3,4,5,6]
*)
(* @assert:cpu:error
stage: frontend
message: "expected )"
*)
(* @assert:metal:error
stage: frontend
message: "expected )"
*)
(* @assert:tiled-metal:error
stage: frontend
message: "expected )"
*)
matmul(a,a,transpose=true)
