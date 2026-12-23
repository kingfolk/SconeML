(* @case unknown *)
(* @test
version: 1
input: source
runs:
  - name: metal
    pipeline: matmul-f32-metal
    profile: f32-matmul-korder-ftz
    arguments:
      - name: a
        dtype: f32
        shape: [0, 2]
        values: []
      - name: b
        dtype: f32
        shape: [2, 3]
        values: [0x00000000, 0x3f800000, 0x40000000, 0x40400000, 0x40800000, 0x40a00000]
*)
(* @assert:metal:error
stage: frontend
message: "unknown matmul operand"
*)
matmul(a,c)

(* @case nested *)
(* @test
version: 1
input: source
runs:
  - name: metal
    pipeline: matmul-f32-metal
    profile: f32-matmul-korder-ftz
    arguments:
      - name: a
        dtype: f32
        shape: [0, 2]
        values: []
      - name: b
        dtype: f32
        shape: [2, 3]
        values: [0x00000000, 0x3f800000, 0x40000000, 0x40400000, 0x40800000, 0x40a00000]
*)
(* @assert:metal:error
stage: frontend
message: "requires matmul(name, name)"
*)
matmul(a * a,b)

(* @case transpose *)
(* @test
version: 1
input: source
runs:
  - name: metal
    pipeline: matmul-f32-metal
    profile: f32-matmul-korder-ftz
    arguments:
      - name: a
        dtype: f32
        shape: [0, 2]
        values: []
      - name: b
        dtype: f32
        shape: [2, 3]
        values: [0x00000000, 0x3f800000, 0x40000000, 0x40400000, 0x40800000, 0x40a00000]
*)
(* @assert:metal:error
stage: frontend
message: "requires matmul(name, name)"
*)
matmul(a,b, transpose=true)

(* @case trailing *)
(* @test
version: 1
input: source
runs:
  - name: metal
    pipeline: matmul-f32-metal
    profile: f32-matmul-korder-ftz
    arguments:
      - name: a
        dtype: f32
        shape: [0, 2]
        values: []
      - name: b
        dtype: f32
        shape: [2, 3]
        values: [0x00000000, 0x3f800000, 0x40000000, 0x40400000, 0x40800000, 0x40a00000]
*)
(* @assert:metal:error
stage: frontend
message: "requires matmul(name, name)"
*)
matmul(a,b) + a

(* @case duplicate-operands *)
(* @test
version: 1
input: source
runs:
  - name: metal
    pipeline: matmul-f32-metal
    profile: f32-matmul-korder-ftz
    arguments:
      - name: a
        dtype: f32
        shape: [0, 2]
        values: []
      - name: b
        dtype: f32
        shape: [2, 3]
        values: [0x00000000, 0x3f800000, 0x40000000, 0x40400000, 0x40800000, 0x40a00000]
*)
(* @assert:metal:error
stage: frontend
message: "two distinct operand"
*)
matmul(a,a)

(* @case missing-binding *)
(* @test
version: 1
input: source
runs:
  - name: metal
    pipeline: matmul-f32-metal
    profile: f32-matmul-korder-ftz
    arguments:
      - name: a
        dtype: f32
        shape: [0, 2]
        values: []
*)
(* @assert:metal:error
stage: frontend
message: "exactly two argument"
*)
matmul(a,b)

(* @case duplicate-binding *)
(* @test
version: 1
input: source
runs:
  - name: metal
    pipeline: matmul-f32-metal
    profile: f32-matmul-korder-ftz
    arguments:
      - name: a
        dtype: f32
        shape: [0, 2]
        values: []
      - name: a
        dtype: f32
        shape: [0, 2]
        values: []
*)
(* @assert:metal:error
stage: frontend
message: "duplicate matmul argument"
*)
matmul(a,b)

(* @case rank *)
(* @test
version: 1
input: source
runs:
  - name: metal
    pipeline: matmul-f32-metal
    profile: f32-matmul-korder-ftz
    arguments:
      - name: a
        dtype: f32
        shape: [0]
        values: []
      - name: b
        dtype: f32
        shape: [2, 3]
        values: [0x00000000, 0x3f800000, 0x40000000, 0x40400000, 0x40800000, 0x40a00000]
*)
(* @assert:metal:error
stage: frontend
message: "input rank must be between 2 and 8"
*)
matmul(a,b)

(* @case storage *)
(* @test
version: 1
input: source
runs:
  - name: metal
    pipeline: matmul-f32-metal
    profile: f32-matmul-korder-ftz
    arguments:
      - name: a
        dtype: f32
        shape: [0, 2]
        values: [0x00000000]
      - name: b
        dtype: f32
        shape: [2, 3]
        values: [0x00000000, 0x3f800000, 0x40000000, 0x40400000, 0x40800000, 0x40a00000]
*)
(* @assert:metal:error
stage: frontend
message: "storage count"
*)
matmul(a,b)

(* @case contracting *)
(* @test
version: 1
input: source
runs:
  - name: metal
    pipeline: matmul-f32-metal
    profile: f32-matmul-korder-ftz
    arguments:
      - name: a
        dtype: f32
        shape: [0, 2]
        values: []
      - name: b
        dtype: f32
        shape: [3, 2]
        values: [0x00000000, 0x3f800000, 0x40000000, 0x40400000, 0x40800000, 0x40a00000]
*)
(* @assert:metal:error
stage: frontend
message: "contracting dimensions"
*)
matmul(a,b)
