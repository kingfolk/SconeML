(* @case shape-2-3-2 *)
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
        shape: [2, 3]
        values: [0xc0400000, 0xc0000000, 0xbf800000, 0x00000000, 0x3f800000, 0x40000000]
      - name: b
        dtype: f32
        shape: [3, 2]
        values: [0xc0000000, 0xbf800000, 0x00000000, 0x3f800000, 0x40000000, 0xc0000000]
  - name: metal
    pipeline: matmul-f32-metal
    profile: f32-matmul-korder-ftz
    arguments:
      - name: a
        dtype: f32
        shape: [2, 3]
        values: [0xc0400000, 0xc0000000, 0xbf800000, 0x00000000, 0x3f800000, 0x40000000]
      - name: b
        dtype: f32
        shape: [3, 2]
        values: [0xc0000000, 0xbf800000, 0x00000000, 0x3f800000, 0x40000000, 0xc0000000]
*)
(* @assert:cpu:result
[0x40800000, 0x40400000, 0x40800000, 0xc0400000]
*)
(* @assert:cpu:shape
[2, 2]
*)
(* @assert:metal:result
[0x40800000, 0x40400000, 0x40800000, 0xc0400000]
*)
(* @assert:metal:shape
[2, 2]
*)
matmul(a,b)

(* @case shape-1-1-1 *)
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
        shape: [1, 1]
        values: [0xc0400000]
      - name: b
        dtype: f32
        shape: [1, 1]
        values: [0xc0000000]
  - name: metal
    pipeline: matmul-f32-metal
    profile: f32-matmul-korder-ftz
    arguments:
      - name: a
        dtype: f32
        shape: [1, 1]
        values: [0xc0400000]
      - name: b
        dtype: f32
        shape: [1, 1]
        values: [0xc0000000]
*)
(* @assert:cpu:result
[0x40c00000]
*)
(* @assert:cpu:shape
[1, 1]
*)
(* @assert:metal:result
[0x40c00000]
*)
(* @assert:metal:shape
[1, 1]
*)
matmul(a,b)

(* @case shape-3-2-5 *)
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
        shape: [3, 2]
        values: [0xc0400000, 0xc0000000, 0xbf800000, 0x00000000, 0x3f800000, 0x40000000]
      - name: b
        dtype: f32
        shape: [2, 5]
        values: [0xc0000000, 0xbf800000, 0x00000000, 0x3f800000, 0x40000000, 0xc0000000, 0xbf800000, 0x00000000, 0x3f800000, 0x40000000]
  - name: metal
    pipeline: matmul-f32-metal
    profile: f32-matmul-korder-ftz
    arguments:
      - name: a
        dtype: f32
        shape: [3, 2]
        values: [0xc0400000, 0xc0000000, 0xbf800000, 0x00000000, 0x3f800000, 0x40000000]
      - name: b
        dtype: f32
        shape: [2, 5]
        values: [0xc0000000, 0xbf800000, 0x00000000, 0x3f800000, 0x40000000, 0xc0000000, 0xbf800000, 0x00000000, 0x3f800000, 0x40000000]
*)
(* @assert:cpu:result
[0x41200000, 0x40a00000, 0x00000000, 0xc0a00000, 0xc1200000, 0x40000000, 0x3f800000, 0x00000000, 0xbf800000, 0xc0000000, 0xc0c00000, 0xc0400000, 0x00000000, 0x40400000, 0x40c00000]
*)
(* @assert:cpu:shape
[3, 5]
*)
(* @assert:metal:result
[0x41200000, 0x40a00000, 0x00000000, 0xc0a00000, 0xc1200000, 0x40000000, 0x3f800000, 0x00000000, 0xbf800000, 0xc0000000, 0xc0c00000, 0xc0400000, 0x00000000, 0x40400000, 0x40c00000]
*)
(* @assert:metal:shape
[3, 5]
*)
matmul(a,b)

(* @case shape-0-2-3 *)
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
        shape: [0, 2]
        values: []
      - name: b
        dtype: f32
        shape: [2, 3]
        values: [0xc0000000, 0xbf800000, 0x00000000, 0x3f800000, 0x40000000, 0xc0000000]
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
        values: [0xc0000000, 0xbf800000, 0x00000000, 0x3f800000, 0x40000000, 0xc0000000]
*)
(* @assert:cpu:result
[]
*)
(* @assert:cpu:shape
[0, 3]
*)
(* @assert:metal:result
[]
*)
(* @assert:metal:shape
[0, 3]
*)
matmul(a,b)

(* @case shape-2-0-3 *)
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
        shape: [2, 0]
        values: []
      - name: b
        dtype: f32
        shape: [0, 3]
        values: []
  - name: metal
    pipeline: matmul-f32-metal
    profile: f32-matmul-korder-ftz
    arguments:
      - name: a
        dtype: f32
        shape: [2, 0]
        values: []
      - name: b
        dtype: f32
        shape: [0, 3]
        values: []
*)
(* @assert:cpu:result
[0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000]
*)
(* @assert:cpu:shape
[2, 3]
*)
(* @assert:metal:result
[0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000]
*)
(* @assert:metal:shape
[2, 3]
*)
matmul(a,b)

(* @case shape-2-3-0 *)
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
        shape: [2, 3]
        values: [0xc0400000, 0xc0000000, 0xbf800000, 0x00000000, 0x3f800000, 0x40000000]
      - name: b
        dtype: f32
        shape: [3, 0]
        values: []
  - name: metal
    pipeline: matmul-f32-metal
    profile: f32-matmul-korder-ftz
    arguments:
      - name: a
        dtype: f32
        shape: [2, 3]
        values: [0xc0400000, 0xc0000000, 0xbf800000, 0x00000000, 0x3f800000, 0x40000000]
      - name: b
        dtype: f32
        shape: [3, 0]
        values: []
*)
(* @assert:cpu:result
[]
*)
(* @assert:cpu:shape
[2, 0]
*)
(* @assert:metal:result
[]
*)
(* @assert:metal:shape
[2, 0]
*)
matmul(a,b)

(* @case shape-0-0-0 *)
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
        shape: [0, 0]
        values: []
      - name: b
        dtype: f32
        shape: [0, 0]
        values: []
  - name: metal
    pipeline: matmul-f32-metal
    profile: f32-matmul-korder-ftz
    arguments:
      - name: a
        dtype: f32
        shape: [0, 0]
        values: []
      - name: b
        dtype: f32
        shape: [0, 0]
        values: []
*)
(* @assert:cpu:result
[]
*)
(* @assert:cpu:shape
[0, 0]
*)
(* @assert:metal:result
[]
*)
(* @assert:metal:shape
[0, 0]
*)
matmul(a,b)

(* @case binding-order *)
(* @test
version: 1
input: source
runs:
  - name: cpu
    pipeline: matmul-f32-cpu
    profile: f32-matmul-korder-ftz
    arguments:
      - name: b
        dtype: f32
        shape: [3, 2]
        values: [0x3f800000, 0x40000000, 0x40400000, 0x40800000, 0x40a00000, 0x40c00000]
      - name: a
        dtype: f32
        shape: [2, 3]
        values: [0x3f800000, 0x40000000, 0x40400000, 0x40800000, 0x40a00000, 0x40c00000]
  - name: metal
    pipeline: matmul-f32-metal
    profile: f32-matmul-korder-ftz
    arguments:
      - name: b
        dtype: f32
        shape: [3, 2]
        values: [0x3f800000, 0x40000000, 0x40400000, 0x40800000, 0x40a00000, 0x40c00000]
      - name: a
        dtype: f32
        shape: [2, 3]
        values: [0x3f800000, 0x40000000, 0x40400000, 0x40800000, 0x40a00000, 0x40c00000]
*)
(* @assert:cpu:result
[0x41b00000, 0x41e00000, 0x42440000, 0x42800000]
*)
(* @assert:cpu:shape
[2, 2]
*)
(* @assert:metal:result
[0x41b00000, 0x41e00000, 0x42440000, 0x42800000]
*)
(* @assert:metal:shape
[2, 2]
*)
matmul(a,b)

(* @case sequential-cancellation *)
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
        shape: [1, 4]
        values: [0x4b800000, 0x3f800000, 0x3f800000, 0xcb800000]
      - name: b
        dtype: f32
        shape: [4, 1]
        values: [0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000]
  - name: metal
    pipeline: matmul-f32-metal
    profile: f32-matmul-korder-ftz
    arguments:
      - name: a
        dtype: f32
        shape: [1, 4]
        values: [0x4b800000, 0x3f800000, 0x3f800000, 0xcb800000]
      - name: b
        dtype: f32
        shape: [4, 1]
        values: [0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000]
*)
(* @assert:cpu:result
[0x00000000]
*)
(* @assert:cpu:shape
[1, 1]
*)
(* @assert:metal:result
[0x00000000]
*)
(* @assert:metal:shape
[1, 1]
*)
matmul(a,b)

(* @case no-fma *)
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
        shape: [1, 2]
        values: [0xbf800000, 0x3f800001]
      - name: b
        dtype: f32
        shape: [2, 1]
        values: [0x3f800000, 0x3f7ffffe]
  - name: metal
    pipeline: matmul-f32-metal
    profile: f32-matmul-korder-ftz
    arguments:
      - name: a
        dtype: f32
        shape: [1, 2]
        values: [0xbf800000, 0x3f800001]
      - name: b
        dtype: f32
        shape: [2, 1]
        values: [0x3f800000, 0x3f7ffffe]
*)
(* @assert:cpu:result
[0x00000000]
*)
(* @assert:cpu:shape
[1, 1]
*)
(* @assert:metal:result
[0x00000000]
*)
(* @assert:metal:shape
[1, 1]
*)
matmul(a,b)

(* @case pre-round-tiny-product *)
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
        shape: [1, 1]
        values: [0x00800000]
      - name: b
        dtype: f32
        shape: [1, 1]
        values: [0x3f7fffff]
  - name: metal
    pipeline: matmul-f32-metal
    profile: f32-matmul-korder-ftz
    arguments:
      - name: a
        dtype: f32
        shape: [1, 1]
        values: [0x00800000]
      - name: b
        dtype: f32
        shape: [1, 1]
        values: [0x3f7fffff]
*)
(* @assert:cpu:result
[0x00000000]
*)
(* @assert:cpu:shape
[1, 1]
*)
(* @assert:metal:result
[0x00000000]
*)
(* @assert:metal:shape
[1, 1]
*)
matmul(a,b)

(* @case tiny-and-signed-zero *)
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
        shape: [1, 4]
        values: [0x00000001, 0x80000001, 0x80000000, 0x00000000]
      - name: b
        dtype: f32
        shape: [4, 1]
        values: [0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000]
  - name: metal
    pipeline: matmul-f32-metal
    profile: f32-matmul-korder-ftz
    arguments:
      - name: a
        dtype: f32
        shape: [1, 4]
        values: [0x00000001, 0x80000001, 0x80000000, 0x00000000]
      - name: b
        dtype: f32
        shape: [4, 1]
        values: [0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000]
*)
(* @assert:cpu:result
[0x00000000]
*)
(* @assert:cpu:shape
[1, 1]
*)
(* @assert:metal:result
[0x00000000]
*)
(* @assert:metal:shape
[1, 1]
*)
matmul(a,b)

(* @case exceptional *)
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
        shape: [1, 2]
        values: [0x7f800000, 0xff800000]
      - name: b
        dtype: f32
        shape: [2, 1]
        values: [0x3f800000, 0x3f800000]
  - name: metal
    pipeline: matmul-f32-metal
    profile: f32-matmul-korder-ftz
    arguments:
      - name: a
        dtype: f32
        shape: [1, 2]
        values: [0x7f800000, 0xff800000]
      - name: b
        dtype: f32
        shape: [2, 1]
        values: [0x3f800000, 0x3f800000]
*)
(* @assert:cpu:result
[0x7fc00000]
*)
(* @assert:cpu:shape
[1, 1]
*)
(* @assert:metal:result
[0x7fc00000]
*)
(* @assert:metal:shape
[1, 1]
*)
matmul(a,b)

(* @case overflow *)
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
        shape: [1, 2]
        values: [0x7f7fffff, 0x7f7fffff]
      - name: b
        dtype: f32
        shape: [2, 1]
        values: [0x40000000, 0x40000000]
  - name: metal
    pipeline: matmul-f32-metal
    profile: f32-matmul-korder-ftz
    arguments:
      - name: a
        dtype: f32
        shape: [1, 2]
        values: [0x7f7fffff, 0x7f7fffff]
      - name: b
        dtype: f32
        shape: [2, 1]
        values: [0x40000000, 0x40000000]
*)
(* @assert:cpu:result
[0x7f800000]
*)
(* @assert:cpu:shape
[1, 1]
*)
(* @assert:metal:result
[0x7f800000]
*)
(* @assert:metal:shape
[1, 1]
*)
matmul(a,b)
