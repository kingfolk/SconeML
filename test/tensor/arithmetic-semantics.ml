(* @case identity *)
(* @test
version: 1
input: source
runs:
  - name: cpu
    pipeline: tensor-cpu
  - name: kernel
    pipeline: tensor-gpu-ir
  - name: shader
    pipeline: tensor-msl
  - name: metal
    pipeline: tensor-metal
    threads-per-group: 4
*)
(* @assert:cpu:result
[1]
*)
(* @assert:kernel:ir-check
CHECK: scf.if
CHECK: %[[E:.*]] = memref.load
CHECK-NEXT: memref.store %[[E]]
*)
(* @assert:shader:text-check
CHECK: const uint v1 = a0[v0];
CHECK-NEXT: a1[v0] = v1;
*)
(* @assert:metal:compare
cpu
*)
let xs = [1] in xs

(* @case negative *)
(* @test
version: 1
input: source
runs:
  - name: cpu
    pipeline: tensor-cpu
  - name: kernel
    pipeline: tensor-gpu-ir
  - name: shader
    pipeline: tensor-msl
  - name: metal
    pipeline: tensor-metal
*)
(* @assert:cpu:result
[10, -2, -11, -23]
*)
(* @assert:kernel:ir-check
CHECK: gpu.func @tensor_map
CHECK: scf.if
CHECK: memref.load
CHECK: memref.store
CHECK-NOT: letalg.tensor_map
*)
(* @assert:kernel:source-unchanged
true
*)
(* @assert:shader:text-check
CHECK: kernel void compute_kernel
CHECK: const uint
CHECK: a1[v0] =
*)
(* @assert:shader:source-unchanged
true
*)
(* @assert:cpu:ir-check
CHECK: llvm.func @tensor_literal
*)
(* @assert:metal:text-check
CHECK: kernel void compute_kernel
CHECK: constant uint *arguments
CHECK: thread_position_in_grid
CHECK: const uint v0 = global_id.x;
CHECK: if ((v0 < arguments[2])) {
*)
(* @assert:metal:compare
cpu
*)
let xs = [0, 4, 7, 11] in 10 - xs * 3

(* @case overflow *)
(* @test
version: 1
input: source
runs:
  - name: cpu
    pipeline: tensor-cpu
  - name: kernel
    pipeline: tensor-gpu-ir
  - name: shader
    pipeline: tensor-msl
  - name: metal
    pipeline: tensor-metal
*)
(* @assert:cpu:result
[-1794967296, 1]
*)
(* @assert:kernel:ir-check
CHECK: gpu.func @tensor_map
CHECK: scf.if
CHECK: memref.load
CHECK: memref.store
CHECK-NOT: letalg.tensor_map
*)
(* @assert:kernel:source-unchanged
true
*)
(* @assert:shader:text-check
CHECK: kernel void compute_kernel
CHECK: const uint
CHECK: a1[v0] =
*)
(* @assert:shader:source-unchanged
true
*)
(* @assert:cpu:ir-check
CHECK: llvm.func @tensor_literal
*)
(* @assert:metal:text-check
CHECK: kernel void compute_kernel
CHECK: constant uint *arguments
CHECK: thread_position_in_grid
CHECK: const uint v0 = global_id.x;
CHECK: if ((v0 < arguments[2])) {
*)
(* @assert:metal:compare
cpu
*)
let xs = [50000, 1] in xs * xs
