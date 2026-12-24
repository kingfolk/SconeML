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
[4, 9, 16]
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
let ts = [1, 2, 3] in ts * ts + 2 * ts + 1
