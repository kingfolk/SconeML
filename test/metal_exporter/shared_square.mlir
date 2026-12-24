// @test
// version: 1
// input: mlir
// runs:
//   - name: shader
//     pipeline: tensor-msl
//   - name: compile
//     pipeline: metal-compile
// @end
// @assert:shader:text-equal
// #include <metal_stdlib>
// using namespace metal;
// #pragma STDC FP_CONTRACT OFF
// kernel void compute_kernel(
//     device const uint *a0 [[buffer(0)]],
//     device uint *a1 [[buffer(1)]],
//     constant uint *arguments [[buffer(2)]],
//     uint3 global_id [[thread_position_in_grid]],
//     uint3 local_id [[thread_position_in_threadgroup]],
//     uint3 group_id [[threadgroup_position_in_grid]],
//     uint3 group_count [[threadgroups_per_grid]],
//     uint local_index [[thread_index_in_threadgroup]]) {
//   const uint v0 = global_id.x;
//   if ((v0 < arguments[2])) {
//     const uint v1 = a0[v0];
//     const uint v2 = (v1 * v1);
//     const uint v3 = (v2 + v2);
//     a1[v0] = v3;
//   }
// }
// @end
// @assert:shader:source-unchanged
// true
// @end
// @assert:shader:entrypoint
// compute_kernel
// @end
// @assert:compile:success
// true
// @end
module {
  gpu.module @kernels {
    gpu.func @tensor_map(%input: memref<?xi32, #gpu.address_space<global>>,
                         %output: memref<?xi32, #gpu.address_space<global>>,
                         %count: i32) kernel {
      %block = gpu.block_id x
      %width = gpu.block_dim x
      %thread = gpu.thread_id x
      %base = arith.muli %block, %width : index
      %index = arith.addi %base, %thread : index
      %size = arith.index_castui %count : i32 to index
      %in_bounds = arith.cmpi ult, %index, %size : index
      scf.if %in_bounds {
        %x = memref.load %input[%index] : memref<?xi32, #gpu.address_space<global>>
        %square = arith.muli %x, %x : i32
        %twice = arith.addi %square, %square : i32
        memref.store %twice, %output[%index] : memref<?xi32, #gpu.address_space<global>>
      }
      gpu.return
    }
  }
}
