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
//     const uint v2 = (v1 + 2147483647u);
//     const uint v3 = (v2 * 2147483648u);
//     const uint v4 = (v3 - 4294967295u);
//     const uint v5 = (v4 + 0u);
//     a1[v0] = v5;
//   }
// }
// @end
// @assert:compile:success
// true
// @end
// @assert:shader:entrypoint
// compute_kernel
// @end
// @assert:shader:source-unchanged
// true
// @end
module {
  gpu.module @kernels {
    gpu.func @integer_bits(%input: memref<?xi32, #gpu.address_space<global>>,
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
        %neg = arith.constant -1 : i32
        %min = arith.constant -2147483648 : i32
        %max = arith.constant 2147483647 : i32
        %zero = arith.constant 0 : i32
        %sum = arith.addi %x, %max : i32
        %prod = arith.muli %sum, %min : i32
        %diff = arith.subi %prod, %neg : i32
        %result = arith.addi %diff, %zero : i32
        memref.store %result, %output[%index] : memref<?xi32, #gpu.address_space<global>>
      }
      gpu.return
    }
  }
}
