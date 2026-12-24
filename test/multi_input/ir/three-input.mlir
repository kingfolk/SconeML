// @test
// version: 1
// input: mlir
// runs:
//   - name: effects
//     pipeline: tensor-effects
//   - name: cpu
//     pipeline: tensor-scf
//   - name: kernel
//     pipeline: tensor-gpu-ir
//   - name: shader
//     pipeline: tensor-msl
// @end
// @assert:effects:effects
// map 0:
//   read operand 0
//   read operand 1
//   read operand 2
//   write operand 3
// @end
// @assert:cpu:ir-check
// CHECK: scf.for
// CHECK: %[[A:.*]] = memref.load
// CHECK-NEXT: %[[B:.*]] = memref.load
// CHECK-NEXT: %[[C:.*]] = memref.load
// CHECK-NEXT: %[[P:.*]] = arith.muli %[[A]], %[[B]] : i32
// CHECK-NEXT: %[[S:.*]] = arith.addi %[[P]], %[[C]] : i32
// CHECK-NEXT: memref.store %[[S]]
// @end
// @assert:kernel:ir-check
// CHECK: %[[A:.*]] = memref.load
// CHECK-NEXT: %[[B:.*]] = memref.load
// CHECK-NEXT: %[[C:.*]] = memref.load
// CHECK-NEXT: %[[P:.*]] = arith.muli %[[A]], %[[B]] : i32
// CHECK-NEXT: %[[S:.*]] = arith.addi %[[P]], %[[C]] : i32
// CHECK-NEXT: memref.store %[[S]]
// @end
// @assert:shader:text-equal
// #include <metal_stdlib>
// using namespace metal;
// #pragma STDC FP_CONTRACT OFF
// kernel void compute_kernel(
//     device const uint *a0 [[buffer(0)]],
//     device const uint *a1 [[buffer(1)]],
//     device const uint *a2 [[buffer(2)]],
//     device uint *a3 [[buffer(3)]],
//     constant uint *arguments [[buffer(4)]],
//     uint3 global_id [[thread_position_in_grid]],
//     uint3 local_id [[thread_position_in_threadgroup]],
//     uint3 group_id [[threadgroup_position_in_grid]],
//     uint3 group_count [[threadgroups_per_grid]],
//     uint local_index [[thread_index_in_threadgroup]]) {
//   const uint v0 = global_id.x;
//   if ((v0 < arguments[4])) {
//     const uint v1 = a0[v0];
//     const uint v2 = a1[v0];
//     const uint v3 = a2[v0];
//     const uint v4 = (v1 * v2);
//     const uint v5 = (v4 + v3);
//     a3[v0] = v5;
//   }
// }
// @end
// @assert:shader:source-unchanged
// true
// @end
module {
  func.func @map_source(%a: memref<4xi32>, %b: memref<4xi32>, %c: memref<4xi32>, %out: memref<4xi32>) {
    "letalg.tensor_map"(%a, %b, %c, %out) ({
    ^bb0(%x: i32, %y: i32, %z: i32):
      %prod = arith.muli %x, %y : i32
      %sum = arith.addi %prod, %z : i32
      letalg.yield %sum : i32
    }) : (memref<4xi32>, memref<4xi32>, memref<4xi32>, memref<4xi32>) -> ()
    func.return
  }
}
