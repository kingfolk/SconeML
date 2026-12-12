# Explicit 16x16 tiled f32 matmul

M10 introduces a checked 16x16-thread Metal variant of M7's rank-2 row-major
f32 matmul. Baseline remains available and is the default. The numerical profile
is still `f32-matmul-korder-ftz`; tiling changes data reuse, not the recurrence.
This is not a fast-math, SIMD-matrix or FMA profile.

## Shader and launch contract

`exportMatmulMetal(plan, MatmulKernel::Tiled16)` returns owning canonical source,
entrypoint `matmul_tiled16`, unchanged f32 argument layout/profile and an explicit
kernel tag. Canonical validation reconstructs the selected variant, rejecting
altered source, entrypoint, layout or a mismatched tag. Both variants use the
same arithmetic helper text; the baseline's complete source remains unchanged.

`planMatmulTiled` is a device-free preflight for a fixed 16x16 group (256 total
threads), ceil(N/16) x ceil(M/16) groups, and ceil(K/16) inner blocks. It checks
shape/count metadata, u32 padded coordinates, per-buffer bytes, total threads,
per-axis thread limits and 2048 declared shared bytes. All coordinate checks
avoid extent+15 and final base+16 overflow. Empty output/K=0 needs no device
resources; shapes and requested thread configuration are still validated.

`MetalLaunchOptions::threadsPerThreadgroup` accepts only 0 or 256 for tiled
execution; both mean the same 16x16 geometry. Baseline keeps its variable 1-D
widths. `validateMatmulMetal` returns count, byte count, total threads and total
groups; tiled x/y geometry must come from `planMatmulTiled`, not a flat dispatch.

Each thread owns one output. It loads one element of A and B into two static
16x16 shared f32 arrays. A and B tails use separately guarded loads and +0
padding. Every thread, including invalid output lanes, participates in both
barriers per inner block. There is no early return before a barrier. Valid
outputs consume only min(16,K-base) real terms, in ascending-k order: no padded
extra multiply/add steps. The second barrier prevents the next tile's writes
from racing another lane's reads. Only valid output coordinates store results.

Input signed-FTZ normalization occurs before shared storage. Products retain M4
pre-round tininess and separate f32 rounding; every addition preserves M7's
positive-zero accumulator normalization. NaN payload/sign remain unspecified.

## M10-A validation and boundary

343 combinations around 1/15/16/17/31/32/33 verify launch metadata. Synthetic
limits exercise threads, axes, shared/buffer bytes, exact bounds and coordinates
near UINT32_MAX without fake host spans or allocating large buffers. A full
hand-authored shader golden at 17x19x23 checks load predicates, both barriers,
ascending recurrence and guarded stores; expected arithmetic helpers come from
the pre-existing M7 golden, not production export output.

On Apple platforms, `matmul_tile_compile --require-metal` compiles the canonical
shader with safe/precise options, creates a pipeline, checks hardware bounds and
observes compiled static shared memory. Ordinary runs explicitly skip this test
without Metal. This A layer does not claim tiled dispatch evidence: nonempty
execution is explicitly rejected until M10-B wires the 2-D runtime path.
