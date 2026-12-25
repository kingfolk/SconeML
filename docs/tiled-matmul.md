# Explicit 16x16 tiled f32 matmul

`Tiled16` is a checked 16x16-thread Metal variant of the rank-2 row-major f32
[matmul](matmul-execution.md). Tensor programs choose [`Blocked`](blocked-matmul.md) by
themselves, which is [faster](blocked-matmul.md#measurements) for all but small matrices; the
functions for a single product use `Baseline` unless told otherwise. The numerical profile
is still `f32-matmul-korder-ftz`; tiling changes data reuse, not the recurrence.
This is not a fast-math, SIMD-matrix or FMA profile.

## Shader and launch contract

`exportMatmulMetal(plan, MatmulKernel::Tiled16)` returns owning canonical source,
entrypoint `compute_kernel` (`matmul_tiled16` until M42), unchanged f32 argument
layout/profile and an explicit kernel tag. Canonical validation reconstructs the
selected variant, rejecting altered source, entrypoint, layout or a mismatched tag.
Since M43 this kernel and the baseline are written in the [kernel
form](kernels.md#text-form-and-c-abi), and the tests
[prove](kernel-verification.md#built-in-matmuls) that they have no data race and no
index outside a buffer.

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

Input signed-FTZ normalization occurs before shared storage. Products retain
pre-round tininess and separate f32 rounding; every addition preserves the
positive-zero accumulator normalization. NaN payload/sign remain unspecified.

## Launch metadata and shader

343 combinations around 1/15/16/17/31/32/33 verify launch metadata. Synthetic
limits exercise threads, axes, shared/buffer bytes, exact bounds and coordinates
near UINT32_MAX without fake host spans or allocating large buffers. A full
hand-authored shader golden at 17x19x23 checks load predicates, both barriers,
ascending recurrence and guarded stores.

On Apple platforms, `matmul_tile_compile --require-metal` compiles the canonical
shader with safe/precise options, creates a pipeline, checks hardware bounds and
observes compiled static shared memory. Ordinary runs explicitly skip this test
without Metal.

## Execution

```cpp
auto executable = compileMatmulF32GPU(
    "matmul(a,b)", signature, MatmulBufferPolicy::Reuse, MatmulKernel::Tiled16);
auto result = executable.execute(arguments); // 0 selects fixed 16x16 threads
```

The one-shot API accepts the kernel as its final optional argument:
`runMatmulF32GPU(source, arguments, nullptr, {}, nullptr, MatmulKernel::Tiled16)`.
Baseline and FreshPerCall remain the defaults. Both fresh/reused policies keep
the [ownership](compiled-matmul.md), updated-input, copy-count, move and failure/discard contracts.
Host empty/K=0 identities still work with the explicit stub. A nonempty explicit
GPU request fails without Metal; an unsupported tile device fails rather than
silently choosing baseline or CPU.

At compilation and each dispatch the executor checks pipeline total threads,
device x/y limits, declared and compiled static shared memory, buffer lengths
and padded geometry. Validation precedes buffer allocation/cache mutation. The
runtime dispatches ceil(N/16) x ceil(M/16) uniform groups of exactly 16x16 lanes;
flat byte/count validation is kept separate from that geometry. One command
buffer/dispatch, full input uploads and final-output readback are preserved.

The unified runner exposes `matmul-f32-tiled-metal` and
`matmul-f32-tiled-msl`, with the same explicit f32 profile, shapes and assertions.
Invalid widths fail at gpu-lowering before a no-device skip. Strict no-Metal
execution rejects nonempty work; host identities succeed without skips.

Direct real/stub tests exercise tails around 15/16/17/31/32/33, wide output 257,
partially aliased/rebound input storage, both policies, changed values, exact
allocation/copy counts, rejection/recovery, moved execution and output guards.
Expected values use independent bounded integer dots, not CPU execution.

The [record of M10](history/m10-acceptance.md#matched-performance-observations) compares the
speed of `Tiled16` and `Baseline` at that time.
