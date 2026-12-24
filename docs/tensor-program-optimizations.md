# Explicit tensor program optimization plans

M13 adds `optimizeTensorProgramResident(canonicalPlan, options, maxBufferBytes,
maxTotalBytes)`. Options independently select adjacent map fusion and private
temporary reuse. The existing resident factory/API remains unoptimized by
default. An optimized plan records fused logical value IDs/expression witnesses,
logical-to-physical allocation IDs and physical capacities. Planning performs
no target execution; the execution APIs below consume its explicit choices.

## Bounded numerical fusion

M22 replaced the original adjacent, three-input serialization. The current rules
are in [elementwise operations](elementwise-operations.md#fusion). Regions are
bounded, keep the exact operation graph and compute shared values once.
[Transposes](shapes-and-views.md#execution) become strides of the maps and
matmuls that read them. No
fast-math profile is introduced: every operator retains its own rounding and FTZ.
Matmul, sum, zero initialization and changed-shape broadcasts remain separate
boundaries. NaN payload/sign remain unspecified as before.

## Disjoint private storage

Needed buffers/lifetimes are recomputed after fusion. Only private intermediates
and sum scratch can share a physical allocation, using best-fit capacity and
strictly disjoint intervals: previous last-use < next first-use. A producer and
consumer at the same dispatch never alias. Shared uploads/constants and final
readback buffers never reuse storage. Every logical binding still uses offset0
and its canonical logical element count; larger reused capacity is not extra
input data. Separate tracked encoders establish ordering across uses.

Per-buffer and total budgets apply to physical allocation capacities using
checked division/subtraction arithmetic. No physical memory, pipeline or device
is accessed by this planner. For the 2x3/3x4/bias[4] program with two consecutive
bias additions, the unoptimized plan has four compute steps, seven buffers and
192 requested bytes. Fusion alone gives two steps/five buffers/128 bytes, since M36 lets
the sum compute both additions;
reuse alone retains four steps but gives six allocations/160 bytes. The native execution checks below independently verify these counts.

## Executing explicit plans

`executeTensorProgramF32ResidentGPU(optimizedPlan, arguments, statistics)` and
its I32 counterpart now bind logical values to the plan's physical slots.
`runTensorProgramF32OptimizedGPU(source, arguments, options, kernel, statistics)`
and `runTensorProgramI32OptimizedGPU` are explicit one-shot conveniences.
Retain prepared plans for repeated fixed-shape execution; one-shot optimization
also pays canonical planning and fused-source export costs on every call.

All physical capacities/device limits and pipelines are checked before native
allocation. One native buffer is created per physical slot; tracked separate
encoders preserve producer/read/overwrite ordering when disjoint logical
lifetimes share that slot. Shared input/constant/final storage remains distinct.
Buffers have no cross-call cache. Current input data uploads on every call and
returned outputs own storage. There is no CPU/unoptimized/other-kernel fallback
when an explicit optimized execution fails. Whole host-only identities remain
device-free and errors clear this call's published statistics.

Real Apple M1 direct checks execute all four policies (none/fusion/reuse/both)
and both matmul kernels. The small two-bias example confirms fusion4→3 dispatches (2 since M36)
and reuse7→6 allocations/192→160 requested bytes with unchanged88 uploaded/
8 read-back bytes and one command. Thirty independent calls also cover changed
and partially aliased inputs, owning outputs, shared producers, grouped
expressions (split before M22), i32 wrapping, separate non-FMA rounding, pre-round
product FTZ and signed-zero preservation. Explicit resident-platform stub
execution rejects required work and accepts identities. Physical device fault/
OOM injection, GPU memory sanitizers and process RSS measurement were not done.
