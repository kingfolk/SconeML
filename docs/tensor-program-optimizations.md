# Explicit tensor program optimization plans

The `optimized` backend uses `optimizeTensorProgramResident(canonicalPlan, options,
maxBufferBytes, maxTotalBytes)`; the `resident` backend does not. Options independently select
adjacent map fusion and private temporary reuse. An optimized plan records fused logical value
IDs/expression witnesses, logical-to-physical allocation IDs and physical capacities. Planning performs
no target execution; the execution APIs below consume its explicit choices.

## Bounded numerical fusion

The rules are in [elementwise operations](elementwise-operations.md#fusion). Regions are
bounded, keep the exact operation graph and compute shared values once.
[Transposes](shapes-and-views.md#execution) become strides of the maps and
matmuls that read them. No
fast-math profile is introduced: every operator retains its own rounding and FTZ.
NaN payload/sign remain unspecified.

## Disjoint private storage

Needed buffers/lifetimes are recomputed after fusion. Only private intermediates
and sum scratch can share a physical allocation, using best-fit capacity and
strictly disjoint intervals: previous last-use < next first-use. A producer and
consumer at the same dispatch never alias. Shared uploads/constants and final
readback buffers never reuse storage. Every logical binding still uses offset 0
and its canonical logical element count; larger reused capacity is not extra
input data. Separate tracked encoders establish ordering across uses.

Per-buffer and total budgets apply to physical allocation capacities using
checked division/subtraction arithmetic. No physical memory, pipeline or device
is accessed by this planner. For the 2x3/3x4/bias[4] program with two consecutive
bias additions, the unoptimized plan has four compute steps, seven buffers and
192 requested bytes. Fusion alone gives two steps/five buffers/128 bytes, since M36 lets
the sum compute both additions;
reuse alone retains four steps but gives six allocations/160 bytes.

## Executing explicit plans

`executeTensorProgramF32ResidentGPU(optimizedPlan, arguments, statistics)` and
its I32 counterpart bind logical values to the plan's physical slots.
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
