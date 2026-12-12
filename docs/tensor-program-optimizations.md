# Explicit tensor program optimization plans

M13 adds `optimizeTensorProgramResident(canonicalPlan, options, maxBufferBytes,
maxTotalBytes)`. Options independently select adjacent map fusion and private
temporary reuse. The existing resident factory/API remains unoptimized by
default. An optimized plan records fused logical value IDs/expression witnesses,
logical-to-physical allocation IDs and physical capacities. Planning performs
no target execution; optimized execution is enabled by the following layer.

## Bounded numerical fusion

Only adjacent map computations with equal output shapes are candidates. Each
internal producer must have one scalar use, cannot be the visible result, and
must not duplicate shared let arithmetic after a prior fusion. Regions contain
at most16 operations and three distinct external bindings. Matmul, sum, zero
initialization and changed-shape broadcasts remain separate boundaries.

A fused region is serialized through the existing verified map frontend and
canonical Metal exporter, retaining every arithmetic operation and its existing
f32 normalization/product-tininess rules. No new fast-math profile or generator
is introduced. Serialization preserves the exact arithmetic tree/precedence.
The existing map grammar has no grouping, so expressions requiring parentheses
are conservatively left split: `(a+b)*c` and `a*(b*c)` are not reassociated.
Flat left-associated chains and `a*b+c` can fuse, with separate rounding/FTZ at
every original operator. NaN payload/sign remain unspecified as before.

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
192 requested bytes. Fusion alone gives three steps/six buffers/160 bytes;
reuse alone retains four steps but gives six allocations/160 bytes. These are
planning expectations until checked by native execution.
