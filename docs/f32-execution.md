# Shaped f32 execution

> An early interface for one f32 expression, which still works. New code should use
> [tensor programs](tensor-programs.md).

`runShapedTensorF32CPU` is declared in `src/tensor/CPURunner.h`.
`ShapedTensorF32Argument` borrows `span<const float>` values and copies a dense
row-major rank-1/rank-2 shape; `ShapedTensorF32Result` owns values and shape.
One to three uniquely named inputs use the existing trailing-axis broadcasting
rules, including empty outputs and overlapping read-only host spans.

```cpp
std::vector<float> a{1, 2, 3, 4, 5, 6}, b{0.25f, -0.5f, 1.5f};
std::array<sconeml::tensor::ShapedTensorF32Argument, 2> args{{
    {"a", a, {2, 3}}, {"b", b, {3}}}};
auto result = sconeml::tensor::runShapedTensorF32CPU("a * 0.5 + b", args);
// shape [2,3], values [0.75, 0.5, 3, 2.25, 2, 4.5]
```

The separate entry point avoids ambiguous existing empty `{}` calls. All
inputs/results are f32; there are no implicit casts, mixed dtypes, division,
transcendentals, f16, reductions, views, caches or sessions. Expressions support
identifiers, finite signed decimal/scientific literals and `+`, `-`, `*`.
Multiplication binds first; equal-precedence operators associate left to right.
Parentheses, unary variable operators and nonfinite source literals are rejected.
Input arrays can contain infinities and NaNs. Decimal constants convert directly
to binary32 with LLVM APFloat, avoiding an intermediate host double; constants
rounding to infinity are rejected even for empty output.

## Numerical contract: f32-ftz

This contract also holds for the f32 operations of tensor programs.

The profile is part of the verified function IR, not a fast-math option.

1. Convert each input and constant subnormal to zero with the same sign.
2. Evaluate each source arithmetic operation in binary32, round to nearest,
   ties to even, without reassociation or multiply-add contraction.
3. Flush tiny arithmetic results to zero with the same sign, detecting
   tininess **before rounding** (exact magnitude below `2^-126`). In particular,
   `minNormal * nextDown(1)` yields zero, even though rounding alone would yield
   `minNormal`. Integer exponent/significand checks enforce this on CPU and
   Metal. Identity programs still normalize input subnormals.
4. Preserve signed zeros and infinity signs; overflow produces signed infinity.
   Invalid arithmetic and NaN inputs produce NaN; NaN payload/sign and signaling
   exceptions are not specified. No exception trapping/status contract is made.

Supported finite results, including zeros and infinities, are compared exactly
by their binary32 bits; NaNs compare by classification. No epsilon is used.
The CPU runner requires the host round-to-nearest environment and rejects other
rounding modes. Integer bit tests and selects implement signed FTZ explicitly;
the validator checks every normalization sequence, local operand, operation and
fast-math flag before lowering. Float data never uses integer host storage.

Empty output validates syntax, names, shapes and literals before returning an
owned empty vector/shape, without JIT and with an empty LLVM dump. Host values
never become translation-time constants. Existing i32 entry points retain their
wrapping arithmetic and grammar.

## The definition in Lean

[Float.lean](../proof/Scone/Float.lean) has these rules as a program of about 100 lines, with `min` and `max`
as well. Every finite number of f32 is an integer times 2<sup>-1074</sup>, so sums and products are computed
exactly, and `Format.round` rounds them once. The definition gives bits: `F32.apply .mul` of `0x00000001` and
`0x3f800000` is `0x00000000`. A NaN is always `0x7fc00000` there, since the rules do not say which NaN an
operation gives.

[Rounding.lean](../proof/Scone/Rounding.lean) proves in `round32_closest` that no number of f32 is closer to
the exact result than the rounded one, and in `F32.word_encode` that a number which no operation touches keeps
its bits. `proof/check.py` compares the results with the [independent reference](#independent-reference) at
ties, at the limits of underflow and overflow, for signed zeros, infinities and NaNs, and for random numbers.

## Unified fixtures

`shaped-f32-cpu` executes the production API; `shaped-f32-ir` exposes verified
Linalg IR. Each run requires `profile: f32-ftz` and explicit `dtype: f32` for each
argument. Arguments retain `name`, `shape` and `values`. Float values/results can
be decimal, `inf`, `-inf`, `nan`, or quoted `0xXXXXXXXX` raw binary32 bits.
Raw bits preserve zero signs and allow subnormal/NaN payload probes. `result`
assertions use the exact/classification policy above, `compare` requires an
earlier f32 run, and numeric execution requires a shape assertion. Integer
fixture parsing/assertions remain exact i32. Unknown profiles/dtypes and cross
dtype comparisons are configuration failures, not expected compiler errors.

## Metal execution

`runShapedTensorF32GPU` in `src/tensor/GPURunner.h` accepts the same typed
arguments, expression and optional source dump, followed by `MetalLaunchOptions`.
It returns an owned `ShapedTensorF32Result` after synchronous dispatch. For
example, `runShapedTensorF32GPU("a * 0.5 + b", args, nullptr, {4})` uses uniform
threadgroups of width 4 and retains the tail guard.

F32 uses the verified shaped/broadcast GPU path even for identical shapes.
Loads/stores and scalar arithmetic are f32; indexing, shapes, counts, guards and
buffer bindings remain integer. Constants are emitted by exact bit pattern,
and the canonical FTZ checks use `uint`/`ulong` bit arithmetic. Export requires
matching f32 buffer types, `sconeml.element_type = f32`, an i64 byte-size of 4,
and `sconeml.float_profile = "f32-ftz"`, as well as the existing validated
broadcast/count metadata and canonical normalized scalar body.

The exported layout owns input/output counts, dtype, byte size and numerical
profile, with no references to MLIR or its context. `runShapedMetalKernelF32`
checks these against actual float spans before byte-level allocation/copy.
Integer typed entry points reject float layouts, and float entry points reject
integer layouts, even though both element types occupy four bytes. Byte sizes,
all specialized input lengths, output capacity, u32/padded grid bounds and device
limits are checked before dispatch. Real and stub runtimes share the checks.

Metal compilation explicitly selects safe math and precise FP32 functions
(`fastMathEnabled = NO` on older systems), and exported f32 source disables FP
contraction. Empty output validates source/shape/launch bounds and returns with
an empty MSL dump without creating a kernel or accessing a device. Nonempty
execution requires a Metal device; there is no fallback or hidden skip in the
production API.

The unified runner also supports `shaped-f32-metal`, `shaped-f32-gpu-ir` and
`shaped-f32-msl`. The execution adapter validates/lower/exports before deciding
whether a nonempty device run must skip; `--require-metal` rejects those skips.
`--no-metal` still executes empty outputs and checks all frontend/launch errors.
Structural adapters verify IR/MSL and source preservation without a device.

## Independent reference

The expected numbers of `test/acceptance_m4` do not come from the compiler. Their oracle uses exact
integers/Fraction arithmetic with per-operation rounding and pre-rounding
tininess, rather than host double arithmetic. Regenerate only with
`python3 test/reference/generate_m4.py`; `--check` verifies fixtures read-only.
No numeric tolerance is configurable in this profile.
