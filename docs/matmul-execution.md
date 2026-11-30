# Rank-2 f32 matrix multiplication

M7-A adds `runMatmulF32CPU` in `src/tensor/Matmul.h`, using borrowed dense,
row-major f32 inputs and an owning `ShapedTensorF32Result`.

```cpp
std::vector<float> a{1,2,3,4}, b{1,2,3,4};
std::array<sconeml::tensor::ShapedTensorF32Argument,2> args{{
    {"a",a,{2,2}}, {"b",b,{2,2}}}};
auto c = sconeml::tensor::runMatmulF32CPU("matmul(a,b)",args);
// c.shape = [2,2]; c.values = [7,10,15,22]
```

## Source, shape and ownership

The source is exactly `matmul(left_name,right_name)` with optional whitespace.
Exactly two uniquely named f32 argument bindings are required. Source operands
must name the two distinct bindings; binding order is independent of operand
order. Both input shapes/storage are validated before empty handling. Names use
ASCII identifier syntax; `matmul`, `let` and `in` are reserved here. This narrow
entry point does not accept map expressions, transpose keywords, batching,
broadcasting, mixed types, rank-1 vectors or arbitrary strided views.

For `[M,K]` times `[K,N]`, the result is `[M,N]`. Input ranks are exactly two,
contracting dimensions agree, and every dimension is a nonnegative u32 value.
Every input/output product also fits u32 and checked host byte sizes. Zero in
another dimension does not hide an invalid extent. Metadata is reconstructed
from dimensions and cannot override counts. Nonempty input spans must have
nonnull storage and exact lengths. Empty output is an owning empty vector;
`K=0` yields `M*N` positive zeros. Empty calls still validate syntax, names,
shapes and storage but create no execution engine; the optional IR dump is empty.

Inputs may overlap read-only storage and remain unchanged. They must stay alive
through the synchronous call. Output owns its data and shape and survives after
the caller's inputs are changed or released.

## Numerical profile: f32-matmul-korder-ftz

For each output `(i,j)`, start an f32 accumulator at positive zero and visit
`k=0..K-1` in ascending order. This is a sequential dot product, distinct from
M5's 256-item sum tree:

1. Normalize each input subnormal to signed zero, as in M4.
2. Multiply normalized inputs with RNE binary32. M4's pre-round multiplication
   tininess rule applies: an exact product below `2^-126` flushes to signed zero,
   even if gradual RNE would have rounded up to minimum normal.
3. Add the separately rounded product to the accumulator with RNE binary32;
   normalize subnormal results and either signed zero to positive zero.
4. Preserve these multiplication/addition boundaries and ascending-k order.
   No FMA, reassociation or fast math is permitted.

NaN sign/payload/signaling status is unspecified; all other output bit patterns
are defined by this recurrence. Infinity and invalid operations follow its IEEE
classification. Finite input values can overflow during multiplication or
accumulation. CPU requires the round-to-nearest environment even for empty calls.
For example `[2^24,1,1,-2^24]` dotted with ones produces zero; the M5 tree would
produce one. `[-1,1+2^-23]` dotted with `[1,1-2^-23]` produces zero; contracting
the final multiplication/addition would retain `-2^-46` and violate the profile.

For finite normalized inputs and no intermediate overflow, let
`S=sum_k abs(a_ik*b_kj)` use exact rational products, `u=2^-24`, `eta=2^-126`,
and `d=K+1`. When `d*u<1`, a conservative absolute error bound against the exact
dot product is `gamma_d*S + 2*K*eta*(1+u)^d`, where
`gamma_d=d*u/(1-d*u)`. The second term allows every multiplication/addition FTZ
event. This bound is relative to normalized inputs, not original subnormals;
it does not apply across overflow or nonfinite values. Exact recurrence and
exceptional-value checks remain required; a blanket epsilon is insufficient.

## CPU implementation and initial evidence

The builder emits zero `linalg.fill`, checked rank-2 views of flat borrowed
buffers, and `linalg.generic` with two parallel iterators and one reduction
iterator. Its maps are `(i,k)`, `(k,j)`, `(i,j)`. Per-operation integer bit tests
make FTZ and product tininess explicit. Linalg lowers to loops, then LLVM and a
synchronous JIT with three flat C-ABI memref descriptors. The compiler performs
all multiplication/accumulation; there is no host C++ matmul loop. Unsupported
raw/nonempty modules are rejected, IR is verified and lowering must leave only
LLVM operations before JIT. Input values are never embedded in generated code.

`test/reference/generate_matmul.py` uses independent exact rational binary32
operations and a separate logical `(i,j,k)` recurrence. CPU fixtures include
rectangular/reordered/empty, cancellation, no-FMA, product-underflow, signed zero,
NaN/infinity/overflow and invalid source/storage/rank/dimensions. Always-on
anchors and read-only `--check` also run under `python3 -O`.
Direct contracts cover overlapping inputs, owned output, changed values with
unchanged generated code, count/extent overflow and RNE/raw-IR rejection.

M7-A local evidence: Apple M1 / arm64 / macOS 15.5 / LLVM+MLIR 22.1.8,
Release; CPU source/IR suite 25/25, CTest 30/30, full strict real Metal suite
1359/1359, zero skips. This CPU layer does not yet claim a matmul Metal path.

## Baseline Metal implementation (M7-B)

`runMatmulF32GPU` in `src/tensor/MatmulGPU.h` accepts the same source/arguments.
One thread owns one output and evaluates the same ascending-k recurrence. A
uniform 1-D padded launch guards `tid>=M*N` before division or input loads.
Input row-major indices fit checked u32 input products. Each output has a
single writer, so no threadgroup scratch, synchronization, or atomics are needed.
The shader is shape-specialized, not value-specialized; there is no tiling or FMA.

`MatmulMetalProgram` owns dimensions, source, entrypoint, typed buffer layout
and profile. The runtime reconstructs the canonical program and rejects altered
metadata/source, type, byte/element lengths and launch bounds before touching a
device. K=0/empty results are positive-zero/empty host identities without a
pipeline or dispatch. Width is numerically independent; nonempty execution also
checks pipeline/device thread and buffer limits via the existing shaped runtime.

The existing synchronous Metal runtime compiles with safe/precise float options,
allocates/copies two shared input buffers, executes one command buffer/dispatch,
waits with error propagation and copies only final results to owning host storage.
No explicit GPU request falls back to CPU. Optional `MetalExecutionStats` reports
runtime preparation, allocation/copies, encode, wait, GPU interval and readback;
it is reset on entry. Failed execution may leave partial observations.

Real and explicit stub contracts exercise metadata/source corruption, dtype,
lengths, partial-element bytes, device limits, invalid width, empty identities,
input overlap, output guards, changed inputs and ownership. CPU/Metal fixtures
share independent exact expected values and include no-FMA/ascending-order and
pre-round product tininess anchors, not only cross-backend comparisons.

M7-B local Apple M1 evidence: new CPU/Metal fixtures 38/38; no-Metal 28 pass /
10 explicit skips; real/stub direct contracts; CTest 32/32 and full strict Metal
1397/1397 with zero skips. Environment remains the M7-A Release toolchain.

## Independent acceptance and baseline measurements

[M7 acceptance](m7-acceptance.md) records seeded finite exact-reference cases,
size/magnitude/FTZ bounds, exceptional values, tail/inner-dimension boundaries,
full shader expectations, runner mutations and final named-device results.
`matmul_benchmark --repeats 7` alternates CPU/Metal one-shot calls and checks
quarter-integer references; `examples/summarize_matmul_benchmark.py` validates
and summarizes its CSV. Per-call JIT/pipeline setup is included, so this is not
cached arithmetic-kernel throughput. Raw observations and limitations accompany
the report; no timing threshold is a correctness gate.
