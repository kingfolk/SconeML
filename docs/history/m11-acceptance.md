# M11 typed tensor composition acceptance

M11 prepares homogeneous i32/f32 tensor programs into an owning, immutable
topological representation and executes each node through existing production
CPU MLIR/JIT or Metal operators. Lexical lets preserve shared values; arithmetic
precedence, trailing-axis broadcasting, matmul and global/axis sum compose in a
single source program. Existing entry points remain compatible. See
[grammar, limits, APIs and ownership](../tensor-programs.md).

```ocaml
let y = matmul(x,w) + b in
sum(y,axis=1)
```

For x[2,3]=1..6, w[3,4]=1..12 and b[4]=1..4, the independent expected result is
[198,432], shape [2]. Matmul yields [38,44,50,56,83,98,113,128]; adding bias yields
[39,46,53,60,84,100,116,132]. This example runs on CPU and both Metal matmul
kernels. Baseline remains the default. Every arithmetic/sum/matmul node owns a
materialized result. No fusion, reassociation or implicit target fallback occurs.

## Numerical and shape contract

Each operator retains its previous profile: wrapping i32, f32 map RNE/signed FTZ
including pre-round product tininess, fixed tree256 sum with positive-zero
normalization, and matmul ascending-k separately rounded products/additions.
No FMA crosses a materialization boundary. NaN payload/sign remain unspecified.
The composed runner profile `f32-composed-materialized-v1` identifies these
operator-specific boundaries, rather than promising one reduction order for
all operators. Direct input returns copy bits without arithmetic normalization;
f32 constants use RNE and signed FTZ.

Input and map shapes are rank 0/1/2; scalars own one element. Sum operands are
rank 1/2; matmul is rank-2 f32. No mixed dtype/promotion, batching, strides or
transpose is added. All shapes/names/counts, including unused bindings and
empty extents, are checked before execution. Prepared graphs retain no host
input spans. Calls may reorder/rebind/alias arguments; outputs own their storage.
All nodes execute in topological order, including unused let definitions;
no dead-code or device-residency optimization is implied.

## Independent acceptance

`generate_m11.py` uses integer/Fraction binary32 arithmetic, independent M7
ascending dots and the independent M5 tree oracle. It imports no production
compiler and never copies expected results from execution. Its 36 numeric
cases include 27 matmul+bias reductions across nine geometries and both axes/
global sum, long N=257 trees, non-FMA map boundaries, tree order distinct from
matmul, exceptional/shared values, multiple consumers, identical matmul
operands, scalar broadcasts, direct subnormal input returns and i32 wrapping/
empty reductions. All f32 expectations match exact bits or NaN classification.

Ten invalid programs check names/forward references, rank, axes, broadcasting,
let syntax, trailing input and unsupported matmul options. A full hand-authored
text expectation covers all nodes, dependencies, types, shapes and result ID
of the representative program. Normal and optimized Python checks retain
always-on numerical anchors. The independent M11 source suite has **47 cases /
137 runs**, including the error and graph fixtures.

Direct CPU contracts cover changed inputs, result lifetime, scalar/empty cases,
i32 overflow, signed FTZ, binding validation and moved-from graphs. Real Metal
contracts execute nine independently expected compositions and check exact
per-stage copies/commands, both kernels, changed values, shared consumers and
K=0 followed by a real GPU consumer. Explicit stub contracts reject nonempty
work and accept host-only identities; a host identity producer does not permit
its nonempty consumer to fall back. Runner mutations reject wrong expected
bits/shapes/profiles/dtypes, enforce strict unavailable-device failure and
check ordinary skips and device-free complete chains.

## Execution/resource boundary

M11 deliberately retains every intermediate on the host. For the example,
matmul uploads72/readbacks32 bytes, bias-map uploads48/readbacks32, and sum
uploads32/readbacks8: **152 uploaded / 72 read back bytes, three command buffers
and three dispatches** on Apple M1. Stage counters are actual runtime
observations, not inferred from operation names. Compilation and buffer creation
are per execution; graph reuse does not cache stage JITs/pipelines. Existing
compiled-matmul owners retain their independent optional buffer-reuse contract.

The GPU API exports/preflights the whole graph before execution; each runtime
also checks actual pipeline/device limits. Errors propagate with RAII cleanup;
published call statistics clear on failure, without claiming earlier GPU work
can be rolled back. Physical OOM/command-fault injection, GPU memory sanitizers,
process RSS and driver allocation measurements were not performed. Map/sum
allocation counters remain uninstrumented, so zero does not establish absence
of native allocations. M12 will compare a resident execution plan against this
materialized reference using observable copy and command/dispatch counts.

## Verification

Local Release, Apple M1, December 12, 2026 America/New_York, arm64,
macOS15.5/SDK15.5, LLVM/MLIR22.1.8 and CMake4.4.2:

- Complete CTest **54/54**, including explicit stub, parser/shape/CPU/GPU
  contracts, oracle regeneration and runner mutation checks.
- Strict real Metal suite **1657 passed, 0 skipped, 0 failed**, retaining M1–M10.
- Independent M11 subset **137/137**, 3 files / 47 cases.
- Ordinary disabled-Metal M11 subset **82 passed / 55 explicitly skipped**.
- Normal and Python `-O` independent oracle checks pass.

```sh
cmake --build build --parallel 3
ctest --test-dir build --output-on-failure
./build/tester --require-metal
./build/tester --suite test/acceptance_m11 --require-metal
./build/tester --suite test/acceptance_m11 --no-metal
./build/tensor_program_gpu_contracts --require-metal
./build/tensor_program_stub_contracts
python3 test/reference/generate_m11.py --check
python3 -O test/reference/generate_m11.py --check
```
