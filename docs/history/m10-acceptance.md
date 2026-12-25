# M10 explicit tiled Metal matmul acceptance

M10 adds opt-in `MatmulKernel::Tiled16`: 16x16 threads, two 16x16 shared f32
arrays and checked 2-D dispatch for dense row-major `[M,K] * [K,N] -> [M,N]`.
Baseline remains the default. Both kernels support FreshPerCall and Reuse;
neither falls back to CPU or to the other kernel. See [usage, launch and device
limits](../tiled-matmul.md) and [ownership](../compiled-matmul.md).

The `f32-matmul-korder-ftz` profile is unchanged: ascending-k accumulation,
separately rounded products/additions, signed input/product FTZ, pre-round
product tininess and positive-zero accumulator normalization. No FMA,
reassociation or padded extra arithmetic is allowed. NaN payload/sign are
unspecified. Every lane participates in both barriers per inner block;
independent guarded A/B loads pad only storage, and valid outputs consume only
real K terms. Validation checks padded u32 coordinates, bytes, thread/axis
limits and both declared/compiled static shared storage before allocation.

## Independent correctness and ownership

`test/reference/generate_m10.py` imports the existing independent integer/Fraction
binary32 oracle, without importing the compiler or reading its output. It adds
23 numeric cases across CPU, baseline Metal and tiled Metal: 10 seeded finite
rectangular/boundary shapes, cancellation crossing K=16/32, no-FMA, pre-round
product tininess, accumulator FTZ, infinity/NaN/overflow, a last-row/last-inner
NaN and three empty/K=0 identities. Finite cases also check the existing
size/magnitude/FTZ rational error bound. Executed outputs must match expected
bits (NaNs by classification), rather than merely agree with the CPU. Oracle
anchors use always-on checks, including under Python `-O`.

Three invalid shape/range cases and a complete hand-authored shader fixture
cover rejection and structure separately. The shader golden was not captured
from production output. Pure launch tests cover 343 geometries around
1/15/16/17/31/32/33, exact resource limits and near-UINT32_MAX padded coordinates
without allocating enormous buffers. Real Apple M1 pipeline compilation
observed **2048 bytes** static shared memory.

`compiled_matmul_acceptance` now runs all **56 independent M7/M10 cases through
1176 CPU/Metal executions**. Both kernels and buffer policies execute original,
zero-replaced and restored inputs; baseline widths are 1/4/64/256, tiled width
is 256. Saved outputs remain valid after input/executor destruction. The
explicit CPU-only run executes **168 calls** on the same 56 cases.

`matmul_buffer_acceptance --require-metal` runs **2304 independent bounded
integer/positive-zero executions, 72 owner lifetimes and 2376 buffer creation
calls**. Six shapes preserve the M9 cases and add 17x33x19, crossing all tile
dimensions. Both kernels/policies repeatedly update values, partially alias and
rebind host inputs, reorder bindings, reject invalid shape/width requests and
recover with valid calls. Resource checks enforce first=3/warm=0 creation calls
for reuse, exact upload/readback/retention bytes and one command/dispatch per
nonempty call. Saved results outlive all borrowed storage and native owners.

Direct real/stub contracts additionally cover moved owners, output guards,
one-shot execution, no-device identities, invalid widths before device skips
and explicit failure of nonempty requests without Metal. Retained buffers have
fixed requested capacity `4*(M*K+K*N+M*N)` bytes; no host pointers are retained.
These counters establish requested buffer capacity/creation, not physical
driver allocation or process RSS. Physical device OOM/command faults and GPU
memory sanitization were not induced; validation-recovery checks do not prove
recovery from every device fault. Calls/moves/destruction require external
serialization, as before M10.

## Local verification

Release build on **Apple M1**, December 6, 2026 America/New_York; arm64,
macOS 15.5 / SDK 15.5, LLVM/MLIR 22.1.8, CMake 4.4.2:

- Complete **CTest 48/48**, including explicit stub, runner mutation, independent
  oracle and committed CSV-integrity checks.
- Strict real Metal suite: **1520 passed, 0 skipped, 0 failed**;
  **148 files / 782 cases**. M1–M9 regressions retained.
- Independent compiled acceptance **56/1176**, CPU-only **56/168**;
  both-kernel lifetime/resource acceptance **2304/2304**.
- M10 ordinary no-device fixtures: **36 passed / 40 explicitly skipped**;
  strict nonempty no-device execution fails and host identities succeed.
- Normal and optimized M7/M10 oracle checks pass. Wrong expected cross-tile
  result bits are rejected. CSV missing/duplicate rows, wrong allocation,
  retention/upload/dispatch counters and nonfinite timings are rejected.

```sh
cmake --build build --parallel 3
ctest --test-dir build --output-on-failure
./build/tester --require-metal
./build/compiled_matmul_acceptance --require-metal \
  test/matmul_cpu/semantics.ml test/acceptance_m7/numerics.ml \
  test/acceptance_m10/numerics.ml
./build/compiled_matmul_acceptance --no-metal \
  test/matmul_cpu/semantics.ml test/acceptance_m7/numerics.ml \
  test/acceptance_m10/numerics.ml
./build/matmul_buffer_acceptance --require-metal
./build/matmul_tile_compile --require-metal
./build/matmul_tile_stub_execution
python3 test/reference/generate_m10.py --check
python3 -O test/reference/generate_m10.py --check
```

## Matched performance observations

[Raw M1 observations](../benchmarks/m10-c-m1.csv) contain **364 measured rows**:
13 shapes x four modes x seven matched samples, after one checked warmup per
mode/shape (52 additional executions). Compilation is excluded; code/pipelines
remain retained. All four modes receive the same new values each sample and
rotate execution order. Every output/shape is checked against an independent
exact integer quarter-product reference outside timing. No build or test ran
during capture; external host load and thermal state were uncontrolled.

The external timer includes validation, owned host-result allocation,
synchronous execution and per-call cleanup. Result checking/freeing and
retained-owner destruction are outside the timer. Reuse buffers are allocated
in the warmup. Upload/readback, allocation, encoding, submit/wait and GPU
interval observations are included in the CSV; wait contains GPU work, so
phase medians are not additive. The summarizer enforces matched complete
sample sets, geometry, finite times, exact resource/copy counts and dispatches.
There is no timing gate or inferred automatic kernel-selection threshold.

Whole-call median milliseconds (inclusive IQR); final two columns are GPU
interval medians in milliseconds:

| Workload | Baseline fresh | Baseline reuse | Tiled fresh | Tiled reuse | GPU baseline reuse | GPU tiled reuse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| tiny | 0.224 (0.170–0.247) | 0.182 (0.158–0.220) | 0.249 (0.184–0.258) | 0.165 (0.153–0.207) | 0.005 | 0.006 |
| tile15 | 0.194 (0.194–0.195) | 0.186 (0.181–0.188) | 0.183 (0.182–0.185) | 0.175 (0.171–0.177) | 0.011 | 0.009 |
| tile16 | 0.199 (0.196–0.200) | 0.190 (0.184–0.192) | 0.186 (0.185–0.187) | 0.177 (0.171–0.178) | 0.012 | 0.010 |
| tile17 | 0.193 (0.190–0.212) | 0.181 (0.176–0.184) | 0.192 (0.188–0.218) | 0.179 (0.177–0.192) | 0.011 | 0.010 |
| square64 | 0.226 (0.225–0.233) | 0.207 (0.206–0.217) | 0.229 (0.226–0.237) | 0.202 (0.196–0.203) | 0.029 | 0.026 |
| square128 | 0.419 (0.355–0.425) | 0.334 (0.325–0.379) | 0.420 (0.380–0.448) | 0.386 (0.327–0.398) | 0.132 | 0.138 |
| square256 | 1.400 (1.396–1.439) | 1.329 (1.315–1.483) | 1.454 (1.425–1.599) | 1.358 (1.347–1.490) | 0.976 | 1.042 |
| square512 | 6.664 (6.021–7.458) | 6.199 (5.543–7.682) | 8.526 (5.945–8.908) | 7.931 (6.542–8.389) | 5.853 | 7.601 |
| tall | 0.252 (0.246–0.254) | 0.218 (0.211–0.225) | 0.260 (0.252–0.267) | 0.227 (0.220–0.234) | 0.031 | 0.038 |
| wide | 0.322 (0.317–0.331) | 0.280 (0.275–0.297) | 0.329 (0.326–0.348) | 0.282 (0.274–0.284) | 0.094 | 0.102 |
| skinny | 0.189 (0.183–0.194) | 0.170 (0.168–0.172) | 0.207 (0.203–0.213) | 0.190 (0.187–0.192) | 0.009 | 0.015 |
| boundary | 0.625 (0.576–0.664) | 0.597 (0.556–0.691) | 0.676 (0.657–0.778) | 0.608 (0.583–0.735) | 0.275 | 0.303 |
| tail511 | 5.665 (5.317–6.390) | 5.871 (5.464–7.488) | 7.684 (6.081–8.611) | 5.895 (5.824–7.696) | 5.516 | 5.602 |


Shapes are M,K,N: tiny=2,3,2; tile15/16/17 and square64/128/256/512 are square;
tall=257,31,65; wide=33,129,257; skinny=512,17,3; boundary=129,257,127;
tail511=511,513,509.

This capture does **not establish a general tiled speedup**. Under reuse,
tile15/16 show small median reductions, but tiny/tile17/square64 have overlapping
IQRs; wide and tail511 whole-call medians are effectively neutral. Square512
regresses from **6.199 to 7.931 ms** (about **28%**); its GPU interval rises from
5.853 to 7.601 ms. Skinny regresses from **0.170 to 0.190 ms** (about **12%**),
and square128/256 also show higher tiled medians with overlapping IQRs. Fresh
buffer results likewise vary by shape. A single seven-sample capture cannot
establish stable hardware-wide performance rankings.

Shared loads reduce source-level global accesses but introduce shared storage,
barriers and scheduling costs; their individual effects have not been isolated.
The precise arithmetic helpers remain in both kernels. No profiler evidence
identifies the cause of these regressions. Baseline therefore remains the
default; Tiled16 is an explicit, independently validated experimental option.
Autotuning, other tile sizes, SIMD matrix instructions and altered numerical
profiles require separate evidence and scope. M10 is accepted for its checked
execution and measured result, without claiming an optimization win.

```sh
./build/tiled_matmul_benchmark --samples 7 > docs/benchmarks/m10-c-m1.csv
python3 examples/summarize_tiled_matmul.py docs/benchmarks/m10-c-m1.csv
```
