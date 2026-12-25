# M8 reusable matmul acceptance

M8 separates rank-2 f32 matmul compilation from synchronous execution. Explicit
move-only objects retain either the CPU JIT/entrypoint or the Metal device,
precise pipeline and queue. Each invocation reads current host inputs and
returns newly owned output. No global cache, retained input/output buffers,
asynchronous execution or map/sum compiled API is added. The M7
`f32-matmul-korder-ftz` numerical contract is unchanged.

## Independent numerical and lifetime evidence

`CompiledMatmulAcceptance.cpp` consumes the existing 33 independent cases in
`test/matmul_cpu/semantics.ml` and `test/acceptance_m7/numerics.ml`, using their
expected result bits/classifications and output shapes. These fixtures come
from the independent integer/Fraction recurrence oracle and finite rational
bounds described in [M7 acceptance](m7-acceptance.md). It does not use CPU
results as the expected Metal answer.

For each case the CPU object executes original values, all-positive-zero new
values in the same allocations, and restored original values. The Metal object
executes original values at widths 1/4/64/256, then new zeros and restored values.
Bindings are reversed before execution. Every invocation checks independent
expectations; zeros require exact positive-zero bits. Device invocations also
check host-copy bytes and the one-command/one-dispatch footprint. Saved results
are checked after both executors and all borrowed inputs are destroyed.

Coverage includes rectangular/tail dimensions (255/256/257 outputs), long inner
dimensions through 1025, zero extents/K=0, pre-round product tininess, signed
zero/subnormals, ascending-order cancellation, no-FMA cases, NaNs/infinities and
overflow. Direct contracts add reallocated/aliased inputs, temporary source and
metadata lifetime, shape/storage/name rejection followed by successful reuse,
move construction/assignment, repeated destruction, rounding-mode rejection and
hardware launch limits. f32-only execution is enforced by typed C++ spans; a
compile-time negative assertion rejects constructing float spans from i32 spans.
The explicit Metal stub requires host identities to succeed and nonempty
compilation to fail, without CPU fallback.

Local Release validation on Apple M1, November 30, 2026 (America/New_York):

- CTest: **38/38**, including real/stub and CPU-only compiled acceptance.
- Independent retained-object acceptance: **33 cases / 297 executions**, real
  Apple M1; CPU-only: **33 cases / 99 executions**.
- Full strict real Metal suite: **1442 passed / 0 skipped / 0 failed**,
  144 files / 754 cases; M1–M7 regressions preserved.
- `generate_matmul.py --check` and `python3 -O ... --check`: all eight fixture
  files and always-on rational anchors verified.
- Additional CPU alias/lifetime contract passed after the full suite.

Commands (build/test configuration matches [M7](m7-acceptance.md): LLVM/MLIR
22.1.8, CMake 4.4.2, Release, arm64, macOS 15.5, SDK 15.5):

```sh
cmake --build build --parallel 3
ctest --test-dir build --output-on-failure
./build/compiled_matmul_acceptance --require-metal \
  test/matmul_cpu/semantics.ml test/acceptance_m7/numerics.ml
./build/compiled_matmul_acceptance --no-metal \
  test/matmul_cpu/semantics.ml test/acceptance_m7/numerics.ml
./build/compiled_matmul_gpu_contracts --require-metal
./build/tester --require-metal
python3 test/reference/generate_matmul.py --check
python3 -O test/reference/generate_matmul.py --check
```

## Separated timing evidence

[Raw Apple M1 CSV](../benchmarks/m8-c-m1.csv) contains **700 observations**: five
workloads, seven batches, two backends; per batch/backend one compile, one first
execution, four subsequent executions and four one-shot calls. One whole-call
warmup per backend/workload precedes measurement. Compile/backend order
alternates; the four execution alternatives rotate order per iteration.

Every input update uses small integers and quarter-integers. An independent
integer dot-product reference is calculated outside the timed region and checks
every numeric result, including warmups. Inputs change between iterations, but
paired one-shot/reused calls receive identical values. No build or test ran
concurrently with capture; external host load is uncontrolled.

An external steady-clock timer wraps each full compile or synchronous execution
call. Compilation includes parsing, validation, lowering/JIT+lookup or canonical
shader generation/device/pipeline/queue creation. First execution is kept
separate. Repeated execution includes signature/launch checks, host output
allocation and, on Metal, fresh shared buffer allocation/upload, encode,
submit/wait, error check and readback. One-shot calls also include destruction
of temporary compiled resources. Compiled-object destruction is outside the
retained-execution interval. There is no application cache; OS/driver caches are
warm after warmup. Metal phase statistics on retained calls exclude compilation.

Median milliseconds; each compile/first cell has seven observations; each
repeated/one-shot cell has 28. The checked summary script prints inclusive IQR
alongside every median.

| M,K,N | Backend | Compile | First execution | Repeated execution | One-shot |
| --- | --- | ---: | ---: | ---: | ---: |
| 2,3,2 | CPU | 15.547 | 0.006 | 0.001 | 19.673 |
| 2,3,2 | Metal | 2.528 | 0.701 | 0.344 | 1.609 |
| 1,17,257 | CPU | 14.568 | 0.018 | 0.014 | 17.805 |
| 1,17,257 | Metal | 0.537 | 0.682 | 0.256 | 1.431 |
| 16,31,19 | CPU | 13.995 | 0.035 | 0.030 | 16.649 |
| 16,31,19 | Metal | 0.548 | 0.690 | 0.239 | 1.344 |
| 64,64,64 | CPU | 13.740 | 1.002 | 0.995 | 17.359 |
| 64,64,64 | Metal | 0.456 | 1.026 | 0.314 | 1.724 |
| 31,257,33 | CPU | 13.715 | 1.187 | 1.180 | 17.236 |
| 31,257,33 | Metal | 0.609 | 0.767 | 0.386 | 1.531 |

Repeated Metal GPU interval medians are 0.006/0.011/0.016/0.030/0.099 ms in table
workload order. These intervals exclude host work. Shared-buffer host-copy bytes
are not physical bus traffic. The summary checks geometry, complete matched
batch/iteration sets, duplicates, nonnegative finite timing and exact byte and
dispatch counts. No timing threshold is a test gate.

```sh
./build/compiled_matmul_benchmark --batches 7 > docs/benchmarks/m8-c-m1.csv
python3 examples/summarize_compiled_matmul_benchmark.py docs/benchmarks/m8-c-m1.csv
```

The observations support explicitly reusing compiled objects: setup dominates
small one-shot calls. For the measured small retained workloads CPU can be
faster than Metal; larger two workloads favor Metal. This is not a BLAS
comparison or universal crossover point. The host/dispatch share remains large
for these GPU workloads. Broader size sweeps should precede choosing tiling,
buffer reuse or automatic backend selection as the next optimization.
