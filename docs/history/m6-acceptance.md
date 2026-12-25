# M6: device-resident map-to-sum acceptance

## Outcome and delivery

M6 keeps the result of a nontrivial map on Metal for its sum consumer. For
`sum(a * b, axis=1)`, both kernels and every partial reduction are encoded into
one command buffer. The map result and nonfinal partials use private storage;
original inputs and the final output use shared storage. Only final values are
copied into the owning host result. Tracked resources, separate serial compute
encoders and precise resource lifetime establish producer/consumer dependencies.

The stack separates measurement (M6-A), runtime composition (M6-B) and this
independent acceptance/comparative evidence layer (M6-C). The validated M4 map
exporter, M5 canonical shader, 256-item adjacent-pair tree, scalar/empty results,
wrapping i32 and f32 profiles remain in force. CPU composition remains available.
The optional `HostMaterialized` GPU execution mode preserves an executable
comparison path with an owned host intermediate and two command buffers.

Kernel fusion is deferred. Residency removes a proven intermediate copy and
submission cost without changing arithmetic. GPU command-buffer intervals are
a small fraction of the observed whole-call time; the current data does not
establish the marginal end-to-end benefit of a fused arithmetic kernel. No
compilation cache, persistent session, autotuning or speed guarantee is added.

## Independent numerical and structural evidence

`test/reference/generate_m6.py` creates 28 self-contained source cases, each
with CPU, resident Metal and host-materialized Metal runs (84 assertions-bearing
runs). Every path has explicit independent result and shape expectations; CPU/
GPU comparison is additional evidence, not the oracle. The generator reuses the
independent M4 rational binary32 arithmetic and M5 logical-coordinate fixed-tree
reference; it does not import production code, compiled shaders or results.
Always-on anchors and `--check` also work under optimized Python.

Coverage includes rank-1 global sums at lengths 0,1,255,256,257,4097; both rank-2
axes with three broadcast inputs; unused inputs affecting empty shapes; empty
rows and empty outputs; integer wrapping; cancellation; signed map FTZ; sum
positive-zero canonicalization; exceptional values; overflow and NaN tails.
The no-FMA case uses `(1+2^-23)*(1-2^-23)-1`: separate f32 multiplication/addition
produce zero, while contraction would retain the nonzero `-2^-46` residual.

Direct real/stub sum contracts additionally verify:

- Map/sum shape, dtype/profile, count, whole-element bytes, exact input length,
  source/entrypoint and device-size boundaries before device work.
- A nontrivial map plus **three sum dispatches** at length 65537, for i32 and
  f32. I32 expected values use independent unsigned multiply/add wrapping;
  f32 uses exactly representable small integer products and partial sums. Both
  resident and host-materialized modes execute these source programs.
- Original-input-only upload, final-output-only readback, exactly one completed
  command buffer and the expected map-plus-sum dispatch counts.
- Overlapping read-only inputs, owned results after caller storage is released,
  changed inputs across consecutive calls and no stale resident values.
- Malformed map source propagates a Metal compilation error without modifying
  caller output; explicit nonempty GPU requests have no CPU fallback.
- Empty identities perform no Metal work and reset observations. Unknown
  execution modes clear prior dump/statistics and reject before device access.

The 65537-element dynamic API cases avoid duplicating megabytes of input arrays
across three fixture runs. Their independent references and dispatch/copy
assertions live in `test/runner/SumGPUContracts.cpp`. Benchmark workloads also
exercise a three-pass global float sum with independent quarter-integer results.

## Reproduction

```sh
cmake --build build --parallel 3
ctest --test-dir build --output-on-failure
./build/tester --require-metal
./build/tester --suite test/acceptance_m6 --require-metal
./build/tester --suite test/acceptance_m6 --no-metal
python3 test/reference/generate_m6.py --check
python3 -O test/reference/generate_m6.py --check
./build/sum_benchmark --compare --repeats 11 > build/m6-comparison.csv
python3 examples/summarize_sum_benchmark.py build/m6-comparison.csv
```

Named environment: Apple M1, arm64, macOS 15.5 (24F74), macOS SDK 15.5,
Release, Homebrew Clang/LLVM/MLIR 22.1.8, CMake 4.4.2. Real/stub contracts are
built on macOS; this is not a claim of native Linux execution.

## Final local results

- Full Release build completed.
- CTest: **28/28 passed**, including real/stub sum contracts and fixture checks.
- Strict real Apple M1 suite: **1334 passed, 0 skipped, 0 failed** across
  136 files and 682 cases; all M1–M5 regressions retained.
- Independent M6 suite: **84 passed, 0 skipped, 0 failed**, 28 cases.
- M6 with Metal disabled: **44 passed, 40 explicitly skipped, 0 failed**.
  Empty identities execute without a device in both GPU modes.
- Generator consistency checks passed normally and with `python3 -O`;
  Python 3.14.6. Existing M5 independent fixtures remained unchanged.
- Both benchmark batches passed numerical checks and summary evidence checks.

## Comparative performance evidence

[Measurement definitions](../sum-performance.md) distinguish frontend, pipeline,
copy/allocation, encoding, submit/wait, GPU interval and readback. Two separate
batches each use eleven measured pairs per workload after one warmup for each
path. The first path alternates each pair. Every sample checks numerical results;
the summary tool also validates complete paired samples, nonnegative finite
observations and exact copy/command/dispatch counts.

Raw samples: [batch 1](../benchmarks/m6-c-m1.csv),
[batch 2](../benchmarks/m6-c-m1-repeat.csv). These are warm one-shot calls, including
frontend and per-call Metal compilation, not cold compile or cached execution.
No local build/test ran during collection. External machine load and scheduling
are uncontrolled; the wide IQRs and difference from M6-A absolute timings expose
that variability. Compare paths within a batch, not across different runs.

| Workload | Batch 1 materialized/resident median ms | Batch 1 total ratio | Batch 2 materialized/resident median ms | Batch 2 total ratio |
| --- | ---: | ---: | ---: | ---: |
| tiny | 8.570 / 5.944 | 1.44 | 11.658 / 6.306 | 1.85 |
| rows257 | 14.684 / 10.640 | 1.38 | 14.995 / 8.198 | 1.83 |
| rows4097 | 16.764 / 11.911 | 1.41 | 20.294 / 11.517 | 1.76 |
| global65537 | 13.415 / 8.749 | 1.53 | 13.279 / 8.745 | 1.52 |
| columns257 | 10.109 / 7.576 | 1.33 | 9.892 / 6.534 | 1.51 |

Ratios divide the two whole-call medians; they are not per-sample or kernel-only
speedups. The summary command prints IQRs for each path. For example, batch 1
`rows4097` totals have IQRs 15.475–19.322 ms (materialized) and 9.450–12.542 ms
(resident). Its median GPU intervals are 0.489/0.473 ms; batch 2 gives
0.492/0.485 ms. These do not demonstrate a comparable arithmetic-kernel speedup.

The deterministic change is the copy/submission footprint. At `[256,4097]`
times `[4097]`, resident uploads 4,211,716 bytes and reads back 1,024 bytes;
materialized uploads 8,407,044 and reads back 4,196,352 bytes. One 4,195,328-byte
host copy in each direction and one command-buffer submission are removed.
The map and both sum dispatches remain (three total). Byte counts describe host
copies into/from shared buffers, not physical unified-memory bus traffic.
