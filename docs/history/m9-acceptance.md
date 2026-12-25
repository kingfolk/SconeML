# M9 Metal matmul buffer reuse acceptance

M9 adds an opt-in `MatmulBufferPolicy::Reuse` to the existing synchronous,
fixed-shape f32 compiled matmul API. FreshPerCall remains the default. Reuse
retains exactly two shared input buffers and one output buffer, allocated lazily
on the first valid nonempty call. Every call still uploads both current inputs,
submits one command/dispatch and returns a new owning host result. M7's
ascending-k, separately rounded multiplication/addition, signed input/product
FTZ and positive-zero accumulator contract is unchanged; no FMA or tiling is
introduced. See [API/lifetime rules](../compiled-matmul.md).

## Independent acceptance

- The existing 33 independent integer/Fraction-generated M7 cases now execute
  through both fresh and reused policies: **495 CPU/Metal executions**. Expected
  bits/classifications and shapes come from the oracle, not CPU output. Cases
  include rectangular/tail/long-inner dimensions, pre-round product tininess,
  cancellation/no-FMA, subnormals/zero, infinities/NaNs, overflow and empties.
  GPU widths 1/4/64/256 run on each compiled object. Inputs change to +0 and are
  restored; resource/copy/dispatch footprints are checked independently.
- `MatmulBufferAcceptance.cpp`: **960 independent exact-integer/positive-zero
  executions, 30 object lifetimes, 891 buffer creation calls**. Five shapes
  include output tails and empty/K=0 identities, both policies and three
  construction/destruction cycles each. Thirty-two calls per owner vary values,
  partially overlap input storage, rebind pointers and reorder bindings. Invalid
  shape/width requests are followed by valid calls without losing a good cache.
  Saved outputs survive later calls and destruction of all inputs/executors.
- Direct real/stub contracts cover first=3/warm=0 allocations, exact requested
  retention/copy bytes, moved cache ownership, replacement-owner destruction,
  unknown policy rejection and no-device identities. Nonempty stub compilation
  fails explicitly under either policy. No CPU fallback occurs.
- Validation precedes cache mutation. Device allocation publishes a cache only
  after all buffers succeed. Allocation/encoding/completion failures clear the
  cache before propagating errors; nullable NSError descriptions have a safe
  fallback diagnostic. These failure branches were reviewed, but hardware OOM
  and GPU command faults were **not artificially induced**. Invalid-request
  recovery tests do not establish recovery from every physical device fault.

Requested retained storage is fixed at `4*(M*K+K*N+M*N)` bytes per live nonempty
reuse object; square512 requests **3,145,728 bytes (3 MiB)**. Counters establish
buffer creation requests and bounded requested cache capacity, not process RSS,
physical driver allocation size or absence of every possible resource leak.
ARC ownership releases buffers on move replacement/destruction. Queues,
pipelines, driver bookkeeping and per-call host output/command resources are
additional. Call/move/destruction concurrency remains outside the contract.

Local Release verification on Apple M1, November 30, 2026 America/New_York:

- **CTest 42/42**, including explicit stub and committed CSV-integrity checks.
- Strict real Metal regression suite: **1442 passed / 0 skipped / 0 failed**,
  144 files / 754 cases; M1–M8 preserved.
- Independent policy acceptance: **33 cases / 495 executions**, real Apple M1;
  explicit CPU-only acceptance: **33 cases / 99 executions**.
- Resource/lifetime stress: **960/960**, plus real/stub direct contracts.
- Normal and optimized Python oracle checks verify all eight generated files
  and always-on rational anchors. CSV mutations with missing/duplicate rows or
  wrong allocation/retention counts are rejected.

Toolchain: LLVM/MLIR 22.1.8, CMake 4.4.2, arm64, macOS 15.5 / SDK 15.5. Commands:

```sh
cmake --build build --parallel 3
ctest --test-dir build --output-on-failure
./build/compiled_matmul_acceptance --require-metal \
  test/matmul_cpu/semantics.ml test/acceptance_m7/numerics.ml
./build/compiled_matmul_acceptance --no-metal \
  test/matmul_cpu/semantics.ml test/acceptance_m7/numerics.ml
./build/matmul_buffer_contracts --require-metal
./build/matmul_buffer_stub_contracts
./build/matmul_buffer_acceptance --require-metal
./build/tester --require-metal
python3 test/reference/generate_matmul.py --check
python3 -O test/reference/generate_matmul.py --check
```

## Matched performance observations

[M9-A baseline](../benchmarks/m9-a-m1.csv) has 112 observations and establishes
separate allocation/upload phases; [M9-C comparison](../benchmarks/m9-c-m1.csv) has
**168 observations**, seven matched samples of CPU, fresh-buffer Metal and
reused-buffer Metal per workload. Compilation is outside timing. Each mode has
one checked warmup per shape; reused buffers are allocated in that warmup.
Input values change each sample; all three modes receive the same values and
rotate execution order. Every output/shape is checked against an independent
integer quarter-product reference outside the timed region. There was no build
or test during capture; external host load is uncontrolled.

The external timer includes validation, owned host output allocation, synchronous
execution and per-call cleanup. Retained-buffer destruction is outside it.
The CSV includes allocation, memcpy upload/readback, encode, submit/wait and GPU
interval observations. Wait contains the GPU interval; medians are not additive.
The summarizer prints inclusive IQR and checks complete matched sample sets,
geometry, finite times, exact allocation/retention/copy bytes and dispatch counts.
There is no timing threshold. See [measurement definitions](../matmul-performance.md).

Median whole-call milliseconds (seven observations per cell):

| M,K,N | CPU | Metal fresh | Metal reuse |
| --- | ---: | ---: | ---: |
| 64,64,64 | 1.242 | 0.372 | 0.317 |
| 128,128,128 | 8.751 | 0.701 | 0.345 |
| 256,256,256 | 71.535 | 1.712 | 1.317 |
| 512,512,512 | 598.254 | 8.886 | 8.467 |
| 257,31,65 | 1.508 | 0.367 | 0.367 |
| 33,129,257 | 4.440 | 0.598 | 0.399 |
| 512,17,3 | 0.075 | 0.251 | 0.246 |
| 129,257,127 | 17.673 | 0.805 | 0.491 |

```sh
./build/matmul_execution_benchmark --samples 7 > docs/benchmarks/m9-c-m1.csv
python3 examples/summarize_matmul_execution.py \
  docs/benchmarks/m9-a-m1.csv docs/benchmarks/m9-c-m1.csv
```

Warm reuse removes three buffer creation requests per call with identical
upload/readback bytes. Some measured total medians improve; tall is effectively
neutral and several IQRs overlap. Upload/readback and scheduling also change,
so total differences must not be attributed solely to allocation milliseconds.
The shader is identical under both policies; observed GPU interval variation
can reflect cache/clock/scheduling effects. A and C were separate captures;
compare fresh/reuse within C rather than subtracting across runs.

Skinny still favors CPU. Square512 is mostly GPU work (reuse GPU interval median
7.209 ms vs 8.467 ms whole call), supporting a separate tiled-kernel experiment
for larger shapes. These results are not BLAS throughput or an automatic backend
selection rule, and buffer reuse is not a universal speedup. Retaining memory
is an explicit caller tradeoff, so the default remains fresh buffers.
