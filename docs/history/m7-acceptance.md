# M7: baseline rank-2 f32 matmul acceptance

## Capability and contract

M7 adds production `runMatmulF32CPU` and `runMatmulF32GPU` for
`matmul(a,b)`: dense row-major `[M,K]` times `[K,N]` returns owned `[M,N]`.
M7-A specifies source, shapes, ownership and CPU MLIR/JIT; M7-B implements
baseline Metal; M7-C provides independent numerical, runtime and performance
evidence. M6 was already merged before this stack began.

The explicit `f32-matmul-korder-ftz` recurrence starts each output at +0 and
visits k in ascending order. Inputs use signed FTZ, products use the M4
pre-round tininess rule with separate binary32 RNE rounding, and every add
normalizes tiny/zero accumulator values to +0. No FMA/reassociation/fast math.
This is deliberately distinct from M5's tree reduction; both contracts remain
available. NaN sign/payload/signaling status is unspecified; non-NaN outputs have
exact recurrence bits. See [full source/API/numerical contract](../matmul-execution.md).

CPU emits explicit `linalg.fill` and `linalg.generic` with `(i,k)`, `(k,j)`,
`(i,j)` maps and parallel/parallel/reduction iterators, then lowers through loops
to LLVM/JIT. Flat borrowed descriptors expose no input values to compilation.
Metal consumes the validated `MatmulPlan` and exports canonical shape-specialized
MSL: one thread/output, a guarded linear index and sequential k loop. The existing
safe/precise synchronous runtime owns two input buffers and the output through
one command buffer/dispatch, propagates failures and returns owned host data.
No nonempty GPU request falls back to CPU. Width changes output scheduling only.

Bindings, complete rank/shape/storage/count/byte and metadata validation precede
empty execution or device skips. Empty outputs and K=0 identities need no device.
Every extent is checked even behind zero dimensions; every input/output count
fits the documented u32/host-byte bounds. Arbitrary source IR, rank promotion,
batching, broadcasting, mixed dtype, transpose/layout extensions, caching,
tiling, atomics and training are outside this baseline scope.

## Independent references and boundaries

`test/reference/generate_matmul.py` imports the independent M4 integer/Fraction
binary32 model, not production code or execution output. Source programs and
reference logical `(i,j,k)` dot products are separate. Always-on anchors detect
left-fold versus tree order, contraction versus separate multiplication/addition,
pre-round multiplication FTZ and a hand-computed matrix result.

The final acceptance adds 15 seeded finite geometries covering output lengths
255/256/257, rectangular matrices, K=1/2/3/7/31/255/256/257/513/1025 and launch
widths 1/4/64/256. Every CPU and Metal result has independent expected bits and
shape. Finite cases also compare CPU/Metal and check a size/magnitude-aware
bound against exact rational dots. The bound is
`gamma_(K+1)*S + 2*K*2^-126*(1+2^-24)^(K+1)`, under the eligibility conditions
in the numerical contract. The oracle checks absence of intermediate overflow
when applying it. Exceptional/overflow cases use recurrence classifications
instead, without pretending a finite error bound covers them.

Additional cases cover signaling-NaN tails, invalid infinity multiplication,
overflow/cancellation, nonempty K=0 outputs, output-size overflow behind empty
inputs, hidden invalid extents and rank-3 rejection. A full hand-authored MSL
expectation checks the shader and entrypoint. Existing M7-A/B cases retain
binding order, empty dimensions, signed zero, cancellation, FTZ, no-FMA,
source/name/storage/rank/contracting-dimension errors.

Direct CPU and real/stub GPU contracts establish read-only overlapping input
spans, owned results after input release, changed values without embedded code
or stale results, canonical source/layout/profile/type/capacity checks, partial
byte rejection, output guards, invalid width/device byte limits, RNE/raw-IR
rejection and exactly one GPU dispatch. A 257-output API case checks all widths
1/4/64/256 against small exact integer results. Dynamic API boundary checks
avoid impossible allocations for synthetic range/size tests.

Runner mutations reject wrong signed-zero expectations, shapes, profiles,
dtypes and missing required assertions. Strict unavailable-device execution
fails, ordinary disabled Metal execution explicitly skips, invalid launches are
validated before skipping and empty GPU identities still pass strict mode.
No test relies solely on CPU/GPU equality or a blanket epsilon.

## Reproduction

```sh
cmake --build build --parallel 3
ctest --test-dir build --output-on-failure
./build/tester --require-metal
./build/tester --suite test/acceptance_m7 --require-metal
./build/tester --suite test/acceptance_m7 --no-metal
python3 test/reference/generate_matmul.py --check
python3 -O test/reference/generate_matmul.py --check
./build/matmul_benchmark --repeats 7 > build/matmul-baseline.csv
python3 examples/summarize_matmul_benchmark.py build/matmul-baseline.csv
```

Named environment: Apple M1 / arm64 / macOS 15.5 (24F74), SDK 15.5,
Homebrew Clang/LLVM/MLIR 22.1.8, Release, CMake 4.4.2, Python 3.14.6.
Explicit stub targets are built on macOS; they do not establish native Linux
execution. The benchmark is built by CI with no timing pass/fail thresholds.

## Final local results

- Complete Release build succeeded.
- CTest **33/33 passed**, including CPU, real/stub GPU, fixture checks and runner
  mutations.
- Full strict real Apple M1 suite: **1442 passed, 0 skipped, 0 failed** across
  144 files and 754 cases. M1–M6 regressions remain in the suite.
- Final M7 independent acceptance: **45/45**, zero skips, 23 cases / 3 files.
- M7 acceptance with Metal disabled: **27 passed, 18 explicit skips, 0 failures**;
  K=0 outputs and empty identities execute without a device.
- Matmul oracle/reference checks passed normally and under `python3 -O`.
- Seven-pair baseline passed every independent numerical and summary footprint
  check; timings are observations rather than pass/fail gates.

## Real Metal baseline and limitations

[Raw samples](../benchmarks/m7-c-m1.csv) contain seven measured CPU/Metal pairs per
geometry after one unreported warmup for each backend. The first backend
alternates per pair. The timer surrounds the whole synchronous API call, including
its resource teardown; every sample then checks shape and values against a
separate exact quarter-integer calculation. The summary tool validates complete
balanced sample pairs, geometries, finite/nonnegative observations and the
expected upload/readback/command/dispatch footprint before computing medians/IQRs.
No local build/test ran during capture. Other host load and driver caches are
uncontrolled.

| Geometry M,K,N | CPU whole-call median ms | Metal whole-call median ms | Metal GPU interval median ms |
| --- | ---: | ---: | ---: |
| 2,3,2 | 12.187 | 0.915 | 0.009 |
| 1,17,257 | 14.303 | 1.028 | 0.017 |
| 16,31,19 | 13.781 | 0.996 | 0.026 |
| 64,64,64 | 14.566 | 1.375 | 0.039 |
| 31,257,33 | 14.799 | 1.092 | 0.105 |

The summary command prints IQRs from the raw data. These are warm **one-shot**
API measurements: CPU retranslates/lowers/JITs every call; Metal exports source,
creates a pipeline and executes every call, with possible underlying driver/OS
cache reuse. They are not cached steady-state kernel throughput, a BLAS
comparison or a general CPU/GPU speed ratio. GPU timestamps are command-buffer
intervals within submit/wait time, not additional host phases. Host compilation,
allocation and scheduling dominate these whole-call measurements.

For `[64,64]` times `[64,64]`, uploaded host-copy bytes are 32,768 and final
readback is 16,384, with one command buffer and one dispatch. These count copies
into/from shared buffers, not physical bus traffic on Apple unified memory.
The baseline repeats scalar loads across output threads and has no threadgroup
tiling or reuse. Further optimization requires separately measured workloads
and an explicit decision about preserving or changing the numerical contract.
