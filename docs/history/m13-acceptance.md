# M13 explicit fusion and temporary reuse acceptance

M13 adds explicit bounded adjacent-map fusion and strictly disjoint private
storage reuse to M12's resident graph. Existing resident APIs stay unoptimized
by default; Baseline remains the default matmul kernel. The optimized API/plan
is an explicit choice. No matmul/sum fusion, reassociation, changed float profile
or alternate-target/kernel fallback is introduced. See [proof rules and APIs](../tensor-program-optimizations.md).

## Legality and ownership

Map regions have equal output shapes, at most16 operations/three external
bindings, single-use internal arithmetic and no eliminated visible result.
Scalar-use counts are retained across prior fusions so deduplicated external
binding lists cannot accidentally duplicate a shared producer. Fusion serializes
the exact arithmetic tree through the existing verified map frontend/exporter.
Every arithmetic rounding/FTZ/product-tininess rule remains. Unsupported grouping
such as `(a+b)*c` or `a*(b*c)` stays split rather than losing parentheses.
Changed-shape broadcasts, sum and matmul stay separate. The profile remains
`f32-composed-materialized-v1`: these are logical numerical boundaries, without
an obligatory host location or one kernel per arithmetic operation.

Needed logical buffers/lifetimes are recomputed after fusion. Only private
intermediates/scratch with previous lastUse < next firstUse may share best-fit
physical capacity. A dispatch's inputs/output never alias. Shared uploads,
constants and final readback remain separate. Physical byte budgets use checked
arithmetic; actual buffer/thread/shared-memory limits and all pipelines pass
before native allocation. Logical IDs bind to the checked physical slot map.
Tracked separate encoders order reads before later overwrites; native resources
remain owned until synchronous completion. Inputs may be reordered/rebound/
aliased, outputs own storage and no cross-call native buffer cache is implied.
Failures clear published call statistics, with no rollback claim for submitted
GPU work. Physical OOM/command faults, GPU memory sanitizers and RSS were not
measured/induced; requested bytes are not physical driver allocation size.

For x[2,3],w[3,4],b[4] and a two-bias epilogue:

```ocaml
let y=matmul(x,w)+b in sum(y+b,axis=1)
```

Real Apple M1 counters independently establish:

| Policy | Compute dispatches | Native allocations | Requested bytes |
| --- | ---: | ---: | ---: |
| None | 4 | 7 | 192 |
| Fusion | 3 | 6 | 160 |
| Reuse | 4 | 6 | 160 |
| Both | 3 | 6 | 160 |

All four upload88 bytes, read back8 and submit one command. Fusion removes one
map intermediate/dispatch. Reuse alone maps the third private intermediate onto
the first after its last read, without in-place aliasing. Longer N=257 sums can
also reuse dead private storage for reduction scratch.

## Independent acceptance

`generate_m13.py` recomputes independent Fraction binary32, ascending matmul
and tree256 expectations. Its45 numeric cases retain M11/M12 coverage and add
three two-bias shapes (including N=257), fused pre-round product tininess,
signed zero, grouping-sensitive overflow/precedence, shared arithmetic after
prior fusion and i32 wrapping. Always-on anchors prove that reassociating
maxFinite*(2*0.5) would change a finite result into infinity. No expected values
come from execution or production code. Ten invalid programs check source,
rank/axis/broadcast and unsupported syntax independently.

The source suite executes **162 independent runs /55 cases /2 files** on CPU
and both optimized Metal matmul kernels. `resident_tensor_acceptance --optimized`
runs **45 cases /1044 original/zero-replaced/restored calls** across all four
policies and both f32 kernels (i32 one kernel), checking independent bits/NaN
classification, shapes, output lifetime and actual physical allocation/copy/
command/dispatch/zero-fill counts against the immutable plan. Device-free
identities are included. Thirty direct real-device calls separately establish
small-example counters, shared/aliased consumers, unsupported grouping staying
split, non-FMA rounding, FTZ/signed zero and i32 wrapping. Pure tests check
expression witnesses, shared-use counts, region/input limits, exact budgets
and every pair of reused intervals. Explicit stubs/runner mutations retain
strict unavailable-device failure and ordinary skip behavior.

Local Release, Apple M1/arm64, December12,2026 America/New_York;
macOS15.5/SDK15.5, LLVM/MLIR22.1.8, CMake4.4.2:

- Full **CTest68/68**, retaining M1–M12 and explicit native/per-operator stubs.
- Strict real Metal **1955 passed,0 skipped,0 failed**;
  **155 files/930 cases**.
- M13 subset **162/162**; disabled-Metal **90 passed /72 explicitly skipped**.
- Four-policy independent acceptance **45/1044** and direct real checks **30**.
- Normal and Python `-O` oracle checks, expected-bits/schema/device mutations
  and CSV missing/duplicate/wrong-resource/nonfinite checks pass.

```sh
cmake --build build --parallel 3
ctest --test-dir build --output-on-failure
./build/tester --require-metal
./build/tester --suite test/acceptance_m13 --require-metal
./build/tensor_program_optimized_contracts --require-metal
./build/tensor_program_optimized_stub_contracts
./build/resident_tensor_acceptance --optimized --require-metal \
  test/acceptance_m13/numerics.ml
python3 test/reference/generate_m13.py --check
python3 -O test/reference/generate_m13.py --check
```

## Matched prepared-plan performance

[Raw M1 CSV](../benchmarks/m13-c-m1.csv) contains **224 measured rows**: eight
shapes x none/fuse/reuse/both x seven matched samples, after32 checked warmup
calls. Every mode receives the same changed inputs each sample and execution
order rotates. An independent exact integer quarter-product/two-bias row-sum
reference checks every result/shape outside timing. Values/partial sums remain
bounded exact quarters; floating edge semantics are validated separately above.
No build/test ran concurrently with capture. External load, thermal state and
driver caching were uncontrolled; there is no timing gate or universal ranking.

Canonical planning and optional optimization/export happen **outside execution
timing** for all modes. Native pipeline compilation, physical allocation,
uploads, command submission/wait, result allocation/readback and native cleanup
are inside the external timer. Result checking/freeing is outside. No native
pipeline cache is retained by the plan; driver caching can still apply. The CSV
records a single planning observation per mode/workload, repeated as metadata
across its samples, not seven independent planning measurements. That observation
is canonical prepare time plus the additional optimization time. For tiny,
canonical planning was4.110ms and both5.317ms; square256,1.856 versus2.647ms.
One-shot optimization pays these costs, so this capture does not establish a
one-shot speedup or an amortization threshold. Reuse prepared plans explicitly.
M12's CSV times one-shot preparation as well and uses a different program;
do not subtract its numbers from this prepared-plan capture.

Whole prepared-plan call median milliseconds (inclusive IQR), Baseline kernel:

| Workload | None | Fusion | Reuse | Both |
| --- | ---: | ---: | ---: | ---: |
| tiny | 1.123 (1.117–1.125) | 1.060 (1.058–1.102) | 1.116 (1.108–1.126) | 1.083 (1.076–1.096) |
| tile17 | 1.584 (1.502–1.610) | 1.417 (1.357–1.472) | 1.562 (1.540–1.615) | 1.537 (1.517–1.546) |
| square64 | 2.063 (2.018–2.072) | 2.002 (1.923–2.041) | 2.041 (2.022–2.053) | 1.982 (1.957–2.008) |
| square128 | 2.247 (2.174–2.256) | 2.094 (1.961–2.152) | 2.176 (2.086–2.238) | 2.147 (1.996–2.201) |
| square256 | 3.534 (3.492–3.547) | 3.393 (3.300–3.429) | 3.501 (3.335–3.529) | 3.422 (3.331–3.486) |
| wide257 | 1.328 (1.302–1.345) | 1.250 (1.157–1.266) | 1.250 (1.188–1.309) | 1.138 (1.088–1.219) |
| tall | 1.997 (1.982–2.100) | 1.969 (1.902–1.985) | 1.965 (1.831–1.981) | 1.956 (1.822–1.968) |
| skinny | 1.992 (1.919–2.019) | 1.950 (1.908–1.980) | 1.979 (1.832–2.014) | 1.964 (1.763–1.978) |

Shapes M,K,N: tiny2,3,4; tile17=17,19,23; square64/128/256 square;
wide257=2,17,257; tall129,31,17; skinny257,17,3. All execute two bias additions.
The summarizer independently checks exact uploads/readback/commands/dispatches,
physical allocation counts/capacities, complete matched sample sets and finite
planning/timing data. Wait includes GPU time; phase medians are not additive.

Fusion removes a dispatch and shows lower medians here, with several overlapping
IQRs. Reuse reduces requested allocation capacity/creation, but many latency
IQRs overlap and tiny is effectively neutral (1.123 versus1.116ms). Both reduces
wide257 from1.328 to1.138ms (~14%), while other gains are modest. For shapes
without remaining scratch-reuse opportunities after fusion, fuse and both are
identical execution plans; their timing differences reflect measurement/cache/
scheduling variation, not additional arithmetic optimization. This capture
supports explicit resource savings and shape-dependent observations, not a
blanket latency claim. Unoptimized resident execution remains the default.

```sh
./build/optimized_tensor_benchmark --samples 7 > docs/benchmarks/m13-c-m1.csv
python3 examples/summarize_optimized_tensor.py docs/benchmarks/m13-c-m1.csv
```
