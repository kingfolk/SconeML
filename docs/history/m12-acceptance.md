# M12 resident tensor program acceptance

M12 executes M11's typed tensor graph with direct producer/consumer Metal
buffers in one synchronous command buffer. Computed intermediates and canonical
sum scratch stay private on the device; only needed inputs/constants upload,
and only computed final output is read back. Separate tracked encoders retain
every operator boundary: no fusion, reassociation, alternate-kernel fallback or
storage alias reuse is introduced. Existing CPU/materialized GPU APIs remain
available. See [plan, APIs, ownership and limits](../resident-tensor-programs.md).

## Dependency/resource contract

The immutable plan owns canonical shader exports, buffer IDs, per-pass sum
scratch, first/last use metadata and checked per-buffer/total requested bytes.
Repeated operands and shared consumers bind the same producer buffer. Every
nonempty computation remains, including unused let definitions; unused declared
inputs are not uploaded solely because they were declared. Needed zero-valued
K=0 matmul/empty-sum producers are blit-initialized before real consumers.
Wholly host-only identities need no device. Direct leaf returns copy original
host bits after any strict unused computations finish, without GPU readback.

Every actual pipeline compiles with safe/precise options, and all real device
buffer/thread/shared-memory checks pass before native buffer allocation.
Resources remain owned through completion; results own host storage and inputs
may be aliased/rebound/reordered. Per-call buffers/pipelines release on scope
exit. Statistics publish only on success; failures propagate without claiming
rollback of submitted work. The explicit resident platform stub reports no
device, permits host identities and rejects all required work without fallback.
Existing per-operator stub tests remain independent.

For x[2,3]=1..6, w[3,4]=1..12 and b[4]=1..4:

```ocaml
let y=matmul(x,w)+b in sum(y,axis=1)
```

The independent result is [198,432]. Real Apple M1 observations:

| Metric | M11 materialized | M12 resident |
| --- | ---: | ---: |
| Uploaded bytes | 152 | 88 |
| Read-back bytes | 72 | 8 |
| Command buffers | 3 | 1 |
| Compute dispatches | 3 | 3 |

The resident plan requests six buffers/160 bytes. Input uploads are exactly
(6+12+4)*4; output readback is2*4. Constants, when needed, contribute to total
uploadedBytes and are also identified by constantUploadBytes. Zero fills are
separate from compute dispatch counts. Counts represent host copies/requested
storage on unified-memory hardware, not bus traffic, physical driver allocation
or RSS. No persistent native-buffer cache or physical leak-free/RSS claim is
made. OOM/command-fault injection and GPU memory sanitizers were not performed.

## Independent acceptance

`generate_m12.py` recomputes M11's independent Fraction binary32, ascending-dot
and fixed-tree expectations, without importing production code or copying
execution output. It provides36 numeric cases and10 invalid programs through
CPU, baseline-resident Metal and tiled-resident Metal (i32 has CPU/resident).
Cases cover rectangular/tile/tail shapes, N=257 multi-pass reduction, both axes/
global sum, exceptional values, non-FMA boundaries, shared consumers, identical
matmul operands, scalars, i32 wrapping and empty/K=0 paths. Every result matches
independent bits (NaNs by classification) and shape. All operator numerical
profiles remain M11's `f32-composed-materialized-v1`; materialization describes
numerical value boundaries, not an obligatory host location.

`resident_tensor_acceptance` reuses all36 independent cases through **210
original/changed/restored calls**, both f32 kernels and i32. It changes every
input to+0, checks independent zero/constant expectations, restores values with
rebinding/reordered arguments, and checks saved outputs after all plan/input
owners die. Runtime allocations/copies/commands/compute/zero-fill counts must
match the immutable dependency plan on each call, including device-free
identities. Direct real execution adds25 independently expected calls covering
updates, sharing, multi-pass trees, strict unused computation/direct leaves,
zero initialization, moved-from rejection and exact small-example counters.

Pure planning checks exact budget boundaries, dependencies, scratch and
lifetimes without fake host spans or huge allocations. Runner mutations reject
wrong expected bits/shapes/dtypes/profiles, distinguish ordinary device skips
from strict failures, and accept complete device-free identity chains. Normal
and Python `-O` oracle checks retain always-on numerical anchors. CSV mutations
reject missing/duplicate rows, wrong upload/readback/command/dispatch/allocation
counts and nonfinite timings.

Local Release verification, Apple M1, December12,2026 America/New_York;
arm64, macOS15.5/SDK15.5, LLVM/MLIR22.1.8, CMake4.4.2:

- Complete **CTest61/61**, including explicit resident/per-operator stubs.
- Strict real Metal M1–M12: **1793 passed,0 skipped,0 failed**;
  **153 files/875 cases**.
- Independent M12 subset **136/136**,2 files/46 cases; disabled-Metal
  **81 passed /55 explicitly skipped**.
- Resident original/changed/restored acceptance **36 cases/210 calls**.
- Normal/optimized oracle and runner/CSV mutation checks pass.

```sh
cmake --build build --parallel 3
ctest --test-dir build --output-on-failure
./build/tester --require-metal
./build/tester --suite test/acceptance_m12 --require-metal
./build/tensor_program_resident_contracts --require-metal
./build/tensor_program_resident_stub_contracts
./build/resident_tensor_acceptance --require-metal test/acceptance_m12/numerics.ml
python3 test/reference/generate_m12.py --check
python3 -O test/reference/generate_m12.py --check
```

## Same-run one-shot performance

[Raw M1 CSV](../benchmarks/m12-c-m1.csv) has **224 measured rows**: eight shapes x
four modes x seven matched samples, after one checked warmup per mode/shape
(32 additional calls). Both paths receive the same changed inputs each sample
and rotate execution order. An independent exact integer quarter-product sum
checks every result/shape outside timing. All bounded products/partial sums are
exactly representable in this benchmark; floating edge semantics are tested by
the independent fixtures above. No build/test ran concurrently with capture;
external load and thermal/driver cache state were uncontrolled.

The external timer includes one-shot parsing, shape/export/preflight, compilation
API calls, host result allocation, execution and native cleanup. Checking and
host-result freeing are outside it. This is a warm one-shot API comparison;
driver shader caching may apply, so it is neither a cold compiler measurement
nor cached-compiled-kernel throughput. Materialized preparation includes its
existing repeated runtime validations; residency also changes scheduling and
frontend work. Therefore elapsed differences cannot be attributed solely to
memcpy or command-count reductions. Materialized GPU timings sum per-command
intervals, whereas resident GPU timing spans one whole command; these do not
isolate identical scheduling boundaries. Wait includes GPU work and phases are
not additive. Old map/sum allocation instrumentation is incomplete, so the CSV
uses NA for materialized allocation counts rather than presenting zeros as proof.

Whole-call median milliseconds (inclusive IQR):

| Workload | Materialized baseline | Resident baseline | Materialized tiled | Resident tiled |
| --- | ---: | ---: | ---: | ---: |
| tiny | 3.286 (3.195–3.431) | 1.916 (1.897–1.944) | 3.477 (3.435–3.548) | 1.944 (1.910–1.954) |
| tile17 | 3.917 (3.725–4.025) | 2.315 (2.190–2.334) | 4.021 (3.793–4.158) | 2.303 (2.297–2.342) |
| square64 | 4.887 (4.472–4.980) | 2.671 (2.637–2.758) | 4.897 (4.509–4.910) | 2.832 (2.657–2.876) |
| square128 | 5.977 (5.893–6.033) | 3.068 (2.986–3.107) | 5.711 (5.570–6.055) | 3.193 (3.063–3.383) |
| square256 | 7.506 (7.465–7.689) | 4.350 (4.341–4.412) | 8.046 (7.920–8.166) | 5.256 (5.218–5.322) |
| wide257 | 3.705 (3.610–3.810) | 2.033 (2.011–2.049) | 4.035 (3.989–4.076) | 2.347 (2.294–2.383) |
| tall | 4.632 (4.512–4.683) | 2.836 (2.793–2.874) | 4.871 (4.851–4.898) | 2.862 (2.762–2.893) |
| skinny | 4.514 (4.467–4.650) | 2.819 (2.785–2.851) | 4.843 (4.745–4.914) | 2.804 (2.769–2.834) |

Shapes are M,K,N: tiny2,3,4; tile17=17,19,23; square64/128/256 are square;
wide257=2,17,257; tall129,31,17; skinny257,17,3. All execute matmul+bias+row-sum.

In this capture, resident Baseline whole-call medians are about38%–49% lower
than materialized Baseline. For square128,5.977→3.068ms; square256,7.506→4.350ms.
The exact copy/command reductions are independently checked; these latency
observations apply to the named device/API/workloads, not arbitrary programs or
future cached implementations. Tiled remains optional: resident square256 is
5.256ms versus Baseline4.350ms here. The baseline kernel default is unchanged.
No timing gate or automatic backend/kernel policy is inferred.

```sh
./build/resident_tensor_benchmark --samples 7 > docs/benchmarks/m12-c-m1.csv
python3 examples/summarize_resident_tensor.py docs/benchmarks/m12-c-m1.csv
```
