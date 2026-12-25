# Measuring map-to-sum execution

Build `sum_benchmark`, then run on an actual Metal device:

```sh
cmake --build build --target sum_benchmark --parallel 3
./build/sum_benchmark --repeats 7 > build/sum-baseline.csv
```

The benchmark exercises `sum(a * b)` and both rank-2 axes. It performs one
unreported warmup per workload, then emits every measured sample as CSV. Each
call still translates, compiles and executes synchronously; warmup does not add
an application compilation cache. Metal/OS compiler caches may be warm. The
first invocation is not a reproducible cold-compilation measurement.

The five deterministic workloads cover tiny inputs, length 257, length 4097,
strided column reductions and a global length 65537 (three sum dispatches).
Inputs and every partial are exactly representable quarter-integers. Every
warmup/sample checks shape and values against separate integer accumulation.
No timing threshold is a correctness test. CI builds the executable; runtime
measurements require a real device and fail explicitly without one.

## Observations

Pass an optional `SumGPUStatistics*` after the launch options to `runSumI32GPU` or
`runSumF32GPU`. It is reset on entry; successful empty execution records zero
Metal work. Exceptions may leave partial observations and do not return a
successful total. Existing calls need no change.

- `totalMs`: whole synchronous sum call, including output allocation, validation,
  frontend, both runtime calls and their resource teardown.
- `frontendMs`: source/shape validation plus sum export and map lowering/export
  (also includes initial host result allocation). No Metal calls.
- `map` and `reduction`: observations for the host-materialized stages or direct
  named-input reduction. `composed` records the complete single-command-buffer
  resident path, including both pipelines. In that case `map`/`reduction` are
  zero; phases cannot be separately attributed to kernels sharing a command.
  CSV sums these three records.
- `prepareMs`: device lookup, source/pipeline compilation and device-limit checks.
- `uploadMs`: input allocation/copy and initial output allocation.
- `encodeMs`: queue/command creation, partial allocation and encoding.
- `waitMs`: commit through synchronous completion, including scheduling.
- `gpuMs`: GPU end minus start timestamps of each completed command buffer.
  This is contained in wait time, not an additive host phase. Zero can mean the
  platform did not provide a usable interval.
- `readbackMs`: final host memcpy; resource teardown is outside runtime phases.
- Byte counters count actual host copies into/out of shared buffers. They are
  not PCIe traffic or device-memory bandwidth, especially on Apple unified memory.
- Command-buffer/dispatch counters count successfully completed work. Stage
  medians do not necessarily add to a median total.

## Baseline with the intermediate on the host

[Raw samples](benchmarks/m6-a-m1.csv) were collected on Apple M1, macOS 15.5,
arm64, Release, LLVM/MLIR 22.1.8, using seven samples after one warmup.
Each materialized map/sum call submits two command buffers. For `rows4097`
(`[256,4097]` times `[4097]`), the intermediate has 1,048,832 floats:

| Observation | Median |
| --- | ---: |
| Whole call | 7.1974 ms |
| Frontend | 1.4563 ms |
| Metal preparation | 0.3885 ms |
| Upload/initial allocation | 0.9426 ms |
| Submit/wait | 2.7532 ms |
| GPU command-buffer interval | 0.4877 ms |
| Readback | 0.3830 ms |

The materialized path copies 8,407,044 bytes into shared buffers and 4,196,352
bytes back to host storage per call. Keeping the intermediate on the device
would remove one 4,195,328-byte copy in each direction and one command-buffer
submission, which the next section describes.

Timings are observations of this machine, not a speed guarantee on other devices.

## Device-resident composition

Resident composition is the default; use `--materialized` on the benchmark to
retain the former host-intermediate path. The API accepts optional final
`SumGPUExecution::HostMaterialized` after the statistics pointer for the same
comparison. Timings include one-shot translation and compilation in both modes.
The baseline path also benefits from the shared sum runtime's private partials;
the raw samples above are older.

For a nontrivial nonempty map, residency changes the completed command-buffer
count from two to one while retaining the map dispatch and every sum dispatch.
Host copies include only original input buffers and the final output. Private
intermediates remain materialized on the GPU; residency is not kernel fusion.
Source/layout/shape/type/byte checks precede device access in both real and stub
runtimes. A direct named-input sum and empty identities keep their existing paths.

Sum contracts verify original-input-only uploads, final-output-only readback, a single command
buffer, retained host-materialized comparison and unchanged owned results.
Comparative timing evidence follows in the acceptance layer; copy elimination
does not by itself guarantee a faster whole call on every workload.

## Alternating comparisons

```sh
./build/sum_benchmark --compare --repeats 11 > build/sum-comparison.csv
python3 examples/summarize_sum_benchmark.py build/sum-comparison.csv
```

`--compare` warms both paths and alternates the first path in each measured
pair. It cannot be combined with `--materialized`. The summary validates the
copy/submission footprint and complete balanced sample pairs before reporting
whole-call medians, IQRs and GPU intervals. It imposes no performance thresholds.
The [record of M6](history/m6-acceptance.md#comparative-performance-evidence) has two batches of
measurements. The observed speed difference is workload/machine dependent; timing variability remains visible in raw data.
