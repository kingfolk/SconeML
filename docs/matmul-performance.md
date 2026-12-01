# Matmul execution measurements

M9 measures retained-code execution at eight geometries: square 64/128/256/512,
tall 257x31x65, wide 33x129x257, skinny 512x17x3 and boundary 129x257x127
(M,K,N). CPU and Metal receive identical new inputs per measured sample. Code
compilation is outside the timers; first execution is a warmup, with seven
subsequent observations per mode/workload and rotating backend order.

`matmul_execution_benchmark` independently calculates every expected dot product
using bounded integer arithmetic and quarter-integer inputs, outside timing.
All intermediate sums are exactly representable binary32 quarters for these
sizes; it checks every output and shape, including warmups. This benchmark is
observational and has no timing CTest threshold. It requires real Metal.

```sh
cmake --build build --target matmul_execution_benchmark --parallel 3
./build/matmul_execution_benchmark --samples 7 > docs/benchmarks/m9-a-m1.csv
python3 examples/summarize_matmul_execution.py docs/benchmarks/m9-a-m1.csv
```

The external whole-call timer includes input/signature checks, output allocation,
all synchronous device work and per-call cleanup. `MetalExecutionStats` now
separates `allocationMs` (new shared buffers) from `uploadMs` (host memcpy) for
compiled matmul. Its `bufferAllocations` and `allocatedBytes` count successful
Metal buffer creation calls and requested bytes for the invocation;
`retainedBufferBytes` reports storage retained by a reusable executor after a
successful invocation. They do not measure physical allocations or bus traffic.
Map/sum runtimes leave the new observations zero and retain their previous
combined upload measurement; zero therefore does not establish absence of
allocation on those older paths.

`prepareMs` is device launch planning; `encodeMs` includes command buffer and
encoder creation; `waitMs` includes submission/scheduling and GPU execution.
`gpuMs` is the command buffer GPU start/end interval and is contained within
the wait, not additive with it. `readbackMs` measures the final host memcpy.
Host output allocation, signature checks, cleanup and some timing overhead are
outside the internal phase observations but inside the external total. Phase
medians must not be summed to reconstruct total medians.

The summarizer validates complete paired samples, geometry, allocation/copy
bytes and dispatch counts, rejects duplicates/missing observations and prints
total medians with inclusive IQR plus phase medians. Raw data records device
identity; compiler/environment and conclusions accompany the accepted milestone.
OS/driver caches are warm; no application compiler cache is added. External host
load is uncontrolled. These are the specified ascending-k/FTZ/no-FMA operations,
not BLAS or fast-math throughput comparisons.

## M9-A baseline and optimization decision

[Apple M1 raw baseline](benchmarks/m9-a-m1.csv), 112 measured observations,
seven per backend/workload, captured after CTest 38/38 and strict real Metal
1442/1442 with zero skips. Release LLVM/MLIR 22.1.8, CMake 4.4.2, arm64,
macOS 15.5 / SDK 15.5. No build or test ran during capture.

| M,K,N | CPU total ms | Metal total ms | Metal allocation ms | Metal GPU interval ms |
| --- | ---: | ---: | ---: | ---: |
| 64,64,64 | 1.082 | 0.336 | 0.024 | 0.030 |
| 128,128,128 | 8.542 | 0.510 | 0.026 | 0.135 |
| 256,256,256 | 71.071 | 1.513 | 0.042 | 0.978 |
| 512,512,512 | 581.761 | 8.949 | 0.068 | 7.868 |
| 257,31,65 | 1.541 | 0.326 | 0.020 | 0.041 |
| 33,129,257 | 4.393 | 0.421 | 0.030 | 0.097 |
| 512,17,3 | 0.078 | 0.201 | 0.018 | 0.009 |
| 129,257,127 | 17.649 | 0.835 | 0.027 | 0.276 |

All Metal invocations create three buffers, upload both current inputs, read
back only the output and submit one command/dispatch. Allocation is measurable
but is not the main cost in this sample: small workloads spend substantial
time in submission/wait, while the square512 workload is mostly GPU execution.

The next bounded change is optional per-object buffer reuse, removing those
three allocation calls from warm execution. Its success criterion is resource
reuse with unchanged copies/results and bounded retained storage. A same-run
fresh/reused comparison must report any speedup, neutral result or regression;
these data do not justify promising a broad latency gain. Larger-kernel
optimization such as tiling remains a separate decision after this comparison.

## Optional reuse comparison

[M9 acceptance](m9-acceptance.md) reports a same-run CPU/fresh/reused comparison
and independent lifetime/numerical evidence. The sweep now rotates all three
modes with identical changing values. Use `MatmulBufferPolicy::Reuse` explicitly
to retain three exact-size buffers; the first checked warmup allocates them.
FreshPerCall remains the default. Warm reuse has zero new buffer creation calls
with unchanged host-copy bytes. Latency observations include neutral results
and overlapping IQRs; report the raw data instead of assuming a universal gain.
