# M14 public entry points and tooling acceptance

M14 adds a common typed C++ entry and a standalone JSON CLI over the existing
CPU/materialized Metal/resident/optimized implementations. Default CPU and
explicit GPU/kernel/policy selection preserve all prior numerical/resource
contracts. No automatic target/kernel/optimization fallback is introduced.
The development source/API version is `0.3.0-dev`; no release/tag or distributed
binary package is created by this milestone. See [build, CLI, schema, C++ and
validation guide](../tensor-program-cli.md).

## Public contract

`runTensorProgramF32` / `runTensorProgramI32` take explicitly typed borrowed
arguments and `TensorProgramRunOptions`. Results own storage; calls are
synchronous and validate every declared binding. Invalid enums, CPU/i32 tiled
settings, malformed source/data and missing devices fail explicitly. Failed
calls clear requested statistics. CPU Metal reports are absent. Materialized
allocation counters are explicitly incomplete; resident/optimized counters
represent actual requested allocations/host copies, not RSS or driver memory.
Old per-operator and prepared-plan APIs remain compatible.

`sconeml` reads a source file and homogeneous JSON input. F32 uses exact
binary32 hex strings, including subnormal/signed-zero/nonfinite inputs; i32
uses signed32-bit integers. No decimal/binary64 ambiguity is added at the file
boundary. Normal execution/explain/capabilities return JSON; help/version are
plain text. Removed legacy token/AST debug printf calls prevent i32 library/CLI
stdout contamination without changing language execution. Source-language
print/lowering semantics are unchanged.

Explain is device-free preparation: graph/shapes and, for resident/optimized,
logical lifetimes/physical allocations/step bindings/fusion witnesses. It does
not claim actual device execution/support. Optional plan files are written
before target work. Errors identify options/input/frontend/planning/execution
on stderr, with nonzero status and no success JSON. Input/source files and
model graph limits remain explicit in the guide.

## Independent acceptance

The C++ API contract executes independently expected two-bias outputs [208,442]
through all selected backends and both GPU matmul kernels. It checks exact
materialized versus resident/optimized copy/command/dispatch counts, unknown
allocation instrumentation, CPU defaults, invalid enums/typed settings,
statistics reset, wrapping i32 and host-only identities. Required GPU failures
remain explicit when unavailable.

`CLIChecks.py` invokes the actual binary as a separate process and parses stdout
as JSON. Checks include [198,432] f32 results, scalar wrapping i32 results,
all backends/kernels, exact runtime resource reports, plan-file equality,
all four optimization plans, raw subnormal/signed-zero/signaling-NaN direct
returns, empty/K=0 identities and zero-argument scalar constants. It rejects
unknown/duplicate flags, malformed JSON/dtypes/bit strings, unknown fields,
wrong shape/storage/rank/name/range, impossible plan destinations and oversized
source/input files. The large-file check uses a temporary sparse file and
fails on metadata before reading it. Device-free explain/identity behavior and
nonempty unavailable-device failures are tested separately from real Metal.

The independent `examples/consumer` CMake project finds LLVM/MLIR, adds the
source tree as a subdirectory and links only `SconeMLTensorProgramAPI`. It does
not copy private include/standard settings. Public include paths and C++20
propagation are exercised by compilation, followed by the independent result
`sum([1,2,3]+1)=9`, scalar shape. Its fresh configuration/build and subsequent
updated-source link/run pass on Apple M1. This establishes source-tree embedding,
not an installed CMake package or binary ABI guarantee.

## Verified local gates

Release build on Apple M1/arm64, macOS15.5/SDK15.5,
LLVM/MLIR22.1.8, CMake4.4.2, December12,2026 America/New_York:

- Complete **CTest70/70**; all prior numerical, exporter, malformed input,
  resource, ownership, explicit stub and CSV-integrity checks retained.
- Strict real Metal source suite **1955 passed,0 skipped,0 failed**,
  **155 files/930 cases**.
- Full strict `tools/validate.sh build --require-metal` passes: full build/CTest,
  source strict suite, real shader compile, compiled matmul56cases/1176calls,
  buffer stress2304calls/72owners/2376creation calls, composed9/resident25/
  optimized30 direct calls, resident36cases/210calls, all-policy45cases/1044calls,
  public API and real CLI acceptance.
- CLI acceptance passes with actual Metal=True and in a separate restricted
  no-device process with Metal=False; no fallback or fake successful GPU work.
- Independent clean C++ consumer build/run passes with result9 and source version.
- Existing normal/optimized Python oracles remain CTest/manual verified; all
  M12/M13 committed measurements retain matched sample/resource integrity.

`tools/validate.sh` is syntax checked and its strict invocation is executed end
to end. It builds all targets, avoiding a stale manually maintained CI target
list. CI uses the same all-target build and CTest, then independently configures,
builds and runs the consumer project with explicit LLVM C/C++/Objective-C++
compilers. CI device availability is not substituted for the named local strict
Metal evidence. No bit-identical/hermetic build or non-macOS full build is claimed.

```sh
tools/validate.sh build --require-metal
./build/sconeml --capabilities
./build/sconeml --program examples/programs/matmul-bias.scone \
  --inputs examples/programs/matmul-bias.json --backend resident
./build/sconeml --program examples/programs/two-bias.scone \
  --inputs examples/programs/matmul-bias.json \
  --backend optimized --explain
```

## Remaining boundaries

The accepted scope is rank0/1/2 homogeneous dense tensor programs, the documented
operator numerical profiles and synchronous ownership. Matmul remains rank2
f32; no batching, arbitrary strides, mixed precision, autodiff or training stack
is implied. Fusion remains bounded/explicit; prepared graph plans do not retain
native compiled pipelines/buffers. Physical fault/OOM injection, GPU memory
sanitizers and process RSS/leak measurements were not performed. The roadmap's
version labels are capability gates; this record does not create a release or
choose the conditional M15+ language/ML/backend directions.
