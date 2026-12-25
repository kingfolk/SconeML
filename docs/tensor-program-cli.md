# Tensor program API and CLI

`sconeml --version` prints the version. The C library keeps ABI 1 stable; the C++ and OCaml interfaces may still change between versions.
The supported tensor language/numerical contract is documented in
[typed programs](tensor-programs.md), [resident execution](resident-tensor-programs.md)
and [explicit optimizations](tensor-program-optimizations.md).

## Configure and build

The verified macOS recipe uses LLVM/MLIR22.1.8, CMake4.4.2, SDK15.5 and Apple M1.
LLVM/MLIR22.1 is required by CMake; the Homebrew commands select major22, not a
hermetic package lock. A C++20 compiler/standard library and exceptions are
required. Metal execution needs a usable macOS device in the current process;
CPU and pure plan inspection do not. Other hosts use the explicit Metal stub.

From the repository root on macOS, with the dependencies installed:

```sh
LLVM_PREFIX="$(brew --prefix llvm@22)"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="$LLVM_PREFIX/bin/clang" \
  -DCMAKE_CXX_COMPILER="$LLVM_PREFIX/bin/clang++" \
  -DCMAKE_OBJCXX_COMPILER="$LLVM_PREFIX/bin/clang++" \
  -DLLVM_DIR="$LLVM_PREFIX/lib/cmake/llvm" \
  -DMLIR_DIR="$LLVM_PREFIX/lib/cmake/mlir" \
  -DCMAKE_PREFIX_PATH="$(brew --prefix zstd)"
cmake --build build --parallel 3
./build/sconeml --version
./build/sconeml --capabilities
```

`--capabilities` reports device availability for this process, not support for
every possible program/thread/memory requirement. Each execution checks actual
limits. The documented recipe is repeatable; no bit-identical/hermetic binary
reproducibility or distributed binary package is claimed.

### Linux

Linux has everything but Metal: the CPU backend, plans and Metal source for inspection, the
interpreter and the [verifier](kernel-verification.md) of kernels, the C library and the
OCaml binding. CI tests this on Ubuntu 24.04 for x86-64 and arm64. The first command
installs LLVM and MLIR 22 from apt.llvm.org, build tools and z3, and asks for `sudo`:

```sh
tools/install-linux.sh
cmake -G Ninja -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=clang-22 -DCMAKE_CXX_COMPILER=clang++-22 \
  -DLLVM_DIR=/usr/lib/llvm-22/lib/cmake/llvm
cmake --build build
ctest --test-dir build --output-on-failure --parallel "$(nproc)"
opam exec -- tools/validate-ocaml.sh build
```

The last line needs an opam switch with OCaml 5.4 or later, `dune` and `ppxlib`.

## Run and inspect

```sh
./build/sconeml \
  --program examples/programs/matmul-bias.scone \
  --inputs examples/programs/matmul-bias.json
```

The default backend is CPU. The example returns shape `[2]` and values
`["0x43460000","0x43d80000"]` (198 and432). Successful execution writes exactly
one JSON object to stdout, with version, selected backend, dtype, shape, values
and statistics. A program with several results has a list `results` of shapes and
values instead. CPU statistics are null. Help/version are plain text;
capabilities and explain are JSON. Parser token/AST debug logging no longer
pollutes library or CLI output; source-language semantics are unchanged.

| Backend option | Execution behavior |
| --- | --- |
| `--backend cpu` | Existing production CPU MLIR/JIT operators |
| `--backend metal` | Materialized Metal stages with host intermediates |
| `--backend resident` | One command, private intermediate/scratch buffers |
| `--backend optimized` | Explicit bounded map fusion/private reuse |

GPU selection never falls back to CPU, another kernel or an unoptimized path.
Whole host-only identities still succeed without a device. `--kernel
auto` is the default and selects [blocked matmul](blocked-matmul.md);
`baseline`, `tiled` and `blocked` select one kernel. All give identical bits.
CPU/i32 reject explicit `tiled` and `blocked`. `--optimizations
none|fuse|reuse|both` applies only to the optimized backend; default both is an
explicit consequence of selecting that backend. Ordinary resident remains
unoptimized. See the acceptance documents for performance scopes/limitations.

```sh
./build/sconeml --program examples/programs/two-bias.scone \
  --inputs examples/programs/matmul-bias.json \
  --backend optimized --optimizations both --explain
```

`--explain` prepares without executing target code. CPU exposes the typed
graph/result shape; materialized Metal also indicates required device work;
resident/optimized additionally expose logical buffers/lifetimes, physical
allocations, compute/zero steps and fusion witnesses. These are planned
capacities/decisions, not runtime/RSS measurements. Actual pipeline/device
checks still occur at execution. `--dump-plan PATH` writes this JSON plan before
execution (or alongside explain); the plan can remain useful if execution later
fails. Its destination must have an existing writable parent directory.

`--profile` runs the program and adds the [device time of each step](step-times.md) of that
plan to the result. It requires the resident or optimized backend.

## Input/result schema

A source file contains the tensor expression itself, without test-runner
`@test` annotations. Input is one JSON object with exactly these fields:

```json
{
  "dtype": "f32",
  "arguments": [
    {"name": "a", "shape": [2], "values": ["0x3f800000", "0x80000000"]}
  ]
}
```

The dtype is `f32`, `f16` or `i32`. An argument may have a `dtype` field of its own, and
a result of another type than the program has one too ([element
types](element-types.md)). Unknown fields/options are rejected. Shapes
have rank 0 to 8; scalar shape `[]` owns one value. Extents/counts must satisfy the
program's checked ranges and values must exactly cover each shape. Names must
be valid unique identifiers; all supplied bindings are validated, including
unused ones. At most64 bindings are accepted. Source/input file limits are
1MiB/64MiB respectively; model node/nesting limits are 16384/128.

F32 values are exact `0x` plus eight hex digits, including subnormals, signed
zero and nonfinite inputs. This avoids accidental decimal/binary64 double
rounding and represents values JSON numbers cannot express. F16 values have four hex
digits. Results use the
same lowercase bit-string form. NaN payload/sign are unspecified after
arithmetic; direct input returns preserve original bits. Source f32 literals
remain finite decimal/scientific literals with RNE/signed FTZ. I32 inputs/results
use signed32-bit JSON integers; arithmetic wraps rather than promoting dtype.
There is no automatic shape/dtype/layout conversion.

Runtime statistics expose host-upload/read-back bytes and command/dispatch
counts. Resident/optimized allocation counts/bytes are complete requested
capacities; materialized allocation fields are null because old map/sum paths
are only partially instrumented. `allocationCountersComplete` makes that
boundary explicit. Constant-upload bytes are a subset of total uploads.
Counters are host copies/requested buffers, not physical bus traffic or RSS.

Failures emit no success JSON on stdout. Stderr reports `sconeml: STAGE: MESSAGE`
with stages options/input/frontend/planning/execution. Grammar/name diagnostics
include byte offsets. Exit2 indicates invalid options/input/validation; exit1
indicates runtime/device/compiler failures. Backend/resource validation can
fail during execution. The CLI does not install dependencies or request device
permission itself.

## C++ embedding

For a prepared graph, `executeTensorProgramF32/I32(program, arguments, options,
statistics)` uses the same unified backend dispatch as the source APIs below.
Other languages can use the [C ABI](c-api.md) without C++/MLIR headers.

Include `src/tensor/TensorProgramAPI.h` and link the CMake target
`SconeMLTensorProgramAPI`. It propagates C++20 and required public include paths.
The source integration example in `examples/consumer` uses `add_subdirectory`
and independently builds a consumer target without copying private include
settings. It is source-tree integration, not an installed CMake package.

```cpp
using namespace sconeml::tensor;
std::vector<int32_t> data{1, 2, 3};
std::array<ShapedTensorArgument, 1> args{{{"a", data, {3}}}};
auto result = runTensorProgramI32("sum(a+1)", args);
// result.shape == {}, result.values == {9}; CPU is the default.
```

`runTensorProgramF32` takes explicitly typed float arguments; `TensorProgramRunOptions`
selects the backend, matmul kernel and optional optimization policy. Calls are
synchronous; borrowed values remain valid through return and are never modified
or retained. Results own storage and bindings may be reordered/rebound/aliased.
Errors propagate as C++ exceptions; failed calls clear requested statistics.
The optional Metal report is absent on CPU; incomplete allocation instrumentation
is flagged on materialized GPU. Prior per-operator/program APIs remain available.

For repeated fixed shapes, retain `TensorProgramResidentPlan` (optionally
optimized) and use its typed execute API. This retains the graph/export plan,
not native pipelines/buffers. Standalone compiled-matmul APIs independently
retain JIT/pipeline resources and optional buffers; do not equate those lifetimes.

```sh
cmake -S examples/consumer -B build-consumer -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="$LLVM_PREFIX/bin/clang" \
  -DCMAKE_CXX_COMPILER="$LLVM_PREFIX/bin/clang++" \
  -DCMAKE_OBJCXX_COMPILER="$LLVM_PREFIX/bin/clang++" \
  -DLLVM_DIR="$LLVM_PREFIX/lib/cmake/llvm" \
  -DMLIR_DIR="$LLVM_PREFIX/lib/cmake/mlir" \
  -DCMAKE_PREFIX_PATH="$(brew --prefix zstd)"
cmake --build build-consumer --target consumer --parallel 3
./build-consumer/consumer
```

## Validate

```sh
tools/validate.sh build
# Named real-device regression/resource/CLI evidence; fails without Metal:
tools/validate.sh build --require-metal
```

The script uses an already configured tree, builds all targets and runs CTest.
Strict mode additionally runs the complete source suite and named real-device
resource/API/CLI checks. It performs no dependency installation, network or Git
writes. Set `SCONEML_JOBS` to change build parallelism. CI builds all targets,
runs CTest and independently configures/builds/runs the C++ consumer. See
[M14 acceptance](m14-acceptance.md) for actual evidence and release boundaries.
