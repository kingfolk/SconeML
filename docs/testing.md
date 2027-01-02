# Testing

```sh
cmake --preset macos   # or linux
cmake --build build --parallel 3
ctest --test-dir build --output-on-failure --parallel 3
```

This runs all C++ and C tests. A test that needs Metal passes without a device and says what it
skipped, so the same commands work on Linux.

While you work, build only the test that you need, or leave out the [proofs](#proofs-of-kernels), in
which most of the time goes:

```sh
cmake --build build --target shape_contracts && ./build/shape_contracts
ctest --test-dir build --output-on-failure --parallel 3 -LE proof
```

If [ccache](https://ccache.dev) 4.8 or later is installed, CMake uses it, also for objects that another copy of the
repository has compiled. `-DCMAKE_CXX_COMPILER_LAUNCHER=` turns it off, and the same with `C` and
`OBJCXX`. Packages are always compiled from nothing.

Two scripts add the rest. They install nothing and use neither the network nor Git:

```sh
tools/validate.sh build --require-metal
(cd proof && lake build && python3 check.py)
export SCONEML_METAL_CHECKER="$PWD/proof/.lake/build/bin/sconeml-proof"
opam exec --switch sconeml -- tools/validate-ocaml.sh build --require-metal
```

The first builds everything, runs CTest, and then every check of the device in a mode that
fails without one. The second tests the [OCaml binding](ocaml-binding.md), its syntax and the
examples in these [documents](#documents). It also tests [checked plans](verified-plans.md) if
`SCONEML_METAL_CHECKER` names their checker, which Lean 4.24.0 builds; with `--require-metal` it
fails without one. `SCONEML_JOBS` sets the number of parallel jobs, 3 by
default.

One command does all of this for a commit, and also builds the programs in `examples` that use
SconeML from C++ and C and runs the tests of the proofs:

```sh
export SCONEML_LEAN=/path/to/lean-4.24.0-darwin_aarch64
tools/validate-commit.sh        # HEAD, or name another commit
```

It works on a copy of the sources in `build-validation`, so you can go on editing, and runs
together what does not depend on each other. At the end it prints the commit and its tree. The
output of each part is in `build-validation/logs`. The copy is kept, so the next run compiles only
what changed; after a change of the CMake files it builds everything anew. It uses `dune` from the path or
from the opam switch `sconeml`, and all cores but two unless `SCONEML_JOBS` is set. It
[keeps the answers of z3](#answers-of-z3) in `~/Library/Caches/sconeml/z3`, or on Linux in
`~/.cache/sconeml/z3`; `SCONEML_Z3_CACHE` names another folder, and `none` asks z3 everything.

On GitHub, macOS runs all tests with the latest OCaml. Linux runs them on x86-64 and arm64 with
the oldest supported OCaml and without Metal, and once more with [sanitizers](#sanitizers). The
OCaml binding and the checker in Lean have jobs of their own.

These jobs keep compiled objects with ccache, so a pull request compiles only
what differs from the last run on main. Each run on main fills the cache; on macOS it only builds.
The package of a release is always compiled from nothing. The OCaml libraries come from a cache
too, which is made anew each week and for each version of the compiler.

If a test on macOS fails there, the last step of the job prints the crash reports of the system.
One abort is not explained yet: `matmul_kernel_family_contracts` stopped once without a message
on 2026-12-27, in a repeated run for [#121](https://github.com/kingfolk/SconeML/pull/121). The same
test passed in all other runs that we looked at, also with sanitizers. If it happens again, the
report says where. Since this job checks only [a sample](#proofs-of-kernels) of these kernels now, it
is less likely to see that abort again; `tools/validate.sh` still checks all of them on a Mac.

## Kinds of tests

- [Source tests](#source-tests) are files with a program, its inputs and what is expected of it.
  The program `tester` runs them. They are the place for a new case of an existing operation.
- [Contracts](#contracts) are C++, C and OCaml programs that test what a file cannot say:
  ownership, failures, random programs, resources.
- [Independent references](#independent-references) compute expected numbers without SconeML.
- [Proofs](#proofs-of-kernels) cover all sizes of the built-in kernels.
- [Documents](#documents) are tested too.

No test has a limit for speed. Benchmarks print what they measure, and the tests of their data
check that it is complete, not that it is fast.

## Source tests

A file under `test` holds one or more programs with their configuration and assertions: `.ml`
for source programs, `.mlir` for IR. The [test layout](test-layout.md) lists the files by
subject.

```sh
./build/tester                                          # everything
./build/tester --file let.ml                            # one file
./build/tester --file test/tensor/polynomial.ml --run kernel
./build/tester --suite test/semantics                   # one folder
./build/tester --suite test/acceptance_m2 --case w32-n033 --run metal
./build/tester --require-metal
```

`--file` takes a path, a path below `test`, or a file name that is unique. `--case` and `--run`
select by exact name; runs that a selected run is compared with are included. A selection
without a match, an ambiguous name, a bad configuration and a failed assertion make the exit
status nonzero. The summary counts files, cases and runs.

Whether a device is needed is decided for each run, so a skipped Metal run does not skip the CPU
runs beside it. `--no-metal` behaves as if there were no device; `--require-metal` makes skipped
runs fail. Errors in a program, its shapes or its launch are reported before a run is skipped,
and programs without any work for the device run everywhere.

### File format

A source test looks like this:

```ocaml
(* @test
version: 1
input: source
runs:
  - name: cpu
    pipeline: tensor-cpu
  - name: kernel
    pipeline: tensor-gpu-ir
*)
(* @assert:cpu:result
[4, 9, 16]
*)
(* @assert:kernel:ir-check
CHECK: gpu.func @tensor_map
CHECK: scf.if
CHECK: memref.load
CHECK: memref.store
*)
let ts = [1, 2, 3] in ts * ts + 2 * ts + 1
```

`version`, `input` and `runs` are required, and each run has a `name` and a `pipeline`. A run
can have further fields, depending on its pipeline:

| Field | Meaning |
| --- | --- |
| `arguments` | a list of inputs with `name` and `values`; where the pipeline needs it, also `shape: [R, C]` and `dtype` |
| `profile` | the numerical rules that the test relies on, required for f32 |
| `threads-per-group` | the width of the thread groups, for some Metal pipelines |

f32 values are decimal, `inf`, `-inf`, `nan` or the bits as `0xXXXXXXXX`.

Unknown or repeated fields, assertions for unknown runs, assertions that the pipeline does not
support, and runs without an assertion fail before anything runs. Each run starts from the
source again, so one cannot change what another sees.

#### Several cases in one file

A line `(* @case NAME *)` starts a case and ends the one before:

```ocaml
(* @case add *)
(* @test
version: 1
input: source
runs:
  - name: cpu
    pipeline: tensor-input-cpu
    arguments:
      - name: a
        values: [2, 3]
*)
(* @assert:cpu:result
[3, 4]
*)
a + 1

(* @case square *)
(* @test
version: 1
input: source
runs:
  - name: cpu
    pipeline: tensor-input-cpu
    arguments:
      - name: a
        values: [4, 5]
*)
(* @assert:cpu:result
[16, 25]
*)
a * a
```

Each case is complete in itself. Run names can repeat in other cases, and comparisons stay
within a case. Case names consist of ASCII letters, digits, underscores and hyphens. Marker-like
text in strings, nested comments and assertions does not start a case.

All cases of the selected files are checked before any of them runs, also those that the
selection leaves out. A failure names `path.ml#case [run]` and the line where the program starts;
the other cases still run.

#### IR files

IR tests use `//` comments, and each block ends with `// @end`:

```mlir
// @test
// version: 1
// input: mlir
// runs:
//   - name: rejected
//     pipeline: tensor-msl
// @end
// @assert:rejected:error
// stage: msl-export
// op: builtin.module
// message: exactly one gpu.module
// @end
module {}
```

An expected output stands in the same file, as in
[shared_square.mlir](../test/kernel_lowering/shared_square.mlir). An IR file has one case.

#### The older format

The files directly in `test` have blocks `@letalg:opt` and `@runner:cpu` instead, for the IR and
the result of a scalar program. New tests do not use them. Both formats cannot be mixed in one
case.

### Assertions

| Kind | Meaning |
| --- | --- |
| `result` | the values, one number or an array; `4` is not `[4]` |
| `shape` | the shape of the result, `[]` for a scalar |
| `compare` | the same result, and shape, as an earlier run of the case |
| `ir-equal` | the same IR after parsing; locations and printed names do not matter |
| `ir-check` | directives of LLVM's FileCheck for the IR |
| `text-equal` | the same text, but for white space around it |
| `text-check` | directives of FileCheck for a text such as Metal source |
| `effects` | the memory effects of a map |
| `entrypoint` | the name of the exported function |
| `source-unchanged` | `true`: lowering keeps the IR that it reads |
| `success` | `true`: the pipeline finishes |
| `error` | a failure: `stage`, `message` and optionally `op` |

f32 results are compared by their bits, but every NaN equals every other. Zeros of different
sign are different.

Runs with shapes must state the expected `shape` and either `result` or `compare`, unless they
expect an error; a mere `success` is not enough.

An `error` passes only if the failure happens at the stated stage: `parse`, `frontend`,
`verify`, `optimize`, `cpu-lowering`, `gpu-lowering`, `msl-export`, `metal-compile`,
`cpu-execute` or `metal-execute`. A mistake in the test itself therefore never looks like an
expected error.

FileCheck can also show that a value is computed once and used twice:

```text
CHECK: %[[ELEMENT:.*]] = memref.load
CHECK-NEXT: %[[SQUARE:.*]] = arith.muli %[[ELEMENT]], %[[ELEMENT]] : i32
CHECK-NEXT: %[[TWICE:.*]] = arith.addi %[[SQUARE]], %[[SQUARE]]
```

Where a file has the complete expected output, keep it that way instead of checking for single
words.

### Pipelines

A pipeline names the part of SconeML that a run calls.

[Tensor programs](tensor-programs.md), with `arguments` that have a `shape` and, for f32,
`dtype`. The f32 pipelines require the profile `f32-composed-materialized-v1`:

| Pipeline | What it runs |
| --- | --- |
| `program-f32-cpu`, `program-i32-cpu` | the CPU backend |
| `program-f32-metal`, `program-i32-metal` | the materialized Metal backend |
| `program-f32-resident-metal`, `program-i32-resident-metal` | the resident backend |
| `program-f32-optimized-metal`, `program-i32-optimized-metal` | the optimized backend |
| `program-f32-tiled-metal`, `program-f32-tiled-resident-metal`, `program-f32-tiled-optimized-metal` | the same with the matmul kernel `Tiled16` |
| `program-f32-plan`, `program-i32-plan` | the typed graph as text, without running it |

Functions for a [single expression](README.md#early-interfaces):

| Pipeline | What it runs |
| --- | --- |
| `tensor-input-cpu`, `-metal`, `-ir` | [i32 vectors](external-tensor-input.md) |
| `shaped-input-cpu`, `-metal`, `-ir`, `-gpu-ir`, `-msl` | i32 with shapes, [on the CPU](shaped-tensor-cpu.md) and [on Metal](shaped-tensor-metal.md) |
| `shaped-f32-cpu`, `-metal`, `-ir`, `-gpu-ir`, `-msl` | [f32](f32-execution.md); profile `f32-ftz` |
| `sum-f32-cpu`, `-metal`, `-ir`, `-msl` and the same with `i32` | [sums](sum-execution.md); profile `f32-sum-tree256-ftz` for f32 |
| `sum-f32-materialized-metal`, `sum-i32-materialized-metal` | sums of maps that pass through host memory |
| `matmul-f32-cpu`, `-metal`, `-ir`, `-msl`, `-tiled-metal`, `-tiled-msl` | [products](matmul-execution.md); profile `f32-matmul-korder-ftz` |

The [first language](early-language.md) and its tensor literals:

| Pipeline | What it runs |
| --- | --- |
| `letalg` | translation to the dialect LetAlg, or verification of IR |
| `letalg-opt` | also the passes for scopes and closures, canonicalization and CSE |
| `scalar-cpu` | a scalar program on the CPU |
| `tensor-cpu`, `tensor-metal` | a program with a tensor literal |

Single steps for IR files:

| Pipeline | What it runs |
| --- | --- |
| `verify` | only the verifier |
| `tensor-effects` | the memory effects of a map |
| `tensor-scf` | lowering of a map to a loop |
| `tensor-gpu-ir` | [lowering](gpu-kernel-lowering.md) of a map to GPU IR |
| `tensor-msl` | the same and the [export](metal-exporter.md) to Metal source |
| `metal-compile` | the same and compilation by Metal, without running it |
| `tensor-cpu-ir`, `tensor-metal-ir` | running a map |

The last two need the inputs as `tensor-input`, an array beside `runs`. The module must have
exactly one function with an input buffer, an output buffer and one map; see
[031-shared.mlir](../test/acceptance/ir/031-shared.mlir). The CPU run also checks that memory
around the buffers stays as it was.

## Contracts

These programs are CTest tests, most with the name of the program. Those for a device accept
`--require-metal`, which `tools/validate.sh` passes.

| Tests | Subject |
| --- | --- |
| `elementwise_contracts` | elementwise operations on all backends, against an oracle on the host; fusion |
| `shape_contracts` | random graphs of movements, reductions and batched products of any rank, against an interpreter |
| `mixed_type_contracts` | random graphs of several element types, and all casts of f16 values |
| `gradient_contracts` | gradients, against exact directional derivatives |
| `elementary_contracts` | the error and the bits of `sqrt`, `exp`, `log` and `tanh`; `--exhaustive` runs all 2^32 arguments |
| `matmul_blocked_contracts`, `matmul_fast_contracts` | the kernels [`Blocked`](blocked-matmul.md) and [`Fast`](fast-matmul.md), also with data chosen to break them |
| `tensor_program_*` | graphs, plans and backends of tensor programs: malformed graphs, ownership, limits, resources |
| `tensor_program_session_contracts` | [sessions](metal-sessions.md) |
| `profile_contracts` | [step times](step-times.md) |
| `runtime_contracts`, `runtime_stub_contracts` | device memory and work without waiting; the second one as on a system without Metal |
| `kernel_contracts` | the [kernel language](kernels.md), with random expressions in the interpreter and on Metal |
| `kernel_verify_*` | the verifier: known verdicts, conditions of launches, and random kernels whose proofs the interpreter must not contradict |
| `solver_cache_contracts` | which [answers of z3](#answers-of-z3) are kept for the next run |
| `kernel_values_contracts`, `kernel_symbolic_contracts` | the interpreter on symbols: its rules on random expressions, and random kernels, against runs on numbers |
| `sconeml_specification_lock_contracts`, `kernel_launches_contracts` | [what keeps kernels from cheating](kernel-check.md#kernels-by-someone-else): fewer sizes, special sizes, other specifications and false certificates; random conditions of launches against trying all sizes |
| `general_equality_*`, `sconeml_general_proof_contracts` | [proofs for all sizes](kernel-equality.md#all-sizes): kernels that are wrong for a few sizes, false invariants, and random changes, of which no wrong one may be proven |
| `agent_benchmark_contracts` | the [tasks for agents](agents.md): each can be solved, kernels that agents wrote stay accepted, cheating does not help, and changed kernels that are accepted give right results |
| `equality_*` | [proofs of results](kernel-equality.md): known verdicts, tensor programs against the CPU backend, the built-in kernels, and random changes of them, of which no wrong one may be proven. `rows` writes the greatest or least number of a row in many ways, right and wrong |
| `c_api_*` | the [C library](c-api.md), also from several threads |
| `sconeml_cli_contracts` | the [command line tool](tensor-program-cli.md) |
| `self_test_contracts` | the [self-test](self-test.md) of the tool finds wrong numbers |
| `*_stub_contracts` | the code that replaces Metal on other systems; it is built and tested on macOS as well |
| `runner_contracts`, `*_runner_contracts`, `grouped_spec_contracts` | `tester` itself: wrong tests must fail, with the expected reason |
| `*_observations` | the data of older measurements in `docs/benchmarks` is complete |
| `version_contracts`, `documentation_links` | [versions](releasing.md) and documents agree |
| `programs_1_0`, `check_interface.py` | [programs that 1.0 accepts](compatibility.md#programs-that-10-accepts), and the OCaml interfaces of the [latest releases](compatibility.md#how-the-tests-compare-versions) |
| `sconeml_answers_1_0` | [commands that 1.0 accepts](compatibility.md#commands-that-10-accepts), with their JSON |
| `c_abi_contracts`, `c_abi_0_3_0_*` | the C header only grows, and [programs of version 0.3.0](c-api.md#compatibility) still run |

The other names belong to the functions for a single expression. They check in particular that
inputs may overlap and stay as they are, that results outlive inputs and compiled objects, that
an altered IR or Metal program is rejected, and that limits hold, with sizes that no test could
allocate.

The binding has its own programs in `bindings/ocaml/test`: `contracts`, `session_contracts`,
`device_contracts`, `tune_contracts`, `kernel_contracts`, `mixed_contracts`, `file_contracts`,
the examples `transformer_contracts`, `training_contracts`, `gpt2_contracts` and
[`digits_contracts`](verified-plans.md#a-trained-network), [`step_contracts`](verified-plans.md#gradients)
and [`state_contracts`](verified-plans.md#state-on-the-device)
with 200 checked updates against those of another process, for all placements of the stages, and Python
scripts that check the messages of the compiler for wrong programs. `gpt2_check` compares with
the published weights if `SCONEML_GPT2_DIR` names a folder that has them; see [model
files](model-files.md).

## Independent references

The expected numbers of the folders `test/acceptance*` and of some others come from Python
programs in `test/reference`. They follow the numerical rules with integers and exact fractions
and never read a result of SconeML, so an error in the compiler cannot enter the expectation.

CTest runs each of them with `--check`, which compares the files and writes nothing:

```sh
python3 test/reference/generate_m4.py --check
```

Without `--check` a program writes its files again. Change such a file only through its program.

| Program | Files |
| --- | --- |
| `generate.py` | `acceptance`: maps over i32 |
| `generate_m2.py` | `acceptance_m2`: one to three inputs, around the sizes of thread groups |
| `generate_broadcast.py`, `generate_gpu_broadcast.py`, `generate_shaped_gpu.py`, `generate_m3.py` | `shaped_input/broadcast`, `broadcast_gpu`, `shaped_gpu`, `acceptance_m3`: shapes and broadcasting |
| `generate_m4.py` | `acceptance_m4`: f32 with exact rounding |
| `generate_sum.py`, `generate_m6.py` | sums, and `acceptance_m6`: sums of maps |
| `generate_matmul.py`, `generate_m10.py` | products, and `acceptance_m10`: across tiles |
| `generate_m11.py`, `generate_m12.py`, `generate_m13.py` | `acceptance_m11` to `acceptance_m13`: tensor programs, resident and optimized |

The Metal source in `test/reference/msl` was written by hand and is compared as a whole. If a
shader changes on purpose, change it there by hand too.

## Proofs of kernels

`sum_kernel_*`, `matmul_kernel_*` and `map_kernel_*` test the built-in kernels in several ways:

- the tests of launches run them in the interpreter, also without Metal;
- the proofs show with z3 that the [reductions](kernel-verification.md#built-in-reductions),
  [matmuls](kernel-verification.md#built-in-matmuls) and
  [maps](kernel-verification.md#built-in-maps) have no data race and no index outside a buffer,
  whatever the sizes;
- those named `family` check that these are the proofs of all kernels that programs can use;
- the refutations change kernels so that they are wrong, and expect that the proof fails.

The proofs are split into four tests each, which can run in parallel.

`matmul_kernel_family_contracts` looks at 177184 kernels, which takes minutes, and far longer with
sanitizers. It compares texts that do not depend on the machine, so on GitHub only the Linux tests for
arm64 check all of them, as does a build on your machine. The other jobs take one of 16 blocked kernels,
still with every pair of values of their shapes. The CMake option `SCONEML_KERNEL_FAMILY_STEP` sets the
size of the sample; 1 is all kernels.

### Answers of z3

Most tests that prove something ask z3 the same questions in each run. The program `solver_cache`
stands between them and z3 and remembers the answers:

```sh
export SCONEML_Z3="$PWD/build/solver_cache" SCONEML_Z3_CACHE=/path/to/a/folder
ctest --test-dir build --output-on-failure --parallel 3
```

An answer counts only for exactly the same script, arguments and version of z3, so a change of a
kernel or of the verifier asks again. Only `sat` and `unsat` are kept. After a time limit or an
error z3 is asked again. `SCONEML_Z3_PROGRAM` names the solver if it is not the `z3` on the path,
and `SCONEML_Z3_CACHE_REFRESH=1` asks everything again and keeps the new answers.

On GitHub, pull requests use the answers of the last run on main. Runs on main and of a release
ask z3 everything. The tests on macOS have the same version of z3 as Linux, which
`tools/install-linux.sh` names, and use its answers; the check of the package has the z3 of Homebrew.
Without these variables, as in the first example of this page, there is no cache.

## Documents

`documentation_links` checks that links between documents lead to a file and a heading that
exist, and that the [index](README.md) names every guide and the [history](history/README.md)
every record:

```sh
python3 test/runner/DocumentationChecks.py
```

`tools/validate-ocaml.sh` also builds and runs the OCaml examples of all documents against the
installed package:

- A block that begins with `open Scone` or `module C = Scone.Compute` is a program.
- A document with the line `<!-- one program -->` is one program: its blocks follow each
  other, as in the [tutorial](tutorial.md).
- A block of the kind `text` after a program is its exact output.
- Without Metal, programs are only built, and those of one document run up to the line
  `<!-- from here on with Metal -->`.

Other blocks are fragments and are not checked.

## Sanitizers

The presets `linux-sanitizers` and `macos-sanitizers` build everything in `build-sanitizers` with
the address and undefined-behavior sanitizers of Clang. On Linux they also report memory that is never
released. LLVM itself is not instrumented, which on macOS needs an option for its use of
`std::vector`:

```sh
ASAN_OPTIONS=detect_container_overflow=0 ctest --test-dir build-sanitizers --output-on-failure
```

Machine code from the CPU backend and shaders are not instrumented either.
`agent_benchmark_contracts` is left out, since Python cannot load such a library. On macOS,
`sconeml_cli_contracts` takes far more than ten minutes: it starts a process per call, and the
shader cache of the system is slow with this memory allocator.

## Notes for changes to the runner

The runner links FileCheck as a library and starts no other program. LLVM 22.1 has its execution
engine in the monolithic libraries of MLIR and LLVM; all targets link these, since a mix with
the libraries of single components would duplicate the type IDs of MLIR.

C++ tests read their programs from the same files with `readCases`, or `readCase` for a file with
one case or a stated name. Add an adapter for a pipeline in `test/runner/Pipelines.cpp`, and what
it accepts in `TestSpec.cpp`.
