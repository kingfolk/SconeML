# C ABI 1 and prepared-graph execution

`include/sconeml.h` is a C11-compatible header. `SconeMLCAPI` builds a shared
`libsconeml` library with ABI major 1. `sconeml_abi_version()` must match the
caller's `SCONEML_ABI_VERSION`. This version describes the C interface, separately
from the development compiler version; incompatible layouts require a new ABI
major. The [package](install.md#c-and-the-command-line) for Apple silicon holds the
header and a library that needs no LLVM.

## Compatibility

ABI 1 only grows. A program that was compiled with the header of version 0.3.0 or a later one runs
with each newer library, without compiling it again:

- No function, structure or constant is changed or removed. New functions are added.
- Only counts and capacities, `SCONEML_..._COUNT` and `SCONEML_..._CAPACITY`, can become larger. A program
  passes the value that it was compiled with, and gets as many entries as before.
- An operation that was rejected can be accepted by a later version.

The test `c_abi_contracts` compares [the header](../include/sconeml.h) with those of version 0.3.0 and of the
[latest releases](compatibility.md#how-the-tests-compare-versions), and checks that the library exports
each function. The tests `c_abi_0_3_0_*` are
[programs of version 0.3.0](../test/abi/0.3.0), which are built with its header.

## Graphs and execution

Construct a builder with a homogeneous I32/F32 signature, obtain input IDs and
add constants, binary operations, elementary functions, selections, sums, transposes and reshapes, then
finish an immutable program.
Alternatively, import `sconeml_node` metadata through `sconeml_program_import`.
Both use the public core verifier, including checks on unused nodes, topology,
shapes, constants and canonical metadata. The [builder contract](tensor-program-builder.md)
applies unchanged. Numeric constants, inputs and results use explicit uint32
bit patterns: binary32 for F32, two's-complement for I32. No implicit conversions
occur. F32 constants must already follow the finite signed-FTZ contract.

`sconeml_program_execute` takes named input tensors and optional explicit run
options. NULL options select CPU; `sconeml_run_options_default` initializes all
fields. Metal/materialized, resident and optimized backends use existing core
execution. No unavailable-device or alternate-kernel fallback is introduced.
A result view exposes dtype, shape and value bits. Calls on host tensors are
synchronous.

The C++ `executeTensorProgramF32/I32(program, arguments, options, stats)`
provides the common dispatch path used by source execution and the C ABI. It
verifies the graph, options and full binding signature before target planning
and execution. Resident/optimized plans and native resources remain per call;
retaining a program does not retain compiled pipelines or device buffers.

## Functions

`sconeml.h` declares all functions. Those marked "Additive to ABI 1" came after the first
version of the ABI, whose number alone does not tell whether a library has them.

| Functions `sconeml_...` | Subject |
| --- | --- |
| `program_i32_graph`, `program_f32_graph` | [snapshot of a graph](verified-plans.md#translation-validation) for the independent checker |
| `program_affine_i32` | the constants of `x * a + b`, for evidence of version 0.7 |
| `builder_create`, `builder_constant`, `builder_finish` and the operations `builder_...` | constructing graphs |
| `builder_reduce`, `_slice`, `_concat`, `_gather`, `_scatter_add`, `_range`, `_broadcast`, `_shape` | [movement and extrema](movement-and-results.md) |
| `builder_create_typed`, `builder_constant_typed`, `builder_range_typed`, `builder_cast`, `builder_dtype`, `program_import_typed` | [several element types](element-types.md); storage of `SCONEML_F16` is packed |
| `builder_gradients` | the nodes of the [derivatives](gradients.md) of one node by several others |
| `builder_finish_many`, `program_import_many`, `program_execute_many` and the other names with `_many` | [several results](movement-and-results.md#several-results) |
| `run_options_default` | the options of a run: the CPU, unless changed |
| `session_create`, `session_execute`, `session_execute_into`, `session_compilation_statistics`, `session_release` | [sessions](metal-sessions.md), which compile once; NULL options select Resident |
| `buffer_create`, `_write`, `_read`, `_release`, also with `_bytes` for f16 and vectors | device memory |
| `queue_trace_create`, `_overlap`, `_finish`, `_keep`, `_events`, `_release` | [recording the private queue of a verified plan](verified-plans.md#queue-evidence) |
| `session_launch`, `synchronize`, `memory_get_statistics`, `memory_trim` | [device tensors](device-tensors.md): work without waiting |
| `kernel_create`, `kernel_source`, `kernel_launch`, `kernel_release` | [compute kernels](kernels.md#text-form-and-c-abi) as text |
| `kernel_create_verified`, `kernel_launch_verified` | [launching only proven kernels](kernel-verification.md#proof-gated-execution) |
| `kernel_verify_properties`, `kernel_verify` | [proofs](kernel-verification.md); runs the program z3 |
| `tuner_create`, `tuner_next`, `tuner_release`, `tuning_load`, `tuning_save` | [measured selection](autotune.md) |
| `session_profile`, `profile_get_run`, `profile_get_step`, `profile_release`, `builder_label` | the [device time of each step](step-times.md) |

A program has at most 1024 inputs. Of the matmul kernels, `SCONEML_MEASURED` is for sessions
only.

## Ownership and errors

Builders, programs and results are opaque owning handles. Release each owner
once with its matching release function; NULL release is a no-op. All other
handle arguments must be live handles of the correct type from this library.
Arbitrary or dangling pointers are not detectable by this ABI. Serialize use
and release of the same owner. Independent owners do not share mutable builder
or error state.

Signature/node arrays are borrowed only during construction/import and copied.
Finishing copies a snapshot and leaves the builder usable. Programs survive
builder destruction. Tensor storage is borrowed through the synchronous execute
call and is not retained. Results own independent storage, surviving input
changes, later calls and program release. Result views borrow their pointers
until result release. The caller guarantees pointer accessibility for every
declared count; metadata validation cannot establish the size of a C allocation.

Every fallible function returns a status and accepts an optional caller-owned
`sconeml_error`. Errors are per call, bounded to 511 message bytes plus NUL, and
reset on success. Invalid arguments, allocation failures, execution failures and
unknown internal failures have distinct statuses. No C++ exception escapes.
Owned outputs are NULL on failure, node IDs SIZE_MAX and result views empty.
An output slot must not contain an unreleased owner. Failed builder additions
leave it unchanged. Failure after device submission does not undo submitted
work. Physical OOM/device fault injection is not claimed.

## Build and validate

Build `SconeMLCAPI`/`c_api_contracts` in the configured compiler tree. The
independent consumer uses only a C compiler, the header and the shared library:

```sh
cmake --build build --target SconeMLCAPI c_api_contracts --parallel 3
cmake -S examples/c-consumer -B build/c-consumer \
  -DSCONEML_INCLUDE_DIR="$PWD/include" \
  -DSCONEML_LIBRARY="$PWD/build/libsconeml.dylib"
cmake --build build/c-consumer
./build/c-consumer/c_consumer
```

Use the appropriate shared-library filename on another platform. CMake install
rules install the C header and shared library; without `SCONEML_STATIC_LLVM`, the
libraries of LLVM and MLIR remain prerequisites. Only Apple silicon has a package.

`c_api_contracts` validates failure outputs, malformed graph metadata, input
validation before copying, snapshots and owning results. `--require-metal`
requires the independent f32 matmul/broadcast/sum result on all three explicit
Metal backends, alongside CPU. The pure C consumer checks `sum(a+1)=9` after
releasing the builder and program. CI runs the C contracts and pure C consumer;
`tools/validate.sh build --require-metal` includes actual device acceptance.

In `c_api_concurrent_contracts`, independent native
threads cold-start map, sum and matmul together, then check repeated independent
results. All CPU operator families share one native-target initialization
guard instead of registering LLVM's target under separate operator-local guards.
