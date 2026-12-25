# C ABI 1 and prepared-graph execution

`include/sconeml.h` is a C11-compatible header. `SconeMLCAPI` builds a shared
`libsconeml` library with ABI major 1. `sconeml_abi_version()` must match the
caller's `SCONEML_ABI_VERSION`. This version describes the C interface, separately
from the development compiler version; incompatible layouts require a new ABI
major. The [package](install.md#c-and-the-command-line) for Apple silicon holds the
header and a library that needs no LLVM.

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

The new C++ `executeTensorProgramF32/I32(program, arguments, options, stats)`
provides the common dispatch path used by source execution and the C ABI. It
verifies the graph, options and full binding signature before target planning
and execution. Resident/optimized plans and native resources remain per call;
retaining a program does not retain compiled pipelines or device buffers.

M19 adds `sconeml_session_create/execute/compilation_statistics/release` for
compiled resident/optimized execution. A session retains its own graph snapshot,
libraries, pipelines and queue after program release. The first run allocates
device buffers, kept for later runs up to 1 GiB. M20 adds
`sconeml_session_result_signature` and `sconeml_session_execute_into`, which
writes caller-owned storage without a result owner. NULL session-creation options select Resident, while the general options
initializer still selects CPU. See the [session guide](metal-sessions.md) for
ownership, additive ABI compatibility, counters and examples.

M25 adds device buffers and [compute kernels](kernels.md):
`sconeml_buffer_create/count/write/read/release` and
`sconeml_kernel_create/source/launch/release`. Kernels are text in the form that
guide defines. `c_api_kernel_contracts` covers them.

M26 makes launches asynchronous and adds `sconeml_session_launch`, which binds
those buffers to a session, with `sconeml_synchronize` and
`sconeml_memory_get_statistics/trim`. Reads wait for the results they need. The
[device tensor guide](device-tensors.md) covers order, failures and memory;
`c_api_session_contracts` covers the calls.

M27 adds `SCONEML_MEASURED` for sessions, `sconeml_tuner_create/next/release` and
`sconeml_tuning_load/save`. See [measured selection](autotune.md).

M29 adds the kernel `SCONEML_FAST`; see [fast matmul](fast-matmul.md).

M45 adds `sconeml_session_profile`, `sconeml_profile_get_run/get_step/release` and
`sconeml_builder_label` for the [device time of each step](step-times.md).

M30 adds `sconeml_buffer_create_bytes`, `sconeml_buffer_write_bytes` and
`sconeml_buffer_read_bytes` for kernels over f16 and vectors.

M31 adds `sconeml_builder_reduce/slice/concat/gather/range/broadcast`, the shape
query `sconeml_builder_shape`, and programs with several results:
`sconeml_builder_finish_many`, `sconeml_program_import_many`,
`sconeml_program_result_count`, `sconeml_program_execute_many`,
`sconeml_session_result_count`, `sconeml_session_result_signature_at`,
`sconeml_session_execute_many` and `sconeml_session_launch_many`. A program takes
1024 inputs instead of 64. See [movement and results](movement-and-results.md).

M32 adds `sconeml_builder_gradients`, which writes the node IDs of the derivatives
of one node by several others. See [gradients](gradients.md).

M33 adds `sconeml_builder_scatter_add`, the reverse of `gather`. See [movement and
results](movement-and-results.md).

M34 adds `sconeml_kernel_verify`, which runs the program z3. See
[kernel verification](kernel-verification.md).

M34 adds the dtype `SCONEML_F16`, whose storage is packed, the operation
`SCONEML_CAST`, and dtypes of single inputs and nodes:
`sconeml_builder_create_typed`, `sconeml_builder_constant_typed`,
`sconeml_builder_range_typed`, `sconeml_builder_cast`, `sconeml_builder_dtype` and
`sconeml_program_import_typed`. See [element types](element-types.md).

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

Local acceptance (LLVM/MLIR 22.1.8, Apple M1): all 73 CTest entries and
1,955 strict source runs passed, with zero source skips/failures. The strict
validation script passed including all C ABI CPU/Metal backend checks. Both the
build-tree and installed-header/shared-library pure C consumers returned 9.

The OCaml integration adds `c_api_concurrent_contracts`: independent native
threads cold-start map, sum and matmul together, then check repeated independent
results. All CPU operator families now share one native-target initialization
guard instead of registering LLVM's target under separate operator-local guards.
