# Reusable compiled Metal sessions (M19, M20)

A session owns a verified graph snapshot, its resident/optimized plan, generated
shaders, compiled libraries/functions/pipelines and dispatch geometry. All
sessions and [compute kernels](kernels.md) of a process share the default Metal
device and one command queue (M26). Creation performs verification, export, planning and
compilation once. Repeated synchronous executions bind new host data and reuse
those resources. The source program and builder can be destroyed after creation.

This guide covers calls on host tensors. [Device tensors](device-tensors.md) feed
the results of one call to the next without copies or waiting. [Step
times](step-times.md) show where the device spends the time of a program.

The signature (names, dtype, shapes and counts), backend, matmul kernel,
optimization policy and device remain fixed for that session. Create another
session to change them. Only `Resident` and `Optimized` are supported; defaults
select Resident/Baseline. CPU and materialized Metal remain available through
the existing one-shot APIs. There is no process-wide compilation cache.

## C++

Link `SconeMLTensorProgramAPI` as in `examples/consumer` and include
`src/tensor/TensorProgramSession.h`. Given an immutable `TensorProgram program`
and correctly typed arguments:

```cpp
using namespace sconeml::tensor;
TensorProgramRunOptions options{TensorProgramBackend::MetalOptimized};
TensorProgramMetalCompilationStatistics cold;
auto session = compileTensorProgramMetal(program, options, &cold);
TensorProgramResidentStatistics warm;
auto first = session.executeF32(arguments, &warm);
// Change the host values, preserving the fixed signature.
auto second = session.executeF32(arguments, &warm);
assert(warm.compilation == MetalCompilationEvents{});
```

Use `executeI32` for i32 graphs. The session is a move-only RAII owner; a moved
owner rejects use. `program()`, `plan()`, `options()` and
`compilationStatistics()` expose immutable metadata borrowed from the live
owner. Serialize use, moves and destruction of the same session. Results own
their storage and survive subsequent runs and session destruction.

## C ABI 1

The additive `sconeml_session` API uses the existing graph, options, tensor and
result types. Existing ABI 1 layouts and entry points are unchanged; clients
using session symbols require a library containing M19 or later. Checking the
ABI major alone does not detect the presence of additive symbols.

```c
sconeml_session *session = NULL;
sconeml_result *result = NULL;
sconeml_error error;
sconeml_compilation_statistics cold;
sconeml_session_run_statistics warm;
/* program and inputs have already been constructed. */
if (sconeml_session_create(program, NULL, &session, &cold, &error) != SCONEML_OK)
  /* handle error */;
/* NULL options select Resident for session creation. */
if (session) {
  sconeml_status status = sconeml_session_execute(
      session, inputs, input_count, &result, &warm, &error);
  if (status == SCONEML_OK) {
    /* Inspect/copy result with sconeml_result_get_view. */
    sconeml_result_release(result);
  }
  sconeml_session_release(session);
}
```

Initialize explicit options with `sconeml_run_options_default` and then set
`backend = SCONEML_RESIDENT` or `SCONEML_OPTIMIZED`: the general options helper
still defaults to CPU. `sconeml_session_compilation_statistics` returns the
immutable creation snapshot. Statistics destinations are optional and cleared
on failure; owned output slots are NULL on failure. As with other C owners,
serialize use/release, release once, and treat result views as borrowed until
result release. `sconeml_session_release(NULL)` is safe.

## OCaml and PPX

Sessions accept programs constructed by either the ordinary graph API or the
restricted PPX. The phantom dtype remains attached to the session:

```ocaml
open Scone
let program = Kernel.compile I32 [|"a",[|3|]|]
  [%scone fun a -> sum (a + 1)]
let session = Session.create ~backend:Optimized program
let () = close_program program
let run values = Session.run_with_statistics session
  [|"a", tensor_i32 ~shape:[|3|] values|]
let () = Fun.protect ~finally:(fun () -> Session.close session) (fun () ->
  let first, _ = run [|1l;2l;3l|] in
  let second, stats = run [|4l;2l;3l|] in
  assert (bits first = [|9l|] && bits second = [|12l|]);
  assert (stats.library_compilations = 0L);
  assert (stats.pipeline_creations = 0L);
  assert (stats.command_queue_creations = 0L))
```

`Session.run` returns just the tensor; `Session.compilation_statistics` returns
the creation snapshot. `Session.close` is idempotent, with a GC finalizer as
fallback. Later use raises `Invalid_argument`. Each owner has its own mutex,
serializing run/statistics/close across OCaml domains. The synchronous binding
keeps the calling domain's runtime lock as documented in the
[binding guide](ocaml-binding.md). Results are copied to independently owned
OCaml storage before the temporary C result is released.

## Per-call work and errors

Each run validates all bindings, including unused declared inputs, before
native work. Names, duplicates, dtype, exact shape/count and nonempty input
pointers must match the fixed signature. Inputs are borrowed only during that
synchronous call. A failed binding does not invalidate the session; a later
valid call can reuse it. No unavailable-device fallback is introduced.

The first successful execution allocates the plan's device buffers. Later calls
reuse them, so warm `buffer_allocations` is zero and `retained_buffer_bytes`
reports the retained total. Retention is bounded: the whole set is kept only if
it fits `TensorProgramRunOptions::maxRetainedBufferBytes` (C++; default 1 GiB, 0
disables). C and OCaml use the default. A plan above the limit allocates per
call as before. A native failure discards the set; a rejected binding does not.

Inputs and constants are still uploaded on every call and zero producers are
still initialized. Command buffers and host results are per call, so results
never alias session storage. Consecutive compute steps share one compute
encoder. Since M33 the plan states which steps must wait (`waits`): a barrier
comes before a step that uses a buffer written since the last barrier, or that
writes one used since then. Other steps may run at the same time.

Empty/identity outputs preserve the existing numerical rules and exact input
bits. A host-only plan creates no Metal resources and works with the stub.
Unused nonempty computations still obey strict-work rules and can require a
device even when the final result is a host identity.

## Measurement and acceptance

Creation statistics count actual calls to `newLibraryWithSource`,
`newComputePipelineStateWithFunction` and `newCommandQueue`. Per-run counters
measure deltas at those same native call sites, using thread-local observation
counters. They count API invocations, including possible driver cache hits;
they do not measure internal compiler passes. Warm zero therefore means these
creation APIs were not called. Library resources are kept alive across the
creation autorelease pool and released with the session.

For the tested f32 `sum(matmul(x,w)+b+b, axis=1)` graph on Apple M1:

| Policy | Creation libraries/pipelines/queues | Warm libraries/pipelines/queues | Warm dispatches |
| --- | --- | --- | --- |
| Resident | 4 / 4 / 0 | 0 / 0 / 0 | 4 |
| Optimized (map fusion) | 3 / 3 / 0 | 0 / 0 / 0 | 3 |

Only the first session, kernel or device buffer of a process creates the queue; a
session that does so reports 1.

Warm calls upload 88 bytes and read back 8 bytes for this fixture; buffer
allocations occur only in the first call. `retained_buffer_bytes`
describes library-owned device buffers, not driver-internal caching. A
multi-pass sum compiles one pipeline and reuses it for both dispatches. One-shot
resident controls still create 4 libraries and 4 pipelines per call.

C++ creation `prepareMs` and C/OCaml `prepare_ms` include graph verification,
export, planning and native setup. C++ per-run Metal phase times describe native
execution only, excluding language-boundary copies and host binding validation.
For the existing one-shot resident path, native `prepareMs` now includes the
temporary executor and queue setup; queue setup previously occurred during
encoding. These are observations, not timing thresholds or speedup claims.

Run `tools/validate.sh build --require-metal` and
`opam exec --switch sconeml -- tools/validate-ocaml.sh build --require-metal`.
The new contracts exercise 160 C++, 64 C ABI and 160 OCaml main fixture repeats,
plus ownership, changed inputs, rejection/recovery, i32 wrapping, zero producers,
multi-pass sums, explicit stub behavior and OCaml domain/GC use. Independent
C++, C and installed OCaml consumers exercise the public boundaries.

## Host boundary (M20)

`TensorProgramMetalSession::executeBytes` takes signature-ordered raw input bits
and writes caller-owned output storage. The C ABI adds
`sconeml_session_result_signature` and `sconeml_session_execute_into` on top of
it, and `sconeml_session_execute` uses the same path. OCaml `Session.run` writes
directly into the returned tensor. Each input and the output is therefore copied
once, between host storage and the shared Metal buffer. Output storage must not
overlap an input; its contents are unspecified after a native failure.

Median warm latency on Apple M1 (21 samples, milliseconds, observational):

| OCaml workload | Before M20 | M20 |
| --- | ---: | ---: |
| `a+b`, 1024x1024 | 6.65 | 1.48 |
| `sum(a)`, 1024x1024 | 1.83 | 0.65 |
| `matmul`, 1024x1024 | 47.87 | 38.57 |
| `matmul`, 512x512 | 9.78 | 8.68 |
| `sum(matmul(x,w))`, 2x3 by 3x4 | 0.18 | 0.26 |

Small graphs are dominated by command submission and vary by about 0.1 ms
between runs; M20 does not improve them. Reproduce with
`build/session_benchmark 21` (C++, with phase times) and
`dune exec --root bindings/ocaml bench/session_bench.exe -- 21`, setting the
library variables as `tools/validate-ocaml.sh` does.
