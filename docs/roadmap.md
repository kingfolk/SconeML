# Compiler core roadmap

The shared boundary is a language-independent, verified `TensorProgram`. The
SconeML parser and OCaml frontend construct that representation and share the
CPU/Metal execution and planning paths through C++ and C ABI 1. Delivery is
tracked in PRs [#63](https://github.com/kingfolk/SconeML/pull/63),
[#64](https://github.com/kingfolk/SconeML/pull/64) and
[#66](https://github.com/kingfolk/SconeML/pull/66).

## M15: Public tensor graph construction and verification

1. [x] Extract signature validation, operation shape inference and whole-graph
   verification from the source parser. Reject invalid metadata before indexing
   operands or doing target work; validate unused inputs and nodes too.
2. [x] Add an owning public builder and a checked graph import API. Preserve the
   homogeneous i32/f32, rank 0/1/2, broadcasting, sum, matmul and numerical
   contracts. Keep prepared graphs immutable and independent of builder storage.
3. [x] Route the source parser through the builder and shared verifier. Keep
   grammar, lexical bindings, decimal literal conversion and source limits in
   the parser, with no new language syntax.
4. [x] Verify malformed graph rejection, source/builder equivalence, ownership,
   CPU results, Metal export/planning and real-device execution when available.
   Exercise graph construction from the independent C++ consumer.
5. [x] Document the public contract and validation evidence in the
   [builder guide](tensor-program-builder.md).

Delivery gate: submit the implementation as a PR, require successful CI and
local strict Metal acceptance, then merge. The associated PR records delivery
and merge status.

This milestone does not add an OCaml frontend, C ABI, persistent device session,
new GPU backend or general SIMT kernel language.

## M16: Prepared-graph execution and C ABI

1. [x] Add a unified prepared-graph execution API, shared by source execution
   and language bindings, with explicit CPU/Metal backend options.
2. [x] Provide a versioned C header and shared library for graph construction,
   checked import/verification, synchronous execution and owning results.
3. [x] Specify handle ownership, borrowed input lifetimes, error conversion and
   ABI version compatibility. Keep C++ exceptions behind the C boundary.
4. [x] Test invalid metadata, failure outputs, result ownership and backend
   parity; build and run an independent pure C consumer.
5. [x] Record local CPU/strict Metal acceptance. Delivery requires CI and merge
   under the shared delivery gate above.

## M17: OCaml graph binding

1. [x] Wrap the C ABI with abstract OCaml graph/program owners and typed
   construction and execution operations; define explicit release/GC behavior.
2. [x] Exercise i32 arithmetic and f32 matmul/broadcast/sum from OCaml on CPU
   and Metal, including changed inputs, error propagation and resource lifetimes.
3. [x] Cover independent cold-start map/sum/matmul execution with a shared CPU
   initialization guard and native-thread acceptance.
4. [x] Add a reproducible OCaml build/test entry point and CI coverage.
   Delivery requires successful CI under the shared merge gate.

## M18: Restricted OCaml PPX

1. [x] Translate a documented expression subset to M17 graph operations, with
   lexical let bindings, explicit tensor inputs and no arbitrary host calls.
2. [x] Preserve source locations and report unsupported syntax at compile time;
   type-check generated construction calls and verify shapes in the core.
3. [x] Test sharing/order/hygiene, diagnostics, CPU/Metal results and an
   independent installed-package consumer. Delivery follows the shared CI gate.

## M19: Reusable compiled Metal sessions

1. [x] Add an owning C++ session for a fixed verified graph/signature, resident
   or optimized plan, kernel policy and device. Retain compiled libraries,
   pipelines, dispatch geometry and command queue across synchronous calls.
2. [x] Keep per-call input uploads, device buffer allocation and owning outputs.
   Validate all bindings before execution; preserve numerical/strict-work rules,
   host-only identities and explicit unavailable-device errors.
3. [x] Instrument actual library/pipeline/queue creation. Demonstrate nonzero
   creation counts and zero repeated-execution compilations, with baseline
   one-shot controls, changed inputs, rejection/recovery and owner lifetimes.
4. [x] Expose additive C ABI session handles/counters and typed OCaml
   Session.create/run/close, with synchronized close, GC fallback and independent
   results. Exercise the installed C/C++/OCaml consumer boundaries.
5. [x] Run full regression and strict Metal acceptance, document observations.
   Delivery requires a PR and merge after CI under the shared delivery gate.

The [session guide](metal-sessions.md) specifies API usage, ownership and counter
semantics. Local Apple M1 acceptance passed all 76 CTest entries, 1,955 strict
source runs (zero skips/failures), the OCaml/PPX suite and independent consumers.
C++/C ABI/OCaml repeated-execution fixtures ran 160/64/160 calls with zero native
library, pipeline or queue creation; one-shot controls recorded nonzero creation.

## M20: Device buffer reuse (follow-on)

- Retain bounded per-session device buffers separately from compiled resources;
  verify warm device-buffer allocation counts are zero while returned host
  results remain independent. M19 retains no buffers between executions.

## Further milestones

- Evaluate a lower-level kernel representation for thread indices, address
  spaces and synchronization only when tensor operations cannot express the
  intended workloads. Add hardware backends against that explicit contract.
