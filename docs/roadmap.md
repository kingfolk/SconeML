# Compiler core roadmap

The next boundary is a language-independent, verified `TensorProgram`. Both the
SconeML parser and future language frontends should construct that representation
and share the existing CPU/Metal execution and planning paths.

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

## Follow-on milestones (not implemented by M15)

- Define a small C ABI for graph construction and execution, including explicit
  error and ownership rules; wrap it in an OCaml library.
- Add an OCaml computation DSL/PPX that produces the same verified tensor graph.
  Define host/device types and diagnostics before broadening the supported subset.
- Design reusable compiled sessions separately from graph/plan lifetimes, with
  explicit specialization keys, buffer ownership and completion semantics.
- Evaluate a lower-level kernel representation for thread indices, address
  spaces and synchronization only when tensor operations cannot express the
  intended workloads. Add hardware backends against that explicit contract.
