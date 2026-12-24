# Typed tensor programs

`prepareTensorProgram(source, signature, TensorDType::F32)` creates an owning,
immutable topological program. The dtype of the program is explicit, and is that of
all inputs and constants without another one; [element types](element-types.md)
covers programs with several. The rest of this page is about programs of one type,
and each value carries its checked dense shape and operand IDs. Let-bound values
retain sharing rather than duplicating their defining operations. `dump()`
exposes dependencies, types, shapes, constants and the selected result.

The [public graph builder and verifier](tensor-program-builder.md) also construct
this representation without source parsing. The source frontend uses that same
builder, shape inference and complete graph verification.

The grammar supports lexical `let name = expression in expression`, grouping,
left-associative `+`/`-`, higher-precedence `*` and `/`, unary minus,
`min`/`max`, `sqrt`/`exp`/`log`/`tanh`, one comparison per level, `if`/`then`/`else`,
`matmul(expression, expression)`, `sum(expression[, axis=nonnegative-integer])`,
`transpose(expression[, axes=[...]])` and `reshape(expression, shape=[...])`.
M31 added `min(a)`, `max(a)`, `slice`, `concat`, `gather`, `range`, `broadcast` and
several results separated by commas, and M33 added `scatter_add`; see [movement and
results](movement-and-results.md).
[Elementwise operations](elementwise-operations.md) defines the operators added
in M22, [shapes and views](shapes-and-views.md) those added in M23,
and [elementary functions](elementary-functions.md) those added in M24. Signed finite
decimal/scientific f32 literals and signed decimal i32 literals are supported. User-defined functions and recursion are excluded.
Input/let names cannot be keywords or operator names. Shadowing is lexical;
self/forward references fail. Existing single-operator APIs are unchanged.

Inputs and results have rank 0 to 8. Rank 0 has shape `{}` and one element.
Broadcasting aligns trailing axes, including scalar values; 0 with 1 stays 0.
Sum operands have at least rank 1 and use the fixed 256-lane adjacent-pair tree.
Matmul is f32, needs at least rank 2, broadcasts leading axes and keeps its ascending-k, separately rounded FTZ profile.
Every operand/result shape, including unused bindings and empty dimensions,
is validated. Extents and counts fit u32 indexing and host byte/capacity ranges;
sum additionally checks padded scratch. The source/input/node/nesting limits
are 1 MiB / 1024 / 16384 / 128. Errors include a byte offset for grammar/name issues.

Materialization at every arithmetic, sum and matmul boundary is the composition
contract: no implicit contraction, reassociation or fusion across operators.
F32 constants round to binary32 RNE and signed FTZ. A direct input return copies
its bits without inventing an arithmetic boundary. I32 arithmetic wraps.
Preparation inspects programs without executing target code; the APIs below
execute the prepared representation through production operators.

```cpp
std::array<ShapedTensorArgumentSpec, 3> signature{{
    {"x", 6, {2, 3}}, {"w", 12, {3, 4}}, {"b", 4, {4}}}};
auto program = prepareTensorProgram(
    "let y = matmul(x,w) + b in sum(y, axis=1)", signature);
// x[2,3], w[3,4] -> matmul[2,4]; +b[4] -> [2,4]; sum -> [2].
```

## Materialized CPU execution

`runTensorProgramF32CPU(source, arguments)` and `runTensorProgramI32CPU` prepare
and execute a program. For repeated source validation, retain the prepared
`TensorProgram` and call `executeTensorProgramF32CPU(program, arguments)` (or
I32). This retains the immutable graph/signature, not compiled per-stage JITs.
All supplied names, shapes, counts and nonnull nonempty storage are checked
before target work. Bindings may be reordered, aliased or rebound each call.

Each map, matmul and sum uses its existing production MLIR/JIT implementation.
The execution baseline copies inputs and owns every intermediate host result;
returned storage outlives the graph, inputs and subsequent calls. Rank-0 map
operands use a private length-one view, restoring the public scalar shape.
This does not change broadcasting or add an arithmetic operation. Matmul can
consume the same value twice using distinct internal argument bindings.

No arithmetic is evaluated in a C++ interpreter and no fusion is performed.
The prepared graph is immutable and copyable/movable; execution on a moved-from
graph is rejected. Execution errors propagate and local intermediate owners
are released by scope. Compiled-program caching and device residency are
separate follow-on capabilities, not promises of this baseline API.

## Materialized Metal execution

`runTensorProgramF32GPU` / `runTensorProgramI32GPU` and corresponding
`executeTensorProgram*GPU` prepared-graph APIs execute every stage with existing
Metal exporters/runtimes. F32 accepts an explicit `MatmulKernel` selection;
Baseline remains the default. This one-shot program API allocates per stage;
retain the existing compiled-matmul API when per-object buffer reuse is needed.

The complete graph is exported and preflighted before execution. Nonempty device
work requires Metal and never falls back to CPU or another kernel. Constants,
input returns and empty/K=0 identities need no device; a later nonempty map or
sum still requires one even when its producer was a host identity. Hardware
pipeline/device resource checks remain enforced by each production runtime.
Failure propagates; local host/native owners clean up by scope. Earlier stage
execution is not rolled back if a later physical device failure occurs.

Every operation materializes an owned host output. Its consumer uploads that
value again. `TensorProgramMetalStatistics::stages` reports the actual existing
per-stage Metal counters/timings, identified by graph value ID; failure clears
this call's published statistics. For the 2x3,3x4,bias[4] example the three
stages upload 152 bytes, read back 72 bytes and submit three commands/dispatches.
These are host copies on unified-memory devices, not physical bus traffic.
Legacy map/sum allocation counters remain uninstrumented (zero does not mean
no allocations). Removing these intermediate round trips is M12 work.
