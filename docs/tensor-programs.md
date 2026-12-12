# Typed tensor programs

`prepareTensorProgram(source, signature, TensorDType::F32)` creates an owning,
immutable topological program. The homogeneous dtype is explicit (F32 or I32),
and each value carries its checked dense shape and operand IDs. Let-bound values
retain sharing rather than duplicating their defining operations. `dump()`
exposes dependencies, types, shapes, constants and the selected result.

The grammar supports lexical `let name = expression in expression`, grouping,
left-associative `+`/`-`, higher-precedence `*`, `matmul(expression, expression)`
and `sum(expression[, axis=nonnegative-integer])`. Signed finite decimal/scientific
f32 literals and signed decimal i32 literals are supported. Unary variables,
functions, recursion, casts, mixed dtypes, layouts and batching are excluded.
Input/let names cannot be keywords or operator names. Shadowing is lexical;
self/forward references fail. Existing single-operator APIs are unchanged.

Inputs and map results have rank 0/1/2. Rank 0 has shape `{}` and one element.
Broadcasting aligns trailing axes, including scalar values; 0 with 1 stays 0.
Sum operands remain rank 1/2 with the existing fixed 256-lane adjacent-pair tree.
Matmul remains rank-2 f32 with its ascending-k, separately rounded FTZ profile.
Every operand/result shape, including unused bindings and empty dimensions,
is validated. Extents and counts fit u32 indexing and host byte/capacity ranges;
sum additionally checks padded scratch. The source/input/node/nesting limits
are 1 MiB / 64 / 4096 / 128. Errors include a byte offset for grammar/name issues.

Materialization at every arithmetic, sum and matmul boundary is the composition
contract: no implicit contraction, reassociation or fusion across operators.
F32 constants round to binary32 RNE and signed FTZ. A direct input return copies
its bits without inventing an arithmetic boundary. I32 arithmetic wraps.
Execution is added in the next layers; this first layer prepares and inspects
programs without executing target code.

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
