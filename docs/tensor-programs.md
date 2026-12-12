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
