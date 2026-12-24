# Elementwise operations (M22)

These operations join add, subtract and multiply in `TensorProgram`, the builder,
the C ABI, the source syntax, OCaml and the PPX. Operands broadcast like those of
the existing arithmetic, and results have the operand dtype.

| Operation | f32 | i32 |
| --- | --- | --- |
| Divide | Correctly rounded quotient, signed FTZ | Rejected |
| Minimum, Maximum | `-0 < +0`; any NaN operand gives NaN | Signed |
| Less, Equal | 1 or 0; false for NaN | 1 or 0, signed |
| Select(c, a, b) | `a` where `c` is nonzero or NaN, else `b` | `a` where `c` is nonzero, else `b` |

Operands are normalized to signed FTZ first, and a quotient that is tiny before
rounding becomes a zero of its sign, as for products. NaN payloads remain
unspecified. Select evaluates both branches: it chooses values, not work.

Negation, `<=`, `>`, `>=` and `<>` are compositions of these operations, so they
add graph nodes. Negation multiplies by -1. `<=` is false and `<>` true for NaN.

| Meaning | Source | PPX | OCaml function |
| --- | --- | --- | --- |
| Quotient | `a / b` | `a / b` | `div a b` |
| Negation | `-a` | `-a` | `neg a` |
| Minimum, maximum | `min(a,b)`, `max(a,b)` | `min a b`, `max a b` | `minimum`, `maximum` |
| Comparison | `<  <=  >  >=  =  <>` | the same | `less`, `less_equal`, `equal`, `not_equal` |
| Selection | `if c then a else b` | the same | `select c a b` |

Source comparisons do not chain; use parentheses. `min` and `max` are operations
only before `(` and remain valid input names. C clients use
`sconeml_builder_binary` with the new operation codes and
`sconeml_builder_select`; all are additive to ABI 1.

## Lowering and verification

Each graph map is a `ScalarProgram`, translated to a canonical arith sequence.
The CPU JIT and Metal exporter accept only those complete sequences, so altered
predicates, swapped branches or fast-math flags are rejected.

Metal quotients rely on correctly rounded division under safe math. On Apple M1,
201 million random and directed operand pairs matched the host. That run did not
cover a quotient rounding up to 2^-126 from below; the contract test does, and
both targets detect it explicitly.

## Fusion

A map absorbs a producer map of the same shape when no other step reads it. The
producer need not be adjacent. Regions keep the exact operation graph, including
grouping, and compute a shared value once. They hold at most 32 operations (16
before M33) and 8 distinct input buffers. A result, or a map of another shape,
stays separate.

A producer that several maps read is computed again in each of them if fewer
elements are then loaded and stored in total, and if no other step needs its
buffer. For the optimizer of the [training example](gradients.md#cost) this
removes most intermediate buffers. The bits do not change.

Since M36 a reduction computes the elements of a map itself where only reductions read
them, so the map stores nothing. If several reductions read it, this must move fewer
elements than storing it. A long sum does so in its first dispatch. Maps of equally many
elements that read common buffers share one dispatch with several results, such as the
weights and means of an optimizer, and load these buffers once. The order of additions
and all bits stay the same. An update of the training example takes 5 % less time with
`Fast` and 2 % less with `Auto`; generating text with GPT-2 gains at most 1 %
([data](benchmarks/m36-m1.csv): medians of 60 pairs in random order). The optimizer alone,
for 4.2 million weights, takes 10 % less time in one dispatch than in three.

`(a+b)*(a-b)*(a+0.5)` on 1024x1024 inputs now runs as one dispatch instead of
five. Its median GPU time on Apple M1 fell from 0.90 ms to 0.20 ms (21 samples).

`elementwise_contracts` checks every operation against an independent host oracle
on the CPU, materialized Metal and optimized Metal backends.
