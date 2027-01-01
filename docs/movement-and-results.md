# Movement, extrema and several results

These operations let a program select, join and repeat elements, and return
several tensors. Together with M22 to M24 they are enough for the inference of a
Transformer, which `bindings/ocaml/examples/transformer.ml` writes in OCaml.

| Meaning | Source | PPX | OCaml function | C |
| --- | --- | --- | --- | --- |
| Least element | `min(a)`, `min(a, axis=1)` | `min a`, `min ~axis:1 a` | `reduce_min` | `sconeml_builder_reduce` |
| Greatest element | `max(a)`, `max(a, axis=1)` | `max a`, `max ~axis:1 a` | `reduce_max` | the same |
| Part of an axis | `slice(a, axis=1, start=2, stop=5)` | `slice ~axis:1 ~start:2 ~stop:5 a` | `slice` | `sconeml_builder_slice` |
| Join along an axis | `concat(a, b, axis=0)` | `concat ~axis:0 [a; b]` | `concat` | `sconeml_builder_concat` |
| Select by index | `gather(a, i, axis=0)` | `gather ~axis:0 a i` | `gather` | `sconeml_builder_gather` |
| Add by index (M33) | `scatter_add(a, i, axis=0, size=4)` | `scatter_add ~axis:0 ~size:4 a i` | `scatter_add` | `sconeml_builder_scatter_add` |
| Numbers 0 to n-1 | `range(5)` | `range 5` | `range builder 5` | `sconeml_builder_range` |
| Repeat elements | `broadcast(a, shape=[4,3])` | `broadcast ~shape:[|4;3|] a` | `broadcast` | `sconeml_builder_broadcast` |
| Several results | `let y = a + 1 in y, sum(y)` | `let y = a + 1 in y, sum y` | `finish_all [|y; sum y|]` | `sconeml_builder_finish_many` |

- Extrema order elements as `min(a,b)` and `max(a,b)` do: `-0` is below `+0`, and
  any NaN gives the NaN `0x7fc00000`. They need at least one element.
- A slice holds the elements `start <= i < stop` and may be empty.
- `concat` takes 1 to 8 tensors that differ at most in the extent of the axis.
  The OCaml function takes any number and builds several nodes.
- The shape of the indices replaces the axis that `gather` selects from. Indices
  may have [any type](element-types.md). They truncate toward zero and are clamped to the
  axis, so every index is defined; NaN selects element 0. An f32 index is exact up
  to 2^24. Selecting from an empty axis is rejected.
- `scatter_add` is the reverse of `gather`. The axes of the indices, which start at
  `axis` of `a`, become one axis of extent `size`. Every element of `a` is added
  where `gather` would select it; places without one are 0. Elements add in
  ascending order from +0 with the rules of `sum`, so the bits are fixed, and any
  NaN gives `0x7fc00000`.
- `range` gives at most 2^24 numbers in f32, so all are exact.
- `broadcast` adds leading axes and repeats axes of extent 1.
- Slices, joins, `gather` and repetitions move bits without arithmetic: NaN
  payloads and subnormals survive.
- A program has 1 to 1024 results. They may repeat, share storage, and be inputs
  or constants. It has at most 1024 inputs and 16384 nodes.

In OCaml, axes from -1 down count from the last one, a slice may omit `~start` and
`~stop` or count them from the end, and reductions take `~keep:true` to leave
extent 1. `dims x` and `dim x axis` give shapes while the graph is built.

## Several results

| | One result | Several results |
| --- | --- | --- |
| C++ | `executeTensorProgramF32`, `executeF32`, `launch` | `executeTensorProgramResultsF32`, `executeBytes` and `launch` with spans |
| C | `sconeml_program_execute`, `sconeml_session_execute`, `sconeml_session_launch` | the same names with `_many` |
| OCaml | `execute`, `Session.run`, `Session.launch` | `execute_all`, `Session.run_all`, `Session.launch_all` |

[Checked plans](verified-plans.md#several-results) have `Verified.execute` and `Verified.execute_all`.
The functions for several results accept one, and those for one reject several.
`launch_all` writes each result into a device tensor of its own, so a program can
update a state on the device: pass the results as the next inputs, and the last
state but one as `~into`. The command-line tool prints several results as a list
`results` of shapes and values.

## Functions and host values in OCaml

`let%tensor` defines a function over expressions. Its unlabelled parameters are
tensors or tuples of them; labelled parameters are ordinary OCaml values.

```ocaml
let%tensor softmax ?(axis = -1) x =
  let weights = exp (x - max ~axis ~keep:true x) in
  weights / sum ~axis ~keep:true weights

let%tensor attention ~heads ~w x =
  let%comptime count = dim x 0 in
  let split x = transpose ~axes:[|1;0;2|] (reshape ~shape:[|count;heads;-1|] x) in
  let query = split (matmul x w.query) and key = split (matmul x w.key) in
  let scores = matmul query (transpose ~axes:[|0;2;1|] key) / sqrt [%comptime dim key 2] in
  let earlier = range count <= reshape ~shape:[|count;1|] (range count) in
  let mixed = matmul (softmax (if earlier then scores else -1e9)) (split (matmul x w.value)) in
  matmul (reshape ~shape:[|count;-1|] (transpose ~axes:[|1;0;2|] mixed)) w.output
```

The [PPX guide](ocaml-ppx.md#functions-and-host-values) has the rules. The result
is an OCaml function, so OCaml code can repeat it over a list of layers, as the
example does.

## Execution

Each of slice, concat and gather is one dispatch that copies 32-bit words. These
cost nothing:

- a slice of the whole axis and a `concat` of one tensor share the storage of
  their operand, as does a broadcast to the same number of elements;
- a map reads a broadcast through strides, like a transpose;
- a range is computed once, when a session first allocates its memory.

`scatter_add` is one dispatch too. Each thread adds one result, for up to 32
neighbors at a time, and reads all indices, so the time grows with the product of
`size` and the number of indices.

An extremum uses the tree of `sum`. Stages with equal kernels share one
compiled pipeline: a step of the example below runs 167 dispatches with 30
pipelines.

## The Transformer example

The model has learned positions, a normalization before attention and before the
feed-forward layer, and a cache of keys and values of fixed size. One program
reads the prompt. Another reads the newest token, stores its keys and values at
the current position and selects the next token. Its results are the inputs of its
next call, so greedy generation runs on the device until the text is complete.

`transformer_contracts` compares the generated text and all scores with plain
OCaml loops in double precision, which read the whole text again for each token.
The state after several tokens has the same bits on the CPU and in Metal sessions.

Medians on Apple M1 for 4 layers of width 256 with 8 heads, 4096 tokens of
vocabulary and room for 256 positions (4.3 million weights), three rounds of 21
samples of `bindings/ocaml/bench/transformer_bench.ml`
([data](benchmarks/m31-m1.csv); observations, not thresholds):

| Backend and kernel | Read 64 tokens | Each further token |
| --- | ---: | ---: |
| Resident | 4.0 ms | 1.55 ms |
| Optimized | 3.7 ms | 1.46 ms |
| Optimized, `Fast` | 2.2 ms | 1.45 ms |

A step for one token has small matrices, which the exact kernels handle as well
as the fast one. With M33, reading 64 tokens and writing 33 takes 5 % less time on
the resident backend and 8 to 10 % less on the optimized one
([data](benchmarks/m33-m1.csv)).

## Representation

`TensorOp::ReduceMinimum` and `ReduceMaximum` have an optional `axis` like `Sum`.
`Slice`, `Concatenate`, `Gather` and `ScatterAdd` require one. The first index of a slice is in
`literal`; extents of slices, ranges and broadcasts are in `shape`. The verifier
checks all of this on imported graphs too.

## Verification

`shape_contracts` adds these operations and several results to its random graphs
and compares every backend with an interpreter over coordinates. It also covers
arbitrary bit patterns, indices of every kind, extrema of zeros, subnormals and
NaN, results that repeat or are inputs, and rejected graphs. The C, OCaml and PPX
tests repeat the main cases through their interfaces.
