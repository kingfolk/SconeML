# Shapes, transposes and batched matmul (M23)

Tensors are dense, row-major and of rank 0 to 8. Two operations rearrange them,
and `matmul` multiplies batches of matrices.

| Meaning | Source | PPX | OCaml function | C |
| --- | --- | --- | --- | --- |
| Reverse the axes | `transpose(a)` | `transpose a` | `transpose a` | `sconeml_builder_transpose` |
| Permute the axes | `transpose(a, axes=[1,0,2])` | `transpose ~axes:[|1;0;2|] a` | the same | the same |
| Change the shape | `reshape(a, shape=[4,-1])` | `reshape ~shape:[|4;-1|] a` | the same | `sconeml_builder_reshape` |

- Result axis `i` of a transpose is operand axis `axes[i]`. The axes must be a
  permutation; negative axes are rejected.
- A reshape keeps the row-major order of elements. One extent may be `-1` and is
  inferred, unless the other extents are zero.
- Both move bits without arithmetic: NaN payloads and subnormals survive.
- In OCaml and the PPX, negative axes count from the last one, and axes and shapes
  are arrays of any OCaml integers.
- `slice`, `concat`, `gather` and `broadcast` are in [movement and
  results](movement-and-results.md).
- `transpose` and `reshape` are operations only before `(` in source text and
  remain valid input names.

`sum(a, axis=n)` accepts every axis of a tensor of rank 1 to 8. Each sum keeps
its fixed 256-lane tree.

`matmul` multiplies the last two axes, `[..., m, k]` by `[..., k, n]`, and
broadcasts the leading axes like an elementwise operation. Every product of a
batch has exactly the bits of the corresponding rank-2 product.

```ocaml
(* Two attention heads over a [n; 4] input. *)
[%scone fun x ->
  let heads = transpose ~axes:[|1;0;2|] (reshape ~shape:[|-1;2;2|] x) in
  matmul heads (transpose ~axes:[|0;2;1|] heads)]
```

## Execution

An elementwise kernel reads each input through a shape and strides, as CubeCL
kernels do. That makes many rearrangements free:

- A reshape, or a transpose that only moves axes of extent 1, shares its
  operand's storage. It runs no kernel and allocates nothing.
- Fusion turns a transpose into strides of the map that reads it. When only maps
  read a transpose, its dispatch disappears. A transpose of a map result is
  computed by that map directly.
- `matmul` reads a transposed operand in place (M33) when each element is read
  few times: at most 1024 times by the `Fast` kernel, at most 64 times by the
  exact ones. A copy with contiguous rows is faster beyond that. The `Fast`
  kernel needs contiguous rows or columns.
- Otherwise a transpose runs as one copy kernel, as for every operand of `sum`.

The optimization plan prints such inputs as `transpose(pN)`: `x + transpose(y)`
is one dispatch, `p0+transpose(p1)`. A computed value read in two different
orders is stored, unless [computing it again](elementwise-operations.md#fusion)
moves fewer elements.

A matmul batch is one dispatch. On Metal each product gets its own threadgroups,
so small products of a batch run at the same time.

Median session calls on Apple M1, three rounds of 21 samples
([raw data](benchmarks/m23-m1.csv); observations, not thresholds):

| Workload | Call | GPU |
| --- | ---: | ---: |
| 64 products of 64x64, one batch | 0.50 ms | 0.10 ms |
| one 64x64 product | 0.28 ms | 0.03 ms |
| `transpose(a)`, 1024x1024 | 0.84 ms | 0.24 ms |
| `a+transpose(b)`, 1024x1024, one dispatch | 1.05 ms | 0.27 ms |
| `a+b`, 1024x1024 | 0.98 ms | 0.21 ms |

The same rounds showed no slowdown of the earlier rank-2 workloads.

## Representation

`TensorOp::Transpose` stores the operand axis of result axis `i` in bits `4i` to
`4i+3` of `literal`; unused bits are zero. `TensorOp::Reshape` has only its
result shape. The verifier checks both on every graph, including imported ones.

A lowered map records permuted inputs in the optional module attribute
`sconeml.input_strides`. The Metal exporter accepts only the exact index
arithmetic that belongs to those shapes and strides.

## Verification

`shape_contracts` interprets random graphs by coordinates, without strides, and
compares every backend with it. It also covers batch broadcasting on all three
matmul kernels, empty axes, preservation of arbitrary bit patterns, dispatch
counts and rejected graphs. Longer runs take a seed and a graph count:

```sh
build/shape_contracts --require-metal 77 120
```
