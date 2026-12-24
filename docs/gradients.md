# Gradients (M32)

`grad loss w` gives the derivatives of a number with respect to every element of
a tensor. It works on the tensor graph: it adds ordinary nodes, so every backend
computes gradients, with the same bits, and an optimizer can be part of the same
program.

```ocaml
let step = [%scone fun x target w b ->
  let error = matmul x w + b - target in
  let loss = sum (error * error) in
  let dw, db = grad loss (w, b) in
  loss, w - 0.01 * dw, b - 0.01 * db]
```

| Interface | Function |
| --- | --- |
| PPX | `grad loss w`, `grad loss (w, b)` |
| OCaml | `gradients loss [|w; b|]` |
| C | `sconeml_builder_gradients` |
| C++ | `TensorProgramBuilder::gradients` |

- The program is f32, and the loss has one element.
- A gradient has the shape of its tensor. The tensor may be an input or any other
  value of the graph.
- `grad` takes names: a new expression, such as `grad loss (w * 2)`, would be a
  value that the loss does not use. The gradient of a value that the loss does not
  depend on is 0.
- Gradients are values like others. Results can use them, and they have gradients
  too: `grad (sum (dw * dw)) w`.

The text form of programs (`.scone`) has no gradients.

## Derivatives where there is a choice

| Operation | Derivative |
| --- | --- |
| Comparisons, indices of `gather`, the condition of `if` | 0 |
| `min a b`, `max a b` of equal elements | goes to `a` |
| `min a`, `max a` with several least or greatest elements | shared equally among them |
| `gather` that selects an element several times | the sum |
| `sqrt` at 0, `log` at 0 | infinity or NaN, as the formula gives |

Both branches of `if c then a else b` are evaluated, also in the gradient. An
infinite derivative in the branch that was not selected makes the gradient NaN,
because it is multiplied by 0. Keep the operand inside the domain, as in
`if x > 0 then sqrt (max x 1e-6) else 0`.

## Cost

The nodes of the loss are used again, not computed twice. Beyond the elementwise
rules:

- the gradient of a matmul is one matmul for each operand that needs it. If a
  batch shares one matrix, its gradient is a single product over all rows;
- the gradient of `gather` is a product with a matrix of zeros and ones, which
  costs as much as a matmul of that size;
- all intermediate values that the gradients use stay in memory until then.

## The training example

`bindings/ocaml/examples/training.ml` trains the [Transformer
example](movement-and-results.md#the-transformer-example): the mean cross-entropy
of the next tokens, its gradients and the Adam optimizer are one program. The
weights and the means of the optimizer stay on the device from update to update.

`training_contracts` trains a model of two layers to repeat texts of 8 random
tokens. After 150 updates of 16 texts each the loss is below 0.05, and the
inference program of the example repeats texts that training has not seen. One
update has the same bits on the CPU and all Metal backends.

One update for 8 texts of 64 tokens on Apple M1, for 4 layers of width 256 with 8
heads and 4096 tokens of vocabulary (4.3 million weights). Each number is the
middle one of three rounds, whose medians cover 9 samples of
`bindings/ocaml/bench/training_bench.ml` ([data](benchmarks/m32-m1.csv);
observations, not thresholds):

| Backend and kernel | Time per update |
| --- | ---: |
| Resident | 70.8 ms |
| Optimized | 52.7 ms |
| Optimized, `Fast` | 29.6 ms |

The loss alone takes 15 ms with the exact kernels and 7.7 ms with `Fast`; loss and
gradients take 50 and 27 ms.

## Verification

`gradient_contracts` builds random graphs from all operations and compares their
gradients with exact directional derivatives: an interpreter runs the original
graph on numbers that carry a derivative, in double precision. Every fourth graph
is differentiated twice. It also covers the choices above, intermediate values,
empty tensors and rejected calls, which leave the builder unchanged. A small
network checks that all backends give the same bits, close to double precision.
