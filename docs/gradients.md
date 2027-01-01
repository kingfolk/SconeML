# Gradients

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

- The loss is f32 or f16 and has one element.
- A gradient has the shape of its tensor. The tensor may be an input or any other
  value of the graph.
- `grad` takes names: a new expression, such as `grad loss (w * 2)`, would be a
  value that the loss does not use. The gradient of a value that the loss does not
  depend on is 0.
- Gradients are values like others. Results can use them, and they have gradients
  too: `grad (sum (dw * dw)) w`.

The text form of programs (`.scone`) has no gradients.

## Sharing and rounding

Two expressions can give the same loss and different gradients. With `let a = w * c`, the
backward pass adds the two contributions to `a` before multiplying by `c`. Writing `w * c`
twice makes two nodes, so each contribution is multiplied by `c` before the addition.

```ocaml
open Scone
let shared = [%scone fun w c s t ->
  let a = w * c in grad (a * s + a * t) w]
let repeated = [%scone fun w c s t ->
  grad ((w * c) * s + (w * c) * t) w]

let show step =
  let scalar x = tensor_f32 ~shape:[||] [|x|] in
  let inputs = [|"w", scalar 1.; "c", scalar 1.5; "s", scalar 1.; "t", scalar 0x1p-24|] in
  let program = Kernel.compile F32 (Array.map (fun (name, x) -> name, shape x) inputs) step in
  Fun.protect ~finally:(fun () -> close_program program) (fun () ->
    Printf.printf "0x%08lx\n" (bits (execute program inputs)).(0))

let () = show shared; show repeated
```

```text
0x3fc00000
0x3fc00001
```

In f32, `1 + 2^-24` rounds to 1. Multiplying first gives `1.5 + 1.5 * 2^-24`, which rounds
to the next number above 1.5.

## The definition in Lean

[Gradient.lean](../proof/Scone/Gradient.lean) says which nodes `grad loss w` adds for a part of the operations.
The checker of [checked plans](verified-plans.md#gradients) uses this definition, and not the builder, so a program
in `[%verified ...]` can have these gradients.

- The loss is an f32 number without axes, and `w` is the name of an input. Several gradients have several
  names, as in `let dw, db = grad loss (w, b) in`.
- Only operations between an input and the loss need a rule. These are `+`, `-`, `*`, the `sum` of all elements,
  `matmul` of two matrices, `to_f16` and `to_f32`. Everything else can use any operation, such as `max x 0.` for an input `x`.
- An operand that needs a gradient can be repeated along the first axes, like a bias `b` in `matmul x w + b` that
  all rows share, or a number. Other axes cannot be repeated, such as the one column of `s` in `x * s`.

The loss begins with the gradient `1.`. Then it is the turn of each node from the loss back to the first. All users
of a node have had their turn before it, so its gradient `g` is complete, and it adds a contribution to the gradient
of each operand that depends on one of the inputs, the left one first:

| Node | Contribution to `a` | Contribution to `b` |
| --- | --- | --- |
| `a + b` | `g` | `g` |
| `a - b` | `g` | `g * (-1.)` |
| `a * b` | `g * b` | `g * a` |
| `matmul a b` | `matmul g (transpose b)` | `matmul (transpose a) g` |
| `sum a` | `g` for each element | |
| `to_f16 a` | `to_f32 g` | |
| `to_f32 a` | `to_f16 g` | |

A gradient has the type of its node. So the two products for a `matmul` of f16 matrices are f16 products, and each of their
elements is [rounded once](element-types.md#numerical-rules). An f16 value has only one contribution, because
[checked plans](verified-plans.md#gradients-through-f16) cannot add f16 numbers.

The first contribution is the gradient so far, and each later one is added to it on the right. If the loss does not
use an input, its gradient is zeros. Several gradients share this pass, so a part that they have in common is there
once. The gradient for an input has the same bits if others are asked for with it. Tests compare these nodes with those of the builder, one by one, for random programs.

### An operand that was repeated

A contribution has the shape of the result. If the operand `b` is smaller, each of its elements was used once for each
row, and its contributions stand in a column. So they are added along the first axis before they count as a contribution
to `b`, and the gradient of `b` in `matmul x w + b` is `sum ~axis:0 g`:

| Shape of `g` and of `b` | What is added |
| --- | --- |
| `4,3` and `3` | `sum ~axis:0 g` |
| `1,3` and `3` | `reshape ~shape:[\|3\|] g`, without an addition |
| `0,3` and `3` | `sum ~axis:0 g`, which is zeros |
| `5,4,3` and `3` | `sum ~axis:0 (reshape ~shape:[\|20;3\|] g)` |
| `4,3` and `1,3` | `reshape ~shape:[\|1;3\|] (sum ~axis:0 g)` |
| `4,3` and a number | `sum (reshape ~shape:[\|12\|] g)` |

The sum of a column has the [order of every other sum](verified-plans.md#f32). It adds neighbours first. If a row has
no neighbour, a zero is added to it, and at the end one more zero is added. With f32 numbers this can give other bits
than adding the rows from the first to the last.

### What is proven about it

A derivative is about exact numbers, and the bits of f32 are about rounding. So there are two statements about the
same nodes, both in [Derivative.lean](../proof/Scone/Derivative.lean).

**Without rounding, the nodes compute the derivatives.** Take fractions in the place of f32 numbers, and let each
element of each input in `grad loss (w, b)` move at a rate of its own, all at the same time. The rates of all results follow from the rules for sums and products
([Exact.lean](../proof/Scone/Exact.lean)), from the first node to the last:

| Result | Value | Rate |
| --- | --- | --- |
| `x + y` | `x + y` | `x' + y'` |
| `x - y` | `x - y` | `x' - y'` |
| `x * y` | `x * y` | `x' * y + x * y'` |
| `to_f16 x`, `to_f32 x` | `x` | `x'` |

A conversion changes nothing here, since only its rounding makes a difference. So the exact derivative is that of the
program without conversions.

`gradient_exact` proves for all inputs and all rates that the rate of the loss is the sum of the products of each
gradient and the rates of its input, element by element. This is the chain rule for several inputs: with the rates `w'`
and `b'`, the rate of the loss is `sum (dw * w') + sum (db * b')`. `gradient_element` is about one element that moves at
the rate 1 while no other moves: the rate of the loss is this element of its gradient. For example, `sum (e * e)` with
`e = matmul x w - y` has the gradient `2 (transpose x) e`.

**With rounding, each bit is fixed.** The gradient is the value of its nodes, and the
rules for [f32](f32-execution.md#the-definition-in-lean) and [conversions](element-types.md#the-conversions-in-lean)
give the bits of each of them. `gradient_value` proves that
there always is such a value, with the shape of the input. For an operand that was repeated, `reduced_elements` says which
numbers are added for each of its elements, and in which order. In the example [above](#sharing-and-rounding) both programs have
the gradient `1.5 * (1 + 2^-24)` without rounding, and two different ones in f32.

Nothing is proven about the distance between the two. Rounding can add up, and a function that rounds has no
derivative itself.

## Derivatives where there is a choice

| Operation | Derivative |
| --- | --- |
| Comparisons, indices of `gather` and `scatter_add`, the condition of `if`, casts from or to i32 | 0 |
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
- the gradient of `gather` is one [`scatter_add`](movement-and-results.md);
- all intermediate values that the gradients use stay in memory until then.

The CPU backend compiles each distinct stage once per process and keeps the 256
most recently used ones (M33), so only the first update pays for compiling.

## The training example

`bindings/ocaml/examples/training.ml` trains the [Transformer
example](movement-and-results.md#the-transformer-example): the mean cross-entropy
of the next tokens, its gradients and the Adam optimizer are one program. The
weights and the means of the optimizer stay on the device from update to update.
`Training.save` and `Training.resume` keep them in a [file](model-files.md).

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

M33 made updates faster. The numbers above are from M32 on an idle machine. For the
comparison the machine was busy with other programs, so both versions took turns,
one update at a time in random order. Medians of 60 updates, and the median ratio
of neighboring updates ([data](benchmarks/m33-m1.csv)):

| Backend and kernel | M32 | M33 | Ratio |
| --- | ---: | ---: | ---: |
| Resident | 79.7 ms | 79.8 ms | 1.00 |
| Optimized | 58.7 ms | 54.5 ms | 0.92 |
| Optimized, `Fast` | 39.4 ms | 34.2 ms | 0.88 |

`Resident` runs every operation by itself, so it gains nothing from fusion. On the
CPU, a small update that took 14 s takes 3.3 s the first time and 0.09 s after
that.

## Verification

`gradient_contracts` builds random graphs from all operations and compares their
gradients with exact directional derivatives: an interpreter runs the original
graph on numbers that carry a derivative, in double precision. Every fourth graph
is differentiated twice. It also covers the choices above, intermediate values,
empty tensors and rejected calls, which leave the builder unchanged. A small
network checks that all backends give the same bits, close to double precision.
