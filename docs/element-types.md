# Element types

Tensor programs have elements of type i32, f32 and f16. One program can use all of
them: token numbers are i32, weights may be f16 to take half the memory, and the
arithmetic stays f32.

```ocaml
open Scone

(* Rows of f16 weights chosen by i32 tokens, times an f32 matrix. *)
let lookup = [%scone fun (tokens : i32) (table : f16) w ->
  let rows = to_f32 (gather ~axis:0 table tokens) in
  matmul rows w, tokens + 1l]

let () =
  let p = Kernel.compile_any F32 [|"tokens",[|3|];"table",[|4;2|];"w",[|2;2|]|] lookup in
  let results = execute_all p [|
    "tokens",any_tensor (tensor_i32 ~shape:[|3|] [|2l;0l;3l|]);
    "table",any_tensor (tensor_f16 ~shape:[|4;2|] [|1.;2.;3.;4.;5.;6.;7.;8.|]);
    "w",any_tensor (tensor_f32 ~shape:[|2;2|] [|1.;0.;0.;1.|])|] in
  assert (values_f32 (typed_tensor F32 results.(0)) = [|5.;6.;1.;2.;7.;8.|]);
  assert (bits results.(1) = [|3l;1l;4l|])
```

| | `.scone` | PPX | OCaml | C |
| --- | --- | --- | --- | --- |
| Conversion | `cast(a, f16)` | `to_f16 a` | `cast F16 a`, `to_f16 a` | `sconeml_builder_cast` |
| Constants | `1l`, `1.5f`, `1.5h` | `1l`, `1.5`, `1.5h` | `i32 b`, `f32 b`, `f16 b` | `sconeml_builder_constant_typed` |
| Range | `range(8, i32)` | | `range (using I32 b) 8` | `sconeml_builder_range_typed` |
| Inputs | JSON field `dtype` | `fun (x : i32) y -> ...` | `create_mixed` | `sconeml_builder_create_typed` |

- A program has a type of its own: that of inputs, constants and ranges that name
  none.
- The operands of an operation have one type. Nothing converts implicitly. Indices
  of `gather` and `scatter_add` are the exception: they may have any type.
- `matmul`, `/`, `sqrt`, `exp`, `log`, `tanh` and gradients take f32 and f16.
- In OCaml, a program with a single type at its boundary keeps it in its own type,
  such as `f32 program`. Other programs are `any program`; `any_tensor` and
  `typed_tensor` convert their inputs and results, and wrong types raise
  `Invalid_argument`.
- In C, f16 elements are packed, two in a word. Counts are in elements.

## Numerical rules

- **An f16 operation is the f32 operation on the same numbers, rounded once to
  f16**: to nearest, ties to even, and to infinity from 65520 on. The f32 result of
  two f16 numbers is never tiny, and it is precise enough that `+ - * / sqrt` are
  correctly rounded. `exp log tanh` round the f32 result.
- **Reductions, `matmul` and `scatter_add` of f16** compute in f32, in the order of
  their f32 versions, and round the final result once. So partial sums may exceed
  the f16 range, and a sum of many small numbers does not stop growing.
- **Subnormal f16 numbers are kept.** f32 keeps its rule: subnormal operands and
  results become zeros of the same sign.
- **Casts** to f32 and f16 round to nearest even. The way from i32 to f16 rounds
  once. Casts to i32 round toward zero and saturate, and NaN gives 0. A cast from
  f32 treats subnormal numbers as zeros.
- **Movement** keeps the bits of every type, including NaNs. The bits of NaNs that
  arithmetic produces are not specified.
- `range` gives at most 2^11 numbers in f16, which are exact.
- The gradient of a cast between f32 and f16 is the cast in the other direction, also in
  [checked plans](verified-plans.md#gradients-through-f16). A
  value that passes through i32 has gradient 0.

The CPU and all Metal backends give the same bits, except for matmuls with the kernel
[`Fast`](fast-matmul.md).

### The conversions in Lean

[Float.lean](../proof/Scone/Float.lean) defines both conversions for [checked plans](verified-plans.md), beside the
[operations on f32](f32-execution.md#the-definition-in-lean). Every finite number of both types is an integer times
2<sup>-1074</sup>. So `to_f32` only writes the same number with other bits, and `to_f16` rounds this integer once. A
NaN is always `0x7e00` in f16 and `0x7fc00000` in f32 there, since the rules do not say which one a conversion gives.

| f32 number | `to_f16` |
| --- | --- |
| `1 + 0x1p-11`, halfway between two numbers | 1, which is even |
| The next f32 number above it | `1 + 0x1p-10` |
| `0x1p-25`, half of the least f16 number | 0 |
| The next f32 number above it | `0x1p-24` |
| The last f32 number below 65520 | 65504, the largest f16 number |
| 65520 | infinity |

[Half.lean](../proof/Scone/Half.lean) proves for all numbers:

- `to_f32` is exact (`F32.ofF16_real`), and `to_f16 (to_f32 x)` has the bits of `x` if `x` is not a NaN
  (`F32.toF16_ofF16`).
- No finite f16 number is closer to an f32 number than the result of `to_f16` (`F32.toF16_closest`), and the result is
  infinite exactly from 65520 on (`half_infinite`).
- It does not matter that f32 operations turn subnormal operands into zeros. `to_f16` gives the zero of this sign for
  them in any case (`Real.half_flush`).

`proof/check.py` compares `to_f32` of all 65,536 f16 bit patterns with the numbers that Python reads from them, and
`to_f16` at each f32 number halfway between two f16 numbers and at the two f32 numbers next to it. The command
`sconeml-proof cast f16 3f801000` prints such a result, here `3c00`. The part `casts` of `verified_contracts` compares
the same numbers with ordinary programs on the CPU and all Metal backends.

A [checked plan](verified-plans.md#conversions-to-f16) can have both conversions, with the bits of this definition.
Its only arithmetic of f16 is [`matmul`](verified-plans.md#products-of-f16).

## Execution

- Casts are maps, so the `Optimized` backend fuses them with other maps, and one
  kernel reads and writes buffers of several types.
- `matmul` reads an f16 operand directly where the program casts it to f32. No f32
  copy of the weights exists, and `matmul x (to_f32 w)` has the bits of the f32
  matmul.
- The exact kernels need no checks of f16 operands for tiny numbers. If both operands
  are f16, they can also fuse each product with its sum without changing a bit.

## Measurements

GPU time per matmul on an Apple M1, relative to f32 operands with the same kernel: medians
of paired samples in random order, on a machine busy with other work
([data](benchmarks/m38-m1.csv); observations, not thresholds).
`bindings/ocaml/bench/half_bench.ml` measures such shapes with the time to launch them.

| Rows x inner x columns | `Auto`: f32 x f16 | `Auto`: f16 x f16 | `Fast`: f32 x f16 | `Fast`: f16 x f16 |
| --- | ---: | ---: | ---: | ---: |
| 256x256x256 | 0.67 | 0.41 | 0.92 | 0.90 |
| 512x512x512 | 0.75 | 0.41 | 0.98 | 0.98 |
| 1024x1024x1024 | 0.76 | 0.40 | 0.98 | 0.97 |
| 64x768x3072 | 0.74 | 0.40 | 0.93 | 0.93 |
| 256x1024x4096 | 0.74 | 0.37 | 0.73 | 0.69 |
| 512x2048x4096 | 0.63 | 0.38 | 0.60 | 0.58 |
| 1x768x3072 | 0.32 | 0.29 | as `Auto` | as `Auto` |
| 1x768x50257 | 0.50 | 0.50 | as `Auto` | as `Auto` |

f16 weights always take half the memory. The exact kernels multiply f32 numbers by f16
weights in about three quarters of the time for f32 weights, because f16 weights need [no
test for tiny numbers](blocked-matmul.md#omitting-normalization-without-changing-results)
and load faster. Before M38 there was no gain ([older data](benchmarks/m34-m1.csv)). If both operands are f16, the time falls to
0.4, but then the result is f16 too.

`Fast` gains where the weights exceed the caches as f32, here with 16 and 32 MiB. Smaller
products are bound by arithmetic: 1024x1024x1024 reaches about 2.2 of the 2.6 TFLOPS of
the GPU, and f16 numbers multiply no faster than f32 ones.

## Verification

`mixed_type_contracts` compares random graphs over all types with an interpreter that
computes in double precision and rounds each node once. It converts every f16 value,
and f32 values at and next to every rounding boundary, and checks the correct rounding
of f16 arithmetic, moved bits, long sums, all matmul kernels and operand types, and
the plans. More seeds: `build/mixed_type_contracts --require-metal 77 200`.
`shape_contracts`, `gradient_contracts`, the C, CLI and OCaml contracts cover casts
too.
