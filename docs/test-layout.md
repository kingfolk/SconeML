# Test layout

[Source tests](testing.md#source-tests) are grouped by what they show. This page lists them;
paths are relative to `test`. The runner prints how many files, cases and runs it selected.

Add a case to the file with the same subject. Start a new file for a new purpose. Files made by a
[Python program](testing.md#independent-references) are changed only through it.

## Tensor programs

| File | Subject |
| --- | --- |
| [acceptance_m11/numerics.ml](../test/acceptance_m11/numerics.ml) | programs of several operations on the CPU and all kernels of the materialized backend |
| [acceptance_m11/structure.ml](../test/acceptance_m11/structure.ml) | typed graphs as text |
| [acceptance_m11/invalid.ml](../test/acceptance_m11/invalid.ml) | rejected programs, shapes and types |
| [acceptance_m12/numerics.ml](../test/acceptance_m12/numerics.ml), [acceptance_m12/invalid.ml](../test/acceptance_m12/invalid.ml) | the resident backend |
| [acceptance_m13/numerics.ml](../test/acceptance_m13/numerics.ml), [acceptance_m13/invalid.ml](../test/acceptance_m13/invalid.ml) | the optimized backend |

Operations that came later, such as movements, elementary functions, f16 and gradients, are
tested by [contracts](testing.md#contracts) with random programs instead.

## Sums and products

| File | Subject |
| --- | --- |
| [sum_cpu](../test/sum_cpu) | sums on the CPU: results, IR, rejected programs |
| [sum_gpu](../test/sum_gpu) | sums on Metal, and their source |
| [map_sum/semantics.ml](../test/map_sum/semantics.ml) | sums of broadcast expressions |
| [acceptance_m5](../test/acceptance_m5) | long sums in three dispatches, exceptional values, complete Metal source |
| [acceptance_m6/composition.ml](../test/acceptance_m6/composition.ml) | sums of maps that stay on the device, or pass through the host |
| [matmul_cpu](../test/matmul_cpu), [matmul_gpu](../test/matmul_gpu) | products with the order of their additions |
| [matmul_tiled/semantics.ml](../test/matmul_tiled/semantics.ml) | the tiled kernel |
| [acceptance_m7](../test/acceptance_m7) | products with exact references and error bounds, complete Metal source |
| [acceptance_m10](../test/acceptance_m10) | products across tiles |

## f32 expressions

| File | Subject |
| --- | --- |
| [f32_cpu](../test/f32_cpu), [f32_gpu](../test/f32_gpu) | rounding, tiny numbers, literals, rejected programs, IR and Metal source |
| [acceptance_m4/arithmetic.ml](../test/acceptance_m4/arithmetic.ml) | arithmetic with exact references, all pairs of exceptional values |
| [acceptance_m4/broadcast.ml](../test/acceptance_m4/broadcast.ml), [acceptance_m4/empty.ml](../test/acceptance_m4/empty.ml) | broadcasting and empty results |
| [acceptance_m4/grid.ml](../test/acceptance_m4/grid.ml), [acceptance_m4/magnitude.ml](../test/acceptance_m4/magnitude.ml) | sizes around thread groups, and numbers of all magnitudes |
| [acceptance_m4/structure.ml](../test/acceptance_m4/structure.ml) | complete Metal source |

## i32 with shapes

| File | Subject |
| --- | --- |
| [shaped_input/same_shape.ml](../test/shaped_input/same_shape.ml) | Rank-1/rank-2 CPU maps, ownership fixtures, empty shapes and Linalg structure |
| [shaped_input/broadcast/semantics.ml](../test/shaped_input/broadcast/semantics.ml) | Independent broadcast oracle, row/column/outer indexing, binding orders and signed data |
| [shaped_input/broadcast/empty.ml](../test/shaped_input/broadcast/empty.ml) | Zero/singleton broadcasting, empty output with nonempty inputs |
| [shaped_input/broadcast/invalid.ml](../test/shaped_input/broadcast/invalid.ml) | Incompatible axes and empty-path validation |
| [shaped_input/invalid.ml](../test/shaped_input/invalid.ml) | Shape, storage, bounds, name and expression rejection |
| [shaped_gpu/semantics.ml](../test/shaped_gpu/semantics.ml) | Same-shape rank-1/rank-2 Metal, metadata/MSL structure, ownership fixtures and empty calls |
| [shaped_gpu/launch-boundaries.ml](../test/shaped_gpu/launch-boundaries.ml) | Independent signed data across explicit threadgroup widths and matrix lengths |
| [shaped_gpu/invalid.ml](../test/shaped_gpu/invalid.ml) | Reject invalid syntax, shapes or launch bounds before device skips |
| [broadcast_gpu/semantics.ml](../test/broadcast_gpu/semantics.ml) | Independent GPU broadcast results, binding permutations, singleton identity and index IR/MSL |
| [broadcast_gpu/empty.ml](../test/broadcast_gpu/empty.ml) | Broadcast 0/1 rules, nonempty inputs with empty output and constant expressions |
| [broadcast_gpu/launch-boundaries.ml](../test/broadcast_gpu/launch-boundaries.ml) | Signed nonsquare broadcasts across widths 1/4/32 |
| [broadcast_gpu/invalid.ml](../test/broadcast_gpu/invalid.ml) | Incompatible axes and validation before empty/device skips |
| [acceptance_m3/semantics.ml](../test/acceptance_m3/semantics.ml) | Seeded shape/value acceptance, constants/unused/reordered inputs and complete MSL expectations |
| [acceptance_m3/grid-boundaries.ml](../test/acceptance_m3/grid-boundaries.ml) | Exact flattened 1/W-1/W/W+1/2W+3 counts at widths 4/32/256 |
| [acceptance_m3/empty.ml](../test/acceptance_m3/empty.ml) | Rank-1/rank-2 zero rules, unused empty inputs and constant fills |

## i32 vectors

| File | Subject |
| --- | --- |
| [external_input/expression-semantics.ml](../test/external_input/expression-semantics.ml) | Subtraction, constants, precedence, whitespace and unused arguments |
| [external_input/errors/expression-syntax.ml](../test/external_input/errors/expression-syntax.ml) | Reject unsupported or malformed expressions |
| [external_input/errors/argument-validation.ml](../test/external_input/errors/argument-validation.ml) | Reject invalid names, missing arguments and unbound names |
| [external_input/errors/empty-input-validation.ml](../test/external_input/errors/empty-input-validation.ml) | Validate expressions even when input is empty |
| [external_input/metal/threadgroup-boundaries.ml](../test/external_input/metal/threadgroup-boundaries.ml) | External-input Metal dispatch and tail guards across widths and lengths |
| [external_input/metal/launch-validation.ml](../test/external_input/metal/launch-validation.ml) | Validate external-input launch widths before device selection |
| [external_input/polynomial.ml](../test/external_input/polynomial.ml), [external_input/identity.ml](../test/external_input/identity.ml) | complete files that the C++ contracts read |
| [multi_input/arithmetic-and-binding.ml](../test/multi_input/arithmetic-and-binding.ml) | Arithmetic, declaration order, repeated and unused operands |
| [multi_input/two-input-length-boundaries.ml](../test/multi_input/two-input-length-boundaries.ml) | Two-input execution across lengths |
| [multi_input/three-input-length-boundaries.ml](../test/multi_input/three-input-length-boundaries.ml) | Three-input execution across lengths |
| [multi_input/empty-inputs.ml](../test/multi_input/empty-inputs.ml) | Empty two/three-input execution without a device |
| [multi_input/errors/argument-validation.ml](../test/multi_input/errors/argument-validation.ml) | Arity, uniqueness, names and unbound variables |
| [multi_input/errors/length-validation.ml](../test/multi_input/errors/length-validation.ml) | Mismatched lengths, including empty and unused inputs |
| [multi_input/ir](../test/multi_input/ir) | IR with several inputs, accepted and rejected |
| [acceptance_m2/matrix/single-input-launch-boundaries.ml](../test/acceptance_m2/matrix/single-input-launch-boundaries.ml) | Independent one-input oracle and launch boundary matrix |
| [acceptance_m2/matrix/two-input-launch-boundaries.ml](../test/acceptance_m2/matrix/two-input-launch-boundaries.ml) | Independent two-input oracle and launch boundary matrix |
| [acceptance_m2/matrix/three-input-launch-boundaries.ml](../test/acceptance_m2/matrix/three-input-launch-boundaries.ml) | Independent three-input oracle and launch boundary matrix |
| [acceptance_m2/lifetime.ml](../test/acceptance_m2/lifetime.ml), [acceptance_m2/overlap.ml](../test/acceptance_m2/overlap.ml), [acceptance_m2/constant.ml](../test/acceptance_m2/constant.ml), [acceptance_m2/unused.ml](../test/acceptance_m2/unused.ml) | overlapping inputs and lifetimes, which the C++ contracts read |

## The first language and maps as IR

| File | Subject |
| --- | --- |
| [let.ml](../test/let.ml) and the other files directly in `test` | the [first language](early-language.md), in the older format |
| [scalar/result.ml](../test/scalar/result.ml) | a scalar program |
| [semantics](../test/semantics) | the rules of `letalg.tensor_map` |
| [tensor/polynomial.ml](../test/tensor/polynomial.ml) | a tensor literal in every pipeline |
| [tensor/arithmetic-semantics.ml](../test/tensor/arithmetic-semantics.ml) | Literal identity, signed results and i32 wrapping |
| [tensor/dispatch/threadgroup-boundaries.ml](../test/tensor/dispatch/threadgroup-boundaries.ml) | Literal dispatch below, at and above a threadgroup boundary |
| [tensor/dispatch/launch-validation.ml](../test/tensor/dispatch/launch-validation.ml) | Reject unsupported launch widths |
| [kernel_lowering](../test/kernel_lowering) | lowering to [GPU IR](gpu-kernel-lowering.md) |
| [metal_exporter](../test/metal_exporter), [metal_exporter/errors](../test/metal_exporter/errors) | export to [Metal source](metal-exporter.md), and IR that it rejects |
| [acceptance/ir](../test/acceptance/ir) | maps as IR with exact references |
| [acceptance/source/literal-semantics.ml](../test/acceptance/source/literal-semantics.ml) | Independent literal arithmetic expectations and empty-literal rejection |
