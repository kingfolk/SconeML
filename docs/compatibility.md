# What later versions keep

Until version 1.0, a new version can change anything but the C ABI. From 1.0 on, a program that
works with version 1.x also works with every later version 1.y, and gives the same results.
This page says what that covers, and which test notices a change.

| Interface | What stays | Test |
| --- | --- | --- |
| [OCaml library](ocaml-binding.md) | every function, type and module of `Scone` and `Safetensors` | `check_interface.py` |
| [OCaml syntax](ocaml-ppx.md) of tensors, [kernels](kernels.md) and [checked plans](verified-plans.md#programs) | the programs below, and what they stand for | `programs_1_0` |
| [C library](c-api.md#compatibility) | ABI 1, also for programs that are already compiled | `c_abi_contracts`, `c_abi_0_3_0_*` |
| Results | the [defined bits](tensor-programs.md) of all operations but [`Fast`](fast-matmul.md) | all tests with references |

Two things have a rule of their own. [Evidence](verified-plans.md#versions-of-the-evidence) of checked plans
belongs to the checker of its release. The C++ interface is not stable: use the C library instead.

## What can change

- New functions, operations and syntax are added. A program that was rejected can be accepted.
- `dtype`, `kernel`, `backend`, `Compute.element` and `Compute.verdict` can get new cases, and
  the records of statistics, profiles and verifications new fields. So a `match` on them needs a case
  for all others, and programs only read these records.
- The words of error messages, the plans that are chosen, the generated Metal source and all
  times can change. `Scone.Error` has a code to rely on.
- A proof can be found where there was none. Another version of z3 can also miss one: the tests
  use 4.16.
- An error is corrected, even if a program relied on it. The [changelog](../CHANGELOG.md) says so.

## Programs that 1.0 accepts

[`programs_1_0.ml`](../bindings/ocaml/test/programs_1_0.ml) uses every form of the syntax. Each
program runs on the CPU and on Metal, and its results are written down beside it. After the release of 1.0
this file does not change any more.

| Program | What it uses |
| --- | --- |
| `arithmetic` | `+ - * /`, one program for i32, f32 and f16, integers that wrap, and broadcasting |
| `literals` | numbers with and without a suffix, unary `-`, and a program without inputs |
| `elementwise` | comparisons, `if`, `min`, `max`, `sqrt`, `exp`, `log` and `tanh`, and several results |
| `matmul` | a layer, and products of batches |
| `reductions` | `sum`, `min` and `max` with `~axis` and `~keep`, before or after the operand |
| `views` | `transpose`, `reshape`, `broadcast`, `slice`, `concat`, `gather`, `scatter_add` and `range` |
| `names` | `let`, `and`, tuples, unused names, names that hide others, and local functions |
| `functions` | `let%tensor` with host values, tuples and records, `let%comptime`, `if%comptime`, `[%comptime ...]`, `dim`, `dims`, and a graph that OCaml code builds |
| `gradients` | `grad` by one tensor and by several |
| `types` | inputs that name their type, conversions, and results of several types |
| `sessions` | `Session.run`, and `Session.launch` with tensors on the device |
| `saxpy` | a kernel with buffers and a number |
| `control` | `shared` arrays, `barrier`, `if`, `for`, `while`, variables and `requires` |
| `threads` | atomic operations, all subgroup operations and `storage_barrier` |
| `numbers` | all operators and functions of kernels, conversions, bits, vectors and half precision |
| `specialized` | `let%cube`, `for%comptime`, host values in kernels, `[%host ...]`, `local` arrays |
| `proofs` | kernels that are proven to be safe and to compute a [specification](kernel-check.md#specifications) for all sizes |
| `checked i32` | a checked plan with all operations of i32 |
| `checked f32` | a checked plan of two layers with `max` between them |
