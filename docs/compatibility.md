# What later versions keep

A program that works with version 1.x also works with every later version 1.y, and gives the same
results. This page says what that covers, and which test notices a change. Versions before 1.0
could change anything but the C ABI.

| Interface | What stays | Test |
| --- | --- | --- |
| [OCaml library](ocaml-binding.md) | every function, type and module of `Scone` and `Safetensors` | `check_interface.py` |
| [OCaml syntax](ocaml-ppx.md) of tensors, [kernels](kernels.md) and [checked plans](verified-plans.md#programs) | the programs below, and what they stand for | `programs_1_0` |
| [Command line](tensor-program-cli.md) | the options, the exit status and the fields of all JSON, for programs and for [kernels](kernel-check.md) | `sconeml_answers_1_0` |
| Text forms | [programs](tensor-programs.md), [kernels](kernels.md#text-form-and-c-abi), [specifications](kernel-check.md#specifications) and inputs | `sconeml_answers_1_0` |
| [C library](c-api.md#compatibility) | ABI 1, also for programs that are already compiled | `c_abi_contracts`, `c_abi_0_3_0_*` |
| Results | the [defined bits](tensor-programs.md) of all operations but [`Fast`](fast-matmul.md) | all tests with references |

Two things have a rule of their own. [Evidence](verified-plans.md#versions-of-the-evidence) of checked plans
belongs to the checker of its release. The C++ interface is not stable: use the C library instead.

## What can change

- New functions, operations and syntax are added. A program that was rejected can be accepted.
- `dtype`, `kernel`, `backend`, `Compute.element`, `Compute.verdict` and `Verified.work` can get new cases, and
  the records of statistics, profiles, verifications and the stages of checked plans new fields. So a `match` on them needs a case
  for all others, and programs only read these records. `Verified.Costs.t` can get new fields too, and the numbers in `m1`
  can change. So write costs of your own as `{ m1 with ... }`.
- The words of error messages, the plans that are chosen, the generated Metal source and all
  times can change. `Scone.Error` and the diagnostics of kernels have codes to rely on.
- JSON answers can have new fields, and there can be new codes for diagnostics. What `--explain` and
  `--dump-plan` say about a plan can change as a whole.
- The proofs of a kernel can fail at another launch, or at other samples than before.
- A proof can be found where there was none. Another version of z3 can also miss one: the tests
  use 4.16. So can a slow or busy computer, since the [time limits](kernel-check.md) of z3 are real time.
- An error is corrected, even if a program relied on it. The [changelog](../CHANGELOG.md) says so.

## How the tests compare versions

Each release copies the C header and the OCaml interfaces to `test/abi`. The tests compare

- this version with the latest release,
- the latest release with the one before, so that a function that a release loses is still noticed when
  the copies are new,
- this version with 0.3.0, for C, and with 1.0, from its first candidate on.

New functions, and new cases and fields of the types above, are accepted. What is changed or missing is
an error. Since the release of 1.0 the files in `test/abi/1.0`, and the programs and commands below, do
not change any more. `tools/version.py frozen` compares them with the tag `v1.0.0`, and no version is
published without it.

## Programs that 1.0 accepts

[`programs_1_0.ml`](../bindings/ocaml/test/programs_1_0.ml) uses every form of the syntax. Each
program runs on the CPU and on Metal, and its results are written down beside it.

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

## Commands that 1.0 accepts

[`answers-1.0.json`](../test/abi/answers-1.0.json) has commands with their files, exit status and
answers. Programs run on all backends.

| Command | What it shows |
| --- | --- |
| layer | `sconeml`: `matmul`, `let` and a sum along an axis |
| elementwise | `sconeml`: operators, comparisons, `if` and functions, and several results |
| movement | `sconeml`: reductions, views, and selection by index |
| integers | `sconeml`: i32 numbers that wrap, and literals |
| types | `sconeml`: inputs and results of several types |
| no inputs | `sconeml`: numbers alone, and the sign of zero |
| statistics | `sconeml`: what a run on the device did |
| profile | `sconeml`: the time of each step |
| plan | `sconeml`: that a plan was made; what it holds can change |
| capabilities | `sconeml`: whether there is a device |
| unknown name | `sconeml`: exit status 2 for a wrong program |
| unknown field | `sconeml`: and for wrong inputs |
| safe | `sconeml check`: a kernel with all properties |
| launch | `sconeml check`: every form of the kernel language, run on one launch |
| race | `sconeml check`: a diagnostic with places, a thread and a launch |
| outer index | `sconeml check`: an index outside its array |
| endless loop | `sconeml check`: a loop that never ends |
| undefined read | `sconeml check`: a read before any write |
| inactive lane | `sconeml check`: a lane that does not take part |
| open question | `sconeml check`: a verdict that is neither, and the source of a place |
| no kernel: syntax | `sconeml check`: a text that does not follow the grammar |
| no kernel: name | `sconeml check`: a name that is not a variable |
| no kernel: type | `sconeml check`: an operand of another type |
| no kernel: limit | `sconeml check`: a group that is too large |
| no kernel: barrier | `sconeml check`: a barrier that some threads miss |
| no kernel: requirement | `sconeml check`: a requirement that is no condition on launches |
| specification | `sconeml check`: the results of a tensor program at some sizes |
| all sizes | `sconeml check`: and at all sizes, with an invariant, a digest and changed kernels |
| certificate | `sconeml check`: an earlier answer |
| false certificate | `sconeml check`: a certificate of another kernel |
| changed specification | `sconeml check`: a specification with another digest |
| wrong result | `sconeml check`: the element that differs, and the launch |
| unsupported size | `sconeml check`: a kernel that excludes a size |
| general result | `sconeml check`: no proof for all sizes |
| signature | `sconeml check`: a buffer that the kernel does not have |
| weak specification | `sconeml check`: one that also accepts a wrong kernel |
