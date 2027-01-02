# What the proofs assume

For the [checked OCaml plans](verified-plans.md), Lean proves one statement about the whole
path from the program text to the result. This page says what the statement is, and lists
everything that it takes for granted. Each assumption has a test that fails if it is broken
in one of the ways that we thought of. A test is no proof, and the list is the place to look
if a checked program ever gives a wrong result.

## The statement

`verified` in [Evidence.lean](../proof/Scone/Evidence.lean) is about a program, its graph, a
plan with its instructions and Metal sources, and the events of one run, as the binding holds
them. If the checker accepts their text, then

- the program has a value for each of its results, for all inputs of the declared type and shapes, by the
  [definition of the language](verified-plans.md#what-a-program-means),
- a run of this plan in the [memory](verified-plans.md#memory-of-a-run) of these events
  returns these values in the order of the program, or nothing. This holds for every order in which the host and the threads
  of the device load and store, if each waits [for what it has to](verified-plans.md#parallel-execution), and whatever the
  memory held before.
- If no stage fails, and the host and the device go on with each thread, then the run ends with these values.

Each value has a definition for each bit, also for f32: [Float.lean](../proof/Scone/Float.lean) says what a
single `+`, `-`, `*`, `min`, `max`, `to_f16` and `to_f32` gives, and [Semantics.lean](../proof/Scone/Semantics.lean) in which order
`sum` and `matmul` use them. So the theorem says which bits the program returns, for stages on the host,
on the device, and in a plan with both. Only the bits of a NaN are open: all NaNs are one number.

A program can have a [gradient](verified-plans.md#gradients). Then its value is that of the nodes that
[Gradient.lean](../proof/Scone/Gradient.lean) defines for it. A separate theorem, `gradient_exact`, says that these
nodes compute the derivatives [if nothing is rounded](gradients.md#what-is-proven-about-it). Conversions to f16
change nothing there.

For f32, `verified` has a hypothesis with the name `Rounds`: a single `+`, `-` or `*` of `float` on the device, and a
single [conversion](verified-plans.md#conversions-to-f16) between `float` and `half`, gives the bits of the definition.
This is A15 below. There is none for the host, where the
[proof](verified-plans.md#host-stages) starts from floats of 64 bits and from integers (A5, A13 and A14), and none for
`min` and `max` on the device, which are [bit operations](verified-plans.md#metal-source).

### Steps with a state

`verified_steps` in the same file is about runs one after another that keep a
[state on the device](verified-plans.md#state-on-the-device). If the checker accepts their text, then each run returns the
values of the program for the inputs that the host gave to it and for the state that the accepted run before it computed.
The new state has the right values too. The theorem says nothing about the time between two runs: other runs of the plan can
fail or be rejected there, and other programs can use the device. It only needs that a number in the events stands for the same
data at the end of one run and at the start of another. This is A16 below.

The binding asks the checker after each step, with the numbers that the last accepted step left. So A4 includes that it
keeps these numbers. A list made with `State.join` does not need this: there the checker reads them from the events itself.

### What is not assumed

The planner, the PPX translation, the graph builder, the kernel parser, the Metal exporter,
the choice of the devices and the readers of the arguments do not appear in the list below.
They can be wrong, and then the program is rejected. For the readers, this has two reasons:
the checker writes everything that it read as text again and compares it with the arguments,
and [Text.lean](../proof/Scone/Text.lean) proves that no two programs, plans or lists of
events have the same text. Names must be free of spaces and parentheses for this, which the
checker requires.

## The assumptions

| | Assumption | Test |
| --- | --- | --- |
| A1 | The OCaml parser and `ppx_source.ml` write down the program as it is in the file, with f32 literals rounded to the nearest number | `text` in `bindings/ocaml/test/trust_contracts.ml` |
| A2 | Lean checks proofs correctly and compiles the checker correctly. Its three standard axioms hold, and no others are used | `verified` in `proof/test/Evidence.lean`, `sorry` in `proof/check.py` |
| A3 | The path given as `checker` leads to the checker built from these files. Each of its answers arrives unchanged, and is for the request with its number. The binding gives each plan another name in [these requests](verified-plans.md#the-checker-process) | `checkers` in `bindings/ocaml/test/trust_contracts.ml` |
| A4 | The binding follows the plan: it copies each input to its slot, runs the accepted stages in order and returns the slots of the results in the order of the plan. A state moves on only after an accepted step | `evidence` in `bindings/ocaml/test/verified_contracts.ml`, `several_results` in `bindings/ocaml/test/verified_contracts.ml`, `states` in `bindings/ocaml/test/verified_contracts.ml`, `failed_steps` in `bindings/ocaml/test/verified_contracts.ml`, `interrupted` in `bindings/ocaml/test/verified_contracts.ml` |
| A5 | The OCaml compiler keeps the few forms of `host_stage.ml` as `Host.lean`, `Blocks.lean` and `Double.lean` read them, also those of `int`, the loops, and the arrays with 16 or 32 bits for each element. It joins no two operations on floats and leaves none out | `host_forms` in `bindings/ocaml/test/trust_contracts.ml`, `views` in `bindings/ocaml/test/trust_contracts.ml`, `blocks` in `bindings/ocaml/test/trust_contracts.ml`, `f32_rules` in `bindings/ocaml/test/trust_contracts.ml`, `half_rules` in `bindings/ocaml/test/trust_contracts.ml` |
| A6 | The Metal compiler and the device run the few forms of the shaders as `Metal.lean` says. They join no two operations on `float`, move none, also not into a loop or out of it, and leave none out, which includes the conversions. A load or store of a `float` or `half` keeps the number, and stores of two neighbours of type `half` by two threads do not disturb each other | `metal_forms` in `bindings/ocaml/test/trust_contracts.ml`, `views` in `bindings/ocaml/test/trust_contracts.ml`, `f32_rules` in `bindings/ocaml/test/trust_contracts.ml`, `half_rules` in `bindings/ocaml/test/trust_contracts.ml`, `tiles` in `bindings/ocaml/test/verified_contracts.ml` |
| A7 | A launch gets the buffers that it names, in this order | `sources` in `bindings/ocaml/test/trust_contracts.ml` |
| A8 | The device runs each thread of a grid to its end. If the threads do not race, their loads and stores have the effect of some order of them. Two stages run one after the other, in the order of their submission, if one of them stores to a buffer that the other one uses | `order` in `bindings/ocaml/test/trust_contracts.ml` |
| A9 | Copies between OCaml arrays and device memory keep every bit, for all three types of elements | `copies` in `bindings/ocaml/test/trust_contracts.ml` |
| A10 | The trace reports the grids, the submissions, their completion and the memory that were really used, in the order in which the host saw them. A copy of the host from a slot begins after the events before its own, and a copy to a slot has ended when its event is written | `queueTraces` in `test/runner/RuntimeContracts.cpp` |
| A11 | Nothing else writes to the memory of a run before the run ends | `isolation` in `bindings/ocaml/test/trust_contracts.ml` |
| A12 | The operating system, the driver and the hardware work | all of these with `--require-metal` in `tools/validate-ocaml.sh` |
| A13 | In OCaml, a single `+.`, `-.` or `*.` gives the float of 64 bits that is closest to the exact result, and the even one of two. `Float.min`, `Float.max`, `Float.abs`, `Float.copy_sign` and `<` are as `Double.lean` says, and `Float.of_int` of a number below 1024 is exact. The rounding mode is the one to nearest, which the binding tests before each run with such a stage, and does not change while a plan runs | `doubles` in `bindings/ocaml/test/trust_contracts.ml`, `f32_rounding` in `bindings/ocaml/test/trust_contracts.ml`, `half_rules` in `bindings/ocaml/test/trust_contracts.ml` |
| A14 | `Int32.float_of_bits` gives the number with these bits, and `Int32.bits_of_float` the bits of the closest f32 number. An array of f32 numbers does the same when one is read or stored. A NaN stays a NaN, but may get other bits. If the processor takes small numbers as zeros, both may give a zero of the same sign for a number below 2<sup>-126</sup>, which `flush` makes of it anyway. Only stages that move bits have no `flush`, and they have no such array | `conversions` in `bindings/ocaml/test/trust_contracts.ml`, `f32_rules` in `bindings/ocaml/test/trust_contracts.ml` |
| A15 | A single `+`, `-` or `*` of `float` on the device gives the bits of the [definition](f32-execution.md#the-definition-in-lean), with zeros for small operands and results. So does `half(x)`, except for finite numbers from 65520 on, for which nothing is assumed. `float(x)` of a `half` gives the same number, and `fabs(x) >= 65520.0f` compares as it says. In the theorem this is `Rounds`. Each process compares the device with the definition before the [first plan](verified-plans.md#f32) that needs it | `definition` in `bindings/ocaml/test/trust_contracts.ml`, `agreement` in `bindings/ocaml/test/trust_contracts.ml`, `f32_rules` in `bindings/ocaml/test/trust_contracts.ml`, `half_rules` in `bindings/ocaml/test/trust_contracts.ml` |
| A16 | The contents of a buffer that stays after a run have a number of their own in the trace. While the buffer has this number, its contents are the same | `keptBuffers` in `test/runner/RuntimeContracts.cpp` |
| A17 | The host and the device can use memory at the same time. If they do not race, their loads and stores have the effect of some order of them, as for A8: both can read the same buffer, and neither sees or disturbs what the other one stores to another buffer. After the host has seen that a stage completed, it loads what this stage stored, and a stage that is submitted later loads what the host stored before | `overlap` in `test/runner/RuntimeContracts.cpp`, `isolation` in `bindings/ocaml/test/trust_contracts.ml` |

`tools/validate-ocaml.sh` runs the OCaml tests, and fails if this table names a test that
does not exist or leaves out one of `trust_contracts.ml`.

A saved list of arguments can be checked again on another machine. This shows that the plan
and the events fit together. It cannot show that such a run happened.

## Running nothing else

```ocaml
open Scone
let () =
  Verified.require_proofs ();
  let program = Kernel.compile I32 [|"x",[|2|]|] [%scone fun x -> x + 1] in
  match execute program [|"x",tensor_i32 ~shape:[|2|] [|1l;2l|]|] with
  | _ -> assert false
  | exception Invalid_argument message -> print_endline message
```

```text
this process runs only programs with a proof
```

After `Verified.require_proofs ()`, the process runs only programs that
`Verified.compile_source`, `Verified.compile_placed` or `Verified.compile_automatic` accepted. `execute`, sessions, compute kernels and plans of graphs
without a text raise `Invalid_argument` before any work starts. This includes kernels that
`compile_verified` accepted, since their proofs come from another tool and say less. There
is no way back. The switch belongs to the OCaml binding and does not stop other code that
calls the C ABI directly.

## Not covered

The statement is about programs of the [accepted form](verified-plans.md#programs) with i32 or
f32 numbers, which can be [rounded to f16](verified-plans.md#conversions-to-f16) on the way, and about steps of one plan one after another. It does not say how far an f32 result is from the exact one, also not
for a gradient, and nothing about what happens over many steps of training, such as whether the loss gets
smaller. It says nothing about arithmetic in f16 except for [`matmul`](verified-plans.md#products-of-f16), sessions, compute kernels, gradients
[without a definition](verified-plans.md#gradients), the
CPU backend for ordinary programs, or how long a run takes and whether it ends.
