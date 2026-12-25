# Device time of each step (M45)

A session can measure how long the device takes for each step of its program, and says
which lines of the source each step computes. This shows what is worth making faster.

## OCaml

`Session.profile` takes the inputs of `Session.launch`, runs the program several times and
waits. `Session.pp_profile` prints a table:

```ocaml
open Scone
let network = [%scone fun x w v -> sum (matmul (tanh (matmul x w)) v)]
let () =
  let program = Kernel.compile F32 [|"x",[|64;512|];"w",[|512;2048|];"v",[|2048;512|]|] network in
  let session = Session.create ~backend:Optimized program in
  let random shape = Device.of_tensor (tensor_f32 ~shape
    (Array.init (shape.(0) * shape.(1)) (fun _ -> Random.float 2. -. 1.))) in
  let inputs = [|"x",random [|64;512|];"w",random [|512;2048|];"v",random [|2048;512|]|] in
  Format.printf "%a@." Session.pp_profile (Session.profile session inputs)
```

This is the start of the table for one token of GPT-2 with 124M parameters on an Apple M1,
from the [example](model-files.md) with `--profile`:

```
443 steps, 13.542 ms one by one, 14.618 ms in one run
       ms      %  steps  operation    shape          source
    5.085   37.5     24  matmul       f32[1,768]     gpt2.ml:79
    3.310   24.4      1  matmul       f32[1,50257]   gpt2.ml:104
    2.108   15.6     12  matmul       f32[1,3072]    gpt2.ml:79
    1.601   11.8     12  matmul       f32[1,2304]    gpt2.ml:79
    0.245    1.8     50  sum          f32[1]         gpt2.ml:75,76
```

Steps of the same operation, shape and source lines share a row, such as those of the 12
equal layers. The value of `Session.profile` lists all steps in order, each with its
positions as `file:line:column`.

- `Optimized` sessions compute several operations in one step. Its row names all of their
  lines, and `map` stands for several elementwise operations.
- Positions come from `[%scone]` and `let%tensor`. An operation in a function has its
  position there, not that of the call. Steps that ordinary OCaml calls construct have no
  position; operation and shape still tell them apart.
- A [gradient](gradients.md) has the position of the operation that it goes through, with
  `(gradient)` added.
- A `zero` step fills the result of an empty sum or product. A large reduction takes several
  steps.

## C, C++ and the command line

In C, `sconeml_session_profile` returns a `sconeml_profile` for the inputs of
`sconeml_session_launch`. `sconeml_profile_get_run` gives the time of a whole run and the
number of steps, and `sconeml_profile_get_step` one step: its operation, dtype, shape, nodes,
labels and milliseconds. `sconeml_builder_label` labels the nodes that a builder creates from
then on. A frontend can pass places in its source or names of layers.

In C++, these are `TensorProgramMetalSession::profile` and `TensorProgramBuilder::label`.

The command line tool adds a field `profile` to its result with `--profile`, which requires
`--backend resident` or `optimized`. Its steps are those of `--explain`, in the same order, and
`values` are the numbers of nodes in the graph there:

```sh
./build/sconeml --program examples/programs/matmul-bias.scone \
  --inputs examples/programs/matmul-bias.json --backend optimized --profile
```

## What the times mean

- Each round runs the program twice: as `launch` does, and with the steps strictly one after
  another. Steps have the median of the second kind of run and `run_ms` that of the first. A
  first round does not count.
- The two totals differ. In an ordinary run independent steps overlap, and starting one step
  need not wait for the end of another. With GPT-2 the steps took 0.93 to 1.13 of a run.
- The clock of the device follows its load, so all times of a run may be higher or lower
  together. The shares are steadier: between runs the largest rows for GPT-2 differed by up to
  8 %. Measure while the device is otherwise idle.
- The steps run in one command, and the device records a time at both ends of each. Devices
  that cannot do that run each step in a command of its own instead. The device then idles
  between steps, which lowers its clock: for GPT-2 the steps then took a quarter longer.
- Programs on the CPU backend and [compute kernels](kernels.md) have no such profile.

Sessions that are not measured do the same work as before.

## Verification

`profile_contracts` checks that each computed node is in exactly one step, passes of
reductions aside, with its labels; that measured runs give the bits of ordinary ones with
both ways to take times; and the order of magnitude of the times. It has more steps than the
device can record in one buffer, zero fills, joined maps and gradients.
`c_api_session_contracts`, `sconeml_cli_contracts` and the OCaml `device_contracts` check the
interfaces, the positions in OCaml sources and the table.
