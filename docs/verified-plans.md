# Checked OCaml plans

`Scone.Verified` runs programs of i32 or f32 whose stages were checked one by one. Programs of f32 can
[round numbers to f16](#conversions-to-f16) on the way. A program is
written as `[%verified ...]`. A separate Lean executable compares its graph with this text,
derives every stage again from the graph and compares the instructions before they can run.
After a run it checks the queue trace before the result is returned. Build it with
Lean 4.24.0 and Lake. The checker has no third-party Lean dependencies.

```sh
(cd proof && lake build)
python3 proof/check.py
```

After [building the OCaml binding](ocaml-binding.md#build-and-run), run
`bindings/ocaml/_build/default/test/verified_contracts.exe "$PWD/proof/.lake/build/bin/sconeml-proof"`.
Add `--require-metal` to require all four combinations of devices. The CPU
path runs without a GPU. No path needs a solver.

Some of these programs are random. [One generator](../bindings/ocaml/test/source_generator.ml) writes
them as OCaml text, with names that hide each other, operators and `sum`, and computes the
expected results itself. Set `SCONEML_TEST_SEED` to another number than 1 when you build the
tests to get other programs. A failure names the seed and the program.

## Example

```ocaml
open Scone
let residual ~checker x y =
  let plan = Verified.compile_source ~checker ~map:GPU ~reduce:Host
    I32 [|"x", shape x; "y", shape y|] [%verified fun x y ->
      let d = x - y in
      sum (d * d) - 3 * sum d] in
  Fun.protect ~finally:(fun () -> Verified.close plan) (fun () ->
    Verified.execute plan [|"x", x; "y", y|])

let () =
  Option.iter (fun checker ->
    let vector = tensor_i32 ~shape:[|3|] in
    assert (bits (residual ~checker (vector [|5l;7l;9l|]) (vector [|1l;2l;3l|])) = [|32l|]))
    (Sys.getenv_opt "SCONEML_METAL_CHECKER")
```

Set `SCONEML_METAL_CHECKER` to the trusted executable path to run this example on Metal.
The differences are 4, 5 and 6, so the result is the scalar 77 - 45 = 32. No shell
evaluates the path or the plan. `Verified.run plan x` is short for a program with one input. A program with
[several results](#several-results) has `Verified.execute_all`.

## Programs

| Part | Accepted |
| --- | --- |
| inputs | up to 64 tensors with up to 8 axes, given by name, all of i32 or all of f32 |
| operations | constants, `+`, `-`, `*`, `min` and `max` of two tensors, `matmul` of two matrices (not i32), `sum` of all elements or along one axis, `transpose`, `reshape` and `broadcast`, in any combination. In programs of f32 also [`to_f16` and `to_f32`](#conversions-to-f16). [`grad`](#gradients) of an f32 number for one or more inputs |
| graph | up to 256 nodes and 64 results |
| plan | up to 128 stages and 65 buffers |

Everything else is rejected when the plan is compiled, such as inputs and results of f16, all arithmetic of f16 but `matmul`, other gradients, `min` and
`max` of the elements of one tensor, slices and `matmul` of tensors with more than two axes. Shapes that meet in an operation are
compared from the last axis, and extents of one are repeated, as in ordinary programs.

`map` and `reduce` place the elementwise stages and those of sums and matrix products. Both default
to `Host`. A value that is used once is computed in the stage that uses it, so
`x * 3 + y` is one stage. A stage has at most 8 sources and 32 operations. Set
`~fuse:false` to give each operation its own stage, or `~reuse:false` to give each stage
a new buffer. To choose [for each stage](#a-device-for-each-stage), use `Verified.compile_placed`. No
choice changes the result.

A view copies nothing. The stage that uses it reads the operand at another index, such as
`i / 3 + i mod 3 * 5` for the transpose of a matrix with three rows and five columns. The
results and the operand of a sum of all elements need a slot, so a view in their place is copied.
A stage goes through one view that changes the index at most, and the operand of a second one
gets a stage of its own. So do values that would be computed again for each repetition.

A sum of all elements, and every sum of f32, halves its operand in passes, where each thread
adds two neighbours. So the sum of 1000 elements has ten stages. For f32 along another axis than the first, a stage before them puts term 0 of
all sums first, then term 1 of all, and so on, which is the order that the passes need. A sum of
i32 along an axis is one stage, where each thread adds all terms of its element one after
another. An axis can have up to 2<sup>31</sup>-1 elements then. One thread for many terms is slow on
a GPU, so prefer `sum` of all elements if the result has only one. Both kinds of sums along an
axis compute their terms in the first stage, so `sum ~axis:1 (m * x)` for a matrix and a vector
has no buffer for the products in the order of `m`.

A matrix product is such a sum too: the thread of an element multiplies a row by a column and
adds the products from the first to the last. An operand that is an input or a view of one
is read directly, such as `transpose w`. Any other one gets a slot, since the product reads each
element many times.

Large products have their result in tiles on the GPU. A thread computes 4 rows of 2 elements,
and a group of 32 threads a tile of 16x16. So the threads that run at the same time read the same
few rows and columns, and the device loads less. A thread at the edge has fewer elements. The
terms of each element are added in the same order as before, so the result has the same bits. The
planner does this from 2<sup>25</sup> multiplications on, if the result has at least 2<sup>15</sup>
elements and 16 rows and columns. The kernels of [ordinary programs](matmul-execution.md) also share
loads through the memory of a group and are still faster, but they are not proven.

## Several results

A program that ends in a tuple has several results. `Verified.execute_all` returns them in the order of the tuple:

```ocaml
open Scone
let centered ~checker x =
  let plan = Verified.compile_source ~checker I32 [|"x", shape x|] [%verified fun x ->
    let total = sum x in
    total, x * 3 - total] in
  Fun.protect ~finally:(fun () -> Verified.close plan) (fun () ->
    Verified.execute_all plan [|"x", x|])

let () =
  Option.iter (fun checker ->
    let results = centered ~checker (tensor_i32 ~shape:[|3|] [|1l; 2l; 6l|]) in
    assert (Array.map bits results = [|[|9l|]; [|-6l; -3l; 9l|]|]))
    (Sys.getenv_opt "SCONEML_METAL_CHECKER")
```

Each result has a shape of its own, but all have the type of the inputs. A result can be an input or a
number, and one value can be there twice. The checker knows the order from the text. So it rejects a graph or a plan with two
results in the wrong places, also if their shapes are equal. A result keeps its slot until all stages have ended,
also if no later stage reads it. A plan that writes this slot again is rejected.

A run returns all results or none. If a stage fails or the checker rejects the run, there is an exception.
`execute`, `run` and the functions with evidence of the same names are for one result, and raise
`Invalid_argument` for a program with several.

Within a program, `let a, b = ... in` names the values of a tuple, of a local function that ends in one, or of
[several gradients](#gradients). A tuple is no operand and has no tuple in it. The PPX finds the results only if the
program itself ends in a tuple or in `grad loss (w, b)`, and not in a call that gives a tuple: name its values first.

## A device for each stage

`map` and `reduce` put a matrix product and all sums on the same device. `Verified.compile_placed` takes a function instead.
It gets the stages in the order of the plan and returns a device for each:

```ocaml
open Scone
let branches ~checker x w y =
  let place = Array.map (fun (stage : Verified.stage) ->
    if stage.results = [1] then Verified.Host else Verified.GPU) in
  let plan = Verified.compile_placed ~checker ~place F32
    [|"x", shape x; "w", shape w; "y", shape y|] [%verified fun x w y ->
      let product = matmul x w in
      let energy = sum (y * y) in
      product, energy] in
  Fun.protect ~finally:(fun () -> Verified.close plan) (fun () ->
    Verified.execute_all plan [|"x", x; "w", w; "y", y|])

let () =
  Option.iter (fun checker ->
    let x = tensor_f32 ~shape:[|2;2|] [|1.;2.;3.;4.|] and y = tensor_f32 ~shape:[|3|] [|1.;2.;2.|] in
    let results = branches ~checker x x y in
    assert (Array.map values_f32 results = [|[|7.;10.;15.;22.|]; [|9.|]|]))
    (Sys.getenv_opt "SCONEML_METAL_CHECKER")
```

The product runs on the GPU. All stages of `energy` run on the host, since only result 1 needs them. A stage has these fields:

| Field | Meaning |
| --- | --- |
| `work` | `Map` for an elementwise stage, `Pass` for one over the terms of a sum, `Loop` if each thread adds all terms of its element, as in a matrix product, and `Arrange` if it only puts terms in the order of a pass |
| `elements` | how many elements the stage writes |
| `terms` | how many numbers it adds for each of them, or 1 |
| `results` | the results of the program that need this stage, counted from 0 |
| `device` | where it runs. The function gets all stages with `Host` |

The passes of one sum can also be on both devices. The GPU needs nearly as long for a pass over few numbers as for one over
thousands, so the last passes can be faster on the host.

`Verified.stages plan` returns the stages of a plan. They depend only on the program, its shapes, `fuse` and `reuse`, so
`~place:(fun _ -> devices)` gives the same plan again if `devices` are those that `stages` had. An array of another length
raises `Invalid_argument`.

Stages start in the order of the plan. The host goes on while the GPU works, and waits only for what it needs: for the GPU stage
that computes a source of its own stage, and for all that use the memory to which it writes. In the example nothing of `energy`
waits for the product. If the second result is `sum product` instead, the host waits before it loads the first number. The GPU
completes its stages in order, so a wait for one is also a wait for those before it. All of them have completed before the run
returns anything. With `~reuse:false` no two results share memory, which needs more memory and can avoid a wait.

The [events of a run](#queue-evidence) show where the host waited. They do not show how long both devices worked at the
same time, and overlap is no promise of speed. A plan that often changes between the devices can be slower than one on a
single device. A stage of the GPU waits for the stages of the host before it, so the host's own work after a launch is what
can overlap with it.

### Automatic placement

`Verified.compile_automatic` chooses the devices itself. It estimates the time of a run from the shapes, and takes
the same arguments as `compile_source`, without `map` and `reduce`:

```ocaml
open Scone
let branches = [%verified fun x w y ->
  let product = matmul x w in
  let energy = sum (y * y) in
  product, energy]
(* For each stage its device, and the number of the GPU stage for which the host waits before it goes on. *)
let show plan =
  Array.mapi (fun i (stage : Verified.stage) ->
    stage.device, Option.map snd (Array.find_opt (fun (host,_) -> host = i) (Verified.waits plan))) (Verified.stages plan)

let () =
  Option.iter (fun checker ->
    let plan = Verified.compile_automatic ~checker F32
      [|"x",[|1024;1024|]; "w",[|1024;256|]; "y",[|1000|]|] branches in
    let device = if metal_available () then Verified.GPU else Verified.Host in
    assert (show plan = Array.init 12 (fun i -> (if i = 0 then device else Verified.Host), None));
    Verified.close plan)
    (Sys.getenv_opt "SCONEML_METAL_CHECKER")
```

The GPU computes the product, the host computes `energy` beside it, and no stage waits. Without Metal all stages are on the host.
The choice is not part of any proof. The checker accepts or rejects the plan like every other one. A plan never changes, so all steps of a
[state](#state-on-the-device) have the same devices.

The estimate follows both devices through the stages. The host copies the sources of a stage and its result and goes through the formula for
each element. Each stage of the GPU takes time of its own, and much more if it is the first one after a stage of the host. The host waits if it
needs a result of the GPU. It also waits before it writes to a buffer that the GPU still uses, or takes another buffer if that is
faster. The search begins with the best of the four choices of `map` and `reduce`, moves one or several stages in a row
to the other device, and keeps what makes the run shorter. If this saves less than one percent, it keeps the choice by kind. For a plan with
30 stages it takes about 1 ms. The order of the stages stays as it is in the program, so write a large product
before the work that the host can do beside it.

`Verified.waits plan` returns each stage of the host that waits, with the last stage of the GPU for which it waits. `Verified.estimate
plan` returns the estimated time in microseconds. It leaves out the copies of inputs and results and the check, which are
the same for all devices. On an M1 the estimates of 14 plans were mostly within 25% of the measured times, and up to half below them for
runs of less than 0.3 ms, where the copies and the check matter most.

The times in `Verified.Costs.m1` are from an Apple M1. Nothing is measured when a plan is compiled, so the same program gets the same plan
each time. On another Mac other devices can be faster. Then give costs of your own:

```ocaml
let costs = Scone.Verified.Costs.{ m1 with host_number = 1.5; gpu_term = 0.01 }
```

`compile_placed` with the devices of this plan computes the same, but always takes the first free buffer and can wait where this plan does not.

These are times of whole runs in milliseconds on an Apple M1, with `fuse` and `reuse`. The first two programs are the one above
with 1,000 and with 100,000 numbers in `y`. The others are steps of a [state](#state-on-the-device) with these rows, columns and results,
in f32 and in [mixed precision](#training-in-mixed-precision):

| Program | Automatic | Host | GPU | Only maps on the GPU | Only products and sums on the GPU | Stages that the automatic placement has on the GPU |
| --- | --- | --- | --- | --- | --- | --- |
| Product beside 1,000 | 2.86 | over 3,000 | 2.95 | over 3,000 | 2.90 | 1 of 12 |
| Product beside 100,000 | 2.54 | over 3,000 | 2.12 | over 3,000 | 2.12 | 1 of 19 |
| Step 4x2x1, f32 | 0.12 | 0.12 | 0.45 | 0.96 | 0.93 | none |
| Step 4x2x1, mixed | 0.12 | 0.12 | 0.49 | 1.40 | 1.03 | none |
| Step 13x5x3, f32 | 0.15 | 0.15 | 0.55 | 0.96 | 1.00 | none |
| Step 13x5x3, mixed | 0.17 | 0.17 | 0.56 | 1.42 | 1.17 | none |
| Step 40x33x2, f32 | 0.25 | 0.25 | 0.57 | 1.04 | 1.00 | none |
| Step 40x33x2, mixed | 0.32 | 0.32 | 0.57 | 1.49 | 1.19 | none |
| Step 64x784x10, f32 | 0.57 | 13.8 | 0.56 | 15.2 | 1.32 | 24 of 25 |
| Step 64x784x10, mixed | 0.73 | 20.0 | 0.74 | 20.4 | 3.80 | 27 of 28 |

The times over 3,000 are estimates. Without `fuse` or `reuse` the picture is the same. The automatic placement was slower than the best fixed
one in these cases:

- The product beside 100,000 numbers takes 20% longer than on the GPU alone, for all four choices of `fuse` and `reuse`. The host needs
  1.8 ms for the numbers, and the costs expect 2 ms for the product. But the clock of the GPU changes with its load by more than a factor of 2, and
  here the product was done earlier. In measurements with longer series of one plan, the difference was between 3% faster and 4% slower.
- The product beside 1,000 numbers was up to 1% slower in one of two measurements, and up to 4% faster otherwise.
- The step 64x784x10 was up to 3% slower in some of its eight cases and up to 7% faster in others. Here the automatic placement has at most the last
  stage on the host, and the difference is about as large as that between two measurements.

For the smaller steps the automatic placement is the plan with all stages on the host, so it cannot be slower. It never waits. In the step
64x784x10 the host waits once, for the source of its last stage. With only the products and sums on the GPU it waits three or four times.
This step copies 203 KB into buffers and out of them: its batch, its loss and what the last stage needs. It copies 894 KB in f32 if all stages are on the host.
Buffers take the same space for all five placements: 6.3 and 7.5 MB for the products, 3 to 14 KB for the smaller steps, and 413 KB and 530 KB for the last two. With
`~reuse:false` the last two need 398 KB and 504 KB, since a small part of the state can otherwise stay in a buffer that had a larger result before.

Compiling a plan, with the search and the check, takes 1 to 7 ms with the automatic placement, 2 to 5 ms for the GPU and about 1 ms for the host. The first
plan with f32 on the GPU takes 0.7 s, because of the [comparison](#f32) before it. `bindings/ocaml/bench/placement_bench.ml` measures all of this, also without `fuse` and `reuse`.

### What the checker sees

The evidence has the device of each stage. Only its code and its number of threads depend on it, and
[what it computes](#translation-validation) does not. The checker accepts the stages in any order in which each one
comes after those that it reads.

## State on the device

In training, most results of a step are inputs of the next one. `Verified.State` keeps them in device memory between the
runs of one plan, so that the host copies only what changes:

```ocaml
open Scone
let train ~checker ?(map=Verified.Host) ?(reduce=Verified.Host) steps =
  let zeros shape = tensor_f32 ~shape (Array.make (Array.fold_left ( * ) 1 shape) 0.) in
  let x = tensor_f32 ~shape:[|3;1|] [|1.;2.;3.|] and target = tensor_f32 ~shape:[|3;1|] [|3.;5.;7.|] in
  let plan = Verified.compile_source ~checker ~map ~reduce F32
    [|"x",[|3;1|];"target",[|3;1|];"w",[|1;1|];"b",[|1|];"vw",[|1;1|];"vb",[|1|]|]
    [%verified fun x target w b vw vb ->
      let error = matmul x w + b - target in
      let loss = sum (error * error) in
      let dw, db = grad loss (w, b) in
      let vw = 0.9 * vw - 0.01 * dw and vb = 0.9 * vb - 0.01 * db in
      loss, w + vw, b + vb, vw, vb] in
  Fun.protect ~finally:(fun () -> Verified.close plan) (fun () ->
    let state = Verified.State.create plan ~next:[|"w",1;"b",2;"vw",3;"vb",4|]
      [|"w",zeros [|1;1|];"b",zeros [|1|];"vw",zeros [|1;1|];"vb",zeros [|1|]|] in
    Fun.protect ~finally:(fun () -> Verified.State.close state) (fun () ->
      let losses = List.init steps (fun _ ->
        let results = Verified.State.step state [|"x",x;"target",target|] in
        (values_f32 results.(0)).(0)) in
      losses,Verified.State.read state))

let () =
  Option.iter (fun checker ->
    let losses,state = train ~checker 200 in
    assert (List.hd losses = 83. && List.nth losses 199 < 0.001);
    assert (Array.map fst state = [|"w";"b";"vw";"vb"|]))
    (Sys.getenv_opt "SCONEML_METAL_CHECKER")
```

`~next` names each input that is state, with the number of the result that replaces it. The input and the result must have
the same shape. `step` takes the other inputs and returns the other results. `read` copies the state to the host, and can
be left out until the end.

The checker validates each step before the state moves on. All parts of it move on together, or none does. If a step raises
an exception, because a stage failed or the checker rejected the run, the state is still the one before this step, and the
step can be tried again. No stage ever writes to the slot of an input, so this needs no copy: each step writes the new state
to other memory, and the memory of the old one is released after the verdict.
A signal handler that raises an exception, as for Ctrl-C, can end a step at any moment. Then the state is the one before the
step or, after the verdict, the one after it, always as a whole. `read` shows which one it is.

`step_with_evidence` also returns the arguments for the checker. Its [events](#events-of-a-state) say which state the run
took. `State.join` makes one list of the evidence of several steps. For this list the checker also compares the state that each
step took with the one that the step before it left, so a step that is missing, out of order or done for an older state is
rejected.

`verified_steps` in [Evidence.lean](../proof/Scone/Evidence.lean) is the theorem about such steps: their results are the
values of the program for the inputs of the host and for the state that the accepted step before computed. Runs that fail
or are rejected can be between them. [What the proofs assume](trusted-base.md#steps-with-a-state) says what this needs
from the runtime.

The test `state_contracts` trains three models for 200 steps, with the program above and with the one in
[mixed precision](#training-in-mixed-precision). It runs only programs with a
proof, and another process runs the ordinary programs. The loss, the weights, the bias and both velocities have the same
bits after each step, with maps and sums on the host and on Metal in all four combinations, with two
[automatic placements](#automatic-placement), and with and without `~fuse` and
`~reuse`. One of the two has the default costs, which put these small models on the host. The other one has costs for which each model uses both devices.
In another run on Metal the host reads the state only after the last step. The events show that it wrote the state
once, before the first step, and that after this each step copied only its batch and its loss. The checker accepts the
evidence of all 200 steps, also of those on both devices, as one list, and rejects it without one of the steps, with two of them swapped, or with a step that
takes an older state. If the checker rejects a step, all bits of the four state tensors are still those from before it, and
the next steps give the same bits as without the rejection.

Steps of one state run one after another. Two states of one plan do not share memory, and `execute_all` still takes all
inputs from the host.

## f32

Lean proves which bits a program of f32 returns. Rounding makes the order of the operations part of
the result, so a plan has exactly the operations of the program, with the same operands in the same
order: nothing is regrouped, contracted, moved or left out. For example, if `x` has the bits `0x00000001`,
`reshape ~shape:[|-1|] x` keeps them and `x * 1.` gives `0x00000000`, on the host and on the GPU.

A sum adds neighbours until one number is left, and then zero. An odd one out gets zero, so
`sum x` of five elements is `(((x[0] + x[1]) + (x[2] + x[3])) + ((x[4] + 0) + 0)) + 0`. These are
the bits of the [sum in ordinary programs](sum-execution.md#numerical-contract), and the rounding
errors grow with the number of passes, not with the number of terms.

A single `+`, `-`, `*`, `min` or `max` gives the bits of the
[definition](f32-execution.md#the-definition-in-lean), which has the rules of ordinary programs. The
exact result is rounded once to the nearest number, and subnormal operands and results become
zeros of the same sign. For `min` and `max`, `-0.` is less than `0.`, and a NaN gives a NaN. A matrix product starts at zero, rounds each product and each sum, and
adds zero at the end, so that no element is `-0.`.

This is proven for the [sequence of operations](#host-stages) on the host and for the
[bit operations](#metal-source) of `min` and `max` on the GPU. That a single `+`, `-` or `*` of the GPU follows
the rules is an [assumption](trusted-base.md#the-assumptions), which each process tests before it relies on it.
For the first plan with a GPU stage for f32, the checker [computes](#values-by-the-definition) small programs
by the definition: all pairs of 44 numbers at the edges of the rules, sums and products of matrices, and
literals such as `1.` that a compiler could leave out. The host and the GPU run the same programs, and the
plan is rejected if one of them gives another bit, even if the two agree. This takes a few tenths of a second,
once for each checker.

The host rounds to nearest only if the thread is in this mode, which is the usual one and which C code
can change. In another mode this comparison and plans with a host stage raise `Invalid_argument`.
[A test](trusted-base.md#the-assumptions) compares both with ordinary programs. So a checked plan
returns the bits of the ordinary program. All NaNs count as one number, and their bits can differ.
A view keeps subnormal numbers.

This is a layer of a network, checked from its text to the bits of the result:

```ocaml
open Scone
let layer ~checker x w b =
  let plan = Verified.compile_source ~checker ~map:GPU ~reduce:GPU
    F32 [|"x", shape x; "w", shape w; "b", shape b|]
    [%verified fun x w b -> matmul x w + b] in
  Fun.protect ~finally:(fun () -> Verified.close plan) (fun () ->
    Verified.execute plan [|"x", x; "w", w; "b", b|])

let () =
  Option.iter (fun checker ->
    let x = tensor_f32 ~shape:[|2;3|] [|1.; 2.; 3.; 4.; 5.; 6.|]
    and w = tensor_f32 ~shape:[|3;2|] [|0.5; 0.; 0.; 0.5; 1.; -1.|]
    and b = tensor_f32 ~shape:[|2|] [|0.25; -0.25|] in
    assert (values_f32 (layer ~checker x w b) = [|3.75; -2.25; 8.25; -3.75|]))
    (Sys.getenv_opt "SCONEML_METAL_CHECKER")
```

With `max x 0.` between them, two layers are a small network:
`matmul (max (matmul x v + c) 0.) w + b`.

The plan of the layer has two stages, the product and the sum with `b`. Lean proves for all inputs of these
shapes that each element of the result is `((0 + x[i;0]*w[0;j]) + x[i;1]*w[1;j] + ...) + 0 + b[j]`
in this order. For each `+` and `*`, the [host proof](#host-stages) uses assumptions A13 and A14
about 64-bit arithmetic and conversions. On the GPU, [A15](trusted-base.md#the-assumptions) gives
the result of each instruction.

The proof costs speed. These are medians of whole runs on an Apple M1, with all inputs and the
result copied, against an ordinary [session](metal-sessions.md) that gives the same bits:

| `x` times `w` | Ordinary session | Checked plan, GPU | Checked plan, host |
| --- | --- | --- | --- |
| 1x1 times 1x1 | 0.15 ms | 0.2 ms | 0.03 ms |
| 64x784 times 784x10 | 0.3 ms | 0.3 ms | 7 ms |
| 256x256 times 256x256 | 0.5 ms | 2 ms | 210 ms |
| 784x784 times 784x100 | 2 ms | 2.5 ms | not measured |
| 1024x1024 times 1024x1024 | 9 ms | 21 ms | not measured |

The check of a run takes about 0.1 ms, and 0.4 ms if a product is in tiles, since its text is
longer. The host stages are for tests and small inputs. Compiling the plan for the GPU takes about
15 ms, and more for the first one of a process.
`bindings/ocaml/bench/verified_bench.ml` measures all of this. It compares the results between two runs, and a GPU that rests becomes
slower. One run after another without a pause, the checked plan for the last product takes 5 ms.

Literals have a point or an exponent, such as `2.`, and mean the nearest f32 number. The PPX rejects
those that are infinite, subnormal, or halfway between two f32 numbers.

## Conversions to f16

`to_f16 a` rounds each number to the closest one of f16, and `to_f32 a` gives the same numbers as f32:

```ocaml
open Scone
let rounded ~checker x w =
  let plan = Verified.compile_source ~checker ~map:GPU ~reduce:GPU
    F32 [|"x", shape x; "w", shape w|]
    [%verified fun x w -> matmul x (to_f32 (to_f16 w))] in
  Fun.protect ~finally:(fun () -> Verified.close plan) (fun () ->
    Verified.execute plan [|"x", x; "w", w|])

let () =
  Option.iter (fun checker ->
    let x = tensor_f32 ~shape:[|1;2|] [|1.; 1.|] and w = tensor_f32 ~shape:[|2;1|] [|2049.; 0.5|] in
    assert (values_f32 (rounded ~checker x w) = [|2048.5|]))
    (Sys.getenv_opt "SCONEML_METAL_CHECKER")
```

f16 has no 2049, so the product has the number 2048 there. The inputs and results of a program are f32. Between
two conversions a value can be moved or repeated, by `transpose`, `reshape` and `broadcast`, and multiplied by
[`matmul`](#products-of-f16). The checker finds the type of each node of the graph, and rejects every other operation
with an f16 operand, and a result of f16. It
never adds a conversion, and no stage leaves one out: `to_f32 (to_f16 x)` is a stage that rounds, also if nothing
is stored in between. A conversion to the type that a value already has is no operation, as in
[ordinary programs](element-types.md).

The bits are those of the [definition](element-types.md#the-conversions-in-lean). This is proven for the
[integer arithmetic](#host-stages) on the host. That the GPU converts a single number like this is an
[assumption](trusted-base.md#the-assumptions), except for the numbers that become infinite.
The [comparison](#f32) before the first plan with such a stage includes 56 numbers, at the places where the result changes.

A buffer of f16 numbers has 2 bytes for each. The stages of a plan can use one buffer for both types, one after the
other. The proof covers this: [a stage](#memory-of-a-run) never reads what another one has stored with the other type.

### Products of f16

`matmul` of two f16 matrices gives an f16 matrix. Each of its elements is a sum of f32 products in f32, as in
[ordinary programs](element-types.md#numerical-rules), and only the sum is rounded to f16. So a partial sum can be larger
than f16 allows, or have more digits:

```ocaml
open Scone
let product ~checker x w =
  let plan = Verified.compile_source ~checker ~map:GPU ~reduce:GPU
    F32 [|"x", shape x; "w", shape w|]
    [%verified fun x w -> to_f32 (matmul (to_f16 x) (to_f16 w))] in
  Fun.protect ~finally:(fun () -> Verified.close plan) (fun () ->
    Verified.execute plan [|"x", x; "w", w|])

let () =
  Option.iter (fun checker ->
    let x = tensor_f32 ~shape:[|2;3|] [|2048.; 1.; -2048.; 65504.; 65504.; -65504.|]
    and w = tensor_f32 ~shape:[|3;1|] [|1.; 1.; 1.|] in
    assert (values_f32 (product ~checker x w) = [|1.; 65504.|]))
    (Sys.getenv_opt "SCONEML_METAL_CHECKER")
```

If each partial sum were rounded, 2048 + 1 would be 2048 and the first element 0, and the second one would be infinite.
In the text of the stage, the operands are `(convert f32 (load ...))` and the stored number is
`(convert f16 (add total0 zero))`. The checker rejects a stage that rounds at another place. Large products have
[tiles](#programs), as those of f32.

The product needs no assumption of its own. It consists of conversions and of the sums and products of f32, and the
[proof](#metal-source) starts from a single one of each. The comparison before the first plan also has sums of
three such products, for all pairs of the 56 numbers.

## Gradients

A checked program can have `grad loss w`. Then the checker knows from the text which gradient was
meant, and not only from the graph that the builder made of it. This trains the linear model of the
[Readme](../Readme.md), in a process that runs [nothing without a proof](trusted-base.md#running-nothing-else):

```ocaml
open Scone
let step = [%verified fun x target w ->
  let error = matmul x w - target in
  let loss = sum (error * error) in
  w - 0.05 * grad loss w]

let train ~checker x target =
  let w = ref (tensor_f32 ~shape:[|2; 1|] [|0.; 0.|]) in
  let plan = Verified.compile_source ~checker
    F32 [|"x", shape x; "target", shape target; "w", shape !w|] step in
  Fun.protect ~finally:(fun () -> Verified.close plan) (fun () ->
    for _ = 1 to 200 do
      w := Verified.execute plan [|"x", x; "target", target; "w", !w|]
    done);
  values_f32 !w

let () =
  Option.iter (fun checker ->
    Verified.require_proofs ();
    let x = tensor_f32 ~shape:[|4; 2|] [|1.; 0.; 0.; 1.; 1.; 1.; 2.; 1.|]
    and target = tensor_f32 ~shape:[|4; 1|] [|2.; -3.; -1.; 1.|] in
    assert (Array.map Float.round (train ~checker x target) = [|2.; -3.|]))
    (Sys.getenv_opt "SCONEML_METAL_CHECKER")
```

What is accepted:

- The loss is an f32 number without axes. The name is that of an input, also through `let w' = w` or
  the parameter of a function.
- Several gradients of a loss come from one pass. Name them with `let dw, db = grad loss (w, b) in`, or let the
  program end in `grad loss (w, b)`.
- Between the input and the loss are only `+`, `-`, `*`, `sum` of all elements, `matmul`, and
  [`to_f16` and `to_f32`](#gradients-through-f16). An operand with the
  input in it can be [repeated](gradients.md#an-operand-that-was-repeated) for all rows, such as the bias in
  `matmul x w + b`. What does not depend on the input can have any operation of checked programs.
- `grad` can occur several times and in any place. In the loss of another `grad` the nodes of the first one count
  too, and some of them are a `transpose` or `broadcast`, which have no rule.
- An f16 value with the input in it is used once. Its gradient would otherwise be a
  [sum of f16 numbers](#gradients-through-f16).

For other gradients `compile_source` raises `Invalid_argument` with this list. They work in
[ordinary programs](gradients.md).

The [definition](gradients.md#the-definition-in-lean) says which nodes the gradient has and in which order the
contributions are added. The checker builds these nodes itself and looks for each of them in the graph. So
it rejects a graph without one of the contributions, with a matrix in the place of its transpose, or with two
contributions in another order, which can change the last bit. It also rejects one that gives the gradients of two
inputs of equal shape in the wrong order. It is [proven](gradients.md#what-is-proven-about-it)
that these nodes compute the derivatives if nothing is rounded.

Each run is checked by itself: for the weights that it gets, it returns the bits that the text means. The
test `step_contracts` runs 200 updates of three models in this way, with maps and sums on the host and on
Metal in all four combinations, and with and without `~fuse` and `~reuse`. Another process runs the ordinary
program, and the weights after each update have the same bits. That the loss gets smaller is not
proven.

### Gradients through f16

The gradient of an f16 value has the type f16, and that of an f32 value is f32. So each conversion gives its gradient
back through the opposite one, and both gradients of a product of f16 matrices are such products too. This step keeps
the weights in f32 and multiplies in f16:

```ocaml
open Scone
let mixed = [%verified fun x target w ->
  let error = to_f32 (matmul (to_f16 x) (to_f16 w)) - target in
  let loss = sum (error * error) in
  w - 0.5 * grad loss w]

let () =
  Option.iter (fun checker ->
    let plan = Verified.compile_source ~checker ~map:GPU ~reduce:GPU
      F32 [|"x", [|1;1|]; "target", [|1;1|]; "w", [|1;1|]|] mixed in
    Fun.protect ~finally:(fun () -> Verified.close plan) (fun () ->
      let number x = tensor_f32 ~shape:[|1;1|] [|x|] in
      let w = Verified.execute plan [|"x", number 1.; "target", number (-2049.); "w", number 0.|] in
      assert (values_f32 w = [|-2048.|])))
    (Sys.getenv_opt "SCONEML_METAL_CHECKER")
```

The error is 2049, and the gradient of the product is twice that. f16 has no 4098, so `to_f16` makes 4096 of it. In f32 the
new weight would be -2049.

Between `loss` and the new weights, this program rounds to f16 in two places: the gradient of the product, and the gradient of
`to_f16 w`, which is the sum of each column of products. The checker finds both in the graph, since they are in the
[definition](gradients.md#the-definition-in-lean). A graph without one of them is rejected, and so is one with another
rounding. Its numbers can be closer to the exact derivative, but the program does not mean them.

Plans have no `+` of two f16 numbers. If a program uses an f16 value twice, as in
`let h = to_f16 w in to_f32 (matmul a h) + to_f32 (matmul b h)`, it has no gradient for `w`. Write `to_f16 w` in both
places. Then each conversion has a gradient of its own, and these are added in f32. In an ordinary program the two ways can give different bits.

### Training in mixed precision

This is the [step with momentum](#state-on-the-device) with its matrix products in f16. The loss, the weights, the
bias and the velocities are f32:

```ocaml
open Scone
let step = [%verified fun x target w b vw vb ->
  let product = matmul (to_f16 x) (to_f16 w) in
  let error = to_f32 product + b - target in
  let loss = sum (error * error) in
  let dw, db = grad loss (w, b) in
  let vw = 0.9 * vw - 0.01 * dw and vb = 0.9 * vb - 0.01 * db in
  loss, w + vw, b + vb, vw, vb]

let () =
  Option.iter (fun checker ->
    Verified.require_proofs ();
    let matrix x = tensor_f32 ~shape:[|1;1|] [|x|] and vector x = tensor_f32 ~shape:[|1|] [|x|] in
    let batch = [|"x", matrix 1.; "target", matrix 1.01|]
    and first = [|"w", matrix 1.; "b", vector 0.; "vw", matrix 0.; "vb", vector 0.|] in
    let plan = Verified.compile_source ~checker ~map:GPU ~reduce:GPU
      F32 (Array.map (fun (name, x) -> name, shape x) (Array.append batch first)) step in
    Fun.protect ~finally:(fun () -> Verified.close plan) (fun () ->
      let state = Verified.State.create plan ~next:[|"w",1; "b",2; "vw",3; "vb",4|] first in
      Fun.protect ~finally:(fun () -> Verified.State.close state) (fun () ->
        let weight () = (values_f32 (snd (Verified.State.read state).(0))).(0) in
        ignore (Verified.State.step state batch);
        assert (weight () > 1. && weight () < 1.0004);
        for _ = 2 to 200 do ignore (Verified.State.step state batch) done;
        assert (weight () > 1.004))))
    (Sys.getenv_opt "SCONEML_METAL_CHECKER")
```

The first step moves the weight by 0.0002. The next f16 number after 1 is about 1.001, so `to_f16 w` is still 1 in the second
step. But the state has the f32 weight, so this small step is not lost, as it would be with a weight in f16.

The checker proves which bits each step gives, with every rounding in its place. It does not prove that training in f16 works
as well as in f32. On an Apple M1 these steps are also not faster: with 1024 rows, 1024 columns and 256 results, both take
about 7.4 ms on the GPU.

## A trained network

[`bindings/ocaml/examples/digits.ml`](../bindings/ocaml/examples/digits.ml) trains a network that reads
digits, and then uses it in a checked plan:

```ocaml
let network = [%verified fun x v c w b -> matmul (max (matmul x v + c) 0.) w + b]
```

A row of `x` is an image of 16x16 pixels, and a row of the result has ten scores, one for each
digit. The example draws its images itself: a digit from a small font is turned, slanted,
stretched and moved, and each pixel gets noise. Training takes 600 steps with
[gradients](gradients.md) in an ordinary session. Of 1000 new images, the network then reads 966 correctly.
The test `digits_contracts` compares all scores of the checked plan with those of the
ordinary program, bit by bit, on the host and on Metal.

On an Apple M1 a run takes 0.4 ms for one image and 0.8 ms for 1000, against 0.2 ms and 0.4 ms
in a session.

The proof says that the plan computes this formula for the weights and images that it gets. It says
nothing about how good the weights are, and training is not part of it. The step from the
scores to a digit is the OCaml function `read` of the example.

## What a program means

[Semantics.lean](../proof/Scone/Semantics.lean) says what a graph computes. The text of a program means
the values of [its graph](#the-graph-of-a-program), one for each result. Without `grad` these are the values that one gets from the text
directly, by the rules for names in [Source.lean](../proof/Scone/Source.lean) and the operations on
tensors, as `means_eval` proves. None of this mentions
devices, buffers or plans, and all theorems refer to it. A value is a shape with its
elements in row-major order, which are 32-bit words with wrapping arithmetic and the order of
signed numbers, or [f32 numbers](#f32). An f16 tensor has f32 numbers too, and `to_f16` is the operation that rounds
each of them. Each operation says
which element of its operands the element at some coordinates needs: axis `i` of a transpose
is axis `axes.(i)` of the operand, and an axis with extent one is read at zero. `Graph.eval`
computes each node once from the nodes before it. Operands whose shapes do not fit have no
value, and neither does a graph that uses a node before its definition. A sum adds neighbours in
passes until one number is left, and then zero. The empty sum is zero. For i32 this is the same as
adding the terms one after another, as `total_fold` proves. Element `[i; j]` of `matmul a b` starts
at zero, adds `a[i; k] * b[k; j]` for ascending `k`, and then zero. For f16 operands, this sum is rounded to f16.

`[%verified fun x y -> ...]` accepts a part of [`[%scone]`](ocaml-ppx.md): literals,
`+`, `-`, `*`, `min a b`, `max a b`, `matmul`, `sum`, `transpose`, `reshape`, `broadcast`, `to_f16`, `to_f32`,
`let ... and ... in` with single names, [tuples](#several-results) and `let a, b = ... in`, local functions of
unlabelled parameters, and [`grad loss w`](#gradients) for one name or `grad loss (w, b)` for several. Axes and
shapes are part of the text, so they are literals: `sum ~axis:1 ~keep:true x`, `transpose ~axes:[|1;0|] x`,
`reshape ~shape:[|2;-1|] x`. As in `[%scone]`, axes can count from the end, one extent of a new
shape can be `-1`, `transpose x` reverses all axes, and `~keep:true` leaves an axis with one
element where the sum was. Names follow the rules of OCaml:

- The innermost name counts, also before `sum` or an operator of the same name.
- Names that are bound together do not see each other, and they differ.
- A function sees the names at its definition, not those at its call. It cannot call itself.
- A value that is bound must exist even if nothing uses it. `let _ = sum 1 in x` has no value.

Values of the surrounding OCaml code and `[%comptime]` are rejected, since the text would
not say what they are. Write an input instead.

## The graph of a program

Two programs can have the same value and different [gradients](gradients.md#sharing-and-rounding). What
counts for a gradient is which results are shared, and the order of the operations. So
[Forward.lean](../proof/Scone/Forward.lean) also defines the graph of a program:

- The inputs are the first nodes. Then each literal and each operation in the text adds one node, operands
  before the operation and the left one before the right one.
- A name stands for the node of its value, so `let a = w * c in a * s + a * t` has one node for `w * c`.
  Writing `w * c` twice gives two.
- Each call of a local function adds the nodes of its body again.
- `grad loss w` adds the nodes of the [reverse pass](gradients.md#the-definition-in-lean) after those of the loss.
  For several inputs it is still one pass.

The rules for names are those above, by the same definition. `Program.graph_eval` proves for all inputs that
the graph of a program without `grad` has the value of the text, and that there is a graph whenever there is a value. The checker prints
it for a [source](#translation-validation), a type and the shapes of the inputs:

```sh
proof/.lake/build/bin/sconeml-proof graph '(program (w c) (let ((a (mul (var w) (var c)))) (add (var a) (var a))))' 'f32;s,s'
```

It prints `graph f32;s,s;3;0:0,0:1,4:0:1,2:2:2`, in the form that the [evidence](#translation-validation) has. Tests
compare it with the graph that the binding builds, node by node, also for random programs. The checker of
plans needs no equal graphs: [it accepts](#source-programs) a graph that shares what the text repeats, since the
value is the same.

## Values by the definition

The checker can compute the value of a graph by this definition. It takes the graph as the
[evidence](#translation-validation) has it, and the bits of each input with eight digits for each element.
An f32 graph uses the [definition of f32 numbers](f32-execution.md#the-definition-in-lean). This is
`x * 1.` for two numbers:

```sh
proof/.lake/build/bin/sconeml-proof value 'f32;2,s;2;0:0,0:1,4:0:1' 0000000140490fdb 3f800000
```

It prints `value 0000000040490fdb`: the first number is subnormal and becomes zero. This is slow. The binding
uses it for the [comparison with the GPU](#f32), and the tests for others. If there is no value, such as for shapes that do not fit, it prints `no value` and fails.

## Source programs

The PPX writes the syntax tree of the program down as text, next to the usual construction
of the graph. `Verified.compile_source` builds the graph and passes both to the checker.
The checker builds [the graph of the text](#the-graph-of-a-program) itself and looks for each
of its nodes in the given graph: there must be a node with this operation and these operands,
also for each step of a [gradient](#gradients), and the nodes of the results must be those of the graph, in the same order.
A graph may share work that the text repeats, or repeat work that the text shares. It may
not use algebra: `x + y` does not match a node for `y + x`.

`source_sound` in [Meaning.lean](../proof/Scone/Meaning.lean) proves for each accepted pair that **the text has its values for all inputs of
the declared shapes, and that the graph has the same ones in the same order**. `program_sound` joins this with
the theorems below: the results that the plan returns are the values of the text. So the
translation of the PPX, `Kernel.compile` and the graph builder are not trusted. An error in
them leads to a rejection. The binding also requires that the inputs of the plan have the
names of the text in the same order, since `Verified.execute` finds inputs by name.

What remains trusted is the OCaml parser and
[ppx_source.ml](../bindings/ocaml/ppx/ppx_source.ml), about 120 lines that write each form
of the syntax tree down. They change nothing but the spelling of literals: an f32 literal becomes
the bits of its number. `Verified.compile` takes a graph that was built
in another way. Its evidence has an empty source, and its results are those of the graph.

## Translation validation

[The checker](../proof/Scone/Evidence.lean) parses exactly the arguments exposed by
`Verified.evidence`. Pass the list as an argument vector. Some arguments contain
spaces and newlines. Every value has one spelling, and arguments with another one, such as
a leading zero, are rejected. Use the matching checker for each binding: the protocols
`scone1` of version 0.7, `scone9` of version 0.9, `scone10` of version 0.10 and all others are
[rejected](#versions-of-the-evidence).

| Argument | Meaning |
| --- | --- |
| `scone16` | the protocol |
| source | `(program (x s) (add (mul (var x) (var s)) (int 5)))` for `fun x s -> x * s + 5`, or empty for a plan that was made from a graph |
| graph | `i32;2x3,s;4;0:0,0:1,4:0:1,1:5,2:2:3` for `x * s + 5`: the type of all elements, the shape of each input or `s` for a scalar, the node of each result, and the nodes in storage order. Several results are separated by commas, as in `3,4`. Each node has its C operation code, then its input, constant bits or operand IDs. Views have their operand and then the axes or the new shape, as in `13:0:1:0` for a transpose, and a sum along an axis has this axis, as in `6:0:1`. A conversion has its operand and the C code of the new type, as in `27:0:2` for `to_f16` and `27:1:1` for `to_f32`. The code of `matmul` is 5, and that of f16 matrices has the code of the type too, as in `5:2:3:2`. Those of `min` and `max` are 8 and 9 |
| slots | the buffer that holds each result at the end, such as `3,2` |
| shapes | the shape of each result that the caller gets, such as `2x3,s` |
| stages | one argument for each stage, see below |
| code | one text for each stage, for the host or for the kernel parser |
| sources | the Metal source of each stage, empty for a host stage |

Other forms of the source are `(f32 3f000000)` for `0.5`, `(cast f16 a)`, `(cast f32 a)`, `(sub a b)`, `(minimum a b)`, `(maximum a b)`, `(matmul a b)`, `(sum a)`,
`(sum (1) a)`, `(sum (1) keep a)`, `(transpose a)`, `(transpose (1 0) a)`, `(reshape (2 -1) a)`,
`(broadcast (2 3) a)`, `(let ((x a) (y b)) body)`, `(fun f (x y) body rest)`, `(call f a b)`, `(grad loss x)`, `(grad loss w b)`, `(tuple a b)` and `(split (x y) a body)` for `let x, y = a in body`.
After the type, the graph comes from `sconeml_program_i32_graph` or `sconeml_program_f32_graph`
and fits in `SCONEML_I32_GRAPH_CAPACITY` bytes. The fields of a stage are decimal numbers
separated by colons.

| Fields | Meaning |
| --- | --- |
| kind, node | elementwise stage (0) that computes the node, pass (1) of the sum with this node ID, loop (2) over the terms of an i32 sum along an axis or of a matrix product, or the terms of a sum along an axis in the order of a pass (3) |
| gpu, dst | device bit, output slot |
| count, guard, columns, groups | number of terms of each sum in the source of a pass, or that a loop adds or a stage of kind 3 writes, and for an elementwise stage the output length again; output length; number of columns of a result in tiles, or 0 if each thread has one element; number of groups |
| slot, version, ... | for each source its slot and the stage that must have written it, counted from 1. Inputs have version 0 and stay in the first slots |

**The plan is not trusted, and neither is the planner.** The checker follows which node of
the graph each slot holds. For a stage it expands the node down to those that its sources
hold, which gives the expression that the stage has to compute. Fusion, sharing, slot reuse
and placement therefore need no rules of their own. On the way through a view or a repeated
operand it computes the index again, by the rules of [Index.lean](../proof/Scone/Index.lean),
and requires that every index stays inside of the tensor and that no part of it needs more
than 32 bits. A slot that was overwritten too early
holds another node, and the expression cannot be built. At the end, the slot of each result
must hold its node. So no stage may write a result's slot again, and no two results can change places.

From the expression Lean writes the instructions itself and requires equal bytes. A host text is
`host`, the type of the output, the loop length, `sum` with the number of terms if there is a loop, and the
expression of the element or of one term. A Metal text is the exact kernel passed to the C API.
The checker can validate a GPU plan on a machine without a GPU.

Width is 1 on the CPU and 32 on Metal. Each output element has exactly one writer. A result in
tiles is one of a loop on Metal, and has a group for each 16 rows and 16 columns that begin. Its
expressions are those of the elements of a thread, where the index of an element is replaced by a
row and a column. Past the edge they take the remainder by the number of rows or columns, so all
loads stay inside, and nothing is stored. Each pass
halves the number of terms of each sum, rounded up. A final odd term is added to zero, the last
pass also adds zero to its result, and the empty sum takes one pass that yields zero. Buffers have the maximum of the lengths assigned to
them. The device queue orders dependent Metal stages. A read of the host waits for the submission that stored
to the slot, and a write for all submissions that use it. Before the results are read, all submissions of the plan have
completed. A read or write ends before the next launch. They and the
launches propagate errors. The binding attempts to drain outstanding work and closes the private buffers on
exceptional exits too.

## Metal source

The checker also writes the complete shader of each Metal stage and requires equal bytes,
before a pipeline exists. The kernel parser and the exporter of the backend are therefore
not trusted. After a pipeline was created, `sconeml_kernel_source` returns the text that
Metal compiled, and the plan is rejected if it is not the checked one.

[Metal.lean](../proof/Scone/Metal.lean) says what this text means, for the few forms that
stages use. An `int` is a signed number and a `uint` is a word whose arithmetic wraps. A
division by zero has no meaning, and the proof shows that the helpers for quotients and
remainders do not divide by zero.
`as_type` converts between them without a change of the bits. The operator `?:` evaluates
only the operand that it selects, and `&&` its second operand only if the first is true. A load or store outside of a buffer has no meaning, so a
proof that a shader has a result also shows that there is none.

- `translate_sound` relates each expression to the checked one. Signed overflow does not
  occur, since the text computes on unsigned words. The text for f32 uses `+`, `-` and `*` of
  `float` with parentheses around each. It switches contraction off, and the backend compiles it
  without fast math. The lesser and the greater of two `int` numbers are defined as in the bodies of
  their helpers. The helpers for `float` compare the bits as integers. `kOrdered_sound` in
  [Extrema.lean](../proof/Scone/Extrema.lean) proves that they give the bits of the
  [definition](f32-execution.md#the-definition-in-lean) for every pair of operands: `-0.` is less than `0.`
  on either side, subnormal operands are zeros, and a NaN with any bits gives a NaN.
- `constant_sound` shows that each number has the bits of the one in the program. The text writes
  the f32 number `1.` as `as_type<float>((1065353216u + (group_count.y - 1u)))`. A stage has one row of
  groups, so this adds zero, but the compiler does not know that. If it sees the number, it
  replaces `x*1.` by `x`, and then a subnormal `x` does not become zero.
- `compute_hold` shows that each operation of the text gives the number of the definition. For `+`, `-` and `*`
  of `float` it uses the hypothesis `Rounds`: a single one of the device follows the rules of f32.
- `kHalf_sound` shows this for the conversion `k_to_half(x)`, which is
  `fabs(x) >= 65520.0f ? half(copysign(INFINITY, x)) : half(x)`. `Rounds` says what `half(x)` gives for the other
  numbers. It says nothing about finite numbers from 65520 on, because the Metal compiler leaves out
  `float(half(x))` for them in some shaders.
- `loop_sound` shows that the loop of a sum along an axis or of a matrix product ends, that its
  counter names each term once, and that the terms are added in ascending order. A loop of a
  product in tiles does this for eight elements at the same time. `finish_sound` adds that each store rounds
  the sum of a [product of f16](#products-of-f16) once.
- `tile_own` and `tile_covered` from [Tiles.lean](../proof/Scone/Tiles.lean) show that each element
  of a result in tiles belongs to exactly one thread, for all numbers of rows and columns.
- `thread_sound` shows that a thread alone loads only from the checked parts of its sources, and
  stores exactly its own elements of the stage, but nothing past the edge of the output. Indices do
  not wrap for all lengths that the checker accepts.
- `work_sound` says what [all threads](#parallel-execution) store together, for all buffers that are at
  least as long as the checked lengths: the output of the stage, and nothing else. The
  [memory of a run](#memory-of-a-run) meets this condition.

The Metal compiler, its reading of these forms and the hardware remain assumptions.

## Host stages

Host stages run in OCaml. Lean writes the source of this executor,
[host_stage.ml](../bindings/ocaml/lib/host_stage.ml), and a test compares the bytes. Its
functions are short: `place`, `text` and `code` print the instructions of a stage for the checker,
the others execute them, and `narrow` and `widen` convert the bits of a number between f32 and f16. CPU programs
outside of `Verified` use LLVM and are not part of these proofs.

The executor computes up to 256 elements at once. For `x * 3. + b` it copies a block of `x`, fills another one with 3,
multiplies them with one loop, copies a block of `b` and adds it with another loop. The terms of a sum or a matrix product are
computed in the same way and then added in their order. Most blocks read every element of a source, or every tenth one, so
`step` finds this distance from the index, and one loop reads the block. If there is no such
distance, as in the middle of some blocks of a transposed matrix, each element gets its own index. All of this changes only the
order of work on different elements, and no bit of a result.

The sources are arrays with 32 bits for each i32 or f32 number and 16 bits for each f16 number. A stage that only moves f32
numbers, such as a view, moves them as `int32` numbers with the same bits, so it cannot change them.

An OCaml float has 64 bits, so an f32 operation on the host is a sequence:

```ocaml
let flush x = if Float.abs x < 0x1p-126 then Float.copy_sign 0. x else x
(* in the loop of an addition *)
s.{k} <- flush (flush s.{k} +. flush s.{start + j})
```

The array `s` has f32 numbers. Reading one gives the float with the same value, and storing a float rounds it to f32.

This rounds twice, first to 53 binary digits and then to 24, which can give another number than rounding
once: `1 + 2^-24 + 2^-60` becomes `1` instead of the next number. `apply_sound` in
[Double.lean](../proof/Scone/Double.lean) proves that this never happens to a sum, difference or product
of two f32 numbers, and that `flush` finds exactly those results that are below 2<sup>-126</sup> before any
rounding. So for all bits of both operands, the sequence gives the bits of the
[definition](f32-execution.md#the-definition-in-lean), also for `Float.min` and `Float.max`. The proof takes
for granted that `+.`, `-.` and `*.` round the exact result to the nearest float, and that the two
conversions of an array [are exact and to the nearest number](trusted-base.md#the-assumptions). C code can also set the processor to
take all small numbers as zeros. Then reading a number does what the `flush` after it does, and the result is the same.

The conversions use integers. `narrow` divides the 24 digits of a number by a power of two and rounds the quotient, and
`narrow_sound` and `widen_sound` in [Host.lean](../proof/Scone/Host.lean) prove that the bits are those of the definition for
every f32 and every f16 number. Only for subnormal f16 numbers `widen` takes a float, which is exact.

[Host.lean](../proof/Scone/Host.lean) says what the expressions of OCaml in this file mean, and
[Blocks.lean](../proof/Scone/Blocks.lean) what its loops do with the memory. An
index outside of an array, an overflow of a native integer, a quotient or remainder of
negative numbers or by zero, and a wrong type have no meaning.

- `code_unique` shows that no two stages have the same text. The tree that the binding
  holds is therefore the one that was accepted, and the printer is not trusted.
- `step_sound` shows that the elements of a block have the distance that `step` finds, and `block_run` that a block has the
  elements of its formula and that the blocks below it, which hold the left operands, stay as they are.
- `stage_sound` shows that the executor computes the output of the accepted stage, and that
  it raises no exception if the sources have the checked lengths. `bits_sound` adds that the bits of
  this output are those of the numbers in the definition, whichever bits a NaN in the sources has. A sum
  of f16 is rounded where it is stored, and `round_once` shows that this gives the same number.

[Execution.lean](../proof/Scone/Execution.lean) puts both kinds of stages together.
`execution_sound` replaces each stage of a plan by its shader or by the executor, in the
[memory of the run](#memory-of-a-run). The results are the values of the graph.

If you change the program in Host.lean or Blocks.lean, write the file again from the `proof` folder:

```sh
lake build
.lake/build/bin/sconeml-proof executor > ../bindings/ocaml/lib/host_stage.ml
```

## The checker process

Starting a process takes about 5 ms, longer than most checks. So the binding starts
`sconeml-proof serve` once and keeps it for later plans and runs. Runs at the same time have a
process each. They end with the process of the program, or when one of them fails. One that
was stopped between two runs is replaced.

A request is a line with a number and the sizes of the arguments in bytes, and then the arguments
without separators. The answer is one line, the number and then the words that the checker prints
for the same arguments on a command line, such as `7 queue accepted`. Everything else is a
rejection: other words, another number, or an end without an answer.

The checker reads a plan once. Two kinds of requests are only for this process:

| Arguments | Answer |
| --- | --- |
| `plan`, a name, then the arguments of a plan | that for the plan alone. If it is accepted, the process keeps the plan under this name |
| `with`, a name, then the evidence of a run without its plan, such as `queue` and the events | that for the complete evidence, or `unknown plan` |

The binding gives each plan a name of its own when it compiles it, and a run sends its events and this name. A process
that is new, or has accepted 64 other plans since, does not know the plan. Then the binding sends it again. The evidence that
callers get is always complete, and a check of it needs no such process.

`kept_plan` in [Session.lean](../proof/Scone/Session.lean) proves that the answer to `with` is the one for the complete evidence,
with a plan that this process accepted under the same name. `Known.judge_eq` says so for each list of events.

For a training step with a batch of 64x784 and 10 classes, an Apple M1 needs 0.82 ms to check the complete evidence of a run
and 0.11 ms with a plan that the process has. The whole step on the GPU takes 0.53 ms instead of 1.27 ms.

## Versions of the evidence

The first argument names the protocol, such as `scone16`. It says how the rest is written and
what an acceptance means, and a checker knows only its own.

- The binding and the checker come from the same release. The package has the sources of its
  checker, and a binding rejects another one with the first plan.
- Releases that differ only in the last number, such as 1.0.0 and 1.0.1, have the same protocol.
  A checker of either accepts the same evidence, unless an error in it was corrected.
- Every other release can have a new protocol, also if only the meaning of a field changed.
- Evidence that is kept needs the release next to it. Old evidence is checked with the checker
  of its release, built from the [tag](https://github.com/kingfolk/SconeML/tags) or the package. A
  newer checker rejects it, which says nothing about the old run.
- A new version of Lean can build the same protocol. The proofs are checked again when it does.

## Queue evidence

`Verified.execute_with_evidence plan inputs` returns the tensor and a list of arguments
for replay, and `Verified.execute_all_with_evidence` all tensors. The list starts with `queue`, followed by a comma-separated event
stream as one argument, then the complete `Verified.evidence plan` list.
With these arguments the checker must exit successfully and print `queue accepted`. All run
functions ask the checker before they return a result. [One process](#the-checker-process) answers
many runs. Keep the checker at the trusted path for the lifetime of the plan.
[An example](install.md#optional-verified-plans) keeps the arguments in a file and checks them again.

| Event | Observation |
| --- | --- |
| `m:slot:start:bytes:busy` | The slot takes over memory: position relative to the lowest block of the run, length as the device reports it, and the last unfinished submission that uses it or 0 |
| `w:slot:bytes` | Host write at offset zero |
| `g:ticket:dst:gx:gy:gz:tx:ty:tz:slot:writer...` | Device submission: output, group counts and threads per group on each axis, then each source with its last producer |
| `c:ticket` | Successful completion, observed when the host had to wait for this submission or a later one |
| `r:slot:bytes:writer` | Host read at offset zero |
| `s` | Queue finished |
| `d:slot` | Private buffer released |
| `t:slot:number`, `k:slot:number` | [Only for a state](#events-of-a-state): contents taken from an earlier run, and contents that stay |

These are the events of the [example](#a-device-for-each-stage) without the `m` events. The inputs `x`, `w` and `y`
have slots 0 to 2, and submission 21 computes the product in slot 3. Before the host sees that it has completed, it writes the
squares, one pass and the energy to slots 4, 5 and 6:

```text
w:0:16,w:1:16,w:2:12,g:21:3:1:1:1:32:1:1:0:0:1:0,
r:2:12:0,w:4:12,r:4:12:0,w:5:8,r:5:8:0,w:6:4,
c:21,r:3:16:21,r:6:4:0,s,d:0,d:1,d:2,d:3,d:4,d:5,d:6
```

If the second result is `sum product`, its first pass reads slot 3, and the completion has to come first:

```text
w:0:16,w:1:16,w:2:12,g:22:3:1:1:1:32:1:1:0:0:1:0,
c:22,r:3:16:22,w:4:8,r:4:8:0,w:5:4,
r:3:16:22,r:5:4:0,s,d:0,d:1,d:2,d:3,d:4,d:5
```

Tickets increase in submission order and can have gaps from other runs.
Writer zero means a host-produced prefix or a fresh zero buffer. Completion
events report checks in submission order. Hardware may have finished earlier
and multiple submissions can share one Metal command. Before the host begins with work that does not wait, the
runtime commits this command, so that the GPU has all submissions. An empty grid issues
no ticket. The log contains no tensor data.

The runtime records both triples from the same grid it passes to Metal.
A GPU event must match `(groups,1,1)` and `(32,1,1)` in the accepted plan.
For example, a 65-element map launches three groups of 32 threads. Its first
pass produces 33 values and launches two groups. Changing that stage
to four groups of 16 fails replay even though both grids have 64 threads.
Rebuild the checker and runtime together.

The C recorder attaches to 1–65 distinct fresh buffers in slot order via
`sconeml_queue_trace_create`. A recorded launch reads up to 8 of them and updates one
other. Serialize all operations for a trace. By default each host read and write waits for all launches of the
run. `sconeml_queue_trace_overlap` with 1 lets them wait only for what they conflict with. Set it back to 0 before the
results are read. Call
`sconeml_queue_trace_finish` before releasing the buffers, then obtain the
borrowed string from `sconeml_queue_trace_events` and keep the trace alive
until done with it. Finally call `sconeml_queue_trace_release`. A failed
device submission, early release or overflow prevents publication. Recording
is specific to these private slots and adds no global device synchronization.

### Events of a state

A step of a [state](#state-on-the-device) takes memory with the results of an earlier run, and leaves new ones. The runtime gives a
number to the contents of each buffer that stays after a run. It never gives the same number to other contents, and takes the
number away when anything writes to the buffer. So a number stands for data, and the trace needs no tensor data to say which
state a run has used.

- `t:slot:number` comes first in a run, for each input that is state, instead of the `w` of the host. The `m` before it has
  the memory that the slot already has.
- `k:slot:number` comes after `s`, instead of the `d` of the slot. The new state is first, and then the old one with the
  numbers that it had. It also stays, because the checker has not seen the run yet.

The arguments of a step start with `steps`. Four arguments follow: the places of the state among the inputs, those of its
results, the numbers of the state before the first run, and the number of runs. They are empty, for the third one, if the host
gives the first state. Then comes the trace of each run, and the plan. The checker answers `steps accepted` if each run has
the events that the plan requires, and has taken the numbers that the run before it left. A trace with these events is no
`queue` evidence, so a state cannot come from a run that was checked without it.

The C function for this is `sconeml_queue_trace_keep`. It takes buffers out of a finished trace, and
`sconeml_queue_trace_create` accepts them for a later one as long as they have a number.

## Memory of a run

Buffers get their memory from a pool, with the data of earlier runs still in it. The trace
records the memory of each slot, and the checker requires that

- a slot takes its memory once, before its first data, and keeps it until the end of the run
  (the memory of a [state](#state-on-the-device) has data already),
- no unfinished submission still uses this memory,
- the blocks of different slots do not overlap, and start at a multiple of 4 bytes,
- each block has room for the longest data that the plan stores in its slot, with 2 bytes for each f16 number
  and 4 for any other.

[Execution.lean](../proof/Scone/Execution.lean) models all blocks as parts of one flat
memory. An address stands for 2 bytes. They hold an f16 number, or the first or second half of another one, and a load of
anything but a whole number of the right type has no meaning. So the proof also shows that no thread loads a number that
was stored with the other type, or the half of one that is overwritten ([Memory.lean](../proof/Scone/Memory.lean)).
`process` copies the inputs into it, runs [all stages](#parallel-execution) on it and reads the results in their order. A
store changes what is at an address, whichever slot they belong to, so slots that overlap
would destroy each other's data. `execution_sound` proves that this does not happen in an
accepted run. It holds **for any contents of the memory at the start**: no result depends on
data that the run did not write, and clearing the memory is not needed for a correct result.

Positions are relative, so a trace does not reveal addresses. It is still an assumption that
the runtime reports the memory it uses, and that no other code writes to it during the run.

## Scope of the proofs

[The plan proof](../proof/Scone/Plan.lean) holds for every accepted plan, all inputs of the
declared shapes, arbitrary old contents of the other slots, and any stages that fail.

- `lower_sound` is the central lemma: the expression that the checker builds for a stage
  gives each element of its node, whatever is fused or shared. For views it uses
  `unary_index` and `repeated_sound` from [Index.lean](../proof/Scone/Index.lean): the index
  names the element of the operand that the definition of the view takes. `along_sound` says
  this for each term of a sum along an axis, `arranged_sound` for the stage that puts these terms
  in the order of a pass, `left_sound` and `right_sound` for a matrix product.
- `stage_sound` and `steps_sound` follow the slots through the plan, with the type of the numbers in each. After each pass, the sums of the
  terms that are left are still those of the program, with the same order of additions.
- `results_hold` shows that after the last stage the slot of each result has its value, in the order of the program.
- `plan_sound` concludes that **results that can be read are the values of the graph, and have
  the shapes that the caller gets. If no stage fails, there are results.** A failed producer
  invalidates everything that depends on it, across transfers and slot reuse.
- `plans_agree` follows: any two accepted plans of a graph give the same results.

[The translation proof](../proof/Scone/Translation.lean) adds in `translation_sound` that the
accepted instruction texts are those of the reference emitter for exactly these stages.

[The queue proof](../proof/Scone/Queue.lean) covers decoded runtime events.
The checker reconstructs the expected slot accesses, byte counts and producer
tickets from the plan and the observed submission IDs. `audit_sound` proves
that each launch and each host read sees the last producer of its source. At a host read, no submission that
stores to the slot is pending, and at a host write none that uses it. Others may be: the trace then says
that the host did not wait for them. All are finished before the host reads the results. `Safe.accounted` proves
that completion tickets match submissions in order before any retirement,
then each private slot retires once or stays with its number.

[The proof about steps](../proof/Scone/Sequence.lean) is for runs with a [state](#state-on-the-device). `perform_sound` says
that a run uses the data that are in the slots of the state, and leaves those of the new state in the slots of its results.
`next_sound` joins this with the numbers of two runs, and `sequence_sound` with any number of them.

Tests of the definitions for [graphs](../proof/test/Semantics.lean) and
[texts](../proof/test/Source.lean) run them on small programs, and check that the theorems
use only the three standard axioms of Lean.

## Parallel execution

The threads of a stage use one memory at the same time, and the host can use it while the device works. In
[the model](../proof/Scone/Threads.lean) a thread does one load or store after another. A stage of the device has
many threads, and one of the host has one, which loads its sources, computes and stores the result. For each access
anyone may be next, of any stage. So between two loads of a sum, other
threads can store their results, and the host can compute another stage. A data race has no meaning: two threads
are about to access the same address, and at least one of them stores.

An access has to wait for some of the stages before its own:

- Every stage waits until the stages of the host before it have ended.
- A stage of the device waits for an earlier one if one of them stores to a slot that the other one uses. If they
  only read the same slot, they can overlap.
- The host waits for a stage of the device if it has seen its completion at this point of the
  [trace](#queue-evidence). The checker requires this before the host loads what the device stored, and before it
  stores to a slot that the device uses, such as one that is used again for other data.

The host may also wait for more than that, as in version 1.4, where each of its accesses waited for everything that was
submitted before. The proof and the checker accept both. `Verified` waits only where the checker requires it. Completions
come in the order of the submissions, so a wait for one includes those before it.

- `race_free` is the theorem about such stages, whatever they compute. No thread stores to an
  address that another one of its stage uses, and a stage that can overlap with an earlier one stores to nothing that this one
  uses, and the other way round. Then no race occurs for any order of the accesses, and all
  orders lead to the same memory: the one that the stages leave if they run one after another. A thread can store
  many elements, and can read its own results.
- `run_ends` says that every run ends in which the host and the device go on with each thread (`Fair`), since a
  stage waits only for earlier ones. Until then there is no result.
- `rule_guards` shows that the waits of an accepted trace are enough for `race_free`, also for slots that hold f16 and f32
  numbers in turn.
- `step_bounded` shows that a stage reads only the checked parts of its sources, which are other
  slots than its output, and `layout_apart` that slots do not overlap. Each thread
  stores only its own elements. `work_sound` and `stage_work` use this for all stages of a plan.
- `thread_ends` and `work_ends` give a number of accesses after which each thread has ended. The result does not
  depend on turns after that.
- `audit_sound` matches all submitted grids in order to the nonempty GPU stages.
- `total_tree` relates the passes of a sum to a fixed binary tree and the
  [strided scratch model](../proof/Scone/Parallel.lean), for i32 and f32. Missing leaves are zero. It
  needs only that zero and zero are zero.

The proof is for all grids at once. The checker does not count threads or accesses, and it needs no
log of their timing. The device and the host can also delay or combine loads and stores in their caches. Without
a race no thread can see this, which is part of the assumptions
[A8 and A17](trusted-base.md#the-assumptions).

## Trust boundary

`verified` in [Evidence.lean](../proof/Scone/Evidence.lean) joins all these proofs in one
statement about what the binding gives to the checker. [What the proofs assume](trusted-base.md)
has this statement in words, a list of everything that it takes for granted with a test for
each point, and the switch `Verified.require_proofs` for processes that must run nothing
else. This opt-in path uses no automatic tuning, fast math or implicit fallback. It does not need
[kernel verification](kernel-verification.md): Lean proves for the final text of each stage that
threads do not race, that indices stay inside the buffers and that loops end.
