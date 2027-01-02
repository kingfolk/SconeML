# Roadmap

The [changelog](../CHANGELOG.md) names what each version has.
[Earlier milestones](history/milestones.md) cover M1 through M53.

## Version 1.5.0 (in development)

The goal is to choose a device for each stage of a [checked plan](verified-plans.md).
In 1.4 `~reduce` puts the matrix product and the sum below on the same device. If the GPU
starts the product, even a host read of `y` waits for it. In 1.5 the GPU should be able to
multiply two large matrices while the CPU computes the energy of a short vector.

```ocaml
let branches = [%verified fun x w y ->
  let product = matmul x w in
  let energy = sum (y * y) in
  product, energy]
```

1. [x] **M106** Let the planner assign stages independently. For the example, put the product
   on Metal and all stages of `energy` on the host. Have the [checker](verified-plans.md#translation-validation)
   verify the order of producers and consumers, the version of each input and the order of both
   results. Reject a schedule that reads an overwritten value or changes the tree of a sum.
   The passes of one sum can be on both devices: on an M1 the sum of 2<sup>20</sup> numbers takes
   1.1 ms instead of 1.6 ms if the host adds the last 1024. Let callers give the [device of each
   stage](verified-plans.md#a-device-for-each-stage), and read the placement of a plan to use it again.
2. [x] **M107** Prove in Lean that every allowed interleaving of host stages and one ordered
   GPU queue gives the same bits as [serial execution](verified-plans.md#memory-of-a-run).
   A host read waits for the last GPU writer. A host write, including reuse of a slot, waits
   for all unfinished GPU readers and writers of the bytes it changes. Cover slots that hold
   f16 and f32 in turn, and simultaneous reads of the same input. Both devices then use memory
   at the same time. List and test what this [assumes](trusted-base.md#the-assumptions) about them.
3. [x] **M108** Commit the Metal command before starting independent host work. Wait only for
   conflicting accesses. In the [queue trace](verified-plans.md#queue-evidence) of M106, show
   the host write of `energy` between submission of the product and observation of its completion.
   Change the sum to `sum product` and require completion before the first host read of the
   product. Replay both traces and reject missing completions, stale tickets and premature
   reuse. Finish all work before releasing buffers or publishing results.
4. [x] **M109** Offer [automatic placement](verified-plans.md#automatic-placement) at compile time to callers who request it. Estimate
   work from the shapes and available devices. Account for copies and waits, including the
   choice between waiting to reuse a busy slot and allocating another one. With fixed costs,
   reproduce the split of M106. Without Metal, choose the host. Show the chosen stages and
   waits. Run only a checked plan and keep it fixed for the lifetime of a [state](verified-plans.md#state-on-the-device).
   Small stages are not always better on the host. In 1.4 a training step with 64 rows, 784
   columns and 10 results takes 1.3 ms on the GPU, and 1.6 ms if the host has all passes and
   elementwise stages with up to 1024 results. The estimate must not choose this.
5. [ ] **M110** With [proofs required](trusted-base.md#running-nothing-else), compare automatic
   placement with all four fixed placements, with fusion and reuse independently on and off.
   For each of the [three models](../bindings/ocaml/test/state_contracts.ml), check all five
   results bit for bit against the ordinary program in a separate process after each of 200
   steps in f32 and in [mixed precision](verified-plans.md#training-in-mixed-precision).
   Replay the [state evidence](verified-plans.md#events-of-a-state). A failed step must leave
   all four state tensors unchanged. Report planning time, time per run, waits, bytes copied
   and peak buffer space for the example and the models. Name each case where the automatic
   placement is slower than the best fixed one.
6. [x] **M111** Check a plan once. In 1.4 [the checker](verified-plans.md#the-checker-process) reads
   the whole plan again after each run, which takes 0.7 of the 1.3 ms of that training step. Let its
   process keep the plans that it accepted, so that a run sends only its events and names its
   plan. Prove that the verdict is the one for the complete list. If the process does not have the
   plan, for example after a new start, it must say so, and the binding sends everything
   again. The evidence for a replay stays complete.
7. [x] **M112** Make [host stages](verified-plans.md#host-stages) faster. They walk through the
   expression again for each number, which takes 35 ns for a result of a pass and 52 ns for a term
   of a matrix product. So the energy of 100,000 numbers takes 6.8 ms on the host. The GPU needs
   3.3 ms for it and a product of 1024x1024 and 1024x256 together, so overlap would not help.
   Have Lean write an executor that computes all stages in blocks of elements or terms. Prove that
   the bits stay the same, and test the new forms of OCaml as part of
   [A5](trusted-base.md#the-assumptions). Passes, products and elementwise stages are 3 to 4 times as
   fast, and conversions to f16 1.5 times. Loops of their own for passes and products would be up
   to twice as fast again, but each would need its own proof.

M111 and M112 need none of the other items. They come before the costs for M109 are measured, and
M110 measures the version with all of them. All times above are from one M1.

The [1.x interfaces](compatibility.md) and the defaults for `~map` and `~reduce` stay the same, so
placements for each stage have functions of their own.
Overlap is within one run. The trace shows where a wait was avoided. It cannot show how long
the devices ran at the same time or guarantee a speedup.

## Version 1.4.0

This version checks a [mixed precision training step](verified-plans.md#training-in-mixed-precision).
In the [model of 1.3](verified-plans.md#state-on-the-device)
the matrix products in both passes take f16 operands, accumulate in f32 and round each
output once to f16. The loss, weights, bias and velocities stay in f32. In particular, the next
step starts with the updated f32 weights, even when the update is too small to change their f16 copy.

```ocaml
let step = [%verified fun x target w b vw vb ->
  let product = matmul (to_f16 x) (to_f16 w) in
  let error = to_f32 product + b - target in
  let loss = sum (error * error) in
  let dw, db = grad loss (w, b) in
  let vw = 0.9 * vw - 0.01 * dw and vb = 0.9 * vb - 0.01 * db in
  loss, w + vw, b + vb, vw, vb]
```

1. [x] **M101** Define both [conversions](element-types.md#numerical-rules) in Lean. Compare
   `to_f32` on all 65,536 f16 bit patterns with an [independent reference](element-types.md#verification).
   Test `to_f16` at each rounding tie and its two f32 neighbours. Cover signed zeros, f16
   subnormals, overflow at 65520, infinities and NaNs.
2. [x] **M102** Check the type of each intermediate from the source through the graph and
   [buffer layout](verified-plans.md#memory-of-a-run). Preserve explicit casts through fusion.
   Reject a missing cast, a slot of the wrong width or overlapping live buffers. Test odd element
   counts and reuse of storage between stages of different types.
3. [x] **M103** Prove the bits of a two-dimensional f16 [matrix product](verified-plans.md#products-of-f16)
   on the host and Metal, including tiled products and transposed operands. With a column of
   ones, the row `[2048, 1, -2048]` must give 1. Rounding each partial sum to f16 would give 0.
   List and test any new [assumptions](trusted-base.md#the-assumptions) about device instructions.
4. [x] **M104** Check the [reverse pass](gradients.md#the-definition-in-lean) through both casts
   and the product. Each cast sends its gradient back through the opposite cast. Prove the
   [chain rule](gradients.md#what-is-proven-about-it) with casts interpreted as identities in
   exact arithmetic, and check every rounding point separately in f32 and f16. Reject a
   [backward graph](verified-plans.md#gradients-through-f16) that skips one of those roundings.
5. [x] **M105** With [proofs required](trusted-base.md#running-nothing-else), run 200 updates of
   each of the [three models of 1.3](../bindings/ocaml/test/state_contracts.ml). Compare all five
   results after every step bit for bit with the ordinary mixed precision program in a separate
   process. Run all four placements with fusion and buffer reuse independently on and off.
   Repeat on Metal with no intermediate state transfers. Replay the [evidence](verified-plans.md#events-of-a-state)
   and test that a rejected step leaves all four f32 state tensors unchanged.

The new path keeps f32 inputs and results and the [1.x interfaces](compatibility.md). Other f16
operations, f16 state, automatic precision selection and [`Fast`](fast-matmul.md) are outside this version.

## Version 1.3.0

This version trains a linear model with a bias and momentum in one checked plan. In
1.2 a step returned one tensor. For `matmul x w + b` it could
differentiate with respect to `w`, but not the vector `b` that every row shares. In 1.3 the
step returns the loss and the next values of both parameters and their velocities.
On Metal the four state tensors [stay on the device](verified-plans.md#state-on-the-device) between steps.

```ocaml
let step = [%verified fun x target w b vw vb ->
  let error = matmul x w + b - target in
  let loss = sum (error * error) in
  let dw, db = grad loss (w, b) in
  let vw = 0.9 * vw - 0.01 * dw and vb = 0.9 * vb - 0.01 * db in
  loss, w + vw, b + vb, vw, vb]
```

1. [x] **M96** Prove that the [gradient](gradients.md#an-operand-that-was-repeated) of each bias
   element collects the contributions from its column. Match the [ordinary builder](../src/tensor/TensorProgramGradients.cpp)
   bit for bit, including an empty batch, a single row with no addition and the
   [order of sums](verified-plans.md#f32) for an odd number of rows.
2. [x] **M97** Check `grad loss (w, b)` in one reverse pass. Prove the
   [chain rule](gradients.md#what-is-proven-about-it) for both inputs together in exact arithmetic.
   Check the order of contributions to each f32 gradient, including shared terms and unused inputs.
3. [x] **M98** Check [several results](verified-plans.md#several-results) from source to
   output slots. Prove their order, shapes and values, keeping each live through the last stage.
   Reject swapped results of equal shape and premature buffer reuse. Keep the single-result
   [interfaces](compatibility.md) unchanged.
4. [x] **M99** Keep the state in private [device buffers](device-tensors.md) across successive
   runs of the same plan. Prove that each step reads the last accepted state. Check the
   [queue](verified-plans.md#queue-evidence) and [memory](verified-plans.md#memory-of-a-run)
   evidence before advancing all four tensors together. A failed step must never supply state
   to the next one.
5. [x] **M100** With [proofs required](trusted-base.md#running-nothing-else), compare all five
   results after each of 200 steps against an ordinary program in a separate process. Cover all
   four placements with fusion and reuse independently on and off. In a separate Metal run,
   read the state only at the end, verify the same final bits and check the trace for zero
   intermediate state transfers to or from the host. Replay the evidence and reject a stale state.

This version targets sequential updates of one f32 model. Overlapping updates, general
asynchronous sessions, Adam and mixed precision can follow separately.

## Version 1.2.0

This version checks one training step from its OCaml text to the new weights. Take the linear
model in the [Readme](../Readme.md) and return only the updated weights. In 1.1
[`Verified.compile`](verified-plans.md#source-programs) can check the resulting graph **after**
[`grad`](gradients.md) has built it. It cannot tell whether that graph computes the gradient
the program asked for. In 1.2 the checker accepts this source and checks that step too.

```ocaml
let step = [%verified fun x target w ->
  let error = matmul x w - target in
  let loss = sum (error * error) in
  w - 0.05 * grad loss w]
```

1. [x] **M91** Define the [forward graph](verified-plans.md#the-graph-of-a-program) in Lean from the
   source, keeping the identity of each `let` binding and the order of operations. Distinguish
   [sharing from repetition](gradients.md#sharing-and-rounding) before taking a gradient.
   Keep the existing rules for programs without `grad`.
2. [x] **M92** Define the [reverse pass](gradients.md#the-definition-in-lean) for a scalar loss and one named
   f32 input. Start with `1.`, add contributions in the order of the
   [ordinary builder](../src/tensor/TensorProgramGradients.cpp) and give an unused input zeros. Cover `+`, `-` and `*` on equal shapes, `sum` of all elements
   and `matmul` of two matrices.
3. [x] **M93** Prove the [chain rule](gradients.md#what-is-proven-about-it) for this fragment in exact arithmetic by comparing the
   dot product of the gradient and any input direction with the forward derivative in that
   direction. Separately specify the f32 bits of the reverse pass with the
   [rounding rules of 1.1](verified-plans.md#f32).
4. [x] **M94** Keep [`grad`](verified-plans.md#gradients) in the [source evidence](verified-plans.md#translation-validation).
   Have Lean check the generated graph against the reverse pass and include it in the
   [whole-run theorem](trusted-base.md#the-statement). Reject a missing contribution, a wrong
   transpose or a changed order of additions. Replay the evidence with the matching checker.
5. [x] **M95** Run the [example](verified-plans.md#gradients) for 200 steps with `Verified.require_proofs ()`. Compare every
   update bit for bit with the ordinary program run in a separate process. Test all four
   placements of maps and reductions with fusion and buffer reuse independently on and off.
   Check that the two rounding examples give their distinct results and that swapping their
   backward graphs fails. Keep the [1.x compatibility tests](compatibility.md).

The proof covers one update for the supplied inputs. It says nothing about convergence or the
derivative of rounding itself. Higher derivatives, multiple results, gradients through `min`
and `max`, and checked f16 programs can follow separately.

## Version 1.1.0

This version finishes M72 for [checked plans](verified-plans.md#f32). In 1.0 Lean proved the
order of f32 operations, but an [assumption](trusted-base.md#the-assumptions) supplied the result of
each one. In 1.1 the theorem says which bits a program returns. For example, if `x` has bits
`0x00000001`, a view keeps them and `x * 1.` gives `0x00000000`.

1. [x] **M86** Write an executable definition of `+`, `-`, `*`, `min` and `max` in Lean using
   exact arithmetic and the [f32 rules](f32-execution.md#numerical-contract-f32-ftz). Compare
   `+`, `-` and `*` with the [independent reference](../test/reference/generate_m4.py) at ties,
   underflow and overflow, and for signed zeros, infinities and NaNs.
2. [x] **M87** Prove for all f32 inputs that the [host](verified-plans.md#host-stages) sequence
   for `+`, `-` and `*` gives those bits. It computes in binary64 and flushes tiny results to
   signed zero before rounding to f32.
3. [x] **M88** Prove that the bit operations in the [Metal helpers](verified-plans.md#metal-source)
   implement `min` and `max` for every pair of inputs, including `-0.` and `0.` in either order.
4. [x] **M89** Use these proofs in the [theorem for the whole run](trusted-base.md#the-statement),
   including `sum` and `matmul` on either device and in mixed plans. List the remaining assumptions
   about primitive instructions, conversions and the compilers, with a test for each.
5. [x] **M90** Before the first f32 plan with a GPU stage runs, compare both the host and Metal
   with expected bits from Lean on boundary cases. Change one answer on both devices in a test
   and require the plan to be rejected even though the devices agree.

The [1.0 results](compatibility.md) stay the same. All bits count except those that distinguish
one NaN from another. How the hardware executes a single instruction, including `+`, `-` and `*` on
Metal, remains an assumption. Checked gradients and f16 can follow separately.

## Version 1.0.0

This version adds no operations. It promises that [what works stays](compatibility.md). After the
first [candidate](releasing.md#release-candidates), [1.0.0-rc.1](https://github.com/kingfolk/SconeML/releases/tag/v1.0.0-rc.1),
only texts, tests and the build files changed. A run on a Mac with another chip than the M1 was planned
before 1.0.0, but is still missing: the [self-test](self-test.md) can show it on any Mac.

1. [x] M80: C programs of version 0.3.0 [run with the present library](c-api.md#compatibility).
2. [x] M81: [One page](guarantees.md) about what ordinary programs, verified kernels and checked plans
   guarantee, and a [rule](verified-plans.md#versions-of-the-evidence) for the versions of checkers and
   their evidence.
3. [x] M82: The OCaml programs and the commands that 1.0 accepts, with their results, and a test that
   notices changes of the OCaml interface.
4. [x] M83: The package is [installed and used](install.md#making-a-package) in a sandbox, with its own
   checker and the replay of evidence.
5. [x] M84: The tools can publish candidates such as `1.0.0-rc.1`.
6. [x] M85: A release that lost a function [fails the tests](compatibility.md#how-the-tests-compare-versions),
   and the interfaces of 1.0 are kept as a baseline that no later version changes.

## Version 0.11.0

The aim of this version is that a small network of f32 runs in a checked plan, fast enough to be
useful, and that Lean also covers what the threads of a GPU do at the same time.

1. [x] M76: A [proof](verified-plans.md#parallel-execution) that the threads of a stage have no data
   race, for every order of their loads and stores.
2. [x] M77: Checked matmuls whose threads share rows and columns, with the same bits.
3. [x] M78: `min` and `max` in checked plans, so that a network can have the layer `max x 0.`.
4. [x] M79: [One trained network](verified-plans.md#a-trained-network) whose results come from a checked
   plan.

## Version 0.10.0

The aim of this version is that checked plans are practical for programs of f32.

1. [x] M73: One checker process for all plans and runs of a program. Starting one for each run took
   nearly all of the time of a small one.
2. [x] M74: `sum` of f32 in [checked plans](verified-plans.md#f32), of all elements and along an axis,
   with the order of additions proven and the bits of ordinary programs.
3. [x] M75: Random programs of i32 and f32, also as OCaml text, that compare checked plans with ordinary
   ones and with a third implementation, and tests with other modes of the processor.

## Version 0.9.0

The aim of this version is a checked path for `matmul x w + b` of f32, the smallest layer of a
network, from the source text to the result.

1. [x] M69: Tensors of any rank, repeated axes, `transpose`, `reshape` and `broadcast` in
   [checked plans](verified-plans.md#programs).
2. [x] M70: `sum` along one axis, as one stage that also computes the terms.
3. [x] M72, first part: [f32](verified-plans.md#f32). The order of the operations is proven to be
   that of the source. The rounding of a single addition or multiplication is an assumption
   with a test. This came before `matmul`, which takes no i32 tensors.
4. [x] M71, first part: [`matmul`](verified-plans.md#programs) as a fold in ascending order, one
   thread for each element.
5. [x] The whole path for [`matmul x w + b`](verified-plans.md#f32), with a test that compares the
   finished layer with ordinary programs on both devices.

## Version 0.8.0

The aim of this version is a small language whose [checked path](verified-plans.md) is
closed: from the source text to the result, with a list of what is still assumed.

| Milestone | Checked scope |
| --- | --- |
| M60 | Reconstruct expressions from the original node IDs and prove agreement with direct graph evaluation, including the output rank |
| M61 | Verify the emitted host loop and kernel text, then relate execution of the lowered expressions to the graph in Lean |
| M62 | Check [actual submissions and completions](verified-plans.md#queue-evidence) and prove that all private slots retire after the queue drains |
| M63 | Match the actual dispatch grids to the plan and prove [lane order independence and the reduction tree](verified-plans.md#parallel-execution) |
| Expressions | Define the [meaning of i32 programs](verified-plans.md#what-a-program-means), and check plans for any graph of `+`, `-`, `*` and `sum` with several inputs instead of one formula |
| M64 | Check the [Metal source](verified-plans.md#metal-source) that is compiled, and prove that it computes the checked stages without undefined behavior |
| M65 | Generate the [host executor](verified-plans.md#host-stages) of checked plans from Lean, with a proof that it computes the accepted stages |
| M66 | Check that the graph of a [program](verified-plans.md#source-programs) has the meaning of its text, without trust in the PPX |
| M67 | Check the [memory of each run](verified-plans.md#memory-of-a-run): room, no overlaps, no earlier work, and results that do not depend on old data |
| M68 | [One statement](trusted-base.md) for the whole path, a list of all assumptions with a test for each, and a mode that runs nothing without a proof |

Placement, fusion and tuning need no proofs of their own. Whatever chooses a plan is not
trusted, and only its output is checked.

## Version 0.7.0

The opt-in execution path verifies a small fragment of OCaml tensor programs.
In 0.7 the proof starts at extracted constants and ends at stage IR.

| Milestone | Checked scope |
| --- | --- |
| M54 | [Active source lanes](kernel-verification.md) in shuffle and broadcast |
| M55 | [Proof-gated handles](kernel-verification.md#proof-gated-execution) with exact launch matching in C and OCaml |
| M56 | [Lean translation validation](verified-plans.md) for a rank-one i32 affine graph |
| M57 | Fused or separate maps, pairwise sum and serial slot reuse |
| M58 | Explicit host and Metal placement, dependencies, transfers and failure propagation |
| M59 | [Exact f32 subset, parallel order and loop invariants](kernel-equality.md#all-sizes), six batch terms per matrix operand |

## Version 0.6.0

Programs that write programs need someone who checks the result, and that should not be a
person who reads kernels. The aim of this version: **a person states what a kernel computes, a
tool writes the kernel, and SconeML decides whether to accept it.** The statement is a tensor
program, which has defined bits and is a few lines long.

1. [x] M48: Prove that kernels end and never read undefined memory. Until now a kernel with an
   endless loop passed all proofs.
2. [x] M49: `sconeml check` proves kernels on the command line, without OCaml. It answers in
   JSON, with codes for errors, source positions and launches that fail.
3. [x] M50: Prove that a kernel gives the same bits as a tensor program, for all values of the
   inputs at given sizes, also for the built-in reductions and matmuls.
4. [x] M51: Make cheating useless: fixed statements and sizes that a kernel must accept, a
   check whether a statement is too weak to notice changes of the kernel, and certificates that
   others can check again.
5. [x] M52: `invariant` in loops, stated by the author and checked by the solver, to extend M50
   to all sizes, first for maps, matmuls and reductions of i32 by one thread for each element.
6. [x] M53: Tasks for programs that write kernels, given only a statement. None of the
   accepted kernels may be wrong. [An agent](agents.md#results) solved all 20, and none is wrong.

Not part of it: other GPU backends, a general programming language, and an export of proofs
for proof assistants.

## Later

These are ideas, not promises:

- Reference pages of the OCaml interface, made from its comments.
- GPU backends for other hardware. All shaders of tensor programs but those of
  [`Fast`](fast-matmul.md) come from the [kernel form](kernels.md#text-form-and-c-abi), so a
  backend has to translate that form and provide memory and launches.
