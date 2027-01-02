# Changelog

## 1.5.0 (2027-01-02)

A [checked program](docs/verified-plans.md#a-device-for-each-stage) can now use the CPU and the GPU at the same time. Each stage of its
plan has its own device, which you give or [let the library choose](docs/verified-plans.md#automatic-placement), and the host goes on while the
GPU computes something else. In version 1.4 all products and sums had the same device, and the host waited for the GPU before each of its
stages. Checked programs also run faster, since a plan is checked once and the host computes in blocks. Ordinary programs, sessions
and kernels are those of 1.4.0.

It is proven that the results have the same bits as if all stages ran one after another. It is not proven that a plan is fast, and the use of
both devices gains little on an Apple M1: a product of 1024x1024 and 1024x256 with a sum of 1,000 numbers beside it was up to 4% faster than the best
placement by kind, and with 100,000 numbers 20% slower. The list of [assumptions](docs/trusted-base.md#the-assumptions) has one more. All tests ran on
an Apple M1 and on the machines of GitHub.

- A [checked program](docs/verified-plans.md#a-device-for-each-stage) can have a device for each stage.
  `Verified.compile_placed` takes a function that gets all stages and returns their devices, and `Verified.stages` returns
  the stages of a plan, so that the same choice can be used again. So a matrix product can run on the GPU and a sum of few
  numbers on the host, and the passes of one sum can be on both.
- It is proven that the host can compute a stage [while the GPU works](docs/verified-plans.md#parallel-execution) on
  another one. The checker accepts such a run if the trace shows that the host waited for each stage whose result it reads or
  whose slots it overwrites, and the results then have the same bits as if all stages ran one after another. The list of
  [assumptions](docs/trusted-base.md#the-assumptions) has a new one, A17, about the host and the GPU using memory at the same
  time, with a test.
- So the host no longer waits for the whole GPU before each of its stages. It computes the sum of few numbers while the GPU
  multiplies two matrices, and waits only if it needs the product or its memory. The
  [events of a run](docs/verified-plans.md#queue-evidence) show this.
- `Verified.compile_automatic` [chooses the devices](docs/verified-plans.md#automatic-placement) from the shapes and from times
  that were measured on an Apple M1, or that the caller gives. It can also give the host another buffer where it would have to wait for the
  GPU. `Verified.waits` shows where a plan waits, and `Verified.estimate` returns its estimated time.
  [Measured](docs/verified-plans.md#automatic-placement) on an Apple M1, it is about as fast as the best placement by kind for nine of
  ten programs, and 20% slower for the other one.
- The [checker process](docs/verified-plans.md#the-checker-process) reads a plan once. A run then sends only its events, and it is
  proven that the answer is the one for the complete evidence. On an Apple M1 a training step with 64 rows of 784 numbers takes
  0.53 ms instead of 1.27 ms.
- [Host stages](docs/verified-plans.md#host-stages) compute 256 elements or terms at once, in loops that Lean writes. It is
  proven that the results have the same bits as before. On an Apple M1 a product of 64x784 and 784x10 takes 6 ms instead
  of 26 ms on the host, the sum of the squares of 100,000 numbers 1.7 ms instead of 6 ms, and `0.9 * v - 0.01 * d` for a
  million numbers 16 ms instead of 58 ms.
- The evidence has a new protocol, `scone16`, since an accepted run can now overlap. The checker belongs to
  one version of the binding: [build it again](docs/install.md#optional-verified-plans) for 1.5.0.
- In C, `sconeml_queue_trace_overlap` lets host reads and writes of a recorded run wait only for what they conflict with.

## 1.4.0 (2027-01-01)

A [checked program](docs/verified-plans.md#training-in-mixed-precision) can now train in mixed precision. Its matrix
products and their gradients multiply f16 numbers, while the loss, the weights, the bias and the velocities are f32. In version
1.3 all numbers of such a step were f32. Ordinary programs, sessions and kernels are those of 1.3.0.

It is proven which bits each step computes, with every rounding to f16 in its place. It is not proven that training works as
well as in f32, and on an Apple M1 such a step is not faster. Checked programs have no other arithmetic in f16,
and a program that uses an f16 value twice has no gradient for it. The list of
[assumptions](docs/trusted-base.md#the-assumptions) is as long as before, but A5, A6, A9, A13 and A15 now also cover numbers with
16 bits. All tests ran on an Apple M1 and on the machines of GitHub.

- Lean has a [definition of the conversions](docs/element-types.md#the-conversions-in-lean) between f32 and f16, bit by bit.
  It is proven that `to_f32` is exact, and that `to_f16` gives the closest number and infinity from 65520 on. Tests compare
  all f16 numbers, and f32 numbers at each place where the result of `to_f16` changes, with Python and with ordinary
  programs on all backends. `sconeml-proof cast` prints the result for given bits.
- A [checked program](docs/verified-plans.md#conversions-to-f16) of f32 can have `to_f16` and `to_f32`. It is proven that
  each one rounds where the program says so, also inside of a fused stage, and that no stage reads f16 numbers as f32
  numbers or the other way round, although stages of both types can use the same memory. The checker rejects a graph
  without one of the conversions, inputs and results of f16, and its arithmetic except for `matmul`.
- It can also have [`matmul` of two f16 matrices](docs/verified-plans.md#products-of-f16), such as
  `to_f32 (matmul (to_f16 x) (to_f16 w))`. The products are added in f32, and it is proven for the host and the GPU that
  only the sum is rounded to f16, also if the result is computed in tiles.
- [Gradients](docs/verified-plans.md#gradients-through-f16) in checked programs can go through both conversions and through
  f16 products. Each conversion sends its gradient back through the opposite one. It is proven that the gradients are the
  derivatives if nothing is rounded, and the checker rejects a graph that leaves out one of the roundings to f16.
- So a checked program can [train in mixed precision](docs/verified-plans.md#training-in-mixed-precision), with matrix
  products in f16 and all of its state in f32. A test makes 200 such steps of three models and compares the loss and
  the state after each of them with the ordinary program, bit by bit, for all placements.
- In C, `sconeml_program_f32_graph` accepts programs with such conversions and products. The text of other programs is
  the same as before.
- The evidence has a new protocol, `scone15`, since it can have conversions. The checker belongs to
  one version of the binding: [build it again](docs/install.md#optional-verified-plans) for 1.4.0.

## 1.3.0 (2027-01-01)

A [checked program](docs/verified-plans.md#state-on-the-device) can now train a linear model with a bias and momentum. One
step returns the loss and the next values of both parameters and both velocities, and these four can stay on the
device between the steps. In version 1.2 a step returned one tensor, could not train a bias, and copied the weights to the
host and back each time. Ordinary programs, sessions and kernels are those of 1.2.0.

It is proven which bits each step computes, and that it starts from the state that the last accepted step left. As before, it
is not proven how far the f32 numbers are from the exact ones, or that training makes the loss smaller. The list of
[assumptions](docs/trusted-base.md#the-assumptions) has one more. Steps of one state run one after another. All tests ran on
an Apple M1 and on the machines of GitHub.

- [Checked programs](docs/verified-plans.md#gradients) can have the gradient for a bias that all rows share, as
  `grad loss b` with `matmul x w + b`. It is the [sum of each column](docs/gradients.md#an-operand-that-was-repeated).
  It is proven that this is the derivative if nothing is rounded, and in which order the f32 numbers are added.
- They can also have several gradients of one loss, as `let dw, db = grad loss (w, b) in`. The checker follows the one
  pass that gives both. The [chain rule](docs/gradients.md#what-is-proven-about-it) is now proven for inputs that change
  at the same time.
- A checked program that ends in a tuple has [several results](docs/verified-plans.md#several-results), which
  `Verified.execute_all` returns. It is proven that they are the values of the tuple in its order. The checker rejects a
  plan with two results in the wrong places, also if they have one shape, and one that uses the memory of a result
  again. The functions for one result did not change. Checked programs can also use tuples inside, as
  `let a, b = f x in`.
- In C, `sconeml_program_i32_graph` and `sconeml_program_f32_graph` accept programs with up to 64 results, and write the
  nodes of all of them. The text for one result is the same as before.
- The [state of a checked program](docs/verified-plans.md#state-on-the-device), as the weights in training, can stay on the
  device between the runs of a plan. `Verified.State` has functions to create it, to run a step and to read it. It is
  proven that each step uses the state that the last accepted step computed. All parts of the state move on together
  after the verdict of the checker. After a failed step the state is as it was before. The list of assumptions has a new one, about
  [the numbers of such buffers](docs/trusted-base.md#the-assumptions).
  In the tests, 200 steps with a bias and momentum have the bits of the ordinary program in all five results, for all
  ways to place the work on the CPU and the GPU.
- In C, `sconeml_queue_trace_keep` takes buffers out of a finished trace, so that a later one can use their contents.
- A signal handler that raises, as for Ctrl-C with `Sys.catch_break`, could leave a program, session, kernel, buffer or plan
  locked in OCaml, if the signal came at the wrong moment. Each later call for it then failed with `Sys_error`. This
  was so in all earlier versions.
- The evidence has a new protocol, `scone14`, since it names the slot and the shape of each result. The checker belongs to
  one version of the binding: [build it again](docs/install.md#optional-verified-plans) for 1.3.0.

## 1.2.0 (2027-01-01)

A [checked program](docs/verified-plans.md#gradients) can now train: the checker follows one step of training from its
text in OCaml, with `grad`, to the bits of the new weights. Version 1.1 could check the graph of such a step, but not
whether it computes the gradient that the program asked for. This version adds no functions, and ordinary programs,
sessions and kernels are those of 1.1.0.

It is proven that the gradients are the derivatives if nothing is rounded, and which bits they have in f32. It is not
proven how far the two are apart, or that training makes the loss smaller. The list of
[assumptions](docs/trusted-base.md#the-assumptions) did not change. As before, all tests ran on an Apple M1 and on the
machines of GitHub.

- [Checked programs](docs/verified-plans.md#gradients) can have `grad loss w`, for losses with `+`, `-`, `*`, `sum` and
  `matmul`. The checker builds the gradient from the text by its own definition and compares each node, so an error in
  the gradients of the builder leads to a rejection. Until now it could only check a graph with the
  gradient already in it, without knowing what was meant. The theorem about a whole run covers these programs.
  In the tests, 200 updates of three small models have the bits of the ordinary program, for all ways to place the
  work on the CPU and the GPU.
- The evidence has a new protocol, `scone13`, since its programs can have gradients. The checker belongs to one version
  of the binding: [build it again](docs/install.md#optional-verified-plans) for 1.2.0.
- Lean defines the [graph of a program](docs/verified-plans.md#the-graph-of-a-program), not only its value: which
  results are shared and in which order the operations come. A gradient depends on both. It is proven that the graph
  has the value of the program, and `sconeml-proof graph` prints it.
- Lean also defines the [nodes of a gradient](docs/gradients.md#the-definition-in-lean) for losses with `+`, `-`, `*`,
  `sum` and `matmul`: each contribution, and the order in which they are added. Random programs get the same nodes as
  with the builder in C++.
- It is [proven](docs/gradients.md#what-is-proven-about-it) that these nodes compute the derivatives of the loss if
  nothing is rounded, for all inputs. With f32 numbers the rules for rounding fix each of their bits.

## 1.1.0 (2026-12-31)

Lean now proves which bits a [checked plan](docs/verified-plans.md) of f32 returns. Version 1.0 proved the order of
its operations, and took the result of each one for granted. This version adds no functions, and ordinary programs,
sessions and kernels are those of 1.0.0.

The proof still rests on a list of [assumptions](docs/trusted-base.md#the-assumptions). One of them is that a single
`+`, `-` or `*` on the GPU follows the rules of f32. This is not proven, but each process now tests it at the edges of
these rules before it relies on it. As for 1.0.0, all tests ran on an Apple M1 and on the machines of GitHub.

- Lean has a [definition](docs/f32-execution.md#the-definition-in-lean) of `+`, `-`, `*`, `min` and `max` of f32
  that gives the bits of each result, and the checker of plans [computes with it](docs/verified-plans.md#values-by-the-definition).
  It agrees with a second definition in Python for 126,080 results at the edges of the rules and between them.
- Lean writes the f32 operations of [host stages](docs/verified-plans.md#host-stages) too, and proves for all
  numbers that they give these bits, although OCaml computes with floats of 64 bits and rounds twice.
- `min` and `max` of f32 in [Metal stages](docs/verified-plans.md#metal-source) are proven too, for every pair
  of bits, with `-0.` before `0.` in either order.
- So the [theorem](docs/trusted-base.md#the-statement) about a whole run now says which bits an f32 program returns,
  also with `sum` and `matmul`, on the CPU, on the GPU and with stages on both. Until now it held for any function in
  the place of a single operation. What is left to assume about single instructions, conversions and compilers is
  [in the list](docs/trusted-base.md#the-assumptions), with a test for each.
- Before the first checked plan of f32 with a GPU stage, the host and the GPU must give the bits that the checker
  computes by the definition, for [numbers at the edges of the rules](docs/verified-plans.md#f32). Until now they
  only had to agree with each other. The comparison takes a few tenths of a second, once in each process.
- The checker belongs to one version of the binding: [build it again](docs/install.md#optional-verified-plans)
  for 1.1.0. The evidence has a new protocol, `scone12`, since an acceptance says more, and evidence of 1.0 can
  only be [replayed](docs/verified-plans.md#versions-of-the-evidence) with the checker of its release.
- Fixed: C code can set the processor to take numbers below 2<sup>-126</sup> as zeros. In this mode a host stage of a
  checked plan without an operation, such as `reshape`, made them zeros too. It now keeps every bit.
- Host stages of checked plans are faster, since their arrays are unboxed. For a million elements they take 0.2 to 0.35
  of the time for i32, and 0.8 to 0.9 for f32.

## 1.0.0 (2026-12-30)

From this version on, what works stays: a program that works with 1.0 also works with every later version 1.x,
and gives the same results. [This page](docs/compatibility.md) says what the promise covers. Version 1.0.0 adds no
functions, and computes the same as 0.11.0.

- The promise covers the OCaml library and its syntax, the command line with its JSON, the C library, the text
  forms, and the bits of all results but those of [`Fast`](docs/fast-matmul.md). The C++ interface can still
  change. [Evidence](docs/verified-plans.md#versions-of-the-evidence) of checked plans belongs to the checker
  of its release.
- [Another page](docs/guarantees.md) says what ordinary programs, proven kernels and checked plans guarantee, and
  what each of them takes for granted.
- The tests ran on an Apple M1 and on the machines of GitHub. If you have a Mac with another chip,
  [`sconeml --self-test`](docs/self-test.md) compares its GPU with the CPU in half a minute. Please report
  an [issue](https://github.com/kingfolk/SconeML/issues) if it finds a difference.
- Since 1.0.0-rc.1 only texts, tests and the build files have changed. The C header said that `SCONEML_DIVIDE`
  is for f32 only, but it takes f16 too. The guides now say that the [time limits](docs/kernel-check.md) of
  proofs are real time: a busy computer may prove less, but nothing wrong.
- Fixed since 0.11.0: the [install guide](docs/install.md#ocaml) named a command that stops when it replaces an
  older version. If an installation stopped with `cp: bin: No such file or directory`,
  `opam install sconeml` completes it.

## 1.0.0-rc.1 (2026-12-29)

The first candidate of version 1.0. It computes the same as 0.11.0 and adds no functions. What is new is a
promise: [what works with 1.0](docs/compatibility.md) works with every later version 1.x, with the same results.

- The promise covers the OCaml library and its syntax, the command line with its JSON, the C library and the
  text forms. [Evidence](docs/verified-plans.md#versions-of-the-evidence) of checked plans still belongs to
  the checker of its release.
- [Another page](docs/guarantees.md) says what ordinary programs, proven kernels and checked plans guarantee, and
  what each of them takes for granted.
- Fixed: the [install guide](docs/install.md#ocaml) and the texts of the releases named a command that installs the
  package, but stops when it replaces an older version. The guide has two commands that do both. If an
  installation stopped with `cp: bin: No such file or directory`, `opam install sconeml` completes it.
- From this candidate on, only errors are corrected before 1.0.0. If something does not work, or would be a
  mistake to keep, please open an [issue](https://github.com/kingfolk/SconeML/issues) now. So far the tests ran on
  an Apple M1 and on the machines of GitHub, so reports from other Macs help most:
  [`sconeml --self-test`](docs/self-test.md) compares the GPU with the CPU in half a minute.

## 0.11.0 (2026-12-29)

A small trained network of f32 now runs in a [checked plan](docs/verified-plans.md), and the largest matrix
products that we measured take less than twice the time of an ordinary [session](docs/metal-sessions.md)
there. The proof also covers threads that run at the same time. This version prepares 1.0 too: tests now
notice a change of what [will stay the same](docs/compatibility.md).

- Lean proves that the threads of a stage of a [checked plan](docs/verified-plans.md#parallel-execution)
  have no data race, and that the result is the same for every order of their loads and stores. Before,
  the proof was about threads that run one after another, in any order.
- Large products of [checked plans](docs/verified-plans.md#programs) are faster on the GPU, since threads
  that run at the same time read the same rows and columns. Two 1024x1024 matrices take 15 ms
  instead of 42 ms on an Apple M1, and an ordinary session takes 9 ms. The bits of the results
  stay the same.
- [Checked plans](docs/verified-plans.md#programs) take `min` and `max` of two tensors, so a network can have
  the layer `max x 0.` between two products. [An example](docs/verified-plans.md#a-trained-network) trains
  a network that reads digits and runs it in a checked plan.
- The [kernel language](docs/kernels.md) has `minimum` and `maximum`, which order `-0.` before `0.` and give a
  NaN for a NaN, as `min` and `max` in tensor programs do. The other ones, `min` and `max`, are a comparison
  and a selection as before. The [proof of results](docs/kernel-equality.md) now covers tensor programs
  with `min` and `max` of f32 and f16.
- C programs that were compiled with the header of version 0.3.0 or a later one [run with this
  library](docs/c-api.md#compatibility). This was true for all releases, and is now tested.
- [One page](docs/compatibility.md) says what will stay the same from version 1.0 on, and lists OCaml
  programs and commands that every later version has to accept. Tests run them, and compare the
  interfaces of the libraries with those of the latest releases.
- The package has [a program](docs/install.md#optional-verified-plans) that runs a checked plan and keeps the
  evidence, which the checker can read again later. The check of a package builds the checker from
  the sources in it, and runs this program without access to Homebrew and the checkout.
- Fixed: `check.py` of the plan checker, which the [install guide](docs/install.md#optional-verified-plans)
  runs, stopped with a syntax error in Python 3.9, the version of macOS. The checker itself was not affected.
- The checker belongs to one version of the binding: [build it again](docs/install.md#optional-verified-plans)
  for 0.11.0. The evidence has a new protocol, `scone11`, and evidence of 0.10.0 can only be replayed with the
  checker of 0.10.0.

## 0.10.0 (2026-12-28)

[Checked plans](docs/verified-plans.md) of f32 are now practical for small programs: they have `sum`,
and the check of a run takes about 0.1 ms. For large matrix products they are still much slower than
[sessions](docs/metal-sessions.md).

- Checked plans of f32 can have [`sum`](docs/verified-plans.md#f32), of all elements or along one axis.
  Lean proves the order of the additions, and the results have the bits of ordinary programs.
- They keep [one checker process](docs/verified-plans.md#the-checker-process) for many plans and
  runs instead of starting one each time. A small run on the GPU takes 0.3 ms instead of 5 ms on an
  Apple M1. `sconeml-proof serve` answers requests on its standard input, with the same words as
  a single check. A rejection now names the reason that the checker gave.
- Fixed: a checked plan with stages on both devices could fail with `unexpected verified queue write`
  if a stage on the host had only constants. The host now waits for the device before
  it writes, as it did before it reads.
- Fixed: the checker could reject a run with an empty tensor, if the host wrote it into
  the memory of an earlier stage on the GPU. [Random programs](docs/verified-plans.md) as OCaml text
  found both faults, which never gave a wrong result.
- The checker belongs to one version of the binding: [build it again](docs/install.md#optional-verified-plans)
  for 0.10.0. The evidence has a new protocol, `scone10`, and evidence of 0.9.0 can only be replayed with the
  checker of 0.9.0.

## 0.9.0 (2026-12-28)

The [checked path](docs/verified-plans.md) now reaches the smallest layer of a network:
[`matmul x w + b`](docs/verified-plans.md#f32) of f32. Lean checks it from the program text to the
result, which has the bits of the ordinary program. How a single `+`, `-` or `*` of f32 rounds
is not proven, but one of the 13 [assumptions with a test](docs/trusted-base.md#the-assumptions).

- [Checked plans](docs/verified-plans.md#programs) take programs of f32 with `+`, `-`, `*`, `matmul` of
  two matrices and views. Lean proves that a plan has the operations of the program in its order.
  The first plan with a GPU stage for f32 compares the device with the host, and is rejected if
  they round differently. Stages on the host need the usual rounding mode, to nearest. There is no
  `sum` of f32 yet.
- They also take tensors with up to 8 axes, `transpose`, `reshape`, `broadcast`, and shapes that
  repeat along axes of extent one. Lean proves that each stage reads the right elements. `sum`
  along one axis works for i32.
- Checked plans are slower than [sessions](docs/metal-sessions.md). A run on the GPU takes about 5 ms
  even for small matrices, and a product of two 1024x1024 matrices 50 ms instead of 10 ms on
  an Apple M1.
- `Verified.t` and `Verified.source` now have the type of the elements as a parameter, as in
  `i32 Verified.t`. `Verified.compile_source` takes that type before the shapes, as
  `Kernel.compile` does: `Verified.compile_source ~checker I32 [|"x", [|3|]|] program`.
- In C, `sconeml_program_f32_graph` writes the graph of an f32 program for the checker.
  `sconeml_program_i32_graph` also writes views and shapes such as `2x3`, and
  `SCONEML_I32_GRAPH_CAPACITY` is larger.
- The checker belongs to one version of the binding: [build it again](docs/install.md#optional-verified-plans)
  for 0.9.0. Evidence of version 0.8 can only be replayed with the checker of 0.8.
- `tools/validate-ocaml.sh --require-metal` fails without `SCONEML_METAL_CHECKER`. Before, it left
  out all tests of checked plans. The package for a release is now checked with them too.

## 0.8.0 (2026-12-27)

The [checked path](docs/verified-plans.md) for i32 programs of vectors and scalars is now closed:
Lean checks it from the program text to the result, and one page says what is still assumed. It
is a small language of constants, `+`, `-`, `*` and `sum`. Programs of f32, sessions and kernels
of your own run as before, without this proof.

- [One theorem](docs/trusted-base.md) covers the path from the program text to the result,
  as a statement about everything that the binding gives to the checker. The document lists
  the 12 assumptions that are left, with a test for each. The planner, the PPX, the kernel
  parser and the readers of the arguments are not among them.
- `Verified.require_proofs ()` limits a process to programs with such a proof.
- `[%verified fun x y -> ...]` with `Verified.compile_source` also checks that the graph has
  the [meaning of the program text](docs/verified-plans.md#source-programs).
- [Verified plans](docs/verified-plans.md) accept all i32 programs made of constants, `+`, `-`,
  `*` and `sum`, with up to 64 inputs. Before, the only program was `x * a + b` with an
  optional sum. `Verified.execute` takes inputs by name; `Verified.run` still takes the only
  input. Lean has a [definition of what a program means](docs/verified-plans.md#what-a-program-means).
- Plans include the [Metal source](docs/verified-plans.md#metal-source) of their stages.
  Lean derives the shader again and proves that it computes the stage without undefined
  behavior. In C, `sconeml_kernel_source` returns the text that Metal compiled.
- Lean writes the OCaml source of the [host executor](docs/verified-plans.md#host-stages) for
  checked plans and proves that it computes the accepted instructions.
- The checker also accepts or rejects each run before its result is returned. It checks the
  [order and completion of the device work](docs/verified-plans.md#queue-evidence), the sizes of the
  launches and the [memory of each buffer](docs/verified-plans.md#memory-of-a-run). Keep the
  checker available while a plan is in use. `Verified.execute_with_evidence` also returns the
  arguments of the checker, to check the run again elsewhere. C has the functions
  `sconeml_queue_trace_*` for these events.
- The [proof for parallel execution](docs/verified-plans.md#parallel-execution) holds for every
  order of the threads, whatever the memory held before.
- The checker belongs to one version of the binding: [build it again](docs/install.md#optional-verified-plans)
  for 0.8.0. Evidence of version 0.7 can only be replayed with the checker of 0.7.
- The kernel verifier tries linear questions that stay open again with the default arithmetic
  engine of Z3, within the same budget. This helps with bounds of unrolled matrix loads in
  Z3 5.5.0.

## 0.7.0 (2026-12-26)

- Kernel verification now checks active source lanes in subgroup broadcasts and
  shuffles. The new `lanes` property participates in CLI and OCaml acceptance.
  Older C callers may still ask for a prefix of the properties.
- C and OCaml can [require safety or exact result proofs](docs/kernel-verification.md#proof-gated-execution)
  before compiling a compute kernel.
- [Verified plans](docs/verified-plans.md) check an i32 affine map and optional
  reduction with Lean before execution on the CPU, Metal or both. The
  Apple silicon package includes [checker sources and build instructions](docs/install.md#optional-verified-plans).
- [General result proofs](docs/kernel-equality.md#all-sizes) include exact f32
  addition, subtraction, multiplication and matmul. OCaml kernels can state
  loop invariants and reduction prefixes. Matrix access proofs cover up to
  six batch terms per operand.

## 0.6.0 (2026-12-25)

- [Verification](docs/kernel-verification.md) also proves that shared memory is written before
  it is read and that all loops end, or names a launch where this fails. In OCaml its result has
  the new fields `reads` and `loops`, and `Compute.proven` sums it up; in C there is
  `sconeml_kernel_verify_properties`. All kernels of tensor programs but `Fast` have these proofs.
- It finds more races behind a barrier that only some launches pass.
- `sconeml check` [checks kernels](docs/kernel-check.md) on the command line, without OCaml. The
  answer is JSON with codes for errors, their places and launches on which they occur, and
  `--launch` runs such a launch again.
- `sconeml check --spec` proves that a kernel [computes a tensor
  program](docs/kernel-equality.md) bit for bit at given sizes, for all contents of its buffers, or
  shows inputs for which an element is wrong. The tests prove it for the built-in matmuls,
  reductions and maps.
- Results are proven [in small steps](docs/kernel-equality.md), so that kernels can find the greatest
  or least number of a long row in their own way. A message about a result that is not proven names
  [the smallest part that is open](docs/kernel-check.md#results-that-are-not-proven).
- Specifications can state the sizes that a kernel [must support](docs/kernel-check.md#sizes-that-a-kernel-must-support).
  `sconeml check` also tries sizes that are not in the specification, finds [specifications that
  overlook errors](docs/kernel-check.md#specifications-that-overlook-errors), and checks digests
  and certificates, for [kernels that nobody reads](docs/kernel-check.md#kernels-by-someone-else).
- A specification with `"general": true` demands results that are right [for all
  sizes](docs/kernel-equality.md#all-sizes), not just for some. Loops of kernels in the text form
  can state an `invariant` for this, which the solver checks. So far this covers maps, matmuls and
  i32 reductions.
- Twenty [tasks for agents](docs/agents.md) that write kernels without people, and a program that runs
  any agent on them. It judges their kernels by the proofs, and the proofs by results that SconeML does
  not compute. [One agent](docs/agents.md#results) solved all of them, and no accepted kernel is wrong.
- The interpreter names both accesses of a data race.

## 0.5.0 (2026-12-24)

- SconeML builds and runs on Linux, for x86-64 and arm64: programs on the CPU, the
  interpreter and verification of kernels, the C library and the OCaml binding. The GPU
  backend still needs macOS ([building](docs/tensor-program-cli.md#linux)).
- [Step times](docs/step-times.md) show how long the device takes for each step of a tensor
  program and which lines of the OCaml source it computes, also for gradients:
  `Session.profile` in OCaml, `sconeml_session_profile` in C and `--profile` on the command line.
- The reductions of tensor programs are compute kernels, for which the tests
  [prove](docs/kernel-verification.md#built-in-reductions) that they have no data race and
  no index outside their buffers, whatever the sizes. Results keep their bits. Reductions of
  long f16 rows take 0.8 of the time.
- So are the matmuls, all but `Fast`, with [the same
  proofs](docs/kernel-verification.md#built-in-matmuls) and the same bits.
  Most take [0.8 to 1.1 of the time](docs/blocked-matmul.md#as-a-verified-kernel-m43), and
  `Tiled16` about half, but 2048x2048x2048 takes 1.23.
- And so are elementwise maps, slices, joins, `gather` and `scatter_add`, with [the same
  proofs](docs/kernel-verification.md#built-in-maps) and the same bits. Thus all shaders of
  tensor programs but those of `Fast` come from proven kernels. `gelu` takes 0.8 of the time,
  `scatter_add` 0.85 to 0.95, and on the CPU programs that multiply f32 numbers take 0.83 to 1.
- `sconeml --self-test` [checks](docs/self-test.md) in half a minute that this machine,
  with its GPU, gives the right results.
- The documents have a [tutorial](docs/tutorial.md) and an [index](docs/README.md), and
  describe what holds today; records of early milestones are in a [history](docs/history/README.md).
  Their OCaml examples are complete programs that the tests build and run.
- A kernel can have 30 buffers and 256 parameters, instead of 16 and 64.
- [Verification](docs/kernel-verification.md) proves more kernels that find a row with a
  division, or that multiply a loop counter, and takes less time.
- In the [text form](docs/kernels.md#text-form-and-c-abi) of kernels, `load` can load 2 or 4
  neighbours of an array of numbers as a vector, and vectors are compared and selected by
  component.
- A tensor expression that is rejected no longer leaks memory, and the OCaml binding builds
  from a checkout with OCaml 5.4.

## 0.4.0 (2026-12-24)

- A [package](docs/install.md) for Macs with Apple silicon holds the C library, the command
  line tool and the OCaml library. It needs neither LLVM nor Homebrew.
- SconeML is available under the [MIT license](LICENSE).
- Exact matmuls are faster with the same bits: 0.65 to 0.85 of the time for f32 matrices and
  0.57 to 0.65 with f16 weights, which now also beat f32 weights by a quarter. `Fast`
  takes about 0.6 of the time for weights that exceed the caches.

## 0.3.0 (2026-12-24)

The first tagged version. SconeML compiles tensor programs and compute kernels written in
OCaml, and runs them on Apple GPUs through Metal. A CPU backend gives the same bits and
serves as the reference.

### Tensor programs

- Elements of type i32, f32 and f16, also several in one program, with exactly defined
  rounding ([element types](docs/element-types.md)).
- Arithmetic, comparison, selection and [elementary
  functions](docs/elementary-functions.md); reductions, batched `matmul`, transposes,
  reshapes, slices, joins, `gather` and `scatter_add`; up to rank 8, and several results
  ([movement and results](docs/movement-and-results.md)).
- [Gradients](docs/gradients.md) of any order, as part of the program.
- The CPU and all Metal backends give the same bits. The opt-in kernel
  [`Fast`](docs/fast-matmul.md) trades this for faster products of matrices.

### Compute kernels

- `let%kernel` and `let%cube` write GPU [kernels](docs/kernels.md) in OCaml, with threads,
  groups, shared memory, barriers, atomics, SIMD-group operations, vectors and f16, and
  specialize them when they are built.
- An interpreter runs them on the CPU and reports data races.
  [Verification](docs/kernel-verification.md) proves the absence of races and outer indices
  for all launches with the program z3.

### Execution

- [Sessions](docs/metal-sessions.md) keep compiled kernels and memory between calls.
- [Device tensors](docs/device-tensors.md) stay in GPU memory between programs and kernels,
  which run asynchronously in the order of their launches.
- [Fusion](docs/elementwise-operations.md#fusion) of maps with each other and with
  reductions, reuse of memory, and kernels chosen from the shape or by
  [measurement](docs/autotune.md).

### Files and examples

- [Safetensors files](docs/model-files.md) for weights and for the state of training.
- A Transformer that is trained and generates text on the GPU, and GPT-2 small with its
  published weights.

### Interfaces

- OCaml 5.4 or later with the PPX `sconeml.ppx`, a C library with ABI 1, a C++ API, and
  the command `sconeml`.

### Limits

- The GPU backend needs macOS and Metal. All measurements and device tests ran on an Apple
  M1; other GPUs are untested.
- Building needs LLVM and MLIR 22. There are no binary packages.
