# Milestones M15 to M46

This page was the roadmap while the milestones were in progress. Each section describes its
milestone at that time; later ones may have changed the limits and speeds. The current plans
are in the [roadmap](../roadmap.md).

The shared boundary is a language-independent, verified `TensorProgram`. The
SconeML parser and OCaml frontend construct that representation and share the
CPU/Metal execution and planning paths through C++ and C ABI 1. Delivery is
tracked in PRs [#63](https://github.com/kingfolk/SconeML/pull/63),
[#64](https://github.com/kingfolk/SconeML/pull/64) and
[#66](https://github.com/kingfolk/SconeML/pull/66).

## M15: Public tensor graph construction and verification

1. [x] Extract signature validation, operation shape inference and whole-graph
   verification from the source parser. Reject invalid metadata before indexing
   operands or doing target work; validate unused inputs and nodes too.
2. [x] Add an owning public builder and a checked graph import API. Preserve the
   homogeneous i32/f32, rank 0/1/2, broadcasting, sum, matmul and numerical
   contracts. Keep prepared graphs immutable and independent of builder storage.
3. [x] Route the source parser through the builder and shared verifier. Keep
   grammar, lexical bindings, decimal literal conversion and source limits in
   the parser, with no new language syntax.
4. [x] Verify malformed graph rejection, source/builder equivalence, ownership,
   CPU results, Metal export/planning and real-device execution when available.
   Exercise graph construction from the independent C++ consumer.
5. [x] Document the public contract and validation evidence in the
   [builder guide](../tensor-program-builder.md).

Delivery gate: submit the implementation as a PR, require successful CI and
local strict Metal acceptance, then merge. The associated PR records delivery
and merge status.

This milestone does not add an OCaml frontend, C ABI, persistent device session,
new GPU backend or general SIMT kernel language.

## M16: Prepared-graph execution and C ABI

1. [x] Add a unified prepared-graph execution API, shared by source execution
   and language bindings, with explicit CPU/Metal backend options.
2. [x] Provide a versioned C header and shared library for graph construction,
   checked import/verification, synchronous execution and owning results.
3. [x] Specify handle ownership, borrowed input lifetimes, error conversion and
   ABI version compatibility. Keep C++ exceptions behind the C boundary.
4. [x] Test invalid metadata, failure outputs, result ownership and backend
   parity; build and run an independent pure C consumer.
5. [x] Record local CPU/strict Metal acceptance. Delivery requires CI and merge
   under the shared delivery gate above.

## M17: OCaml graph binding

1. [x] Wrap the C ABI with abstract OCaml graph/program owners and typed
   construction and execution operations; define explicit release/GC behavior.
2. [x] Exercise i32 arithmetic and f32 matmul/broadcast/sum from OCaml on CPU
   and Metal, including changed inputs, error propagation and resource lifetimes.
3. [x] Cover independent cold-start map/sum/matmul execution with a shared CPU
   initialization guard and native-thread acceptance.
4. [x] Add a reproducible OCaml build/test entry point and CI coverage.
   Delivery requires successful CI under the shared merge gate.

## M18: Restricted OCaml PPX

1. [x] Translate a documented expression subset to M17 graph operations, with
   lexical let bindings, explicit tensor inputs and no arbitrary host calls.
2. [x] Preserve source locations and report unsupported syntax at compile time;
   type-check generated construction calls and verify shapes in the core.
3. [x] Test sharing/order/hygiene, diagnostics, CPU/Metal results and an
   independent installed-package consumer. Delivery follows the shared CI gate.

## M19: Reusable compiled Metal sessions

1. [x] Add an owning C++ session for a fixed verified graph/signature, resident
   or optimized plan, kernel policy and device. Retain compiled libraries,
   pipelines, dispatch geometry and command queue across synchronous calls.
2. [x] Keep per-call input uploads, device buffer allocation and owning outputs.
   Validate all bindings before execution; preserve numerical/strict-work rules,
   host-only identities and explicit unavailable-device errors.
3. [x] Instrument actual library/pipeline/queue creation. Demonstrate nonzero
   creation counts and zero repeated-execution compilations, with baseline
   one-shot controls, changed inputs, rejection/recovery and owner lifetimes.
4. [x] Expose additive C ABI session handles/counters and typed OCaml
   Session.create/run/close, with synchronized close, GC fallback and independent
   results. Exercise the installed C/C++/OCaml consumer boundaries.
5. [x] Run full regression and strict Metal acceptance, document observations.
   Delivery requires a PR and merge after CI under the shared delivery gate.

The [session guide](../metal-sessions.md) specifies API usage, ownership and counter
semantics. Local Apple M1 acceptance passed all 76 CTest entries, 1,955 strict
source runs (zero skips/failures), the OCaml/PPX suite and independent consumers.
C++/C ABI/OCaml repeated-execution fixtures ran 160/64/160 calls with zero native
library, pipeline or queue creation; one-shot controls recorded nonzero creation.

## M20: Device buffer reuse and single-copy host boundary

1. [x] Retain a bounded, complete device buffer set per session. Warm calls
   allocate no buffers, results stay independent, native failure discards the
   set, and rejected bindings keep it.
2. [x] Encode consecutive compute steps in one serial encoder.
3. [x] Add a raw-bit session entry, additive C ABI result-signature and
   execute-into functions, and direct OCaml result storage.
4. [x] Add C++ and OCaml warm-session benchmarks and record measurements in the
   [session guide](../metal-sessions.md).

## Review, December 2026

The goal is an OCaml frontend with Metal execution, designed along the lines of
[CubeCL](https://github.com/tracel-ai/cubecl). Findings that order the next work:

- Execution time. The exact f32 product check multiplied two 64-bit
  significands per multiply-add, and matmul kept one output per thread. At
  1024x1024 the kernel is 35 ms of a 39 ms call. Large maps were the opposite:
  0.26 ms of GPU work in a 6.65 ms OCaml call, the rest being host copies and
  page faults (addressed by M20).
- Fusion. The map frontend has no grouping, so `(a+b)*(a-b)*(a+0.5)` runs as
  five dispatches and 0.9-1.0 ms of GPU time instead of about 0.2-0.3 ms.
- Tensor operations. Only add, subtract, multiply, matmul and sum exist: no
  division, negation, minimum/maximum, comparison/selection or elementary
  functions, no transpose/reshape, no rank above 2 and no mixed dtypes.
- OCaml syntax. The PPX has no division, unary minus on tensors, conditional or
  local function. There is no kernel-level language like `#[cube]`.
- Compared with CubeCL, there is no launch-time kernel selection (autotune),
  vectorized or SIMD-group kernel, cross-session memory pool or asynchronous
  execution.

## M21: Exact blocked matmul and kernel selection

1. [x] Add a register-blocked f32 matmul with bits identical to the k-order,
   separately rounded, signed-FTZ contract. Skip per-operation normalization
   only where operand exponents prove it redundant; otherwise recompute exactly.
2. [x] Add an `Auto` kernel policy that selects it, and make it the default of
   `TensorProgramRunOptions`, the C options initializer, OCaml and the CLI.
3. [x] Check it against the independent rational fixtures, the CPU JIT and the
   baseline kernel, including operands around the fast-path boundary.

See the [blocked matmul guide](../blocked-matmul.md).

## M22: Elementwise operations, OCaml syntax and grouped fusion

1. [x] Add division, minimum, maximum, comparison and selection with exactly
   specified results on CPU and Metal, through the builder, C ABI, source, CLI
   and OCaml.
2. [x] Add those operators, unary minus, `if`, `let ... and ...` and local
   functions to the PPX.
3. [x] Fuse maps as element graphs: grouping and sharing are preserved,
   producers need not be adjacent, and a kernel reads up to eight buffers.

See [elementwise operations](../elementwise-operations.md).

## Measured effect of M20-M22

Median of three alternating rounds against `7d3b289` on Apple M1, 21 warm session
calls per round, optimized backend. [Raw data](../benchmarks/m20-m22-m1.csv).
These are observations, not timing thresholds.

| Workload | OCaml call before | OCaml call after | GPU before | GPU after |
| --- | ---: | ---: | ---: | ---: |
| `matmul` 1024x1024 | 49.06 ms | 8.95 ms | 35.30 ms | 5.36 ms |
| `matmul` 512x512 | 10.00 ms | 1.89 ms | 4.43 ms | 1.00 ms |
| `a+b` 1024x1024 | 6.32 ms | 1.46 ms | 0.27 ms | 0.21 ms |
| `sum` 1024x1024 | 1.74 ms | 0.64 ms | 0.27 ms | 0.27 ms |
| `sum(matmul)` 2x3 by 3x4 | 0.19 ms | 0.21 ms | 0.01 ms | 0.01 ms |

Two C++ session workloads show fusion: `(a+b)*(a-b)*(a+0.5)` on 1024x1024 inputs
fell from 3.90 ms to 0.97 ms, and a 256-wide two-layer graph from 1.73 ms to
0.49 ms. Small graphs remain bound by about 0.2 ms of command submission.

## M23: Shapes, transposes and batched matmul

1. [x] Extend maps, sums and programs from rank 2 to rank 8 on every backend.
2. [x] Add transpose and reshape through the builder, C ABI, source, CLI, OCaml
   and PPX. Reshapes share storage, and fused maps read transposed inputs through
   strides instead of copies.
3. [x] Broadcast the leading axes of matmul, one dispatch per batch.

See [shapes and views](../shapes-and-views.md).

## M24: Elementary functions

1. [x] Add sqrt, exp, log and tanh under their own profile: documented maximum
   errors, and the same bits on the CPU and Metal.
2. [x] Expose them through the builder, C ABI, source, CLI, OCaml and PPX, and
   fuse them with other element operations.
3. [x] Check error bounds and equality for all 2^32 arguments on Apple M1.

See [elementary functions](../elementary-functions.md).

## M25: Compute kernels in OCaml

1. [x] Define a verified kernel form with thread indices, address spaces,
   barriers, atomics and SIMD-group operations, and total semantics.
2. [x] Execute it on Metal, and on an interpreter that reports data races with
   source lines and serves as the reference for further backends.
3. [x] Add `let%kernel` and `let%cube` with typed launches, unrolling and
   compile-time parameters, over a public OCaml module and the C ABI.
4. [x] Omit bounds checks where the index provably stays inside the array.

See [compute kernels](../kernels.md).

## M26: Device tensors and asynchronous execution

1. [x] Run sessions and kernels on one shared queue, in the order of the calls,
   without waiting for each of them.
2. [x] Launch sessions on device memory, shared with compute kernels, without
   copies between dependent programs.
3. [x] Report a device failure at every result that depends on it.
4. [x] Take device memory from one bounded pool of the process.
5. [x] Expose device tensors through typed OCaml, C++ and the C ABI.

See [device tensors](../device-tensors.md).

## M27: Measured kernel selection

1. [x] Select the fastest of several implementations by device time, for any
   kernel, and remember the choice by device and key, optionally in a file.
2. [x] Give the blocked matmul kernel several block sizes with identical bits.
3. [x] Let `Auto` choose the block size from the shape, and let sessions measure
   it on request.

See [measured selection](../autotune.md).

## M28: Shared commands

1. [x] Encode launches of sessions, kernels and copies into one command buffer
   while the device is busy, and submit at once while it is not.
2. [x] Bound each command by the measured time of its launches.
3. [x] Keep order, waiting, timing and failure reports exact across threads.

See [device tensors](../device-tensors.md#commands).

## M29: Fast matmul

1. [x] Add an opt-in kernel that uses the matrix instructions of Apple GPUs and
   may round differently from the CPU. The default stays bit-identical.
2. [x] Choose its blocks from the shape, and keep the exact kernels for vectors,
   small results and other devices.
3. [x] Test the error bound, exact integer results and special values.

See [fast matmul](../fast-matmul.md).

## M30: Vectors and half precision in kernels

1. [x] Add f16 and vectors of two or four numbers to the kernel form, with the
   same bits on the interpreter and Metal.
2. [x] Write them in OCaml: `f16x4 input`, `vec4`, `v.x`, `1.5h`, and views of
   buffers with another element type.
3. [x] Compare every f16 value, and random kernels over all types, between the
   backends; find and avoid the compiler errors that this showed.

See [compute kernels](../kernels.md#vectors-and-half-precision).

## M31: Movement, extrema and several results

1. [x] Add reductions by minimum and maximum, slices, concatenation, selection by
   index, ranges and explicit broadcasting, with the same bits on all backends.
2. [x] Let programs return several tensors, also into device memory, so that a
   session can update a state without host copies.
3. [x] Add OCaml functions over tensors with host parameters: `let%tensor`,
   `let%comptime` and shapes known while the graph is built.
4. [x] Generate text with a small Transformer written in OCaml, and compare it
   with independent loops.

See [movement and results](../movement-and-results.md).

## M32: Gradients

1. [x] Differentiate tensor programs in the graph, so that all backends compute
   gradients with the same bits, and gradients have gradients.
2. [x] Compare them with exact directional derivatives of random graphs over all
   operations.
3. [x] Write `grad loss (w, b)` in OCaml, and train the Transformer example with
   Adam on the device.

See [gradients](../gradients.md).

## M33: Faster training

1. [x] Fuse larger maps, and compute shared values again where that moves fewer
   elements.
2. [x] Give reductions as many threads as they can use, with the same tree and bits.
3. [x] Let `matmul` read transposed operands in place.
4. [x] Add `scatter_add`, the reverse of `gather`, and use it for gradients.
5. [x] Run steps that do not depend on each other at the same time.
6. [x] Keep the compiled kernels of the CPU backend.

See [the cost of a training step](../gradients.md#cost).

## M34: Verification of kernels

1. [x] Prove for all inputs, sizes and schedules that a kernel has no data races
   and no outer indices, or give a launch on which the interpreter reports one.
2. [x] Let kernels state what a launch must meet with `requires`, which proofs use
   and launches check.
3. [x] Check the verifier with random kernels against the interpreter, and with
   deliberate errors in itself.

See [kernel verification](../kernel-verification.md).

## M34: Several element types

1. [x] Add f16 and conversions to tensor programs, and let inputs, constants and
   results have types of their own, with i32 indices in f32 and f16 programs.
2. [x] Define the rounding: an f16 operation is the f32 operation, rounded once. The
   CPU and Metal agree in every bit.
3. [x] Expose them through the graph, text syntax, CLI, C ABI, OCaml, PPX, gradients
   and device tensors.
4. [x] Read f16 weights in place in f32 matmuls, and measure the effect.

See [element types](../element-types.md).

## M35: Model files and GPT-2

1. [x] Read and write safetensors files from OCaml, without trusting them.
2. [x] Save the state of training and resume it with the same bits.
3. [x] Generate text with the published weights of GPT-2 small, in f32 and f16, with its
   tokens.
4. [x] Compare scores and text with independent loops in double precision.

See [model files](../model-files.md).

## M36: Fewer dispatches

1. [x] Let reductions compute the maps that they read.
2. [x] Compute several results that read common buffers in one dispatch.
3. [x] Keep all bits, and measure the gain: 5 % of a training step with `Fast`.

See [fusion](../elementwise-operations.md#fusion).

## M37: Version 0.3.0

1. [x] Describe the first tagged version in the [changelog](../../CHANGELOG.md), and
   publish it on GitHub.

## M38: Faster products with f16 weights

1. [x] Load vectors in the exact matmul, and let the threads of a group share the test for
   tiny numbers, which f16 operands do not need. All bits stay the same.
2. [x] Read weights that exceed the caches fewer times, with taller blocks in the exact and
   the fast kernel.
3. [x] Measure f32 x f16 products: 0.57 to 0.65 of the time before M38 for matrices with
   `Auto`, and 0.75 of the time for f32 weights.

See [blocked matmul](../blocked-matmul.md#loading-and-testing-m38) and [element
types](../element-types.md#measurements).

## M39: Packages

1. [x] Link the parts of LLVM and MLIR in use into `libsconeml`, and export only the C ABI.
2. [x] Package the library, the tool and the OCaml binding for Apple silicon. opam installs
   them from one address.
3. [x] Check the archive without Homebrew, LLVM and the checkout.
4. [x] Release version 0.4.0 with this package.

See [installing](../install.md).

## M40: Linux

1. [x] Build and test on Ubuntu 24.04 for x86-64 and arm64: the CPU backend, the interpreter
   and verifier of kernels, the C library, the command line tool and the OCaml binding.
2. [x] Run these tests for every pull request, beside those on macOS.
3. [x] Run the tests with the address, leak and undefined-behavior sanitizers.

See [building on Linux](../tensor-program-cli.md#linux) and [sanitizers](../testing.md#sanitizers).

## M41: Releases by tag

1. [x] Keep the version in one state with `tools/version.py`, checked by CTest, and derive the
   text of a release from the changelog.
2. [x] Build, check and publish the package on GitHub when a tag is pushed, after the Linux
   tests of the same commit.
3. [x] Build and check the package for pull requests that touch it.

See [releasing](../releasing.md).

## M42: Verified reductions

1. [x] Write the built-in reductions as kernels, and derive their Metal source from these.
2. [x] Prove for all of them, and for all sizes, that they have no data race and no index
   outside a buffer. Check each launch against the conditions of the proofs.
3. [x] Teach the verifier the ranges of loop counters and more about quotients, and give
   shaders only the helpers that they use.
4. [x] Keep all bits and the speed; f16 reductions of long rows take 0.8 of the time.

See [built-in reductions](../kernel-verification.md#built-in-reductions).

## M43: Verified matmuls

1. [x] Write the blocked, the tiled and the baseline matmul as kernels, and derive their
   Metal source from these.
2. [x] Let kernels load neighbours of an array of numbers as a vector, and compare and
   select vectors by component.
3. [x] Prove for all sizes that the matmuls have no data race and no index outside a
   buffer. Check each launch against the conditions of the proofs.
4. [x] Keep all bits, with the sizes as constants of the Metal source. Most products take
   [0.8 to 1.1 of the time](../blocked-matmul.md#as-a-verified-kernel-m43); 2048x2048x2048
   takes 1.23.

See [built-in matmuls](../kernel-verification.md#built-in-matmuls). `Fast` remains outside,
since the kernel form has no matrix instructions.

## M44: Verified maps

1. [x] Write elementwise maps, also joined and fused ones, and all movements as kernels, and
   derive their Metal source from these.
2. [x] Prove for all sizes that they have no data race and no index outside a buffer. Check
   each launch against the conditions of the proofs.
3. [x] Keep all bits. GPU times are 0.8 to 1.0 of what they were: `gelu` takes 0.80,
   `scatter_add` 0.85 to 0.95 and most others the same. The test for tiny products needs no
   64-bit numbers any more, by which the CPU gains up to 17 %.

See [built-in maps](../kernel-verification.md#built-in-maps). All shaders of tensor programs but
those of `Fast` now come from proven kernels.

## M45: Step times

1. [x] Measure the device time of each step of a session, in one command so that the clock of
   the device stays as in an ordinary run, or in separate commands where the device records no
   times between steps.
2. [x] Label the nodes of a graph, in OCaml with the source position of each operation, and
   carry the labels through fusion and gradients.
3. [x] Offer the times in C++, C, OCaml with a table by source line, and on the command line.
   Ordinary runs are as fast as before.

See [step times](../step-times.md).

## M46: Documentation

1. [x] Write a [tutorial](../tutorial.md) from the first expression to a trained network and a
   verified kernel, and an [index](../README.md) of all guides.
2. [x] Run the OCaml examples in the documents as tests, with the output that the documents
   show. Check all links between documents.
3. [x] Move the records of the early milestones to a [history](README.md), and describe in the
   guides what holds today.

See [testing](../testing.md#documents).

## M47: Self-test

1. [x] Let the command line tool check the machine that it runs on, with fixed programs and
   digests of their results: all backends, all exact matmul kernels, sessions, compute
   kernels, the error of `Fast` and step times.
2. [x] Show that it finds errors: sixteen deliberate mistakes in the Metal source, such as
   missing barriers, contracted or approximate arithmetic and tiny numbers that are kept.
   Six of them went unnoticed until inputs for them were added. Another last bit in a
   coefficient of `exp`, which the CPU shares, still does, since it changes no result here.

See [self-test](../self-test.md).

## M48: Undefined reads and endless loops

1. [x] Prove that no thread reads shared memory that nobody has written. The verifier guesses
   the thread and iteration that wrote an element, by inverting the index of the write, and the
   solver checks the guess.
2. [x] Prove that loops end, by a number that gets smaller in each iteration. Let the
   interpreter recognize a loop that returns to an earlier state, so that a refutation is a fact.
3. [x] Prove both for the kernels behind tensor programs, and check the verifier with 1400 random
   kernels and ten deliberate errors. Two of these change nothing, and two showed gaps in the
   tests, which are closed.
4. [x] Two older weaknesses came up: a race could have been taken for another question with the
   same formula, and races behind a barrier that only some launches pass were not refuted.

See [verification](../kernel-verification.md).

## M49: Checking kernels on the command line

1. [x] Give every error of the parser, the verifier and the interpreter a code and places instead
   of only a text. A data race names both accesses.
2. [x] Print all answers of `sconeml check` as JSON, with a status that separates a rejected
   kernel from a missing solver.
3. [x] Describe a failing launch completely, with the contents of buffers, and run it again with
   `--launch`. The tests do this for every kind of error.

See [checking kernels](../kernel-check.md).

## M50: Kernels that compute a tensor program

1. [x] Let the interpreter run a kernel on symbols instead of numbers, with both branches of a
   condition that depends on a buffer. Runs of random kernels on numbers agree with it.
2. [x] Define all operations of tensor programs on these symbols, apart from the backends, and
   compare the definition with the CPU on random programs.
3. [x] Decide whether two results are the same: by rules that keep every bit on devices that flush
   subnormal numbers and on those that do not, by z3, or by an input that shows the difference and
   that the interpreter and the CPU confirm.
4. [x] Prove the built-in matmuls, reductions and maps at selected sizes. Change them at random and
   let no wrong one pass.
5. [x] Read specifications with `sconeml check --spec`: a program, the form of a launch and the
   sizes.

A first version of the rules held for devices that flush, or for those that do not, but not for
both: `-(-x)` is not `x` if the device flushes `x`. Tests on random expressions found this. See
[kernels and tensor programs](../kernel-equality.md).

## M51: Kernels that nobody reads

1. [x] State the sizes that a kernel must support, and prove that it accepts them all or name the
   least one that it rejects.
2. [x] Prove results also at sizes that depend on the text of the kernel, and next to the numbers
   in it.
3. [x] Change an accepted kernel in small ways, and call the specification weak if it accepts a
   change that is wrong elsewhere.
4. [x] Hold a specification in place by its digest, and let every answer be a certificate that
   others can prove again.

The tests are attempts to cheat: kernels that exclude sizes, that are right only for the sizes of
the specification or for some contents, that do nothing, and specifications and certificates that
were changed. One attempt worked at first: more sizes in a false certificate made a weak
specification look strong. See [kernels by someone else](../kernel-check.md#kernels-by-someone-else).

## M52: Results for all sizes

1. [x] Let loops state an `invariant`, also about what a reduction of the specification gives after
   some of its terms.
2. [x] Prove each write and that every element is written, for symbolic sizes, from invariants that
   the solver checks.
3. [x] Demand it with `"general": true` in a specification, and say which invariant or write is open.
4. [x] Let no kernel pass that is wrong for a few sizes, and no false invariant.

The matmul of the examples is proven for all sizes up to 4096 in about a second. A review of the
first version found four ways to prove a wrong kernel: atomic operations on an output did not count
as writes, an index in an invariant was taken as proven, facts about threads that do not exist
counted, and a number in the program could depend on the size. Each has a test now. See [all
sizes](../kernel-equality.md#all-sizes).

## M53: Kernels by agents

1. [x] Write 20 specifications, each with a kernel that shows that it can be met.
2. [x] Let any command work on them without people, away from the solutions, and note its checks.
3. [x] Compare accepted kernels with results that SconeML does not compute, on the interpreter and
   the GPU, and show that this comparison notices errors.
4. [x] Let an agent do all tasks, and publish what happened.

Claude Opus 5.6 solved all 20 tasks, 19 of them with one or two checks, and no accepted kernel is
wrong. In the other task the prover did not accept a kernel in which 45 launches found no error, and
its message did not say what it could not show. See [the results](../agents.md#results).
