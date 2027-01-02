# What SconeML guarantees

There are three ways to run something, and each promises something else. The first one is
tested. The other two are proven, and rely on different tools.

| | Ordinary programs | Kernels with a proof | Checked plans |
| --- | --- | --- | --- |
| Written as | `[%scone ...]`, `let%tensor` | `let%kernel`, or the text form | `[%verified ...]` |
| Run by | `execute`, sessions, C, the command line | `Compute.compile_verified`, `compile_specified`, `sconeml check` | `Verified.compile_source`, `Verified.compile_placed`, `Verified.compile_automatic` |
| Promise | the [defined bits](tensor-programs.md), on the CPU and on Metal | nothing undefined happens; with a specification, also the bits of a tensor program | the value of the text of the program, or no result |
| Shown by | tests against independent references | the prover of SconeML with z3 | proofs in Lean about the plan that runs |
| For | the programs that were tested | all launches that meet the requirements; results at the given sizes, or at all sizes for some kernels | all inputs of the declared shapes |
| Takes for granted | the compiler, the device | the prover, z3, the compiler from the kernel to Metal, the device | [the assumptions of the proof](trusted-base.md#the-assumptions), each with a test |
| Accepts | everything | everything in the kernel language, but not everything can be proven | [a small language](verified-plans.md#programs) of i32 or f32, with [conversions to f16](verified-plans.md#conversions-to-f16) |

## Ordinary programs

Every operation has a defined result, including the rounding of [f32](f32-execution.md#numerical-contract-f32-ftz)
and [f16](element-types.md#numerical-rules), so the CPU and all exact kernels on Metal give the
same bits. All NaNs count as the same number. The kernel [`Fast`](fast-matmul.md) is the exception. It
rounds in another way and has to be chosen by name.

Thousands of comparisons with references that share no code with SconeML support this, and the
kernels behind sums, maps and matmuls are [proven to do nothing undefined](kernel-verification.md#built-in-reductions).
There is no proof that the compiler translates each program correctly.

## Kernels with a proof

`Compute.verify` proves [five properties](kernel-verification.md): no race, no index outside of an
array, no undefined read, no read from an absent thread and no endless loop. This says nothing
about the results. A [specification](kernel-equality.md) adds them: the kernel leaves the bits of a
tensor program in its output. This proof is about the kernel text. The way from there to the
Metal program is tested, not proven.

An answer `Unproven` means that no proof was found, not that the kernel is wrong. `Refuted` comes
with a launch that shows the error.

## Checked plans

A separate program, built from Lean, accepts or rejects each plan before it runs, and the record of
each run before its result is returned. If it accepts both, the result is the value of
the program text, also if this has a [gradient](verified-plans.md#gradients). The [statement](trusted-base.md#the-statement) and the
[assumptions](trusted-base.md#the-assumptions) are written down in one place. For f32 the proof says which
bits the result has. The host proof assumes the rules of 64-bit arithmetic and conversions.
On the GPU the proof assumes the f32 rules for a single `+`, `-` or `*`.

If something goes wrong, there is an exception and no result. A plan can be slower than a session, and it
is rejected if the program needs something that the small language does not have.
`Verified.require_proofs ()` [stops a process](trusted-base.md#running-nothing-else) from running
anything without such a proof.

## What none of them covers

- How far an f32 result is from the exact one. The errors of single functions
  [have bounds](elementary-functions.md), a whole program has none.
- Whether a network was trained well, or whether a program is the one that you wanted.
- How long a run takes, or that a device answers at all.
- Errors of the operating system, the driver or the hardware. The [self-test](self-test.md)
  finds some of them.
