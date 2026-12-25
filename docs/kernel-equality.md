# Kernels that compute a tensor program

The four [properties](kernel-verification.md) say that a kernel does nothing undefined, not that
its results are right. A kernel that writes nothing has all of them. For the results there is a
second proof: a launch leaves in the output buffers, bit for bit, what a
[tensor program](tensor-programs.md) defines, whatever the input buffers contain. It holds for the
sizes that were asked for, not for others.

[`sconeml check --spec`](kernel-check.md#specifications) asks for it on the command line.

## How it works

The interpreter runs the kernel once, but with symbols instead of numbers: `x[3]` stays `x[3]`,
and an addition gives the sum of two symbols. Where a condition depends on the contents of a
buffer, both branches run, and each variable becomes a choice between two values. The
definition of the tensor program is evaluated on the same symbols. Then the two are compared:

1. Equal expressions are equal values. They are stored once, so that a comparison takes no time.
   Rules bring them into one form, for example for the [treatment of tiny
   numbers](f32-execution.md), which kernels write with integer operations. Integers may be added
   in any order, floating-point numbers may not.
2. What still differs goes to the solver z3, if it is small.
3. If z3 finds no proof, both expressions are evaluated on many inputs. An input that tells them
   apart is made simpler and run by the interpreter and by the CPU backend. Only if these two
   disagree, the kernel is refuted.

Thus a wrong answer of the search cannot refute a kernel, and a refutation is always a launch
that anyone can run. If nothing is found, the answer is `unproven`, with both expressions.

A matmul of 100x100x100 takes 2 seconds and 0.6 GB, one of 64x64x64 less than half a second. The
limit is ten million different values in one launch.

## What a proof assumes

- An operation gives equal results for equal operands, and `+` and `*` are commutative. Nothing
  else is assumed of f32 and f16: a device may flush subnormal numbers or not, and its `exp` may
  be any function, but the same one for the program and the kernel.
- Operations on constants are carried out at once, with the result that is defined for all
  devices. If a subnormal number takes part, this is left to the device.
- All NaNs count as the same number.
- The kernel has no data race and no undefined read. The proof follows one schedule, and these two
  properties say that all others give the same. `sconeml check` accepts a kernel only with all
  proofs.
- All threads of a launch see one lane count, a power of two up to 128. If loops depend on it,
  each is proven. What `lane`, `subgroup_id` and operations on subgroups give is unknown, and so
  is the old number that an atomic operation returns.

The contents of buffers may not decide which element is used or how often a loop runs. Then the
answer is `unproven` or a refutation, and the program may not do it either, as `gather` with
indices from an input does.

## Tiny numbers

Tensor programs define results that do not depend on the device: they replace each f32 number
below 2^-126 by zero, and each result whose exact value is below it. A plain `(mul a b)` leaves
this to the device, so it does not have the same bits on all of them, and is refuted by a
subnormal number.

A specification can leave this aside. Then the kernel is proven equal for all inputs for which no
input, no result and no exact product is such a number except zero. The message of a refutation
says when this is the only difference.

## Built-in kernels

The tests prove these kernels of tensor programs at selected sizes:

| Kernels | Sizes | Tiny numbers |
| --- | --- | --- |
| matmul `Baseline` and `Tiled16`, for f32 and f16 | 1x1x1 to 17x33x9 and 4x40x18, also with batches | exact |
| matmul `Blocked` of two f16 matrices | the same | exact |
| matmul `Blocked` with an f32 matrix | the same | left aside |
| sums, least and greatest elements, along each axis | 1 to 256 elements; sums also 257 and 600, by several dispatches | exact |
| elementwise maps, casts, slices, `broadcast` and `concat` | one of each operation and type | exact |

`Blocked` [omits the treatment of tiny numbers](blocked-matmul.md#omitting-normalization-without-changing-results)
where it finds that there are none. This is right, but the argument is about the size of numbers,
which no rule knows. `Fast` has no kernel in the text form. `gather` and `scatter_add` read their
indices from a buffer.

## How the prover is tested

A prover that is wrong would be worse than none. `equality_contracts` and two other tests compare
it with ways to compute the same that share no code with it:

- random expressions, step by step on numbers, with and without flushing, against the rules;
- random kernels, run on numbers, against the run on symbols;
- random tensor programs on the CPU backend against their definition on symbols;
- the built-in kernels with a random change: whatever is still proven must give the right elements
  on 60 random inputs, and each refutation must show its difference in another run.

In none of 2000 changed kernels a wrong one was proven; 1357 were refuted and 130 stayed open,
nearly all because the change has no effect that the rules know.
