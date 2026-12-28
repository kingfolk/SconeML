# Kernels that compute a tensor program

The five [properties](kernel-verification.md) say that a kernel does nothing undefined, not that
its results are right. A kernel that writes nothing has all of them. For the results there is a
second proof: a launch leaves in the output buffers, bit for bit, what a
[tensor program](tensor-programs.md) defines, whatever the input buffers contain. It holds for the
sizes that were asked for, not for others. A third one is about [all sizes](#all-sizes), but
covers fewer programs.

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
2. What still differs is compared in small steps by the solver z3. Parts of both expressions that
   agree on some inputs are proven equal, the smallest ones first, and count as one value from
   then on. For the greatest or least number of a row, z3 proves that each step of the kernel gives
   that of two numbers, however the step is written, and the rest follows by induction. What is left
   goes to z3 as a whole, if it is small.
3. If z3 finds no proof, both expressions are evaluated on many inputs. An input that tells them
   apart is made simpler and run by the interpreter and by the CPU backend. Only if these two
   disagree, the kernel is refuted.

Thus a wrong answer of the search cannot refute a kernel, and a refutation is always a launch
that anyone can run. If nothing is found, the answer is `unproven`, with the smallest parts that
are [not shown to be equal](kernel-check.md#results-that-are-not-proven).

A matmul of 100x100x100 takes 2 seconds and 0.6 GB, one of 64x64x64 less than half a second. The
limit is ten million different values in one launch, and twenty million iterations of all threads.

## What a proof assumes

- An operation gives equal results for equal operands, and `+` and `*` are commutative. An f16
  number as f32 is the same number. Nothing else is assumed of f32 and f16: a device may flush subnormal numbers or not, and its `exp` may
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

## All sizes

If a specification has [`"general": true`](kernel-check.md#results-for-all-sizes), the kernel is
also proven for all sizes that it must support. Here nothing runs. One thread, with symbols for its
position and for the sizes, stands for all, and one arbitrary iteration for all iterations of a
loop. z3 has to show that

1. each write to an output stores the element that the program defines there,
2. each element has a thread, and iterations of `for` loops, that write it.

What a loop leaves in variables is known only from its invariants, which stand at the beginning of
its body. z3 shows that each holds when the loop begins and, if it holds before an iteration, also
after it. For a `for` loop this includes the value of the counter after the last one.

```text
(for i (mul blocks (u32 4)) (sub n (u32 1))
  (invariant (eq sum (partial i32 y () i)))
  (set sum (add sum (load x i))))
```

`(partial T OUTPUT (COORDINATE...) COUNT)` exists only in invariants. It is what the reduction in
the program gives for this element of an output after its first COUNT terms: i32 for i32 programs,
and f32 for matmuls, also of f16 matrices. The result must have exactly one reduction. `eq` on f32
numbers does not mean equal bits: NaN differs from itself, and -0 equals 0. So compare `(bits u32
...)`. `min` and `max` of f32 and f16 programs are `minimum` and `maximum` in kernels, whose own `min`
and `max` treat -0 and NaN differently.

| Covered | Not covered |
| --- | --- |
| elementwise operations, casts, `transpose`, constants, `range` of a constant | `reshape`, `broadcast`, `slice`, `concat`, `gather`, `scatter_add` |
| `matmul`; `sum`, `min` and `max` of i32 along one axis, or of a vector | those reductions of f32 and f16 |
| buffers with numbers of the types in the program | vectors, or numbers read as another type |
| results that a thread computes from inputs | values from shared arrays, subgroups and atomic operations |
| programs in which only extents depend on sizes | `{n}` in the text of the program |

For pure f32 programs, `"tiny": "exact"` (the default) covers inputs, constants, transpose,
addition, subtraction, multiplication and matmul. See the [kernel](../examples/kernels/matmul-exact.kernel)
and [specification](../examples/kernels/matmul-exact.spec.json). Operands and tiny products
retain their sign on flushing. The accumulator starts at +0 and tiny sums become +0.
The low word of the significand product distinguishes a result rounded up to the least
normal from one already at or above it. Multiplication and addition stay separate.
Other f32 operations and mixed programs with f32 still need `"tiny": "ignored"` for
the general prover, or it returns `unproven`. Such a relaxation excludes cases from
the guarantee. It supplies no numerical error bound and is unavailable for strict execution.

The general proof relies on the safety and launch proofs. An index is understood if it is a
sum of multiples of the strides, as `row * n + column`. Operations on f32 and f16 are unknown
functions, so that a kernel must use the same ones as the program, in the same order.

In [OCaml kernels](kernels.md), write `invariant` before the first statement of an ascending
`for` or `while` body. For example, a row sum uses the following loop.

```text
for k = 0 to n - 1 do
  invariant (!total = partial_i32 out [|row|] k);
  total := !total + x.(row*n+k)
done
```

Use `[||]` for a scalar output. For a floating-point dot product compare the
accumulator bits with `bits_u32 (partial_f32 c [|row; column|] k)`.
Prefix expressions are proof annotations and cannot perform stores or atomics.
The general result proof checks the induction step. Running or proving only
memory safety does not establish an invariant.

## Parallel order and approximation

[Lean lemmas](../proof/Scone/Parallel.lean) establish the adjacent-pair tree
of shared-memory rounds separated by barriers, distinct pairs per round, the
16×16 shared tile address and preservation of fold order across partial tiles.
They work for an arbitrary binary operation, including rounding after every
step. The low-word lemma assumes a product near a normal boundary.
These are algorithmic lemmas. They do not identify an arbitrary emitted
shader with the model or implement IEEE arithmetic in Lean.
The access proofs and result checks below apply to generated kernels.

The optional [Fast contract](fast-matmul.md#what-changes) compares each
finite dot product against its mathematical value, with an absolute bound
of `(K+1) * 2^-24 * sum(abs(a_i*b_i))` in the stated domain.
It is tested on device and excluded from exact verification.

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

`general_equality_contracts` tests the proof for all sizes with kernels that are wrong at a few
sizes only, with false or useless invariants, and with random changes of both. Whatever is still
proven must be right at all sizes that the test tries.
