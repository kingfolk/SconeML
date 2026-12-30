# Kernel verification

A test runs a compute kernel on one input and one schedule. `Scone.Compute.verify`
answers five questions for all of them at once:

- **races**: can two threads touch the same element of a shared array or a buffer
  without a barrier between them, where one of them writes? The result would
  depend on the schedule. Two atomic operations do not race.
- **bounds**: can an index lie outside its array? If not, `~checked:false`, which
  removes the bounds checks, behaves the same.
- **reads**: can a thread read an element of a shared array that no thread of its group has
  written? Shared arrays start undefined, so the result could be anything.
- **lanes**: can a broadcast or shuffle read from a thread that does not participate?
- **loops**: can a loop run forever?

```ocaml
let%kernel scale (x : f32 input) (y : f32 output) (a : f32) =
  requires (group_count.y = 1 && group_count.z = 1);
  requires (global_count.x <= Array.length x && global_count.x <= Array.length y);
  let i = global_id.x in
  y.(i) <- a * x.(i)

let kernel = Scone.Compute.compile ~group:(64,1,1) scale
let { Scone.Compute.races; bounds; reads; loops; lanes } = Scone.Compute.verify kernel
```

Each answer is one of three:

| Answer | Meaning |
| --- | --- |
| `Proven` | No launch that meets the requirements has the error. |
| `Refuted text` | The interpreter ran a launch that has it. The text names the line, the thread, the element and the sizes. |
| `Unproven text` | Neither was found. The text names the accesses in question. |

`Scone.Compute.proven` tells whether all answers are `Proven`, as they are here. Without the second requirement `bounds` is refuted by a
launch with short buffers. Without the first one `races` is refuted, because two
rows of groups write the same elements:

```text
kernel scale scale.ml:4:3: thread (0,0,0) of group (0,1,0): data race on y[0] with the write at scale.ml:4:3; groups (1,2,1), Array.length x = 4096, Array.length y = 96
```

The tiled matmul of the tests has a race that is hard to find by testing. If the
launch is at most `columns` wide, `row * columns + column` still wraps for huge
sizes, and two rows meet in one element: `verify` reports it with `columns =
2576980377`. The requirement `global_count.y * columns <= Array.length c`
excludes that, and then all answers are `Proven`.

## Proof-gated execution

Use `Compute.compile_verified` for an abstract safety handle. For a result
contract use `Compute.compile_specified ~spec` with the JSON text of a
[specification](kernel-check.md#specifications). These handles have different
phantom types. Both use `Compute.launch_verified` and `Compute.close_verified`.
The ordinary compiler and launches remain available for development.

Creation requires every safety proof before compiling a pipeline without
index checks. Unknown answers, missing solvers and failed proofs raise an
error. A specification must keep tiny numbers exact. Every explicit case,
and any requested support and general proof, must pass. Only explicit cases
are admitted at execution, even with a general proof. Buffer byte lengths,
parameter bits and group counts must match **one complete case**. The
compiled program fixes the group size, subgroup contract and backend. Aliasing
and launch requirements are always rechecked. No automatic tuning or fallback
occurs. An external tuner must use verified handles for every trial.

C callers use `sconeml_kernel_create_verified` and
`sconeml_kernel_launch_verified`. Passing 1 for `require_results` excludes
safety-only handles. Neither ordinary creation nor a later diagnostic query
grants a proof. The ordinary launch function also enforces any case restriction.
Use the normal release function.

## Requirements

`requires condition` states what every launch must meet. It is part of the
kernel: proofs may use it, and each launch on either backend is checked against it
before it starts:

```text
kernel scale scale.ml:3:3: the launch does not meet the requirement (global_count.x <= Array.length x) && (global_count.x <= Array.length y): global_count.x = 128, Array.length x = 100, Array.length y = 128
```

A condition consists of integer parameters, `Array.length`, `group_count`,
`global_count` (the threads per axis), literals, comparisons, `&& || not` and
`+ - * / mod min max abs`. **Its arithmetic is exact**: products do not wrap and
differences may be negative, unlike in the rest of the kernel. A launch without
groups does nothing and needs no requirement.

## How it works

### Races and bounds

Only two threads take part in a race, so the verifier follows two arbitrary ones
through the kernel. The compiler already ensures that all threads of a group pass
the same barriers. Three cases cover all pairs of accesses that nothing orders:

| Case | Arrays | Threads | Ordered by |
| --- | --- | --- | --- |
| Shared | shared arrays | of one group | any barrier |
| Device | buffers | of one group | `storage_barrier` |
| Foreign | buffers | of different groups | nothing |

A loop is summarized by one arbitrary iteration, before which everything that the
loop assigns is unknown. If barriers cut the loop, both threads are in the same
iteration, or the end of one iteration meets the beginning of a later one.
Otherwise the threads are in unrelated iterations. A variable that starts as a
constant and that the loop computes from itself and constants, like the stride of
a tree reduction, keeps the set of values that it can take.

Each pair of accesses becomes a formula that says: both threads get there, and
their indices are equal and inside the array. The program [z3](https://github.com/Z3Prover/z3)
decides it in two steps:

1. With exact integers, in which 32-bit wrapping is explicit and products of two
   unknowns are replaced by facts about them. Most proofs end here, in
   milliseconds and for all sizes.
2. With 32-bit words. This finds the remaining proofs and proposes launches that
   fail, small ones first.

A proposed launch counts only if the interpreter of the `CPU` backend reports the
error on it, so `Refuted` is never a false alarm.

### Undefined reads

A read of a shared array needs an earlier write of the same element: by the thread itself,
or by any thread of the group if a barrier lies between them. The verifier guesses which
thread, and which iteration of a loop that has ended, wrote the element, and z3 checks the
guess. It finds the writer if

- the index is a sum of multiples of thread positions and loop counters, such as
  `local_id.y * 16 + local_id.x`, `63 - local_index` or `local_index * 4 + i`,
- threads rotate or exchange elements, as in `(local_index + 1) mod 64` or `local_index lxor 1`,
- the first lane of each subgroup writes, if the kernel requires a subgroup size that divides
  the group, and otherwise if the element is that of the first subgroup.

Several writes can define an array together, for example in the branches of an `if`.

### Endless loops

`for` always ends. A `while` loop ends if some number gets smaller from each test of its
condition to the next. The verifier tries the distances between what the condition compares,
such as `n - i`, their sum, and the variables that the loop changes. So `i := i + 1` ends for
every `n`, but `i := i + 4` needs a requirement such as `n <= 0xfffffffc`: otherwise `i` can
wrap and miss `n`. A loop is refuted if the interpreter sees it return to an earlier state.

### Active lanes

A shuffle or broadcast can read its own lane. For other source lanes the
verifier requires a declared subgroup width that divides the group size,
a source below that width, and uniform control flow as for barriers.
Otherwise the solver must exclude the access or it stays open. Only an
interpreter replay can refute the property.

## Limits

- What a kernel reads from memory that it writes is unknown to the verifier, as
  are the results of atomic and subgroup operations and of floating-point
  arithmetic. An index that depends on them is usually `Unproven`. A condition
  such as `if i < Array.length y` makes its bounds provable.
- The writes of an iteration of a `while` loop, or of an earlier iteration of any loop
  that is still running, do not count for `reads`.
- Invariants over loops other than the one above are not found. Copy the fact into
  a condition, or index by loop counters.
- A query stops after `~timeout` seconds of real time, 5 by default, so a busy
  computer may prove less. The linear pass
  reserves half of this budget to retry inconclusive queries with Z3’s
  default arithmetic engine. Only an `unsat` answer proves that the
  violation is impossible. The exact pass leaves unresolved
  obligations `Unproven` after five times the query limit.

A proof assumes that the device and the Metal compiler run the kernel as its text
says, that equal floating-point operations on equal operands give equal results,
that the verifier and z3 are correct, and, without bounds checks, that `bounds` is
proven too. It says nothing about numerical results.

## Built-in reductions

The sums, minima and maxima of tensor programs are kernels in the same form, without
bounds checks. Users cannot call `verify` on them, but the tests do, for all of them, and
all five answers must be `Proven`:

- A reduction takes one of 7071 kernels, whatever its shape: by element type, reduction,
  position of the axis, number of threads and, for short rows, their length. A test
  exports many shapes and checks that they use exactly these kernels.
- What a kernel adds does not matter for races and bounds. The test reduces each kernel to
  its outline: its launch conditions, accesses with their indices, and the conditions,
  loops and barriers around them. 784 outlines remain, and `verify` proves each for all
  sizes, in 0.2 seconds on average.
- `requires` states what the proofs need, such as `rows * length <= Array.length input`.
  Each launch is checked against it when the program is compiled.

The proofs cover the reduction. If a [fused](elementwise-operations.md#fusion) map computes
its input, they show that the reduction asks only for elements that exist. For each of
these the map reads what its own thread would read, which the proofs of the next section
cover.

## Built-in maps

Elementwise operations, transposes, `broadcast`, `slice`, `concatenate`, `gather` and
`scatter_add` are kernels in this form too, with one thread per element. The tests prove
them for all sizes:

- A map can compute anything, for up to 24 buffers and several results at once. But its
  thread `i` writes only element `i` of each result, and each of its loads has its own
  parameters and its own condition in `requires`. So one proof per kind of load is enough.
- The index of a load is a sum of up to 8 terms `i / divisor % extent * stride` and an
  offset. What remains are 355 kinds of access: by the number of terms, by which of the
  divisions, remainders and factors are needed, and by whether there is an offset. A test
  checks for 1000 random kernels, of up to four maps each, that all of their accesses are
  among these.
- The other movements choose elements by data or by the operand, and are 327 kernels: by the
  types, by the number of operands and, for `scatter_add`, by the length of the inner axes
  up to 32. The proofs hold for whatever the indices say.
- `requires` states that the last element that a load can reach lies in its buffer. Each
  launch is checked against this when the program is compiled. As for matmuls, the Metal
  source has the sizes as constants.

All proofs together take about 40 seconds of one processor.

## Built-in matmuls

The kernels `Blocked`, `Tiled16` and `Baseline` of `matmul` are in this form too, so all
matmuls that `Auto` and `Measured` run are. The tests prove them for all sizes:

- Extents and strides are parameters. What remains are 177184 kernels: by the types of
  operands and result, by which elements of an operand are neighbours in memory, by the
  number of outputs per thread, by who tests the terms of a [chunk](blocked-matmul.md), and
  by how the batches of an operand broadcast.
- A race concerns one array, and an outer index one access. So the test reduces each kernel
  to one outline per array, with the accesses to that array only. It drops the computation
  and every condition on data, that is, the outline may access more than the kernel does.
  897 outlines remain. The tests require `verify` to prove every outline.
- `requires` states that the last element of each operand lies in its buffer, that the
  matrices of the result do too, and that no group lies behind the result. Each launch is
  checked against this when the program is compiled.
- The Metal source of a launch has its sizes as constants, from which the Metal compiler
  makes faster code. The proofs hold for every value of them.

The enumeration includes up to six terms per operand for batch indexing,
including transposed and alternating broadcast axes. It excludes `Fast`,
which uses Apple GPU matrix instructions outside the kernel language.
[Result equality](kernel-equality.md#built-in-kernels) is checked separately at selected sizes.

## Use from C and C++

`sconeml_kernel_verify_properties` returns the answers and their texts, and
`sconeml_kernel_verify` only those about races and bounds; see the
[C ABI](c-api.md). `sconeml check` [prints them](kernel-check.md) as JSON, with codes, places and
launches. In C++, `verifyKernel` is declared in
`src/kernel/KernelVerifier.h`. In the [text form](kernels.md#text-form-and-c-abi) a
requirement is `(requires E)` among the parameters.

z3 is needed only by these calls: install it with `brew install z3`, or name the
program in the variable `SCONEML_Z3`. Nothing is linked against it.

## Tests

`kernel_verify_contracts` has three parts, which CTest runs side by side:

- `known`: kernels whose answers are known, among them tree reductions, tiled
  matmul, missing and wrong barriers, races across iterations, subgroups, atomics,
  indices that wrap, arrays that are only partly written, and loops that may not end.
- `requirements`: exact arithmetic, diagnostics and launches that break them.
- `fuzz COUNT [SEED [verbose]]`: random kernels, half of which are correct but for
  at most one barrier or index. The interpreter runs each of them on 60 random
  launches and must not find an error that was excluded.

`sum_kernel_contracts` proves the built-in reductions in four parts, checks that wrong
variants of them are refuted, and runs them in the interpreter against the documented tree.
`matmul_kernel_contracts` does the same for the matmuls, against a reference that follows
the documented profile term by term, and checks that the proofs cover all 177184 kernels.

Seventeen deliberate errors in the verifier, such as a forgotten loop edge, a sum that
never wraps or a write that counts without a barrier, were each found by `known`, and seven of
them also by `fuzz 150`. These
tests, like those of the C ABI and OCaml, need z3.
