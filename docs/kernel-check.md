# Checking kernels on the command line

`sconeml check` proves that a kernel in its [text form](kernels.md#text-form-and-c-abi) has no
data race, no index outside its arrays, no read of undefined shared memory or inactive lane and no endless loop,
for all launches. It asks the same [questions](kernel-verification.md) as `Compute.verify`, but
needs no OCaml, only the tool and [z3](install.md). The answer is JSON for other programs, such
as one that writes kernels. With a [specification](#specifications) it also proves that the
kernel computes the right results.

```sh
sconeml check examples/kernels/scale.kernel
```

```json
{
  "accepted": true,
  "diagnostics": [],
  "digests": {
    "kernel": "c5a2e9bfb0e82a67415952ef7a140b433314cc3444866cf0478a4f3b821394cf"
  },
  "kernel": "scale",
  "properties": {
    "bounds": "proven",
    "lanes": "proven",
    "loops": "proven",
    "races": "proven",
    "reads": "proven"
  },
  "version": "0.6.0"
}
```

| Exit status | Meaning | Output |
| --- | --- | --- |
| 0 | accepted: all properties are proven | JSON |
| 3 | not accepted | JSON |
| 2 | wrong arguments or files | a message on stderr |
| 1 | no answer, for example because z3 is missing | a message on stderr |

A kernel is read from a file, or from the standard input with `-`. `--timeout MS` limits each
question to the solver, 5000 by default. This is real time, so a slower or busy machine may prove
less, but nothing wrong.

## Diagnostics

[This kernel](../examples/kernels/reverse-race.kernel) lacks a barrier. One of its diagnostics,
with less space than the tool prints:

```json
{
  "code": "race",
  "verdict": "refuted",
  "message": "data race on s[63] with the write at 8:3",
  "places": [{"line": 9, "column": 3}, {"line": 8, "column": 3}],
  "thread": [0, 0, 0],
  "group": [0, 0, 0],
  "launch": {
    "groups": [1, 1, 1],
    "parameters": {},
    "buffers": {"x": {"length": 4096}, "y": {"length": 4096}}
  }
}
```

| Code | Meaning | Property |
| --- | --- | --- |
| `race` | two threads touch an element and one of them writes; the second place is the other access | `races` |
| `outer-index` | an index is outside its array | `bounds` |
| `undefined-read` | no thread has written this element of a shared array | `reads` |
| `endless-loop` | a loop never ends | `loops` |
| `inactive-lane` | the source lane does not participate | `lanes` |
| `syntax` | the text does not follow the [grammar](kernels.md#text-form-and-c-abi) | |
| `name` | a name is unknown, defined twice, or of something else | |
| `type` | an operand has the wrong type | |
| `limit` | the kernel is too large | |
| `barrier` | only some threads of a group may reach a barrier | |
| `requirement` | a requirement is not a condition on launches, or no launch meets it | |
| `wrong-result` | an element differs from the [specification](#specifications) | `results` |
| `general-result` | no proof that the results are right for [all sizes](#results-for-all-sizes) | `general` |
| `unsupported-size` | the kernel rejects a launch of the specification | `supports`, `results` |
| `signature` | the kernel lacks a buffer or parameter of the specification, or has another one | `results` |
| `weak-specification` | the specification also accepts a [wrong kernel](#specifications-that-overlook-errors) | |
| `changed-specification`, `certificate` | the files are [not the ones](#kernels-by-someone-else) that they should be | |

The `verdict` of the first five is `refuted` if there is a `launch` on which the error occurs,
and `unproven` if the tool has found neither a proof nor an error. Then the message names the
accesses in question. One cause can have several diagnostics: without the barrier the read above
is also not known to be defined. Mend refuted ones first; for the others, a condition or a [requirement](kernel-verification.md#requirements)
usually helps. The six from `syntax` to `requirement` say that the text is not a kernel; there are no `properties`.
Programs should rely on codes and fields, and not on messages, whose words may change.

A place is a line and a column of the text. After a [`;@` comment](kernels.md#text-form-and-c-abi)
it also has a `source`, the place in the program that wrote the kernel.

## Specifications

The properties above say nothing about results. A specification does: it names a [tensor
program](tensor-programs.md), and the kernel must [compute the same bits](kernel-equality.md) for
all contents of its buffers. [This one](../examples/kernels/matmul.spec.json) is for [a
matmul](../examples/kernels/matmul.kernel):

```json
{
  "program": "matmul(a, b)",
  "dtype": "f32",
  "tiny": "ignored",
  "inputs": {
    "a": {"shape": ["m", "k"]},
    "b": {"shape": ["k", "n"]}
  },
  "outputs": [{"name": "c", "shape": ["m", "n"]}],
  "parameters": {"m": "m", "k": "k", "n": "n"},
  "threads": ["n", "m", 1],
  "sizes": [{"m": [1, 3, 16], "k": [1, 5, 16], "n": [1, 6, 16]}, {"m": 64, "k": 64, "n": 64}],
  "supports": {"m": [1, 4096], "k": [1, 4096], "n": [1, 4096]},
  "general": true
}
```

```sh
sconeml check examples/kernels/matmul.kernel --spec examples/kernels/matmul.spec.json
```

| Field | Meaning |
| --- | --- |
| `program` | the source of a tensor program; `{n / 2}` in it stands for the number |
| `dtype` | the type of its inputs and constants: `f32`, the default, `f16` or `i32` |
| `inputs` | the inputs of the program, which are input buffers of the kernel with the same names, their shapes and, if it is another, their `dtype` |
| `outputs` | the output buffers for the results of the program, in their order, as names or with the shape as here |
| `parameters` | the values of the parameters of the kernel |
| `threads` or `groups` | the size of the launch along the three axes; groups are filled up. This does [not limit](#launches-that-a-kernel-accepts) the launches that the kernel accepts |
| `sizes` | the cases to prove. A list as a value stands for each of its members, and an object for all combinations, at most 1000 together |
| `supports` | the least and the greatest value of each size for which the kernel must [accept its launch](#sizes-that-a-kernel-must-support) |
| `general` | `true` if the results must be [proven for all sizes](#results-for-all-sizes) in `supports` |
| `tiny` | `exact`, or `ignored` to leave [tiny numbers](kernel-equality.md#tiny-numbers) aside |

Extents, parameters and threads are integers or expressions of the sizes with `+ - * / %` and
parentheses, where `/` rounds down. Parameters that are floating-point numbers are given as bits. A
buffer has exactly the elements of its tensor, in row-major order, and output buffers start with
any contents.

The answer has the additional property `results`, and in `cases` the verdict for each of the
sizes. `accepted` needs all properties and all cases. A `wrong-result` shows the first case that
fails, here for a loop that ends one step too early:

```json
{
  "code": "wrong-result",
  "verdict": "refuted",
  "message": "c[0] is 0 (0x00000000), but the program gives 1 (0x3f800000)",
  "places": [],
  "sizes": {"k": 1, "m": 1, "n": 1},
  "element": {"buffer": "c", "index": 0, "position": [0, 0], "expected": "0x3f800000", "actual": "0x00000000"},
  "launch": {
    "groups": [1, 1, 1],
    "parameters": {"k": 1, "m": 1, "n": 1},
    "buffers": {
      "a": {"length": 1, "values": {"0": "0x3f800000"}},
      "b": {"length": 1, "values": {"0": "0x3f800000"}},
      "c": {"length": 1, "values": {"0": "0x5a5a5a5a"}}
    }
  }
}
```

If it is `unproven`, the message says [what is open](#results-that-are-not-proven). After four such
cases the solver is not asked about further ones.

### Results that are not proven

An `unproven` result may be right: neither a proof nor an input with a wrong element was found. The
message names the smallest part that is open. For a kernel that finds the greatest number of a row,
but forgets that 0 is above -0:

```text
cannot show that out[0] is the greatest number of a row, since it is open whether the kernel gets
that of x[0] and x[1] by (if (not (x[0] = x[0]) or not (x[1] = x[1])) then 0x7fc00000 else
(if (x[0] < x[1]) then x[1] else x[0])); NaN is beyond all numbers, and -0 is below 0
```

Here `x[1]` is the element 1 of the input. Other messages have the form "where the program has A, the
kernel computes B", with parts that agreed on all inputs that were tried. Look for numbers for which
they differ. If there are none, write B more like A, or in smaller steps. Two other messages have
other causes:

- "cannot follow the kernel" comes with the place where the contents of a buffer decide which element
  is used, or how often a loop runs. A `select` between two loaded values avoids this.
- "the launch is too large for a proof" asks for smaller `sizes`.

### Launches that a kernel accepts

The [properties](#diagnostics) must hold for all launches that the kernel accepts, and not only for
those of the specification. If threads along an axis write the same elements, there is a `race` with
two groups along it. A kernel for one row of groups therefore begins with

```text
(requires (and (eq (group_count 1) (u32 1)) (eq (group_count 2) (u32 1))))
```

### Sizes that a kernel must support

A kernel states with `requires` which launches it accepts. One that excludes more than it should
still has all proofs. `supports` therefore demands that it accepts the launches for all sizes in a
range, and the property `supports` tells whether this is proven. An `unsupported-size` names the
least sizes that the kernel rejects:

```json
{
  "code": "unsupported-size",
  "verdict": "refuted",
  "message": "kernel matmul 14:3: the launch does not meet the requirement n <= 64: n = 65",
  "places": [{"line": 14, "column": 3}],
  "sizes": {"k": 1, "m": 1, "n": 65}
}
```

Launches that cannot exist do not count, for example with 2^32 threads.

The five properties without a specification hold for all sizes, but `results` only for those
in `cases`, unless the specification demands [more](#results-for-all-sizes). So that a kernel cannot be right for the `sizes` alone, ten more from the range are
proven, and some in which a size is next to a number in the kernel, as in `n = 977`. These have
`"sampled": true`. They depend on the text of the kernel, so that they cannot be known before.

### Results for all sizes

With `"general": true` the results must be right for every size in `supports`, not just for the
cases. The property `general` tells whether this is proven. Elementwise maps usually need nothing
for it. Where a loop computes a result, its author has to say what holds at the start of each
iteration. In [the matmul](../examples/kernels/matmul.kernel) this is

```text
(for t (u32 0) (sub k (u32 1))
  (invariant (eq (bits u32 total) (bits u32 (partial f32 c (row column) t))))
  ...
```

`total` has the bits of element `(row, column)` of `c` after `t` of its `k` terms. [What can be
stated and proven](kernel-equality.md#all-sizes) has limits, for example reductions of f32 numbers
other than matmuls. An invariant is a claim that is checked. A wrong one costs the proof, and
nothing else:

```json
{
  "code": "general-result",
  "verdict": "unproven",
  "message": "cannot show that this invariant holds after an iteration",
  "places": [{"line": 19, "column": 7}]
}
```

A `general-result` is always `unproven`: it says what could not be shown, not that a size is
wrong. If one of the cases is wrong or open, this proof is not tried.

### Specifications that overlook errors

`--mutations 100` asks whether the specification is good enough. If the kernel is accepted, up to
100 small changes are made to it: another operation, a number plus or minus one, a loop that ends
earlier, a statement less, or no statements at all. The specification should reject each of them.
If it accepts one that gives a wrong result for other sizes, the answer is a
`weak-specification`:

```json
{
  "code": "weak-specification",
  "verdict": "refuted",
  "message": "the specification accepts a wrong kernel, in which the set is missing: y[0] is 0, but the program gives 1",
  "places": [{"line": 21, "column": 7}],
  "sizes": {"n": 5},
  "element": {"buffer": "y", "index": 0, "position": [], "expected": 1, "actual": 0}
}
```

This is from a sum in blocks of four, whose specification has only the sizes 4, 8 and 16. The
sizes 5, 6 and 7 are missing. The diagnostic also has the changed kernel as `mutant` and a `launch`
to run it on. `mutations` counts how many changes were `tried`, `rejected`, `weak`, or `equal`: for
those no difference is known.

A specification that is itself wrong, for example because the program does not fit the shapes, is
an error with exit status 2, whatever the kernel is.

## Kernels by someone else

If a program writes the kernels and nobody reads them, the specification is what a person
decides. It must then not be part of what the program may change. Either take it from a place that
the program cannot write to, such as the main branch,

```sh
git show origin/main:kernels/matmul.spec.json |
  sconeml check kernels/matmul.kernel --spec - --mutations 100
```

or keep its digest there, which `shasum -a 256` prints and each answer has in `digests`:

```sh
sconeml check kernels/matmul.kernel --spec kernels/matmul.spec.json --spec-digest "$DIGEST"
```

With another specification the answer is `changed-specification`, and nothing is proven.

Every answer is also a certificate. It has the digests of both files and what is proven about them.
With `--certificate` anyone can check it again:

```sh
sconeml check matmul.kernel --spec matmul.spec.json --mutations 100 > matmul.proof.json
sconeml check matmul.kernel --spec matmul.spec.json --certificate matmul.proof.json
```

The second command rejects the certificate if one of the files has changed since. Otherwise it
proves everything again, including the sizes and the number of changes that the certificate
names, since anyone could have written this file. It takes as long as the first one.

What can still go wrong:

- Without `general`, `results` holds for the sizes in `cases`. A kernel that is wrong for others is accepted if
  neither the samples nor the numbers in the kernel lead there. Samples are launches with up to
  about a million elements.
- A specification may say something else than its author meant. `--mutations` finds only what these
  changes show.
- The proofs rely on SconeML, on z3 and on what [equal results](kernel-equality.md#what-a-proof-assumes)
  assumes.

## Running one launch

`--launch FILE` proves nothing. It runs the kernel on the reference interpreter, on one launch
in the form that `launch` has above, and finds the same error again:

```sh
sconeml check kernel.txt --launch launch.json
```

If there is no error, `passed` is true and `buffers` has the contents of the output buffers,
which shows what a kernel computes. Values are integers, or for f32 and f16 the
[bits](tensor-program-cli.md#inputresult-schema) as `"0x3f800000"`. A vector is a list of them.
A buffer has a `length`, and `values` as a list of all or as an object such as `{"5": 7}`; other
elements are zero. Two more codes can occur here: `loop-limit` after ten million iterations, and
`inactive-lane` if a thread asks for the value of a lane that does not take part.
