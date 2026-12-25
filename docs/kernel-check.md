# Checking kernels on the command line

`sconeml check` proves that a kernel in its [text form](kernels.md#text-form-and-c-abi) has no
data race, no index outside its arrays, no read of undefined shared memory and no endless loop,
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
  "kernel": "scale",
  "properties": {
    "bounds": "proven",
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
question to the solver, 5000 by default. A slower machine may prove less, but nothing wrong.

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
| `syntax` | the text does not follow the [grammar](kernels.md#text-form-and-c-abi) | |
| `name` | a name is unknown, defined twice, or of something else | |
| `type` | an operand has the wrong type | |
| `limit` | the kernel is too large | |
| `barrier` | only some threads of a group may reach a barrier | |
| `requirement` | a requirement is not a condition on launches, or no launch meets it | |
| `wrong-result` | an element differs from the [specification](#specifications) | `results` |
| `unsupported-size` | the kernel rejects a launch of the specification | `results` |
| `signature` | the kernel lacks a buffer or parameter of the specification, or has another one | `results` |

The `verdict` of the first four is `refuted` if there is a `launch` on which the error occurs,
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
  "outputs": ["c"],
  "parameters": {"m": "m", "k": "k", "n": "n"},
  "threads": ["n", "m", 1],
  "sizes": [{"m": [1, 3, 16], "k": [1, 5, 16], "n": [1, 6, 16]}, {"m": 64, "k": 64, "n": 64}]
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
| `outputs` | the output buffers for the results of the program, in their order |
| `parameters` | the values of the parameters of the kernel |
| `threads` or `groups` | the size of the launch along the three axes; groups are filled up |
| `sizes` | the cases to prove. A list as a value stands for each of its members, and an object for all combinations, at most 1000 together |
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

If it is `unproven`, the message has both expressions that could not be shown to be equal, or the
place where the contents of a buffer decide which element is used. After four such cases the
solver is not asked about further ones.

A specification that is itself wrong, for example because the program does not fit the shapes, is
an error with exit status 2, whatever the kernel is.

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
