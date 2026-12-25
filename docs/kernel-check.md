# Checking kernels on the command line

`sconeml check` proves that a kernel in its [text form](kernels.md#text-form-and-c-abi) has no
data race, no index outside its arrays, no read of undefined shared memory and no endless loop,
for all launches. It asks the same [questions](kernel-verification.md) as `Compute.verify`, but
needs no OCaml, only the tool and [z3](install.md). The answer is JSON for other programs, such
as one that writes kernels.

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
| 0 | accepted: all four properties are proven | JSON |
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

The `verdict` of the first four is `refuted` if there is a `launch` on which the error occurs,
and `unproven` if the tool has found neither a proof nor an error. Then the message names the
accesses in question. One cause can have several diagnostics: without the barrier the read above
is also not known to be defined. Mend refuted ones first; for the others, a condition or a [requirement](kernel-verification.md#requirements)
usually helps. The other six say that the text is not a kernel; there are no `properties`.
Programs should rely on codes and fields, and not on messages, whose words may change.

A place is a line and a column of the text. After a [`;@` comment](kernels.md#text-form-and-c-abi)
it also has a `source`, the place in the program that wrote the kernel.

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
