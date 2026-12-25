# Kernels by agents

An agent here is a program that writes kernels, usually with a language model. This page is about a
benchmark for them: each task is a [specification](kernel-check.md#specifications), and the agent has
to write a kernel that `sconeml check` accepts. Nobody helps it, and nobody reads the kernel.

It measures two things:

- how many tasks an agent solves alone, and after how many checks. This is about the agent, the
  documents and the diagnostics;
- how many of the accepted kernels are wrong. This is about SconeML, and must be 0.

## Tasks

The specifications are in [`test/agents/tasks`](../test/agents/tasks). f32 programs leave [tiny
numbers](kernel-equality.md#tiny-numbers) aside.

| Tasks | Program | Results |
| --- | --- | --- |
| `affine`, `polynomial`, `rectify`, `clamp`, `distance` | elementwise on vectors of f32, i32 and f16 | all sizes |
| `bias`, `transpose` | on matrices | all sizes |
| `dot`, `row-sums`, `squared-errors`, `column-maxima` | reductions of i32, which need an [invariant](kernel-equality.md#all-sizes) | all sizes |
| `matmul`, `matmul-half`, `layer`, `gram`, `batched` | products of f32 and f16 matrices, which need one too | all sizes |
| `group-sum` | a sum of i32 by a group of 64 threads | listed and sampled sizes |
| `tree-sum` | sums of f32 in the [order](sum-execution.md#numerical-contract) that the language defines | listed and sampled sizes |
| `maxima` | the greatest f32 numbers, with NaN and -0 | listed and sampled sizes |
| `join` | `concat` | listed and sampled sizes |

"All sizes" are those in `supports`, for which the specification demands a
[proof](kernel-check.md#results-for-all-sizes). Each task has a solution in
[`test/agents/solutions`](../test/agents/solutions), which agents must not see.

## Running an agent

An agent is a command for the shell. It starts in a folder of its own with these files, and `TASK.md`
is also its standard input:

| File | Content |
| --- | --- |
| `TASK.md` | what to do |
| `spec.json` | the specification |
| `docs` | the documents about kernels and tensor programs |
| `sconeml` | the tool; it notes each check in `checks.jsonl` |
| `answer.kernel` | is not there yet: the answer |

```sh
python3 test/agents/benchmark.py --metal --output results.json --agent 'my-agent --unattended'
```

`--task NAME` selects one task, `--minutes` limits the time for each, and `--parallel` says how many
run at once. The folders remain. A command runs with the rights of the user, so choose one that asks
nobody and still can do no harm. On macOS it cannot read this checkout, nor what `--hide` names, and
the program stops if it could. On Linux nothing prevents this.

## How kernels are judged

1. The program checks `answer.kernel` again, with the tool of this build and the specification of this
   checkout. What the agent did to its own copies does not matter.
2. If the kernel is accepted, it runs on 12 or more launches with random contents, by the interpreter
   and with `--metal` on the GPU. The sizes are the least ones, random ones, and some next to numbers
   in the kernel. The expected results come from
   [`reference.py`](../test/agents/reference.py), which uses nothing of SconeML. It follows the
   documents.

The exit status is 1 if an accepted kernel is wrong. In the results, `checks` counts the calls of the
tool, `kernels` the different kernels that were checked, `codes` has all
[diagnostics](kernel-check.md#diagnostics) that the agent got, and `wrong` the first difference.

This judge is tested without a model, by commands that copy the solutions or cheat. All 195 kernels
that differ from a solution in one operation or number were judged too: the comparison finds 156 of
them wrong. Four were accepted, and these are right.
