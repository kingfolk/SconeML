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
tool with the specification of the task, `trials` those with others that the agent made up, `kernels`
the different kernels that were checked, `codes` has all [diagnostics](kernel-check.md#diagnostics)
that the agent got, and `wrong` the first difference.

## Results

On 2026-12-25 Claude Opus 5.6 did each task once, as a subagent of Claude Code with a shell
([data](benchmarks/m53-agents.csv), [kernels](../test/agents/answers)).

| | Tasks |
| --- | --- |
| accepted | 20 of 20 |
| accepted, but wrong | 0 |
| accepted by the first check | 10 |
| by the second | 9 |
| by the fifth, after 37 trials with other specifications | 1, `maxima` |

19 tasks took 15 to 26 seconds each, and `maxima` 169. The accepted kernels ran on 596 launches in
the benchmark and on 2980 more with other random numbers, on the interpreter and on an Apple M1, and
all results were right.

- Eight of the nine second checks were for launches with several groups along an axis that the
  specification does not use. Threads there write the same elements. The diagnostic `race` was
  enough to add the requirement; one kernel also lacked a requirement on lengths. The ninth was for a
  hexadecimal `u32` number, which the text form does not have.
- Every invariant was right in the first version. The documents show the one for a matmul.
- The first kernel for `maxima` was not wrong as far as 45 launches can tell, but it was not proven
  either. It compared f32 numbers, and later versions tested for NaN with `v = v`. The solver did not
  find that these are the same as the operations on bits in the program. The message did not help: it
  shortened both expressions, and what was left of them was equal. The agent then tried many
  variants. **A kernel that is not accepted may be right**, and this is where agents lose time.
  [What changed since](#maxima-again) helps here.

These agents were not kept from other files by the system, as a command of `benchmark.py` would be on
macOS. They were told to stay in their folders, the solutions were taken away, and none of their
142 shell commands names another folder. One run for each task with one model says little about how
often agents succeed. The tasks are short, and all but `maxima` were easy for this one.

### Maxima again

Since then the solver [goes in small steps](kernel-equality.md), and a message names
[the step that is open](kernel-check.md#results-that-are-not-proven). The first kernel for `maxima`
above is now proven at all of its sizes. On the same day six more agents of the same kind did this
task ([data](benchmarks/m53-maxima.csv), [kernels](../test/agents/answers/maxima)). The documents now
have an example that is close to it, so three of the agents got the documents from before.

| | Before | Now | Now, with the earlier documents |
| --- | --- | --- | --- |
| agents | 1 | 3 | 3 |
| accepted | 1 | 3 | 3 |
| accepted, but wrong | 0 | 0 | 0 |
| checks, with trials | 43 | 1, 1, 1 | 1, 1, 2 |
| seconds | 169 | 33 to 37 | 36 to 49 |

The solver makes the difference, not the example: the tool from before accepts none of these six
kernels, and leaves 9 to 12 of their 20 or 21 sizes open. All six compare f32 numbers, like the first
kernel above. The one second check was for a missing requirement that rows are not empty.

No agent saw a message about an open step, so these runs do not tell whether it helps. A check of
these kernels takes 13 to 19 seconds, nearly half of the time of an agent. One agent wrote the answer
of a check to a temporary file outside its folder; otherwise they stayed in their folders.

## How the judge is tested

This judge is tested without a model, by commands that copy the solutions or cheat. All 195 kernels
that differ from a solution in one operation or number were judged too: the comparison finds 156 of
them wrong. Four were accepted, and it finds no error in these.
