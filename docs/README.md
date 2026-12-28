# Documentation

New here? Begin with the [tutorial](tutorial.md).

## Using SconeML

| Guide | Subject |
| --- | --- |
| [Tutorial](tutorial.md) | from the first tensor expression to a trained network and a verified kernel |
| [Guarantees](guarantees.md) | what ordinary programs, kernels with a proof and checked plans each promise |
| [Compatibility](compatibility.md) | what stays the same from version 1.0 on, and the programs that it accepts |
| [Installing](install.md) | the package for Apple silicon, for OCaml, C and the command line |
| [Self-test](self-test.md) | whether a machine and its GPU give the right results |
| [OCaml binding](ocaml-binding.md) | graphs, programs, owners and errors in OCaml |
| [OCaml syntax](ocaml-ppx.md) | what `[%scone ...]` and `let%tensor` can contain |
| [C](c-api.md) | the C library, ABI 1 |
| [Command line, C++ and building](tensor-program-cli.md) | the tool `sconeml`, its files, C++ projects, and building on macOS and Linux |

## Tensor programs

| Guide | Subject |
| --- | --- |
| [The language](tensor-programs.md) | the text form of programs, their types, shapes and limits |
| [Elementwise operations](elementwise-operations.md) | arithmetic, comparisons, selection, and how they are fused |
| [Elementary functions](elementary-functions.md) | `sqrt`, `exp`, `log` and `tanh` with bounded error and fixed bits |
| [Shapes and views](shapes-and-views.md) | `transpose`, `reshape`, axes, batches |
| [Movement and results](movement-and-results.md) | `slice`, `concat`, `gather`, `range`, extrema, several results, and the Transformer example |
| [Element types](element-types.md) | i32, f32 and f16 in one program |
| [Gradients](gradients.md) | derivatives, and the training example |
| [Model files](model-files.md) | safetensors files, and GPT-2 |

## Running on the device

| Guide | Subject |
| --- | --- |
| [Checked OCaml plans](verified-plans.md) | i32 and f32 programs with Lean proofs of every plan, for the CPU and Metal |
| [What the proofs assume](trusted-base.md) | the statement about checked plans, all assumptions with their tests, and how to run nothing else |
| [Sessions](metal-sessions.md) | compile once, run often |
| [Device tensors](device-tensors.md) | results that stay on the device, and work without waiting |
| [Step times](step-times.md) | the device time of each step, by source line |
| [Measured selection](autotune.md) | let the device choose the fastest of several kernels |
| [Fast matmul](fast-matmul.md) | the matrix instructions of Apple GPUs, with other rounding |
| [Blocked matmul](blocked-matmul.md) | how the exact products work, and their speed |

## Compute kernels

| Guide | Subject |
| --- | --- |
| [Kernels](kernels.md) | the language of `let%kernel`, launches, and the text form |
| [Verification](kernel-verification.md) | proofs without races, outer indices, undefined reads and endless loops, and those of the built-in kernels |
| [Kernels and tensor programs](kernel-equality.md) | proofs that a kernel computes the bits of a tensor program |
| [Checking kernels](kernel-check.md) | all these proofs on the command line, with answers in JSON |
| [Kernels by agents](agents.md) | tasks for programs that write kernels, and how their kernels are judged |

## Defined results

All backends agree in every bit because each kind of operation has a fixed rule:

- [f32 arithmetic](f32-execution.md#numerical-contract-f32-ftz) rounds each operation to nearest even,
  and tiny numbers become zero.
- [Sums](sum-execution.md) add in a fixed tree.
- [Products of matrices](matmul-execution.md) add their terms in order.
- [Elementary functions](elementary-functions.md) have one implementation for all backends.
- [f16 operations](element-types.md) are the f32 operations, rounded once.

## Working on SconeML

| Guide | Subject |
| --- | --- |
| [Testing](testing.md) | how to run the tests, their file format, and what each group covers |
| [Test layout](test-layout.md) | the source tests by subject |
| [Releasing](releasing.md) | versions, tags and packages |
| [Graph builder](tensor-program-builder.md) | building and checking graphs in C++, for other frontends |
| [Resident plans](resident-tensor-programs.md) | the buffers and steps of a program on the device |
| [Optimized plans](tensor-program-optimizations.md) | fusion and reuse of buffers |
| [Roadmap](roadmap.md) | what may come next |
| [History](history/README.md) | milestones, and records of their tests and measurements |

## Early interfaces

SconeML grew one operation at a time. These C++ functions evaluate a single expression on host
data. They still work, and tensor programs build on their code, but new code should use tensor
programs, which can do all of this.

| Guide | Functions |
| --- | --- |
| [External inputs](external-tensor-input.md), [several inputs](multi-input-tensor-map.md) | `runTensorCPU`, `runTensorGPU` for i32 vectors |
| [Shapes on the CPU](shaped-tensor-cpu.md) and [on Metal](shaped-tensor-metal.md) | `runShapedTensorCPU`, `runShapedTensorGPU` |
| [f32](f32-execution.md) | `runShapedTensorF32CPU`, `runShapedTensorF32GPU` |
| [Sums](sum-execution.md), [measured](sum-performance.md) | `runSumI32CPU` and its relatives |
| [Matmul](matmul-execution.md), [compiled](compiled-matmul.md), [tiled](tiled-matmul.md), [measured](matmul-performance.md) | `runMatmulF32CPU`, `compileMatmulF32GPU` and their relatives |
| [Kernel IR](gpu-kernel-lowering.md), [its Metal source](metal-exporter.md), [its execution](metal-runtime.md) | the path of these functions through MLIR |
| [The first language](early-language.md) | functions and closures as an MLIR dialect |
