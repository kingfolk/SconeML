# SconeML

SconeML is an MLIR compiler prototype for typed tensor programs and ML-style
syntax, with CPU JIT and Metal execution. The tensor subset supports
i32/f32/f16 arithmetic, comparison and selection, broadcasting, sum, matmul and
lexical expression composition. GPU residency and proven optimizations are explicit choices.

Development version: `0.5.0-dev`. The latest release is
[0.4.0](https://github.com/kingfolk/SconeML/releases/tag/v0.4.0); see the
[changelog](CHANGELOG.md).

## Install

On a Mac with Apple silicon and macOS 15 or later, [install a package](docs/install.md) for
OCaml, C and the command line. It needs neither LLVM nor Homebrew.

To build from the sources, start with [the API/CLI guide](docs/tensor-program-cli.md) and
the [acceptance evidence](docs/m14-acceptance.md). [Linux](docs/tensor-program-cli.md#linux)
runs programs and kernels on the CPU.

```sh
cmake --build build --target sconeml --parallel 3
./build/sconeml --program examples/programs/matmul-bias.scone \
  --inputs examples/programs/matmul-bias.json --backend cpu
```

See the guide for initial LLVM/MLIR configuration, JSON bit-precise inputs,
explicit backends, plan inspection, C++ embedding and complete validation.

The [compiler core roadmap](docs/roadmap.md) tracks the frontend boundary;
[public tensor graph construction](docs/tensor-program-builder.md) describes
source-independent construction and verification for other frontends.
The [C ABI](docs/c-api.md) exposes graph construction and synchronous execution
through a C11 header and shared library.
The [OCaml binding](docs/ocaml-binding.md) builds typed graphs over that C ABI
and executes them on the same CPU and Metal backends. The
[restricted OCaml PPX](docs/ocaml-ppx.md) adds `[%scone ...]` tensor expressions.
[Compute kernels](docs/kernels.md) are written in OCaml with `let%kernel`, with
explicit threads, shared memory, barriers and compile-time specialization.
[Verification](docs/kernel-verification.md) proves that a kernel has no data races
and no outer indices for any input and size, or shows a launch that fails.
The [compiled Metal session guide](docs/metal-sessions.md) covers reusable
libraries/pipelines through C++, C ABI and typed OCaml sessions.
[Device tensors](docs/device-tensors.md) chain sessions and kernels in device
memory, asynchronously and without host copies.
[Step times](docs/step-times.md) show how long the device takes for each step of a program,
with the lines of its source.
[Measured selection](docs/autotune.md) runs competing kernels on the device and
keeps the fastest. [Fast matmul](docs/fast-matmul.md) uses the matrix
instructions of Apple GPUs where results may round differently from the CPU.
Programs can mix [element types](docs/element-types.md): i32 indices, f16 weights and
f32 arithmetic.
A [small Transformer](docs/movement-and-results.md#the-transformer-example) in
OCaml generates text on the device. [Gradients](docs/gradients.md) of tensor
programs train it there.
[Model files](docs/model-files.md) in the safetensors format hold weights and training
states; an example generates text with the published weights of GPT-2.

SconeML is available under the [MIT license](LICENSE).

## Earlier language experiments

These lists describe the broader ML-language experiments; they are separate
from the supported tensor execution subset and its documented numerical limits.

language syntax:
- [ ] `mut` keyword allow variable mutable
- [ ] variant, tuple, list type

compiler opts:
- [x] Alpha transformation to solve name conflict
- [x] Variable capture as formal parameter
- [ ] Inline let/lambda to some extent
- [ ] Lower dialect to llvm and native

I would like to achieve these above features based on optimization passes or extending LetAlg dialect we already have. I would also like to finish a compact runtime data structure design

- [ ] efficient stack frame

## Tensor IR and runners

SconeML supports rank-1 integer tensor literals such as
`let ts = [1, 2, 3] in ts * ts + 2 * ts + 1`.
`letalg.tensor_map` contains a scalar region evaluated for every input element
and writes the result to the matching output element. The current frontend
generates `i32` constants and element-wise addition, subtraction, and multiplication.

The CPU and GPU runners share `TensorFrontend.cpp`, which verifies the generated
IR before target lowering. A tensor map body is isolated from enclosing values
and accepts only i32 constants and wrapping addition, subtraction, and
multiplication. Captures, memory effects inside the body, and other scalar
operations are rejected. The map itself declares an input read and an output
write, so it is not treated as a pure operation by optimization passes.

The [unified test runner](docs/testing.md) reads programs, pipeline configuration,
and assertions from the same `.ml` or `.mlir` file. Source test files can group
independent programs with `(* @case NAME *)`; select one with `--case NAME`.
The [test layout](docs/test-layout.md) groups related cases by purpose. Run compiler tests without a
GPU with `cmake --build build --target tester tensor_interfaces metal_runtime_checks metal_stub_checks cpu_input_contracts gpu_input_contracts gpu_input_stub_contracts grouped_spec_checks shaped_cpu_contracts shaped_gpu_contracts shaped_gpu_stub_contracts` followed by
`./build/tester --no-metal`.

An independent [GPU kernel extraction](docs/gpu-kernel-lowering.md) API converts
a verified tensor map into `gpu.module` / `gpu.func` with explicit buffer/count
arguments, thread indexing, and guarded loads/stores. This device-IR path is
tested without a GPU. An independent [MSL exporter](docs/metal-exporter.md)
converts that restricted kernel IR into Metal source, with per-SSA temporaries
and explicit unsigned integer semantics. The [Metal runtime](docs/metal-runtime.md) executes these exported shaders
with uniform, padded threadgroups and checked input/output/count bindings.

The CPU runner lowers the operation through SCF and memref to the LLVM dialect,
then executes native machine code through MLIR's execution engine:

```text
letalg.tensor_map -> scf.for + memref -> LLVM dialect -> native CPU JIT
```

Run the CPU assertion with:

```sh
cmake -S . -B build \
  -DLLVM_DIR="$(brew --prefix llvm@22)/lib/cmake/llvm" \
  -DMLIR_DIR="$(brew --prefix llvm@22)/lib/cmake/mlir" \
  -DCMAKE_CXX_COMPILER="$(brew --prefix llvm@22)/bin/clang++"
cmake --build build --target tester tensor_interfaces metal_runtime_checks metal_stub_checks cpu_input_contracts gpu_input_contracts gpu_input_stub_contracts grouped_spec_checks shaped_cpu_contracts shaped_gpu_contracts shaped_gpu_stub_contracts -j3
./build/tester --suite test/tensor --run cpu
```

The tests compare the CPU result against expected values for several tensor
expressions, including negative results and 32-bit overflow.

On macOS, the GPU runner translates the same scalar region to Metal Shading
Language, compiles it for the default Apple GPU, dispatches the kernel, and
compares every result element against both the expected tensor and the CPU JIT:

```text
letalg.tensor_map -> GPU kernel IR -> Metal Shading Language -> native Apple GPU
```

Run cross-target cases with
`./build/tester --suite test/tensor --require-metal` on a Metal-capable machine.
The `tensor-metal` pipeline executes the GPU IR/exporter path; `tensor-msl`
and `metal-compile` also allow checking export and compilation independently.
The GPU runner currently accepts a top-level tensor literal expression with one
tensor map; it extracts the literal values from the translated IR. Other
platforms keep the CPU test active and use a GPU runtime stub until a CUDA,
ROCm, or SPIR-V backend is added. Shaped rank-1/rank-2 execution with trailing-axis broadcasting is available on CPU through the
[shaped tensor API](docs/shaped-tensor-cpu.md). The
[shaped Metal API](docs/shaped-tensor-metal.md) executes rank-1/rank-2 shapes
with row, column, singleton and outer broadcasting on GPU. Reductions remain
future work. The [M3 acceptance record](docs/m3-acceptance.md)
links the complete shape/value, indexing, bounds, ownership and device evidence,
including exact grid boundaries and complete representative MSL checks.

The [M1 acceptance matrix](docs/m1-acceptance.md) adds an independent 32-bit
reference, reproducible source/IR fixtures and real CPU/Metal result checks.
Python 3 is required for the read-only fixture consistency check in CTest.
The IR execution adapters are test-only; the source API still accepts literals.

The CPU and GPU runners additionally accept [one to three external host tensors](docs/external-tensor-input.md):
`runTensorCPU("xs * xs + 1", arguments)` or `runTensorGPU(...)` accepts named
i32 data and returns a new host vector. The expression is specialized to the supplied length; input values
are not embedded in IR. GPU execution uses the same frontend and existing Metal runtime.
Equal-length inputs can be combined as `a * b + c`; see [multi-input maps](docs/multi-input-tensor-map.md). Existing literal APIs continue to work.

## ML in MLIR dialect

- ML's let sytle
```ocaml
let x = 1 in let y = 2 in x + y
```

in LetAlg dialect
```llvm
module {
  func.func @test_function() {
    %0 = letalg.let (){
      %c1_i32 = arith.constant 1 : i32
      %c2_i32 = arith.constant 2 : i32
      %2 = arith.addi %c1_i32, %c2_i32 : i32
      letalg.yield %2 : i32
    } -> i32 attributes {declCnt = 2 : i32}
    letalg.yield %0 : i32
  }
}
```

This is dumping before passes. It shows the primitive form of letalg. We can still see the scope info like two constants are defined inside `let` op's region.

- lambda
```ocaml
let f x = x + 10 in f 2
```

in LetAlg dialect
```llvm
module {
  func.func @test_function() {
    %0 = letalg.let (){
      %2 = letalg.lambda "f" (%arg0: i32){
        %c10_i32 = arith.constant 10 : i32
        %5 = arith.addi %arg0, %c10_i32 : i32
        letalg.yield %5 : i32
      } -> (i32) -> i32
      %c2_i32 = arith.constant 2 : i32
      %3 = "letalg.apply"(%2, %c2_i32) : ((i32) -> i32, i32) -> i32
      letalg.yield %3 : i32
    } -> i32 attributes {declCnt = 1 : i32}
    letalg.yield %0 : i32
  }
}
```

`lambda` is a callable op and `apply` is a call op.

### Elementwise tensors

The tensor frontend recognizes a bracket literal as a rank-1 integer tensor.
Its elementwise body supports `+`, `-`, `*`, and parentheses:

```ocaml
let ts = [1, 2, 3] in ts * ts + 2 * ts + 1
```

It infers `ts` as `tensor<i32>`, materializes `memref<3xi32>` input/output
buffers, and translates the scalar body to `letalg.tensor_map`. Tensor fixtures
use `@letalg:tensor` to assert this generated LetAlg IR.

- currying

```ocaml
let f x y = x + y + 10 in f 2
```

in LetAlg dialect
```llvm
module {
  func.func @test_function() {
    %0 = letalg.let (){
      %2 = letalg.lambda "f" (%arg0: i32,%arg1: i32){
        %5 = arith.addi %arg0, %arg1 : i32
        %c10_i32 = arith.constant 10 : i32
        %6 = arith.addi %5, %c10_i32 : i32
        letalg.yield %6 : i32
      } -> (i32, i32) -> i32
      %c2_i32 = arith.constant 2 : i32
      %3 = "letalg.apply"(%2, %c2_i32) : ((i32, i32) -> i32, i32) -> ((i32) -> i32)
      letalg.yield %3 : (i32) -> i32
    } -> (i32) -> i32 attributes {declCnt = 1 : i32}
    letalg.yield %0 : (i32) -> i32
  }
}
```

`%0 = letalg.let` return type is `(i32) -> i32`. This `let` op take function type `(i32, i32) -> i32` and only provide the first parameter and return the curried function.

## Passes

There only a few rewriting/optimization passes right now. It's in very primitive stage. An example of rewriting before and after

Current passes mainly works on closure and scope, like erase scope(`let`) and capture as parameters of closure. It will made easy to lower to next step low level dialect.

input is following. lambda `f` has a capture variable from outer closure.
```ocaml
let a = 1 in let f x = x + a + 10 in f 2
```

__before__. Following is initial form of letalg representation, which is nested. This nested representation is good expressive for input in natural because ml's syntax is deeply nested.
```llvm
func.func @test_function() {
  %0 = letalg.let (){
    %c1_i32 = arith.constant 1 : i32
    %2 = letalg.lambda "f" (%arg0: i32){
      %5 = arith.addi %arg0, %c1_i32 : i32
      %c10_i32 = arith.constant 10 : i32
      %6 = arith.addi %5, %c10_i32 : i32
      letalg.yield %6 : i32
    } -> (i32) -> i32
    %c2_i32 = arith.constant 2 : i32
    %3 = "letalg.apply"(%2, %c2_i32) : ((i32) -> i32, i32) -> i32
    letalg.yield %3 : i32
  } -> i32
  letalg.yield %0 : i32
}
```

__after__. All `let` ops are eliminated. The op structure is less nested but in a flat way.

```llvm
func.func @test_function() {
  %c1_i32 = arith.constant 1 : i32
  %0 = letalg.lambda "f" (%arg0: i32,%arg1: i32){
    %3 = arith.addi %arg1, %arg0 : i32
    %c10_i32 = arith.constant 10 : i32
    %4 = arith.addi %3, %c10_i32 : i32
    letalg.yield %4 : i32
  } -> (i32) -> i32
  %c2_i32 = arith.constant 2 : i32
  %1 = "letalg.apply"(%0, %c1_i32, %c2_i32) : ((i32) -> i32, i32, i32) -> i32
  letalg.yield %1 : i32
}
```

### Typed f32 execution (M4)

Dense rank-1/rank-2 f32 expressions and broadcasting are available through
`runShapedTensorF32CPU` and `runShapedTensorF32GPU`, with explicit float spans, owned results and the
`f32-ftz` numerical profile. See [usage and numerical contract](docs/f32-execution.md)
and [CPU validation evidence](docs/m4-a-acceptance.md) /
[Metal validation evidence](docs/m4-b-acceptance.md).
[Full M4 acceptance](docs/m4-acceptance.md) records the independent rational
binary32 oracle and real-device results: CTest 22/22 and strict Metal 1040/1040,
with zero skips.

### Sum reductions (M5)

`runSumI32CPU` / `runSumF32CPU` and their GPU counterparts execute global or single-axis sums with owned
rank-0/rank-1 results, defined empty identities and fixed-tree numerical order.
See [sum usage and numerical policy](docs/sum-execution.md) and
[CPU evidence](docs/m5-a-acceptance.md), [Metal evidence](docs/m5-b-acceptance.md)
and [map composition evidence](docs/m5-c-acceptance.md).
`sum(a * b, axis=1)` supports trailing-axis broadcasting and materialized execution.

[Full M5 acceptance](docs/m5-acceptance.md) records CTest 27/27 and strict
Apple M1 execution 1250/1250 with zero skips. Build `sum_walkthrough` to trace
`sum(a * b, axis=1)` through broadcasting and reduction; use `--metal`,
`--ir` and `--msl` to inspect execution and generated code.

### Map-to-sum GPU composition

Metal sum calls keep nontrivial map results on the device through all reduction
passes and copy only final results to the host. See [sum execution](docs/sum-execution.md),
[performance measurements](docs/sum-performance.md) and [M6 acceptance](docs/m6-acceptance.md).

### Rank-2 f32 matmul

`runMatmulF32CPU` / `runMatmulF32GPU` evaluate `matmul(a,b)` for dense row-major
`[M,K] * [K,N] -> [M,N]`, with explicit ascending-k f32 semantics and owned output.
See [API and numerical contract](docs/matmul-execution.md) and
[independent acceptance / real Metal baseline](docs/m7-acceptance.md).

### Reusable f32 matmul compilation

`compileMatmulF32CPU` / `compileMatmulF32GPU` return move-only owners for repeated
synchronous execution with new data and fixed names/shapes. CPU retains the JIT;
Metal retains the device, precise pipeline and queue. See
[usage and ownership](docs/compiled-matmul.md) and
[independent acceptance and separated measurements](docs/m8-acceptance.md).

`MatmulBufferPolicy::Reuse` optionally retains three exact-size Metal buffers
inside a compiled matmul object. Every call still uploads current input values
and returns independently owned results. See [buffer lifetime and measurements](docs/matmul-performance.md)
and [M9 acceptance](docs/m9-acceptance.md).

`MatmulKernel::Tiled16` explicitly selects a checked 16x16 shared-memory Metal
kernel with the same ascending-k numerical contract and both buffer policies.
Baseline remains the default. See [tiled usage and device limits](docs/tiled-matmul.md)
and [independent acceptance and paired measurements](docs/m10-acceptance.md).

### Composed tensor programs

`runTensorProgramF32CPU` / `runTensorProgramF32GPU` and their I32 counterparts
execute arithmetic, broadcasting, matmul and sum in a single lexical-let program:
`let y = matmul(x,w) + b in sum(y,axis=1)`. Every operator retains its numerical
contract and materializes its result. See [typed program usage](docs/tensor-programs.md)
and [independent CPU/Metal acceptance](docs/m11-acceptance.md).

`runTensorProgramF32ResidentGPU` / `runTensorProgramI32ResidentGPU` keep composed
intermediates and sum scratch on Metal, uploading needed inputs and reading only
the final computed output in one synchronous command buffer. The materialized
APIs remain available. See [resident plans and ownership](docs/resident-tensor-programs.md)
and [independent acceptance and matched measurements](docs/m12-acceptance.md).

`runTensorProgramF32OptimizedGPU` / `runTensorProgramI32OptimizedGPU` explicitly
select bounded exact-tree map fusion and disjoint private temporary reuse.
Unoptimized resident APIs remain the default reference. See
[optimization proof rules and APIs](docs/tensor-program-optimizations.md) and
[independent policy/performance acceptance](docs/m13-acceptance.md).

### Tensor language summary

| Area | Supported |
| --- | --- |
| Shapes | Dense, rank 0 to 8, trailing-axis broadcasting |
| Elementwise | `+ - * /`, unary minus, `min`, `max`, comparisons, `if` — see [elementwise operations](docs/elementwise-operations.md) |
| Elementary functions | `sqrt`, `exp`, `log`, `tanh` with [bounded error and fixed bits](docs/elementary-functions.md) |
| Shape changes | `transpose`, `reshape`, mostly without a copy — see [shapes and views](docs/shapes-and-views.md) |
| Movement and extrema | `slice`, `concat`, `gather`, `scatter_add`, `range`, `broadcast`, `min`, `max`, and several results — see [movement and results](docs/movement-and-results.md) |
| Linear algebra | `matmul` with batches, `sum` over one or all axes |
| Gradients | `grad loss (w, b)` in OCaml and through C — see [gradients](docs/gradients.md) |
| Interfaces | C++, [C](docs/c-api.md), [OCaml](docs/ocaml-binding.md) and its [`[%scone ...]` syntax](docs/ocaml-ppx.md) |
| Execution | CPU JIT and Metal, including [reusable sessions](docs/metal-sessions.md) |

The [roadmap](docs/roadmap.md) lists what comes next.
