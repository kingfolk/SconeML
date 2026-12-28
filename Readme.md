# SconeML

SconeML compiles tensor programs and compute kernels written in OCaml, and runs them on the
GPU of Apple silicon through Metal. A CPU backend gives the same results, bit for bit.

```ocaml
open Scone

(* One step of gradient descent for a linear model. *)
let step = [%scone fun x target w ->
  let error = matmul x w - target in
  let loss = sum (error * error) in
  let slope = grad loss w in
  loss, w - 0.05 * slope]

let () =
  let program = Kernel.compile F32 [|"x", [|4; 2|]; "target", [|4; 1|]; "w", [|2; 1|]|] step in
  let session = Session.create ~backend:Optimized program in
  let on_device shape values = Device.of_tensor (tensor_f32 ~shape values) in
  let x = on_device [|4; 2|] [|1.; 0.; 0.; 1.; 1.; 1.; 2.; 1.|] in
  let target = on_device [|4; 1|] [|2.; -3.; -1.; 1.|] in
  let w = ref (on_device [|2; 1|] [|0.; 0.|]) in
  for _ = 1 to 200 do
    w := (Session.launch_all session [|"x", x; "target", target; "w", !w|]).(1)
  done;
  Array.iter (Printf.printf "%.3f\n") (values_f32 (Device.to_tensor !w))
```

```text
2.000
-3.000
```

The [tutorial](docs/tutorial.md) goes from here to a trained network and a kernel of your own.

Development version: `0.11.0-dev`. The latest release is
[0.10.0](https://github.com/kingfolk/SconeML/releases/tag/v0.10.0); see the
[changelog](CHANGELOG.md).

## What it does

- **Tensor programs** in OCaml syntax: arithmetic, reductions, batched `matmul`, movement
  and [elementary functions](docs/elementary-functions.md) on i32, f32 and f16 tensors, with
  [gradients](docs/gradients.md) of any order. The compiler checks shapes and names the source
  line of an error.
- **Fixed results.** Every operation has a defined rounding, so the CPU and all Metal backends
  agree in every bit. Only the kernel [`Fast`](docs/fast-matmul.md), which you choose
  yourself, trades this for speed.
- **[Compute kernels](docs/kernels.md)** with threads, shared memory and barriers, as OCaml
  functions that OCaml code can specialize.
- **[Proofs](docs/kernel-verification.md)** that a kernel has no data race, no index
  outside its arrays, no undefined shared read, no inactive source lane and no endless loop, for all inputs and sizes. The
  shaders behind tensor programs are proven in the same way, all but `Fast`.
- **[Proofs of results](docs/kernel-equality.md)**: that a kernel computes the bits of a tensor
  program, for all inputs at given sizes, and for many kernels at all sizes. `sconeml check` does
  this [on the command line](docs/kernel-check.md) and answers in JSON, so that
  [agents](docs/agents.md) can write kernels that nobody has to read.
- **[Checked OCaml plans](docs/verified-plans.md)** use Lean to check small i32 and f32
  programs, such as `matmul x w + b`, from their text to the result, on the CPU and Metal, with
  a [list of what is assumed](docs/trusted-base.md). [One page](docs/guarantees.md) compares what
  these ways to run a program promise.
- **Work that stays on the device**: [sessions](docs/metal-sessions.md) compile once, and
  [device tensors](docs/device-tensors.md) pass results on without copies or waiting.
- **[Step times](docs/step-times.md)** show which lines of the source take how long on the GPU.

The examples include a [Transformer](docs/movement-and-results.md#the-transformer-example) and
[its training](docs/gradients.md#the-training-example), and
[GPT-2](docs/model-files.md#gpt-2) with its published weights. Programs can also be built and
run from [C](docs/c-api.md), C++ and the [command line](docs/tensor-program-cli.md).

## Install

| System | What runs | How |
| --- | --- | --- |
| Apple silicon, macOS 15 or later | everything | [package](docs/install.md) for opam, C and the command line, without LLVM |
| Linux, x86-64 and arm64 | the CPU backend and the verifier | [build](docs/tensor-program-cli.md#linux) |

The OCaml library needs OCaml 5.4 or later.

## Build from the sources

On a Mac with CMake, and with `llvm@22`, `zstd` and, for the tests, `z3` from Homebrew:

```sh
LLVM_PREFIX="$(brew --prefix llvm@22)"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="$LLVM_PREFIX/bin/clang" \
  -DCMAKE_CXX_COMPILER="$LLVM_PREFIX/bin/clang++" \
  -DCMAKE_OBJCXX_COMPILER="$LLVM_PREFIX/bin/clang++" \
  -DLLVM_DIR="$LLVM_PREFIX/lib/cmake/llvm" \
  -DMLIR_DIR="$LLVM_PREFIX/lib/cmake/mlir" \
  -DCMAKE_PREFIX_PATH="$(brew --prefix zstd)"
cmake --build build --parallel 3
./build/sconeml --program examples/programs/matmul-bias.scone \
  --inputs examples/programs/matmul-bias.json
tools/validate.sh build
```

The last line runs the [tests](docs/testing.md). Building and testing the OCaml library is
described [with the binding](docs/ocaml-binding.md#build-and-run).

## Documentation

The [index](docs/README.md) names all guides. The [roadmap](docs/roadmap.md) says what may come
next, and the [history](docs/history/README.md) how the project got here.

## Limits

- Shapes are fixed when a program is compiled, and tensors are dense, up to rank 8.
- The only GPU backend is Metal. Measurements in the documents come from one Apple M1.
- The C interface is stable within ABI 1. The C++ and OCaml interfaces may still change
  between versions.

SconeML is available under the [MIT license](LICENSE).
