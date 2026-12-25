# The first language

SconeML began as an experiment: a small ML language as an MLIR dialect. This page describes
what is left of it. It is separate from [tensor programs](tensor-programs.md), and nobody
extends it at present.

## Language

Programs are expressions over i32 numbers:

- `let x = 1 in ...` and functions, `let f x y = ... in ...`, also nested;
- `+`, `-`, `*`, parentheses and calls such as `f 2`;
- `if c then a else b`, which takes `a` if `c` is **zero**.

A bracket literal such as `[1, 2, 3]` is a rank-1 tensor, on which arithmetic works element by
element: `let ts = [1, 2, 3] in ts * ts + 2 * ts + 1`.

The parser in `src/parser` is a proof of concept. It does not check everything, and may crash
with programs outside this list.

## The dialect LetAlg

`src/dialect` defines the dialect `letalg`, whose operations keep the form of the source:

| Operation | Meaning |
| --- | --- |
| `letalg.let` | a scope, with a region that yields the value of the body |
| `letalg.lambda` | a function, which may use values of the scopes around it |
| `letalg.apply` | a call; with fewer arguments than parameters, its result is a function |
| `letalg.yield` | the value of a region |
| `letalg.tensor_map` | a scalar computation for every element of tensors |

For example, `let a = 1 in let f x = x - a + 10 in f 2` becomes

```mlir
%0 = letalg.let (){
  %c1_i32 = arith.constant 1 : i32
  %1 = letalg.lambda "f" (%arg0: i32){
    %3 = arith.subi %arg0, %c1_i32 : i32
    %c10_i32 = arith.constant 10 : i32
    %4 = arith.addi %3, %c10_i32 : i32
    letalg.yield %4 : i32
  } -> (i32) -> i32
  %c2_i32 = arith.constant 2 : i32
  %2 = "letalg.apply"(%1, %c2_i32) : ((i32) -> i32, i32) -> i32
  letalg.yield %2 : i32
} -> i32 attributes {declCnt = 2 : i32}
```

Two passes in `src/conversion` make this flat. `UnwrapLet` removes the scopes, and
`ClosureConversion` turns the captured `a` into a parameter of `f`:

```mlir
%c1_i32 = arith.constant 1 : i32
%0 = letalg.lambda "f" (%arg0: i32,%arg1: i32){
  %2 = arith.subi %arg1, %arg0 : i32
  %c10_i32 = arith.constant 10 : i32
  %3 = arith.addi %2, %c10_i32 : i32
  letalg.yield %3 : i32
} -> (i32) -> i32
%c2_i32 = arith.constant 2 : i32
%1 = "letalg.apply"(%0, %c1_i32, %c2_i32) : ((i32) -> i32, i32, i32) -> i32
```

`LowerToLLVM` translates the result to the LLVM dialect, which runs on the CPU. It supports
functions without captured variables that are called with all arguments. Programs with captures
or partial application have the forms above but cannot run.

`./build/mlir_example` prints all stages of `let f x = x + 10 in f 2`.

## Tensor literals

A tensor literal goes the way that later became the one of the [functions for host
data](external-tensor-input.md): `letalg.tensor_map` runs on the CPU as a loop through LLVM, or
on Metal through [GPU kernel IR](gpu-kernel-lowering.md), an [exporter](metal-exporter.md) and a
[runtime](metal-runtime.md). The body of a map contains i32 constants, additions, subtractions
and multiplications, which wrap, and nothing from outside the map.

## Tests

The files `test/*.ml` contain a program with the expected IR or result, and `test/semantics`
checks the rules of `letalg.tensor_map`. The pipelines `letalg`, `letalg-opt` and `scalar-cpu`
are described in [testing](testing.md#pipelines).

```sh
./build/tester --file lambda_capture.ml
./build/tester --suite test/tensor --run cpu
```

## What was planned

Mutable variables, variants, tuples and lists, inlining of functions, and an efficient stack
frame were ideas for this language. None of them exists.
