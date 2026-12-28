# Restricted OCaml tensor PPX

The Dune rewriter `sconeml.ppx` converts `[%scone ...]` expressions into typed
`Scone` graph construction. It produces an immutable kernel descriptor; native
compilation/execution occurs only after explicit `Scone.Kernel.compile` and
`Scone.execute` calls. It neither emits SconeML source strings nor compiles
arbitrary OCaml functions to GPU code.

```lisp
(executable
 (name main)
 (libraries sconeml)
 (preprocess (pps sconeml.ppx)))
```

```ocaml
open Scone
let computation =
  [%scone fun x w b ->
    let y = matmul x w + b in
    sum ~axis:1 y]
let program = Kernel.compile F32
  [|"x",[|2;3|]; "w",[|3;4|]; "b",[|4|]|] computation
let ones shape = tensor_f32 ~shape (Array.make (Array.fold_left ( * ) 1 shape) 1.)
let result = execute ~backend:Resident program
  [|"x",ones [|2;3|]; "w",ones [|3;4|]; "b",ones [|4|]|]
let () = Array.iter (Printf.printf "%g\n") (values_f32 result)
```

```text
16
16
```

Parameter names declare all inputs. `Kernel.compile` accepts the signature in
any order, requires exactly one entry for each declared name, creates the builder
in declaration order and closes it after producing an independent program.
They have ASCII letters, digits and underscores, and are no words of the [text form](tensor-program-cli.md),
such as `sum`, `matmul` or `axis`. Local names can be any names of OCaml.
A parameter can name its [type](element-types.md), as in `fun (tokens : i32) x ->
...`; such kernels are compiled by `Kernel.compile_any`.
Tensor binding order at execution remains independent. Constant-only expressions
are also supported: `[%scone -2147483648 - 1]` compiles with an empty signature.

## Supported expressions and types

The subset contains input/local variables, signed decimal i32-range integer
literals, OCaml float literals, f16 literals such as `1.5h`, `to_i32`, `to_f32` and
`to_f16`, `+`, `-`, `*`, `/`, unary `-`, `min a b`, `max a
b`, `sqrt`, `exp`, `log`, `tanh`, the comparisons `<`, `<=`, `>`, `>=`, `=` and
`<>`, `matmul a b`, the reductions `sum a`, `min a` and `max a` with optional
`~axis` and `~keep`, `transpose a`, `transpose ~axes:[|...|] a`, `reshape
~shape:[|...|] a`, `broadcast ~shape:[|...|] a`, `slice ~axis ~start ~stop a`,
`concat ~axis [a; b]`, `gather ~axis a indices`, `scatter_add
~axis ~size a indices`, `range n`, `if c then a else b`, and nonrecursive lexical `let`, including `let ... and ...`. Labels may stand
before or after the operand. A tuple at the end of the expression makes a program
with [several results](movement-and-results.md#several-results). `grad loss (w, b)`
gives [gradients](gradients.md). Parentheses
retain their normal grouping. See [elementwise
operations](elementwise-operations.md), [elementary
functions](elementary-functions.md), [shapes and views](shapes-and-views.md) and
[movement and extrema](movement-and-results.md) for their exact semantics. Comparisons give 1 or 0 tensors, and `if` selects
elements after evaluating both branches; its `else` is required.

A `let` can also define a local function of unlabelled variables:

```ocaml
[%scone fun x ->
  let clamp lo hi v = min (max v lo) hi in
  clamp (-1) 1 x]
```

It is an ordinary OCaml function over expressions, so each call builds its own
nodes. Calls must supply every argument, and a local function is not a value.

Recursion, patterns other than names and tuples of names, and anonymous functions
are rejected. A free value must be an input or a host value, as described below;
no implicit host capture occurs. Input identifiers use ASCII
letters/digits/underscores and remain subject to core naming restrictions.

## Functions and host values

`let%tensor` defines a function over expressions, at the top level or in OCaml
code. Tensor expressions call it by name, also from another module.

```ocaml
let%tensor normalize ~epsilon gain x =
  let%comptime width = dim x (-1) in
  let centered = x - sum ~axis:(-1) ~keep:true x / [%comptime width] in
  let variance = sum ~axis:(-1) ~keep:true (centered * centered) / [%comptime width] in
  centered / sqrt (variance + [%comptime (epsilon : float)]) * gain
let kernel = [%scone fun x gain -> normalize ~epsilon:1e-5 gain x]
```

- Unlabelled parameters and arguments are tensors, or tuples of them; at least
  one is required. A function may return a tuple, which `let a, b = f x in`
  separates.
- Labelled parameters and arguments are host values: ordinary OCaml code that
  runs while the graph is built. So are the arguments of `~axis`, `~axes`,
  `~shape`, `~start`, `~stop` and `~keep`, and the count of `range`.
- `[%comptime e]` inserts a host `int` as a number of any dtype. Write
  `[%comptime (e : float)]` for a `float`, which makes the program f32.
- `let%comptime n = e in` names a host value, and `if%comptime c then a else b`
  builds only one branch.
- Host code reads the shape of a tensor with `dim x axis` and `dims x`.
- `w.query` is a tensor of a host record, such as the weights of a layer.

The function is an ordinary OCaml function on `Scone.expr`, so OCaml code can also
call it on expressions of a builder, for instance once for each layer of a list.
A failure names the source line of the operation that failed.

The region uses tensor operators regardless of ordinary OCaml arithmetic
operator bindings. Generated calls are checked by OCaml: matmul requires f32,
and explicit i32/f32 constants cannot be mixed. Unsuffixed signed i32-range
integer literals select the builder's dtype; their f32 conversion is exact to
binary64 before binary32 rounding. `1l` explicitly selects i32. Float literals
use their OCaml binary64 value, then the binding's binary32 conversion and signed
FTZ; they do not promise direct decimal-to-binary32 single-rounding semantics.
The core's operation boundaries, i32 wrapping and f32 profiles are unchanged.
For arbitrary bit patterns or numeric ingestion policies, use the construction
API and typed tensor inputs outside the region.

A descriptor is generated as an immutable constructor containing an input-name
list and a construction function. This makes generic definitions nonexpansive
under OCaml's value restriction: one arithmetic definition can be compiled for
both i32 and f32 when its operations allow that. Matmul and explicit scalar types
constrain the descriptor normally. Public `Kernel.make` also supports manually
written construction functions; the restricted-language guarantees apply to
PPX regions, and compile checks that the returned expression belongs to its
own builder.

## Ordering, sharing and diagnostics

Lexical lets construct their RHS once and preserve shared node IDs. Operand
construction is explicitly sequenced left-to-right with fresh let bindings,
independently of OCaml's function-argument evaluation order. Generated names
avoid variables appearing in the payload. Unused computations remain in the
prepared graph, following the existing strict evaluation contract. OCaml's
ordinary unused-variable warnings still apply; `_unused` is useful for an
intentional unused let binding.

Unsupported syntax and captures are rejected at their original source locations.
Generated AST retains those locations so dtype errors also point to the region.
Each construction operation carries its file/line/column; core shape/bounds
errors during `Kernel.compile` become source-located `Scone.Error` messages.
This does not attach a location map to native code or promise source locations
for later device/driver execution failures.

`let%kernel` and `let%cube` of the same PPX define [compute kernels](kernels.md).
`[%verified ...]` accepts a smaller language and also keeps the text of the program, so that
[Lean can compare it](verified-plans.md#source-programs) with the graph.

## Build and acceptance

Add `ppxlib >=0.39` to the binding's OCaml environment, then use:

```sh
opam install --switch sconeml dune ppxlib -y
opam exec --switch sconeml -- tools/validate-ocaml.sh build --require-metal
```

With `--require-metal` it needs the [checker of verified plans](testing.md).
The validator runs the ordinary binding suite, compiler type checks, PPX
construction/execution checks and 57 independent source-located negative
compilation cases. Tests observe actual construction calls to verify sharing,
left-to-right order and retained unused work, and exercise lexical shadowing,
fresh names, generic dtype instantiation, constants/FTZ, signature reordering
and source-located shape errors. Independent expected results are checked on
CPU and all three explicit Metal backends with both matmul kernels and updated
inputs.

The script also installs the public Dune package into the build directory and
builds/runs `examples/ocaml-consumer` as a separate project against those installed
public names, including its required-Metal mode. The [package](install.md#ocaml)
installs the PPX without LLVM. See the [binding](ocaml-binding.md) and the [C ABI](c-api.md)
for the surrounding interfaces.
