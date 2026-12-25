# OCaml typed graph binding

`bindings/ocaml` is a Dune package (`sconeml`, module `Scone`) over C ABI 1. It
constructs graphs without generating or parsing SconeML source. OCaml phantom
types distinguish i32/f32 builders, expressions, programs and tensors; matmul
accepts only f32 expressions. The core verifier remains responsible for shapes,
axes, bounds and numerical contracts. Combining expressions from different
builders fails even if their local numeric IDs happen to match.

## Build and run

The [package](install.md#ocaml) installs this binding with opam, without LLVM. To work on
SconeML itself, build the C ABI library first in the configured compiler tree:

```sh
cmake --build build --target SconeMLCAPI --parallel 3
opam init --bare --no-setup -y
opam switch create sconeml ocaml-system -y
opam install --switch sconeml dune ppxlib -y
opam exec --switch sconeml -- tools/validate-ocaml.sh build
opam exec --switch sconeml -- tools/validate-ocaml.sh build --require-metal
```

The switch creation commands are one-time setup; reuse an existing compatible
switch instead. Local acceptance uses OCaml 5.5.2 and Dune 3.25.0. The package
requires OCaml >=5.4, Dune >=3.15 and ppxlib >=0.39; those minimum versions are not separately
verified by this acceptance. The script sets absolute `SCONEML_INCLUDE_DIR` and
`SCONEML_LIBRARY_DIR` for Dune's C stubs and linker, builds all binding targets,
always executes the tests (not just a cached test alias) and checks negative
compilation cases. The current validator also checks the PPX and installed public
package from a separate consumer project. CI runs it after C/C++ acceptance. CMake's ordinary build
continues to work without an OCaml installation.

For another Dune consumer, install the [package](install.md#ocaml), or depend on `sconeml`
and configure the include/library directories for the separately built C ABI.

`finish_all` makes a program with [several
results](movement-and-results.md#several-results), which `execute_all`,
`Session.run_all` and `Session.launch_all` return as arrays. `gradients loss
values` adds the [derivatives](gradients.md) of a number to the graph.

Module `Compute` holds [compute kernels](kernels.md) and device buffers. Module
`Device` holds [device tensors](device-tensors.md), which sessions and kernels
share without host copies. Module `Tune` [selects the fastest
kernel](autotune.md) of several by measuring them. `Session.profile` measures the [device
time of each step](step-times.md) of a program.

## Example

```ocaml
open Scone
let program =
  let b = create F32 [|"x",[|2;3|]; "w",[|3;4|]; "b",[|4|]|] in
  Fun.protect ~finally:(fun () -> close_builder b) (fun () ->
    let x = input b 0 and w = input b 1 and bias = input b 2 in
    finish (sum ~axis:1 (add (matmul x w) bias)))
(* execute ~backend:Resident program [|"x",x_data; "w",w_data; "b",bias_data|] *)
```

`tensor_i32` and `tensor_f32` create owning tensors from host arrays. `tensor_bits`
accepts explicit int32 bit patterns and a dtype witness. Shape/count checks occur
before execution. F32 host values round to binary32; input subnormal/nonfinite
bits are preserved. `f32 builder value` creates a finite scalar constant with
signed FTZ normalization; `constant_bits` requires already-normalized constant
bits. No implicit i32/f32 conversion occurs. `bits` and `shape` return copies;
`values_f32` decodes a result to OCaml floats.

`execute` selects CPU by default, or explicit Metal/Resident/Optimized. Tiled16
is available only with the existing f32 Metal policy. Unavailable Metal fails;
there is no CPU fallback. Builder/program owners retain graphs, not compiled
pipelines or persistent device buffers.

Use `Session.create` with Resident (default) or Optimized to retain compiled
Metal resources across `Session.run` calls. It owns a program snapshot and
survives `close_program`; `Session.close` is idempotent and synchronized with
use across domains. `run_with_statistics` exposes native creation/allocation
counters. See the [session guide](metal-sessions.md) for a PPX example, ownership
and evidence that warm execution performs zero compilation calls.

## Ownership, GC and concurrency

Abstract native owners use custom blocks with finalizers. `close_builder` and
`close_program` release deterministically and are idempotent. Later operations
on a closed owner raise `Invalid_argument`. Expressions keep their builder
reachable, and finished programs own independent graph snapshots. Result data
is copied to an OCaml-managed Bigarray and survives owner release and GC.
The temporary native result is released with `Fun.protect`, including when
result copying raises. No callback or retained OCaml heap pointer crosses the
native execution boundary.

Per-owner mutexes serialize construction/use and explicit close across OCaml
domains. CPU map/sum/matmul share one native-target initialization guard across
operator families; a separate cold-start C ABI test runs those families from
three native threads before any CPU execution has warmed initialization. Native custom-block roots remain registered during calls. Execution on
host tensors keeps the calling domain's runtime lock, because the C arguments
borrow OCaml names. Launches on device memory return after submission, and reads
of device memory release the lock while they wait.
Input records/shapes are private copies, and tensor storage is immutable through
the public interface. Unsafe `Obj`/`Bytes` aliases are outside that contract.

C ABI failures raise `Scone.Error(status, message)` with the C status code.
OCaml-side misuse (mixed builder owners, closed owners, invalid tensor storage)
raises `Invalid_argument`. Ordinary OCaml construction calls remain available alongside the
[restricted PPX](ocaml-ppx.md).

## Acceptance

The binding suite checks independent i32 and f32 values, all explicit Metal
backends and matmul kernels, input updates, results after close, repeated close,
GC compaction/finalization, shape/signature failures, cross-builder rejection,
signed FTZ and 400 concurrent uses plus concurrent close of one program.
Separate compiler tests reject integer matmul, mixed dtype addition/input and
builder/program owner confusion. Physical OOM/finalizer leak instrumentation
is not claimed.

Local acceptance on Apple M1 with OCaml 5.5.2/Dune 3.25.0 passed the full binding
suite with required Metal, including all backends/kernels, concurrent operations
and the four independent compile-time rejection cases.

M19 adds two session-specific compile-time rejection cases (six in total),
repeated real-device sessions, explicit close/GC and cross-domain session use.
The installed public-package consumer also exercises `Session`.
