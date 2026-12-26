# Checked OCaml plans

`Scone.Verified` lowers a small, closed fragment of a real `[%scone]` graph.
A separate Lean executable checks the generated instructions against the
source before they can run. Build it with Lean 4.24.0 and Lake. The checker
has no third-party Lean dependencies.

```sh
(cd proof && lake build)
python3 proof/check.py
```

After [building the OCaml binding](ocaml-binding.md#build-and-run), run
`bindings/ocaml/_build/default/test/verified_contracts.exe "$PWD/proof/.lake/build/bin/sconeml-proof"`.
Add `--require-metal` to require all four combinations of devices. The CPU
path runs without a GPU or solver. The GPU stages also need z3.

## Example

```ocaml
open Scone
let compute ~checker x =
  let p = Kernel.compile I32 [|"x", shape x|] [%scone fun x -> sum (x*3+1)] in
  let plan = Fun.protect ~finally:(fun () -> close_program p) (fun () ->
    Verified.compile ~checker ~map:GPU ~reduce:Host p) in
  Fun.protect ~finally:(fun () -> Verified.close plan) (fun () ->
    Verified.run plan x)

let () =
  Option.iter (fun checker ->
    let x = tensor_i32 ~shape:[|3|] [|1l;2l;3l|] in
    assert (bits (compute ~checker x) = [|21l|]))
    (Sys.getenv_opt "SCONEML_METAL_CHECKER")
```

Set `SCONEML_METAL_CHECKER` to the trusted executable path to run this example on Metal. For [1, 2, 3] the result is the
scalar 21. No shell evaluates the path or the plan. Input must be a single
rank-one i32 tensor. The accepted graph has a multiplication by an i32
constant, addition of an i32 constant and optionally a sum to a scalar.
Extra nodes, reordered arithmetic and implicit conversions are rejected.
Both placements default to Host. Set `~fuse:false` to split the maps or
`~reuse:false` to give each stage a new slot.

## Translation validation

[The checker](../proof/Main.lean) parses exactly the arguments exposed by
`Verified.evidence`. The first five are `scone1 n a b reduce` (constants as
unsigned word bits). Each remaining argument describes one executable stage,
in order, with colon-separated decimal fields.

| Fields | Meaning |
| --- | --- |
| op, a, b | multiply (0), add (1), affine (2), adjacent pair (3). Unused fields are zero |
| gpu, src, dst | device bit, live input slot, distinct output slot |
| version, waitFor, transfer | input version, dependency on that version, change of device |
| count, guard, offset, groups | logical input length, output length, store offset, number of groups |

Width is 1 on the CPU and 32 on Metal. Each output has exactly one writer.
A final odd element is added to zero. Empty sum yields one zero. Each
pass halves the live prefix rounded up. Private slot capacities are the
maximum lengths assigned to them. The serial plan can alternate two slots.
The device queue orders dependent Metal operations. A host read waits for
its producer and a host write completes before the next launch. Reads and
launches propagate errors. All slots retire on success or failure.

## Scope of the proofs

[The Lean development](../proof/Scone.lean) proves the following for any
accepted plan, any input of the given length and arbitrary old slot contents.

- `accepted` relates the slot machine to the source with 32-bit modular arithmetic.
  `pairs_sum` and `operations_sound` cover the tree and fused or separate maps.
- `launch_sound`, `guarded` and `pair_indices` establish the thread-to-output
  relation, unique writers, the guarded loads and the index arithmetic.
- `ordered` gives a trace of the required dependencies and transfers.
  `placement_independent` proves equal results across accepted placements.
- `checked_dispatch` models an asynchronous failure as an invalid output.
  For any initial contents of all other slots, a failed producer invalidates
  the observable result, even across device transfers and slot reuse.

The theorem starts at the extracted affine source and ends at stage IR.
It trusts the graph recognizer, serialization, checker binary, OCaml
runtime and lowering of a stage to the host loop or Metal kernel. GPU stages
additionally pass [kernel verification](kernel-verification.md) before use.
Device queue ordering, memory management, drivers and hardware remain
assumptions. The proof does not cover arbitrary PPX expansions, unrelated
resident optimizations or the native instruction stream. This opt-in
path uses no automatic tuning, fast math or implicit fallback.
