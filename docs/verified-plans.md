# Checked OCaml plans

`Scone.Verified` lowers a small, closed fragment of a real `[%scone]` graph.
A separate Lean executable checks the generated instructions against the
source before they can run and checks the queue trace before returning
each result. Build it with Lean 4.24.0 and Lake. The checker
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
`Verified.evidence`. Pass the list as an argument vector. Some arguments contain
spaces and newlines. The 0.8 protocol starts with `scone2 graph n a b reduce`.
Use the matching checker for each binding. The 0.7 `scone1` format has no
graph or emitted code, so the new checker rejects it.

The binding takes two independent readings under the program lock.
`sconeml_program_affine_i32` proposes the length, constant word bits and
scalar result flag. `sconeml_program_i32_graph` exports the original nodes in
storage order with operand IDs. Its output fits in `SCONEML_I32_GRAPH_CAPACITY`
bytes. For example, `3,5,0:0,1:7,4:0:1,1:5,2:2:3,6:4` gives a vector length
of three, result node five, and six nodes for `sum(x * 7 + 5)`. The first
number of each node is its C operation code. The remaining numbers give the
input ID, constant bits or operand IDs. Lean follows those edges and checks
the resulting expression, length and rank against the proposal.

The rest of the arguments are two lists of the same length. First come
the stages, each with colon-separated decimal fields.

| Fields | Meaning |
| --- | --- |
| op, a, b | multiply (0), add (1), affine (2), adjacent pair (3). Unused fields are zero |
| gpu, src, dst | device bit, live input slot, distinct output slot |
| version, waitFor, transfer | input version, dependency on that version, change of device |
| count, guard, offset, groups | logical input length, output length, store offset, number of groups |

Then comes one instruction string per stage. A host string gives the loop
length, output offset and serialized expression tree. The host evaluates
that same immutable tree. A Metal string is the exact kernel text passed
to the C API. The binding builds the text once. Lean constructs the expected
instructions independently and requires byte equality before the binding
creates any pipeline. The checker can validate a GPU plan on a CPU-only
machine. Actually running GPU stages requires Metal.

Width is 1 on the CPU and 32 on Metal. Each output has exactly one writer.
A final odd element is added to zero. Empty sum yields one zero. Each
pass halves the live prefix rounded up. Private slot capacities are the
maximum lengths assigned to them. The serial plan can alternate two slots.
The device queue orders dependent Metal operations. A host read waits for
all outstanding submissions of the plan and a host write completes before
the next launch. Reads and launches propagate errors. The binding attempts
to drain outstanding work and closes the private buffers on exceptional
exits too.

## Queue evidence

`Verified.run_with_evidence plan x` returns the tensor and a list of arguments
for replay. The list starts with `queue`, followed by a comma-separated event
stream as one argument, then the complete `Verified.evidence plan` list.
The checker must exit successfully and print `queue accepted`. Both run
functions start a checker process on each successful execution. Keep the
checker at the trusted path for the lifetime of the plan.

| Event | Observation |
| --- | --- |
| `w:slot:bytes` | Host write at offset zero |
| `g:ticket:src:dst:writer:gx:gy:gz:tx:ty:tz` | Device submission, group counts and threads per group on each axis |
| `c:ticket` | Successful completion observed when draining the plan |
| `r:slot:bytes:writer` | Host read at offset zero |
| `s` | Queue finished |
| `d:slot` | Private buffer released |

Tickets increase in submission order and can have gaps from other runs.
Writer zero means a host-produced prefix or a fresh zero buffer. Completion
events report checks in submission order. Hardware may have finished earlier
and multiple submissions can share one Metal command. An empty grid issues
no ticket. The log contains no tensor data.

The runtime records both triples from the same grid it passes to Metal.
A GPU event must match `(groups,1,1)` and `(32,1,1)` in the accepted plan.
For example, a 65-element map launches three groups of 32 threads. Its first
pair stage produces 33 values and launches two groups. Changing that stage
to four groups of 16 fails replay even though both grids have 64 threads.
Earlier development traces that omit the six dimensions fail GPU replay.
Rebuild the checker and runtime together.

The C recorder attaches to 1–65 distinct fresh buffers in slot order via
`sconeml_queue_trace_create`. Serialize all operations for a trace. Call
`sconeml_queue_trace_finish` before releasing the buffers, then obtain the
borrowed string from `sconeml_queue_trace_events` and keep the trace alive
until done with it. Finally call `sconeml_queue_trace_release`. A failed
device submission, early release or overflow prevents publication. Recording
is specific to these private slots and adds no global device synchronization.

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

[The translation proof](../proof/Scone/Translation.lean) extends this result.

- `graph_result` proves agreement with a direct node-by-node evaluation,
  distinguishing a one-element vector from a scalar.
- `lower_sound` and `grid_sound` connect the lowered expression and its
  guarded reads to each stage. `code_refines` composes the stages across
  slot reuse, including invalid values from failed producers.
- `translation_sound` proves that accepted instruction strings match the
  reference emitter. Executing the corresponding lowered formulas returns
  the input graph’s result if all stages succeed, and no value otherwise.

[The queue proof](../proof/Scone/Queue.lean) covers decoded runtime events.
The checker reconstructs the expected slot accesses, byte counts and producer
tickets from the plan and the observed submission IDs. `audit_safe` proves
that each host access has no pending submissions. `Safe.accounted` proves
that completion tickets match submissions in order before any retirement,
then each private slot retires once. `audited_translation_sound` combines
this property with the translation theorem.

## Parallel execution

[The lane model](../proof/Scone/Interleaving.lean) allows each stage to
finish its lanes in any permutation of the complete grid. This includes
the inactive lanes of a partial last group. The check is symbolic. It
requires neither a log of thread timings nor enumeration of the grid.

- `audit_sound` matches all submitted grids in order to the nonempty GPU
  stages. `global_ids` maps the group and local coordinates to each global
  thread index exactly once.
- `read_addresses` shows that selected loads stay within the live source
  prefix and cannot alias the destination. `prefix_reads` permits arbitrary
  stale data in the source tail. `stores_sound` proves that the active
  prefix gets the lowered values and all other destinations stay unchanged.
- `reduction_order` relates compact pair passes to the fixed binary tree
  and the [strided scratch model](../proof/Scone/Parallel.lean). Odd inputs
  have a zero right leaf. The empty sum produces one zero.
- `parallel_translation_sound` ties the recorded grids, queue lifetime,
  exact instruction strings and graph result together. The result is
  independent of the lane order even when slots are reused. A failed
  stage still invalidates the result.

The model assumes each dispatched lane executes once, with an immutable
source for that stage. It covers the generated i32 map and pair kernels.
It makes no claim about arbitrary kernels with barriers or floating-point
reassociation.

## Trust boundary

These proofs assume faithful snapshots, event recording and completion
reports, wire parsers, the checker binary, the host interpreter and C kernel
parser. Offline replay checks consistency and cannot authenticate a log.
Metal stages additionally pass [kernel verification](kernel-verification.md).
Native code generation, physical queue ordering, allocation and pooling,
drivers and hardware remain assumptions. This opt-in path uses no automatic tuning,
fast math or implicit fallback.
