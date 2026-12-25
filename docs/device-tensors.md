# Device tensors and asynchronous execution

A program whose inputs and outputs stay in device memory needs no upload and no
readback between dependent calls, and the host does not wait for each of them.
`Scone.Device` holds such tensors. Compiled sessions and compute kernels share
them:

```ocaml
open Scone
let%kernel halve (x : f32 output) =
  let i = global_id.x in
  if i < Array.length x then x.(i) <- 0.5 * x.(i)

let () =
  let program = Kernel.compile F32 [|"x",[|2;2|];"w",[|2;2|]|]
    [%scone fun x w -> tanh (matmul x w) + x] in
  let layer = Session.create ~backend:Optimized ~kernel:Auto program in
  let halve = Compute.compile ~backend:Metal halve in
  let w = Device.of_tensor (tensor_f32 ~shape:[|2;2|] [|0.5;-1.;1.;0.25|]) in
  let x = ref (Device.of_tensor (tensor_f32 ~shape:[|2;2|] [|1.;2.;3.;4.|])) in
  for _ = 1 to 100 do
    x := Session.launch layer [|"x", !x;"w",w|];
    Compute.launch halve ~groups:(4,1,1) (Device.buffer !x)
  done;
  Array.iter (Printf.printf "%g\n") (values_f32 (Device.to_tensor !x))
```

```text
-2.77074e-08
6.2306e-08
-6.14462e-08
6.52905e-08
```

`Session.launch` returns without waiting for the device. `Device.to_tensor`
waits for the work that its tensor depends on, and for nothing else. Results
have the same bits as those of `Session.run`.

| OCaml | C ABI | C++ |
| --- | --- | --- |
| `Session.launch ?into session inputs` | `sconeml_session_launch` | `TensorProgramMetalSession::launch` |
| `Device.of_tensor`, `to_tensor`, `create` | `sconeml_buffer_write`, `read`, `create` | `runtime::DeviceBuffer` |
| `Device.synchronize` | `sconeml_synchronize` | `runtime::synchronize` |
| `Device.memory_statistics`, `trim_memory` | `sconeml_memory_get_statistics`, `trim` | `runtime::memoryStatistics`, `releasePooledMemory` |

`Device.buffer` and `Device.of_buffer` convert to and from the buffers of
[compute kernels](kernels.md) without copying: both are one memory.

## Order and waiting

- Work takes effect in the order of the calls. Sessions, kernels and copies use
  one command queue of the process, and the device runs work that shares a
  buffer in submission order.
- Reading a tensor waits for its last writer. Replacing all its values never
  waits: if the device still uses the old memory, the tensor gets other memory.
  A partial `Buffer.write` waits for all uses.
- `Session.run` and other calls on host tensors remain synchronous. They can be
  mixed with launches of the same session.
- With 32 unfinished commands, a further launch waits until one finishes, so a
  loop cannot run ahead without bound.
- The `CPU` backend of kernels works on the same buffers. It first waits for the
  device.

## Commands

A Metal command buffer costs the host about 0.03 ms, more than many small
kernels take. Launches, also of different sessions and kernels, therefore share
one while the device is busy (M28):

- If fewer than two commands are in flight, a launch goes to the device at once.
- Otherwise it joins the open command. That one is committed when it holds about
  1 ms of work, when an earlier command finishes, or when a thread waits for the
  device. No launch needs a further call to start.
- The time of a launch is estimated from earlier launches of the same session or
  kernel, per group of threads. The first launch runs alone. So does each launch
  of 1 ms or more, which keeps commands far below the time limit of the system.

`command_buffers` in the statistics of a session launch is 1 if the launch began
a command and 0 if it joined one.

## Failures

A binding with a wrong name, shape or element count is rejected by the call
itself. A failure of the device appears later: reading a result of the failed
work raises it, and so does reading anything computed from that result. Launches
in one command fail together. Other work that shares no data with them is
unaffected. Replacing the values makes a tensor usable again. `Device.synchronize` waits for everything and raises the first
failure since the last call, also one of a result that is never read.

## Memory

Device memory comes from one pool of the process. A buffer takes memory at its
first use. Closing it, or its collection by the OCaml garbage collector, returns
the memory to the pool, even while the device still uses it: later device work
can take it at once, because it runs after the earlier work. Memory for host
access is taken only when idle. Sizes are rounded up to one of eight steps per
power of two, so buffers of similar sizes share memory. The pool keeps at most
1 GiB; `Device.trim_memory` empties it.

The garbage collector accounts for the size of device tensors, but it cannot
know when device memory is scarce. In a long loop, close intermediate tensors,
or alternate between two of them with `~into`. This loop overwrites both tensors
that it is given:

```ocaml
let rec iterate session w x spare = function
  | 0 -> x
  | n -> iterate session w (Session.launch ~into:spare session [|"x",x;"w",w|]) x (n-1)
```

A session keeps the memory of its intermediate results between calls, as
described in the [session guide](metal-sessions.md). These buffers do not come
from the pool. Its constants are uploaded once for all launches.

## Concurrency

Every OCaml value has its own lock, so domains can share sessions, kernels and
tensors. A read releases the OCaml runtime lock while it waits. In C and C++,
serialize calls that use the same session or buffer; others may run in parallel.

## Measurements

`bindings/ocaml/bench/device_bench.ml` runs 32 dependent calls and ends with the
result in host memory. "Host" passes every intermediate result through OCaml
tensors, and "separate" gives every launch its own command, as before M28. All
paths give equal bits. Medians on Apple M1 of five rounds that alternate between
the last two columns, while other programs were compiling. [Data](benchmarks/m28-m1.csv),
and [M26 data](benchmarks/m26-m1.csv) from an idle machine.

| 32 calls of | Host tensors | Separate commands | Shared commands |
| --- | ---: | ---: | ---: |
| `x + w`, 16x16 | 6.0 ms | 1.1 ms | 0.5 ms |
| `x + w`, 1024x1024 | 66 ms | 10.4 ms | 9.8 ms |
| `tanh (matmul x w) + x`, 128x128 | 8.8 ms | 1.8 ms | 1.4 ms |
| `tanh (matmul x w) + x`, 512x512 | 53 ms | 20.8 ms | 19.7 ms |

A kernel launch that is not waited for costs about 0.003 ms, against 0.03 ms in a
command of its own, and 0.18 ms for a launch and a wait (`kernel_bench.ml`).
