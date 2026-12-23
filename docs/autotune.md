# Measured kernel selection (M27)

Which implementation of a computation is fastest depends on the device and the
problem size. `Scone.Tune` runs the candidates on the device, returns the fastest
and remembers it. Sessions use the same mechanism for matmul.

## Kernels of your own

Candidates can be anything that computes the same result: other compile-time
parameters, group sizes or algorithms.

```ocaml
open Scone
let%kernel sum_rows ~width (x : f32 input) (y : f32 output) (columns : u32) =
  let total = ref 0. in
  for block = 0 to columns / [%comptime width] - 1 do
    (for%comptime i = 0 to width - 1 do
      total := !total + x.(global_id.x * columns + block * [%comptime width] + [%comptime i])
    done)
  done;
  y.(global_id.x) <- !total

let () =
  let rows = 1024 and columns = 256 in
  let x = Compute.Buffer.of_array Compute.F32 (Array.init (rows * columns) float_of_int) in
  let y = Compute.Buffer.create Compute.F32 rows in
  let candidates = List.map (fun width ->
    Printf.sprintf "width %d" width,
    Compute.compile ~backend:Metal ~group:(32,1,1) (sum_rows ~width)) [4;16;64] in
  let launch kernel =
    Compute.launch kernel ~groups:(Compute.groups_for kernel ~threads:(rows,1,1)) x y columns in
  let key = Printf.sprintf "sum_rows %dx%d" rows columns in
  let best = Tune.fastest ~key candidates ~launch in
  launch best
```

- `launch` must be safe to repeat, since every candidate runs several times.
- Launch only the work to compare. The device time of all work that `launch`
  submits counts. Without device work, such as on the `CPU` backend, host time
  counts.
- The key identifies the problem. Include what decides the choice, such as sizes.
  A later call with the same key returns the remembered candidate at once.
- The first candidate wins unless another is more than 3% faster.
- Measure while the device is otherwise idle.

C and C++ use the same loop as `sconeml_tuner_create/next/release` and
`runtime::Tuner`.

### How candidates are measured

Candidates take turns, so a change of the device clock affects all of them. A
turn repeats short launches up to 32 times to fill a millisecond. The fastest
turn of a candidate counts. After the first round, which includes one-time costs,
candidates slower than three times the fastest drop out, and later those slower
by a quarter. Measuring ends when one candidate is left, after 8 rounds, or after
3 rounds once 100 ms of device time are spent.

## Matmul in sessions

`Session.create ~kernel:Measured` (`SCONEML_MEASURED`, `MatmulKernel::Measured`)
measures each matmul shape of the program once per process, on synthetic
operands. All candidates compute identical bits, so the choice affects only
speed: the [blocked kernel](blocked-matmul.md) with blocks of 4x4, 2x2, 4x2, 2x4,
4x8, 8x2 or 1x1 outputs per thread, and `Tiled16`. Extents above 1024 are
measured as 1024. Without a matmul, nothing is measured.

`Auto` stays the default and measures nothing. It selects 2x2 blocks when at most
1024 blocks of 4x4 would cover the result, because so few threads leave most of
the device idle, and 4x4 blocks otherwise.

Median time per matmul on Apple M1, from `matmul_bench.ml`: 64 or fewer launches
on device tensors and one wait, so about 0.03 ms of each figure is submission.
The first column always uses 4x4 blocks, as `Auto` did before M27. Values are the
middle of three rounds; [all data](benchmarks/m27-m1.csv).

| Rows x inner x columns | 4x4 | `Auto` | `Measured` |
| --- | ---: | ---: | ---: |
| 10x784x128 | 0.282 ms | 0.215 ms | 0.154 ms |
| 64x1024x64 | 0.209 ms | 0.117 ms | 0.094 ms |
| 1x1024x1024 | 0.171 ms | 0.122 ms | 0.101 ms |
| 1024x1024x1 | 0.151 ms | 0.111 ms | 0.117 ms |
| 64x64x64 | 0.043 ms | 0.039 ms | 0.037 ms |
| 128x128x128 | 0.045 ms | 0.044 ms | 0.043 ms |
| 256x256x256 | 0.148 ms | 0.151 ms | 0.150 ms |
| 512x512x512 | 0.698 ms | 0.704 ms | 0.705 ms |
| 1024x1024x1024 | 5.23 ms | 5.17 ms | 5.15 ms |

Creating a measured session took 0.13-0.44 s for a new shape, most of it for
compiling the candidates, and 0.01-0.2 s once macOS had them in its shader cache.
It pays off for programs that run often. With remembered choices it costs no more
than `Auto`.

## Remembering choices across processes

```ocaml
let () =
  let path = Filename.concat (Filename.get_temp_dir_name ()) "my-app.tuning" in
  ignore (Scone.Tune.load path);
  (* create sessions, tune kernels *)
  Scone.Tune.save path
```

The file is text, with a line for each device, key and candidate. Nothing is
read or written unless the program asks for it. A choice that no longer names a
candidate is measured again. A wrong one costs only speed. Loading a missing file
returns false; a malformed one raises an error.
