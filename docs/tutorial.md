# Tutorial

In this tutorial a small network learns to tell the inside of a circle from the outside, on
the GPU of a Mac. On the way it shows tensor programs, gradients, sessions, step times, and a
compute kernel that is proven to have no data race. You need to know OCaml and
[Dune](https://dune.build) a little, and nothing about GPUs.

<!-- one program -->

## Set up

On a Mac with Apple silicon, [install the package](install.md#ocaml) for OCaml with opam. With
a [build from the sources](tensor-program-cli.md#configure-and-build), run
`tools/validate-ocaml.sh build` and set `OCAMLPATH` to `build/ocaml-install/lib` in that folder.
On Linux only the latter works, and only the first two sections run, on the CPU.

Make a folder with a file `dune-project` that says `(lang dune 3.15)`, and a file `dune`:

```lisp
(executable
 (name main)
 (libraries sconeml sconeml.safetensors)
 (preprocess (pps sconeml.ppx)))
```

The OCaml blocks below, one after the other with an empty line between them, are `main.ml`.
`dune exec ./main.exe` runs what you have so far.

## Compute with tensors

```ocaml
open Scone

let polynomial = [%scone fun x -> x * x + 2 * x + 1]

let () =
  let program = Kernel.compile F32 [|"x", [|2; 3|]|] polynomial in
  let x = tensor_f32 ~shape:[|2; 3|] [|0.; 1.; 2.; 3.; 4.; 5.|] in
  let result = execute program [|"x", x|] in
  Array.iter (Printf.printf "%g\n") (values_f32 result)
```

```text
1
4
9
16
25
36
```

Inside `[%scone ...]`, operators work on whole tensors. The function is a description, not
yet a program: `Kernel.compile` gives its inputs a type and shapes and checks everything.
`execute` runs the program, here on the CPU. With `~backend:Optimized` it would run on the
GPU and give the same result, down to the last bit.

Shapes that do not fit are found when the program is compiled, at the operation in your
source:

```ocaml
let () =
  let product = [%scone fun a b -> matmul a b] in
  match Kernel.compile F32 [|"a", [|2; 3|]; "b", [|2; 3|]|] product with
  | _ -> print_endline "compiled"
  | exception Error (_, message) -> print_endline message
```

```text
main.ml:12:36: matmul contracting dimensions must match
```

## Describe a network and its training

The network maps a point of the plane to a score. `let%tensor` defines a function that
tensor expressions can call:

```ocaml
let%tensor network (w1, b1, w2, b2) x =
  matmul (tanh (matmul x w1 + b1)) w2 + b2
```

One update of the weights is a program as well. It takes 256 points, the scores they should
have and the weights. Its results are the loss, which says how wrong the network is, and
better weights. `grad` gives the derivatives of the loss:

```ocaml
let update = [%scone fun x target w1 b1 w2 b2 ->
  let error = network (w1, b1, w2, b2) x - target in
  let loss = sum (error * error) / 256 in
  let d1, e1, d2, e2 = grad loss (w1, b1, w2, b2) in
  loss, w1 - 0.15 * d1, b1 - 0.15 * e1, w2 - 0.15 * d2, b2 - 0.15 * e2]

let names = [|"w1"; "b1"; "w2"; "b2"|]
let shapes = [|[|2; 16|]; [|16|]; [|16; 1|]; [|1|]|]
let bind values = Array.map2 (fun name value -> name, value) names values

let program =
  Kernel.compile F32 (Array.append [|"x", [|256; 2|]; "target", [|256; 1|]|] (bind shapes)) update
```

The data are the points of a grid. Those in the circle should have the score 1, and the
others -1. The weights start with random numbers:

```ocaml
(* Points in the square from -1 to 1, row by row. *)
let grid columns rows =
  let place i count = (2. *. float i +. 1.) /. float count -. 1. in
  let points = Array.init (columns * rows) (fun i ->
    [|place (i mod columns) columns; place (i / columns) rows|]) in
  tensor_f32 ~shape:[|columns * rows; 2|] (Array.concat (Array.to_list points))

let data =
  let points = grid 16 16 in
  let place = values_f32 points in
  let targets = Array.init 256 (fun i ->
    let x = place.(2 * i) and y = place.(2 * i + 1) in
    if x *. x +. y *. y < 0.4 then 1. else -1.) in
  [|"x", points; "target", tensor_f32 ~shape:[|256; 1|] targets|]

let initial =
  let random = Random.State.make [|1|] in
  Array.map (fun shape ->
    let count = Array.fold_left ( * ) 1 shape in
    tensor_f32 ~shape (Array.init count (fun _ -> Random.State.float random 2. -. 1.))) shapes

let () =
  let results = execute_all program (Array.append data (bind initial)) in
  Printf.printf "loss %.4f\n" (values_f32 results.(0)).(0)
```

```text
loss 1.6006
```

<!-- from here on with Metal -->

## Train on the GPU

`execute` compiles, copies the inputs to the device, runs and copies the results back, every
time. A session compiles once, and tensors of module `Device` stay in the memory of the GPU.
`launch_all` does not even wait: it returns tensors that the GPU will fill, and they can be
the inputs of the next launch. Only `Device.to_tensor` waits, for what it reads.

```ocaml
let session = Session.create ~backend:Optimized program
let on_device = Array.map (fun (name, value) -> name, Device.of_tensor value)
let weights = ref (Array.map Device.of_tensor initial)

let () =
  let data = on_device data in
  for i = 1 to 2000 do
    let results = Session.launch_all session (Array.append data (bind !weights)) in
    weights := Array.sub results 1 4;
    if i mod 500 = 0 then
      Printf.printf "update %4d  loss %.4f\n" i (values_f32 (Device.to_tensor results.(0))).(0)
  done
```

```text
update  500  loss 0.2099
update 1000  loss 0.2061
update 1500  loss 0.2026
update 2000  loss 0.1983
```

On an Apple M1 these 2000 updates take about 0.13 seconds. You should see exactly these
numbers: all backends round in the same, documented way.

What has the network learned? Another program asks it for the scores of a finer grid:

```ocaml
let scores =
  let score = [%scone fun x w1 b1 w2 b2 -> network (w1, b1, w2, b2) x] in
  let program = Kernel.compile F32 (Array.append [|"x", [|800; 2|]|] (bind shapes)) score in
  let session = Session.create ~backend:Optimized program in
  Session.launch session (Array.append (on_device [|"x", grid 40 20|]) (bind !weights))

let () =
  let scores = values_f32 (Device.to_tensor scores) in
  for row = 0 to 19 do
    print_endline (String.init 40 (fun i -> if scores.(40 * row + i) > 0. then '#' else '.'))
  done
```

```text
........................................
........................................
........................................
........................................
.............############...............
..........##################............
.........######################.........
........########################........
........#########################.......
........#########################.......
........#########################.......
........########################........
.........######################.........
..........####################..........
............################............
..............############..............
........................................
........................................
........................................
........................................
```

## See where the time goes

From version 0.5.0 on, `Session.profile` measures each step that the program takes on the GPU,
and names the lines of `main.ml` that the step computes. This is the start of the table:

```ocaml
let () =
  let inputs = Array.append (on_device data) (bind !weights) in
  Format.printf "%a@." Session.pp_profile (Session.profile session inputs)
```

```
16 steps, 0.099 ms one by one, 0.069 ms in one run
       ms      %  steps  operation    shape        source
    0.022   22.1      1  matmul       f32[2,16]    main.ml:18 (gradient)
    0.020   20.7      1  matmul       f32[16,1]    main.ml:18 (gradient)
    0.007    7.1      1  map          f32[256,16]  main.ml:18 (gradient)
    0.006    5.9      1  sum          f32[]        main.ml:18,22,23
    0.006    5.8      1  sum          f32[16]      main.ml:18 (gradient)
```

The two products for the gradients are the slowest steps. The [guide](step-times.md) says how
exact such times are.

## Write a kernel

Tensor programs say what to compute. When you want to decide what each thread of the GPU
does, write a compute kernel. This one shall count the points inside, with one thread for
each point:

```ocaml
let%kernel count_inside (scores : f32 input) (count : i32 output) =
  let i = global_id.x in
  if i < Array.length scores && scores.(i) > 0. then
    count.(0) <- count.(0) + 1l

let run ?backend kernel =
  let kernel = Compute.compile ?backend ~group:(64, 1, 1) kernel in
  let count = Compute.Buffer.create Compute.I32 1 in
  let groups = Compute.groups_for kernel ~threads:(800, 1, 1) in
  Compute.launch kernel ~groups (Device.buffer scores) count;
  Printf.printf "%ld points are inside\n" (Compute.Buffer.to_array Compute.I32 count).(0)

let () =
  try run ~backend:CPU count_inside
  with Error (_, message) -> print_endline message
```

```text
kernel count_inside main.ml:90:5: thread (45,0,0) of group (2,0,0): data race on count[0] with the read at main.ml:90:5
```

The kernel is wrong. Two threads can read the same count, add 1 and write the same sum, so
points get lost. On a GPU nothing would tell you. The `CPU` backend interprets a kernel and
reports such data races. An atomic addition is right:

```ocaml
let%kernel count_inside (scores : f32 input) (count : i32 output) =
  requires (Array.length count >= 1);
  let i = global_id.x in
  if i < Array.length scores && scores.(i) > 0. then
    ignore (atomic_add count 0 1l)

let () = run count_inside
```

```text
245 points are inside
```

One correct run proves little, since a race may show itself rarely. `Compute.verify` proves
that there is none, for all inputs, sizes and orders of the threads, that no index is
outside of its array, that shared memory is written before it is read, and that all loops
end. `requires` states what callers must respect. It needs the program z3
(`brew install z3`):

```ocaml
let () =
  let answers = Compute.verify (Compute.compile ~group:(64, 1, 1) count_inside) in
  print_endline (if Compute.proven answers then "proven" else "not proven")
```

```text
proven
```

## Keep the weights

```ocaml
let () =
  let weights = Array.map (fun w -> any_tensor (Device.to_tensor w)) !weights in
  Safetensors.write "circle.safetensors" (Array.to_list (bind weights));
  let file = Safetensors.read "circle.safetensors" in
  print_endline (String.concat " " (Safetensors.names file))
```

```text
w1 b1 w2 b2
```

Other programs read this format too, among them the Python library `safetensors`.

## Go on

- [Movement and results](movement-and-results.md) and [gradients](gradients.md) describe a
  Transformer in OCaml and its training.
- [Model files](model-files.md) runs GPT-2 with its published weights.
- [The PPX](ocaml-ppx.md) lists everything that tensor expressions can contain, and
  [compute kernels](kernels.md) the language of kernels.
- [Fast matmul](fast-matmul.md) and [f16 numbers](element-types.md) make programs faster.
- The [index](README.md) names all guides.
