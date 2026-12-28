(* A network of two layers that reads digits. It is trained by an ordinary program, and
   then classifies new images in a plan that Lean has checked.

   The images are made here, so that nothing has to be downloaded: a digit from a small
   font is turned, slanted, stretched and moved, and every pixel gets some noise. *)
open Scone

let side = 16 and hidden = 64
let pixels = side*side

(* Seven rows of five cells for each digit. *)
let font = [|
  "01110 10001 10011 10101 11001 10001 01110"; "00100 01100 00100 00100 00100 00100 01110";
  "01110 10001 00001 00110 01000 10000 11111"; "01110 10001 00001 00110 00001 10001 01110";
  "00010 00110 01010 10010 11111 00010 00010"; "11111 10000 11110 00001 00001 10001 01110";
  "00110 01000 10000 11110 10001 10001 01110"; "11111 00001 00010 00100 01000 01000 01000";
  "01110 10001 10001 01110 10001 10001 01110"; "01110 10001 10001 01111 00001 00010 01100"|]
(* The ink at a cell, and between cells the mean of the four around it. *)
let ink digit x y =
  let cell i j = if i < 0 || i > 4 || j < 0 || j > 6 || font.(digit).[6*j + i] = '0' then 0. else 1. in
  let i = Float.to_int (Float.floor x) and j = Float.to_int (Float.floor y) in
  let u = x -. Float.floor x and v = y -. Float.floor y in
  (1. -. v)*.((1. -. u)*.cell i j +. u*.cell (i+1) j) +. v*.((1. -. u)*.cell i (j+1) +. u*.cell (i+1) (j+1))

(* [count] images as the rows of a matrix, and the digits on them. *)
let images random count =
  let between low high = low +. Random.State.float random (high -. low) in
  let digits = Array.init count (fun _ -> Random.State.int random 10) in
  let image digit =
    let angle = between (-0.25) 0.25 and slant = between (-0.3) 0.3 in
    let wide = between 1.3 2.2 and high = between 1.4 2. in
    let left = between (-1.5) 1.5 and up = between (-1.) 1. in
    let middle = Float.of_int (side-1) /. 2. in
    Array.init pixels (fun at ->
      let x = Float.of_int (at mod side) -. middle +. left and y = Float.of_int (at/side) -. middle +. up in
      let x = x*.cos angle +. y*.sin angle and y = y*.cos angle -. x*.sin angle in
      ink digit ((x +. slant*.y)/.wide +. 2.) (y/.high +. 3.) +. between (-0.4) 0.4) in
  tensor_f32 ~shape:[|count;pixels|] (Array.concat (Array.to_list (Array.map image digits))),digits

(* {1 Training} *)

let names = [|"v";"c";"w";"b"|]
let shapes = [|[|pixels;hidden|];[|hidden|];[|hidden;10|];[|10|]|]
let zeros shape = tensor_f32 ~shape (Array.make (Array.fold_left ( * ) 1 shape) 0.)
let initial random =
  Array.map (fun shape -> match shape with
    | [|inputs;_|] ->
      let size = Float.sqrt (6. /. Float.of_int inputs) in
      tensor_f32 ~shape (Array.init (shape.(0)*shape.(1)) (fun _ -> Random.State.float random (2.*.size) -. size))
    | _ -> zeros shape) shapes

(* One step against the gradient of the mean of -log of the probability of the right
   digit. [target] has a one in its column. The velocity remembers earlier steps. *)
let update batch = Kernel.compile F32
  (Array.concat [[|"x",[|batch;pixels|];"target",[|batch;10|]|];
    Array.map2 (fun name shape -> name,shape) names shapes;
    Array.map2 (fun name shape -> "velocity_" ^ name,shape) names shapes])
  [%scone fun x target v c w b velocity_v velocity_c velocity_w velocity_b ->
    let scores = matmul (max (matmul x v + c) 0) w + b in
    let scores = scores - max ~axis:1 ~keep:true scores in
    let logs = scores - log (sum ~axis:1 ~keep:true (exp scores)) in
    let loss = - sum (target*logs) / [%comptime (Float.of_int batch : float)] in
    let dv,dc,dw,db = grad loss (v,c,w,b) in
    let velocity_v = 0.9*velocity_v - 0.05*dv and velocity_c = 0.9*velocity_c - 0.05*dc
    and velocity_w = 0.9*velocity_w - 0.05*dw and velocity_b = 0.9*velocity_b - 0.05*db in
    v+velocity_v,c+velocity_c,w+velocity_w,b+velocity_b,velocity_v,velocity_c,velocity_w,velocity_b]

let train ?(backend=CPU) ~steps ~batch random =
  let program = update batch in
  let names = Array.append names (Array.map (( ^ ) "velocity_") names) in
  let state = ref (Array.append (initial random) (Array.map zeros shapes)) in
  let step run =
    for _ = 1 to steps do
      let x,digits = images random batch in
      let target = tensor_f32 ~shape:[|batch;10|]
        (Array.init (batch*10) (fun i -> if digits.(i/10) = i mod 10 then 1. else 0.)) in
      state := run (Array.append [|"x",x;"target",target|] (Array.map2 (fun name x -> name,x) names !state))
    done in
  Fun.protect ~finally:(fun () -> close_program program) (fun () ->
    if backend = CPU then step (execute_all ~backend program) else begin
      let session = Session.create ~backend program in
      Fun.protect ~finally:(fun () -> Session.close session) (fun () -> step (Session.run_all session))
    end);
  Array.sub !state 0 4

(* {1 Inference} *)

(* The ten scores of each image. *)
let source = [%verified fun x v c w b -> matmul (max (matmul x v + c) 0.) w + b]
let compile ~checker ?map ?reduce ~batch () =
  Verified.compile_source ~checker ?map ?reduce F32
    (Array.append [|"x",[|batch;pixels|]|] (Array.map2 (fun name shape -> name,shape) names shapes)) source
let scores plan weights x =
  Verified.execute plan (Array.append [|"x",x|] (Array.map2 (fun name w -> name,w) names weights))
(* The place of the greatest score of each row. *)
let read scores =
  let all = values_f32 scores in
  Array.init (Array.length all/10) (fun row ->
    let best = ref 0 in
    for digit = 1 to 9 do if all.(10*row + digit) > all.(10*row + !best) then best := digit done;
    !best)
