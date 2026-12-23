(* let%kernel and Scone.Compute: results on the interpreter and Metal, compile-
   time specialization, and diagnostics that name positions in this file. *)
module C = Scone.Compute
module B = Scone.Compute.Buffer
let require b message = if not b then failwith message
let contains text part =
  let rec find i = i + String.length part <= String.length text &&
    (String.sub text i (String.length part) = part || find (i+1)) in
  find 0
let reports part f = match f () with
  | _ -> failwith ("accepted: " ^ part)
  | exception (Scone.Error (_,message) | Invalid_argument message) ->
    require (contains message part) (Printf.sprintf "expected %S in %S" part message)
let strict = Array.exists ((=) "--require-metal") Sys.argv
let backends = if Scone.metal_available () then Scone.[CPU;Metal] else [Scone.CPU]
let each ?group ?subgroup definition f =
  List.iter (fun backend ->
    let kernel = C.compile ~backend ?group ?subgroup definition in
    f kernel;
    C.close kernel) backends

let%kernel saxpy (x : f32 input) (y : f32 output) (a : f32) =
  let i = global_id.x in
  if i < Array.length y then y.(i) <- a * x.(i) + y.(i)

(* A labelled parameter specializes the kernel. *)
let%kernel sum_groups ~size (x : u32 input) (y : u32 output) =
  let cells = shared u32 [%comptime size] in
  cells.(local_index) <- x.(global_id.x);
  let stride = ref 1 in
  barrier ();
  while !stride < [%comptime size] do
    if local_index mod (2 * !stride) = 0 then
      cells.(local_index) <- cells.(local_index) + cells.(local_index + !stride);
    barrier ();
    stride := !stride * 2
  done;
  if local_index = 0 then y.(group_id.x) <- cells.(0)

let%kernel histogram (x : u32 input) (bins : u32 output) =
  atomic_add bins x.(global_id.x) 1

(* Helpers are OCaml functions; labelled arguments are host values. *)
let%cube polynomial ~coefficients (x : f32) =
  let result = ref 0.0 in
  (for%comptime k = 0 to Array.length coefficients - 1 do
    result := fma !result x [%comptime (coefficients.(k) : float)]
  done);
  !result
let%kernel evaluate ~coefficients (x : f32 input) (y : f32 output) =
  let i = global_id.x in
  y.(i) <- polynomial ~coefficients x.(i)

let%kernel matmul ~tile (a : f32 input) (b : f32 input) (c : f32 output) (inner : u32) (columns : u32) =
  let left = shared f32 [%comptime tile*tile] and right = shared f32 [%comptime tile*tile] in
  let row = global_id.y and column = global_id.x in
  let cell = local_id.y * [%comptime tile] + local_id.x in
  let total = ref 0. in
  for block = 0 to (inner - 1) / [%comptime tile] do
    let base = block * [%comptime tile] in
    let k = base + local_id.x in
    left.(cell) <- (if k < inner then a.(row * inner + k) else 0.);
    let k = base + local_id.y in
    right.(cell) <- (if k < inner then b.(k * columns + column) else 0.);
    barrier ();
    (for%comptime p = 0 to tile - 1 do
      total := !total + left.(local_id.y * [%comptime tile] + p) * right.(p * [%comptime tile] + local_id.x)
    done);
    barrier ()
  done;
  c.(row * columns + column) <- !total

let%kernel lanes (y : u32 output) =
  let x = local_index + 1 in
  let first = subgroup_prefix_sum x = 0 in
  let total = subgroup_sum x - subgroup_max x + subgroup_min x in
  let other = subgroup_shuffle x (lane lxor 1) in
  y.(local_index) <- (if first && not (subgroup_any (x > 4)) then total else other)
    + subgroup_broadcast x 0

(* Everything that is evaluated once, conditionally or in order. *)
let%kernel control (y : i32 output) =
  let next counter = counter := !counter + 1l; !counter in
  let sign x = if x < 0l then -1l else if x > 0l then 1l else 0l in
  let clamp (x : i32) ~low = max x [%comptime (low : int32)] in
  let pair a b = (a + b, a - b) in
  let counter = ref 0l in
  y.(0) <- next counter - next counter * 10l;
  y.(1) <- !counter;
  let a = !counter in
  counter := 7l;
  y.(2) <- a;
  let taken = if a = 2l then (let v = next counter in v * 2l) else next counter in
  y.(3) <- taken * 100l + !counter;
  let skipped = a = 3l && next counter > 0l in
  y.(4) <- (if skipped then 1l else !counter);
  let (s, d) = pair 5l 3l in
  y.(5) <- s * 10l + d;
  y.(6) <- sign (-3l) * 10l + sign d + clamp (-5l) ~low:(-2l);
  let values = local i32 4 in
  for i = 3 downto 0 do values.(i) <- to_i32 i * to_i32 i done;
  let total = ref 0l in
  for i = 0 to Array.length values - 1 do total := !total + values.(i) done;
  for _ = 1 to 0 do total := 99l done;
  y.(7) <- !total;
  y.(8) <- (-8l) asr 1 + bits_i32 (0xffffffff lsr 28) + to_i32 (-2.75) + (-1l) lsr 31;
  y.(9) <- to_i32 (sqrt 16. +. abs (-1.5) *. 2. -. floor 0.5 /. 3.);
  y.(10) <- lnot (6l land 3l) lor 1l;
  let x = 1l and y' = 2l in
  let x = y' and y' = x in
  y.(11) <- x * 10l + y';
  ignore (next counter);
  (if%comptime Sys.word_size = 64 then y.(12) <- !counter else y.(12) <- 0l);
  let%comptime size = 6 * 7 in
  y.(13) <- to_i32 [%comptime size]

(* One definition for every element type, through the host value of a type. *)
let scale (type a h) (element : (a,h) C.element) (factor : h) =
  [%kernel fun (x : [%host element] input) (y : [%host element] output) ->
    let i = global_id.x in
    y.(i) <- x.(i) * [%host C.number element factor]]

let u32s values = B.of_array C.U32 values
let f32s values = B.of_array C.F32 values
let () =
  require (backends <> [Scone.CPU] || not strict) "real Metal required";
  each saxpy ~group:(32,1,1) (fun kernel ->
    let n = 100 in
    let x = f32s (Array.init n float) and y = f32s (Array.make n 1.) in
    C.launch kernel ~groups:(C.groups_for kernel ~threads:(n,1,1)) x y 2.;
    C.launch kernel ~groups:(4,1,1) x y 1.;
    require (B.to_array C.F32 y = Array.init n (fun i -> 1. +. 3. *. float i)) "saxpy";
    require (B.read C.F32 ~offset:98 ~count:2 y = [|295.;298.|]) "partial read";
    B.write C.F32 ~offset:1 x [|-1.|];
    require (B.read C.F32 ~count:3 x = [|0.;-1.;2.|]) "partial write");
  let x = Array.init 256 (fun i -> i*i mod 97) in
  let sum first count = Array.fold_left (+) 0 (Array.sub x first count) in
  List.iter (fun size ->
    let groups = 256/size in
    each (sum_groups ~size) ~group:(size,1,1) (fun kernel ->
      let y = B.create C.U32 groups in
      C.launch kernel ~groups:(groups,1,1) (u32s x) y;
      require (B.to_array C.U32 y = Array.init groups (fun g -> sum (g*size) size)) "group sums")) [8;64];
  each histogram ~group:(16,1,1) (fun kernel ->
    let bins = B.create C.U32 97 in
    C.launch kernel ~groups:(16,1,1) (u32s x) bins;
    require (B.to_array C.U32 bins = Array.init 97 (fun v ->
      Array.fold_left (fun n x -> if x = v then n+1 else n) 0 x)) "histogram");
  each (evaluate ~coefficients:[|1.;-2.;0.5|]) ~group:(4,1,1) (fun kernel ->
    let y = B.create C.F32 4 in
    C.launch kernel ~groups:(1,1,1) (f32s [|0.;1.;2.;3.|]) y;
    require (B.to_array C.F32 y = [|0.5;-0.5;0.5;3.5|]) "unrolled polynomial");
  let m,k,n = 9,11,13 in
  let a = Array.init (m*k) (fun i -> float (i mod 7 - 3)) and b = Array.init (k*n) (fun i -> float (i mod 5 - 2)) in
  let product = Array.init (m*n) (fun i ->
    let total = ref 0. in
    for p = 0 to k-1 do total := !total +. a.(i/n*k+p) *. b.(p*n+i mod n) done;
    !total) in
  List.iter (fun tile ->
    each (matmul ~tile) ~group:(tile,tile,1) (fun kernel ->
      (* Whole groups: threads outside the result store past the end of a row, so
         the result has a column for each of them. *)
      let columns = (n+tile-1)/tile*tile in
      let b = Array.init (k*columns) (fun i -> if i mod columns < n then b.(i/columns*n+i mod columns) else 0.) in
      let rows = (m+tile-1)/tile*tile in
      let c = B.create C.F32 (rows*columns) in
      C.launch kernel ~groups:(C.groups_for kernel ~threads:(n,m,1)) (f32s a) (f32s b) c k columns;
      let c = B.to_array C.F32 c in
      Array.iteri (fun i expected ->
        require (c.(i/n*columns+i mod n) = expected) "tiled matmul") product)) [2;4;8];
  each lanes ~group:(4,1,1) (fun kernel ->
    let y = B.create C.U32 4 in
    C.launch kernel ~groups:(1,1,1) y;
    require (B.to_array C.U32 y = [|8;2;5;4|]) "subgroup operations");
  each control (fun kernel ->
    let y = B.create C.I32 14 in
    C.launch kernel ~groups:(1,1,1) y;
    let expected = [|-19l;2l;2l;1608l;8l;82l;-11l;14l;10l;7l;-3l;21l;9l;42l|] in
    Array.iteri (fun i v -> require (v = expected.(i))
      (Printf.sprintf "control flow %d: %ld" i v)) (B.to_array C.I32 y));
  each (scale C.I32 (-3l)) (fun kernel ->
    let y = B.create C.I32 1 in
    C.launch kernel ~groups:(1,1,1) (B.of_array C.I32 [|5l|]) y;
    require (B.to_array C.I32 y = [|-15l|]) "i32 instance");
  each (scale C.F32 0.5) (fun kernel ->
    let y = B.create C.F32 1 in
    C.launch kernel ~groups:(1,1,1) (f32s [|5.|]) y;
    require (B.to_array C.F32 y = [|2.5|]) "f32 instance");

  (* Specialization is visible in the program: no loop, one term per coefficient. *)
  let text = C.text (evaluate ~coefficients:[|1.;2.;3.|]) in
  require (not (contains text "(for ") && List.length (String.split_on_char '\n' text
    |> List.filter (fun line -> contains line "(fma ")) = 3) "compile-time unrolling";
  let kernel = C.compile ~backend:Scone.CPU saxpy in
  require (contains (C.source kernel) "k_load") "checked source";
  C.close kernel;
  C.close kernel;
  reports "closed" (fun () -> C.source kernel);
  let kernel = C.compile ~backend:Scone.CPU ~checked:false saxpy in
  require (not (contains (C.source kernel) "k_load")) "unchecked source";
  let x = f32s [|1.|] in
  reports "output y" (fun () -> C.launch kernel ~groups:(1,1,1) x x 1.);
  reports "u32 range" (fun () -> C.launch kernel ~groups:(-1,1,1) x (f32s [|1.|]) 1.);
  B.close x;
  reports "closed" (fun () -> C.launch kernel ~groups:(1,1,1) x (f32s [|1.|]) 1.);
  reports "CPU or Metal" (fun () -> C.compile ~backend:Scone.Resident saxpy);
  reports "outside a kernel" (fun () -> C.barrier ());
  reports "u32 range" (fun () -> C.u32 (-1));

  (* Errors that OCaml types cannot express name the statement. *)
  let _,line,_,_ = __POS__ in
  let%kernel uneven (y : u32 output) =
    if local_index = 0 then
      barrier ();
    y.(0) <- 1 in
  reports (Printf.sprintf "kernel_contracts.ml:%d:7: a barrier" (line+3)) (fun () ->
    C.compile ~backend:Scone.CPU uneven);
  let%kernel remainder (y : f32 output) = y.(0) <- 1. mod 2. in
  reports (Printf.sprintf "kernel_contracts.ml:%d:" (line+7)) (fun () -> C.compile ~backend:Scone.CPU remainder);
  let%kernel race (y : u32 output) =
    let i = local_index in
    y.(i / 2) <- i in
  let kernel = C.compile ~backend:Scone.CPU ~group:(4,1,1) race in
  reports (Printf.sprintf "kernel_contracts.ml:%d:5: thread (1,0,0) of group (0,0,0): data race on y[0]" (line+11))
    (fun () -> C.launch kernel ~groups:(1,1,1) (B.create C.U32 4));
  Printf.printf "Kernel syntax, specialization, results and diagnostics passed; Metal=%b\n"
    (List.length backends = 2)
