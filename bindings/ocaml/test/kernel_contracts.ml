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
let%cube sum_group ~size (x : u32 input) (y : u32 output) =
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
let%kernel sum_groups ~size (x : u32 input) (y : u32 output) = sum_group ~size x y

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

let%cube multiply ~tile (a : f32 input) (b : f32 input) (c : f32 output) (inner : u32) (columns : u32) =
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
let%kernel matmul ~tile (a : f32 input) (b : f32 input) (c : f32 output) (inner : u32) (columns : u32) =
  multiply ~tile a b c inner columns

let%kernel bad_lane (y : u32 output) =
  if lane = 1 then
    let a = subgroup_broadcast lane 0 in
    if global_id.x < Array.length y then y.(global_id.x) <- a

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

(* Vectors and half precision. *)
let%cube sum4 (v : f32x4) = (v.x + v.y) + (v.z + v.w)
let%kernel dots (a : f32x4 input) (b : f32x4 input) (y : f32 output) =
  let i = global_id.x in
  y.(i) <- sum4 (a.(i) * b.(i))
let%kernel narrow (x : f32 input) (y : f16 output) =
  y.(global_id.x) <- to_f16 x.(global_id.x)
let%kernel halves (x : f16 input) (y : f16 output) (z : f16x2 output) (scale : f16) =
  let i = local_index in
  let v = scale * x.(i) + 0.5h in
  y.(i) <- v;
  z.(i) <- vec2 (sqrt v) (fma v v (-1.0h))
let%kernel vectors (y : i32x4 output) (z : f32x2 output) =
  let cells = shared i32x4 2 and mine = local u32x2 2 in
  let v = vec4 1l (-2l) 3l (-4l) in
  if local_index = 0 then begin cells.(0) <- v; cells.(1) <- v * splat4 10l end;
  barrier ();
  let total = ref (splat4 0l) in
  for i = 0 to 1 do total := !total + cells.(i) done;
  mine.(0) <- vec2 7 9;
  if local_index = 0 then begin
    y.(0) <- !total;
    y.(1) <- (v asr 1) lxor (v lsr 30);
    y.(2) <- to_i32x4 (vec4 1.5 (-2.5) 1e10 0.) + bits_i32x4 (splat4 1.0);
    y.(3) <- (if v.x < v.y then v else (let w = abs v in w + to_i32x4 (splat4 mine.(0).y)));
    z.(0) <- max (to_f32x2 (vec2 1.5h 2.5h)) (splat2 2.);
    z.(1) <- [%host C.number (C.X2 C.F32) [|0.25;-8.|]]
  end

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
  each (scale (C.X2 C.F16) [|0.5;-2.|]) (fun kernel ->
    let y = B.create (C.X2 C.F16) 1 in
    C.launch kernel ~groups:(1,1,1) (B.of_array (C.X2 C.F16) [|[|5.;3.|]|]) y;
    require (B.to_array (C.X2 C.F16) y = [|[|2.5;-6.|]|]) "vector instance");

  each dots ~group:(8,1,1) (fun kernel ->
    let a = Array.init 32 float and b = Array.init 32 (fun i -> float (i mod 5)) in
    let x = f32s a and y = B.create C.F32 8 in
    let vectors = B.view (C.X4 C.F32) x in
    require (B.length vectors = 8 && (B.read (C.X4 C.F32) ~offset:7 vectors) = [|Array.sub a 28 4|]) "view";
    C.launch kernel ~groups:(1,1,1) vectors (B.of_array (C.X4 C.F32) (Array.init 8 (fun i -> Array.sub b (4*i) 4))) y;
    require (B.to_array C.F32 y = Array.init 8 (fun i ->
      Array.fold_left (+.) 0. (Array.init 4 (fun c -> a.(4*i+c) *. b.(4*i+c))))) "dot products");
  each halves ~group:(3,1,1) (fun kernel ->
    let y = B.create C.F16 3 and z = B.create (C.X2 C.F16) 3 in
    C.launch kernel ~groups:(1,1,1) (B.of_array C.F16 [|1.;7.;127.|]) y z 0.5;
    require (B.to_array C.F16 y = [|1.;4.;64.|]) "f16 arithmetic";
    require (B.to_array (C.X2 C.F16) z = [|[|1.;0.|];[|2.;15.|];[|8.;4096.|]|]) "f16 vectors");
  each vectors ~group:(2,1,1) (fun kernel ->
    let y = B.create (C.X4 C.I32) 4 and z = B.create (C.X2 C.F32) 2 in
    C.launch kernel ~groups:(1,1,1) y z;
    let one = Int32.bits_of_float 1. in
    let expected = [|[|11l;-22l;33l;-44l|];[|0l;-4l;1l;-3l|];
      [|Int32.add one 1l;Int32.sub one 2l;Int32.add one Int32.max_int;one|];[|10l;11l;12l;13l|]|] in
    require (B.to_array (C.X4 C.I32) y = expected) "vector operations";
    require (B.to_array (C.X2 C.F32) z = [|[|2.;2.5|];[|0.25;-8.|]|]) "vector conversions");
  (* Host values become f16 like the device converts them, and back exactly. *)
  let bits = Array.init 0x10000 Fun.id in
  let all = B.view C.F16 (u32s (Array.init 0x8000 (fun i -> bits.(2*i) lor (bits.(2*i+1) lsl 16)))) in
  let values = B.to_array C.F16 all in
  require (values.(1) = 0x1p-24 && values.(0x7bff) = 65504. && values.(0xfc00) = neg_infinity) "f16 values";
  let back = B.create C.F16 0x10000 in
  B.write C.F16 back values;
  Array.iteri (fun i pair -> List.iter (fun (i,b) ->
      require (if Float.is_nan values.(i) then b land 0x7fff = 0x7e00 else b = i) "f16 round trip")
    [2*i,pair land 0xffff;2*i+1,pair lsr 16]) (B.to_array C.U32 (B.view C.U32 back));
  let samples = Array.init 4096 (fun i ->
    let v = Float.ldexp (float (4096 + i*7 mod 4096)) (i mod 34 - 38) in
    Int32.float_of_bits (Int32.bits_of_float (if i land 1 = 0 then v else -.v))) in
  each narrow ~group:(64,1,1) (fun kernel ->
    let y = B.create C.F16 4096 in
    C.launch kernel ~groups:(64,1,1) (f32s samples) y;
    require (B.to_array C.F16 y = B.to_array C.F16 (B.of_array C.F16 samples)) "f16 rounding");
  (* Rounded once: by way of f32 this would be a tie, which gives 1. *)
  require (B.to_array C.F16 (B.of_array C.F16 [|1. +. 0x1p-11 +. 0x1p-40;1. +. 0x1p-11;65519.9;65520.|])
    = [|1. +. 0x1p-10;1.;65504.;infinity|]) "f16 rounding of a double";
  reports "whole elements" (fun () -> B.view (C.X4 C.F32) (f32s [|1.;2.|]));
  reports "are numbers" (fun () -> B.create (C.X2 (C.X2 C.F32)) 1);
  reports "are numbers" (fun () -> C.splat2 (C.bool true));
  reports "number of components" (fun () -> B.of_array (C.X4 C.F32) [|[|1.|]|]);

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
  let%kernel ordered (y : f32x2 output) = y.(0) <- (if y.(0) < y.(1) then y.(0) else y.(1)) in
  reports (Printf.sprintf "kernel_contracts.ml:%d:43: comparisons are not for vectors" (line+9)) (fun () -> C.compile ~backend:Scone.CPU ordered);
  let%kernel integers (y : i32 output) = y.(0) <- sqrt y.(0) in
  reports (Printf.sprintf "kernel_contracts.ml:%d:" (line+11)) (fun () -> C.compile ~backend:Scone.CPU integers);
  let%kernel race (y : u32 output) =
    let i = local_index in
    y.(i / 2) <- i in
  let kernel = C.compile ~backend:Scone.CPU ~group:(4,1,1) race in
  reports (Printf.sprintf "kernel_contracts.ml:%d:5: thread (1,0,0) of group (0,0,0): data race on y[0]" (line+15))
    (fun () -> C.launch kernel ~groups:(1,1,1) (B.create C.U32 4));

  (* Static verification: the same kernels with and without their requirements. *)
  let verify ?group ?subgroup definition =
    let kernel = C.compile ~backend:Scone.CPU ?group ?subgroup definition in
    Fun.protect ~finally:(fun () -> C.close kernel) (fun () -> C.verify ~timeout:20. kernel) in
  let show = function
    | C.Proven -> "proven" | C.Refuted s -> "refuted: " ^ s | C.Unproven s -> "unproven: " ^ s in
  let expect ?(reads=`Proven) ?(loops=`Proven) what (v : C.verification) races bounds =
    let holds expected verdict = match expected,verdict with
      | `Proven,C.Proven -> true
      | `Refuted part,C.Refuted s | `Unproven part,C.Unproven s -> contains s part
      | _ -> false in
    require (holds races v.races && holds bounds v.bounds && holds reads v.reads && holds loops v.loops)
      (Printf.sprintf "%s: races %s; bounds %s; reads %s; loops %s"
        what (show v.races) (show v.bounds) (show v.reads) (show v.loops));
    require (C.proven v = List.for_all ((=) `Proven) [races; bounds; reads; loops]) (what ^ ": proven") in
  expect "saxpy" (verify ~group:(8,1,1) saxpy) (`Refuted "data race on y[") (`Refuted "is outside ");
  expect "histogram" (verify ~group:(8,1,1) histogram) `Proven (`Refuted "is outside ");
  let invalid = verify ~group:(32,1,1) ~subgroup:32 bad_lane in
  require (not (C.proven invalid) &&
    match invalid.lanes with C.Refuted _ -> true | _ -> false) "inactive lane";
  expect "control" (verify ~group:(4,1,1) lanes) (`Refuted "data race on y[") (`Refuted "is outside ");
  let%kernel sum_line ~size (x : u32 input) (y : u32 output) =
    requires (group_count.y = 1 && group_count.z = 1);
    requires (global_count.x <= Array.length x && group_count.x <= Array.length y);
    sum_group ~size x y in
  List.iter (fun size -> expect "sum_groups" (verify ~group:(size,1,1) (sum_line ~size)) `Proven `Proven) [8;256];
  expect "sum_groups in a larger group" (verify ~group:(16,1,1) (sum_line ~size:8))
    `Proven (`Refuted "is outside ");
  let _,line,_,_ = __POS__ in
  let%kernel product ~tile (a : f32 input) (b : f32 input) (c : f32 output) (inner : u32) (columns : u32) =
    requires (group_count.z = 1 && global_count.x <= columns);
    requires (global_count.y * columns <= Array.length c);
    requires (global_count.y * inner <= Array.length a && inner * columns <= Array.length b);
    multiply ~tile a b c inner columns in
  List.iter (fun tile -> expect "matmul" (verify ~group:(tile,tile,1) (product ~tile)) `Proven `Proven) [2;8];
  expect "matmul without requirements" (verify ~group:(4,4,1) (matmul ~tile:4))
    (`Refuted "data race on c[") (`Refuted "is outside ");
  let zeros n = f32s (Array.make n 0.) in
  each ~group:(2,2,1) (product ~tile:2) (fun kernel ->
    C.launch kernel ~groups:(1,1,1) (zeros 4) (zeros 4) (zeros 4) 2 2;
    C.launch kernel ~groups:(0,1,1) (zeros 1) (zeros 1) (zeros 1) 2 2;
    reports (Printf.sprintf "kernel_contracts.ml:%d:5: the launch does not meet the requirement \
        (global_count.y * columns) <= Array.length c: global_count.y = 2, columns = 2, Array.length c = 3" (line+3))
      (fun () -> C.launch kernel ~groups:(1,1,1) (zeros 4) (zeros 4) (zeros 3) 2 2));
  let kernel = C.compile ~backend:Scone.CPU saxpy in
  reports "positive time limit" (fun () -> C.verify ~timeout:0. kernel);
  C.close kernel;
  reports "closed" (fun () -> C.verify kernel);
  let%kernel bound (y : u32 output) (n : u32) =
    let width = n * 2 in
    requires (width < 4);
    y.(0) <- width in
  reports "a requirement cannot use values that the body binds" (fun () -> C.text bound);
  let%kernel position (y : u32 output) = requires (global_id.x < 4); y.(0) <- 1 in
  reports (Printf.sprintf "kernel_contracts.ml:%d:" (line+25)) (fun () -> C.compile ~backend:Scone.CPU position);
  let%kernel inc (x : i32 input) (y : i32 output) (n : u32) =
    requires (group_count.y = 1 && group_count.z = 1);
    requires (n <= Array.length x && n <= Array.length y);
    let i = global_id.x in
    if i < n then y.(i) <- x.(i) + 1l in
  let spec = {|{"program":"x + 1","dtype":"i32","inputs":{"x":{"shape":["n"]}},
    "outputs":[{"name":"y","shape":["n"]}],"parameters":{"n":"n"},
    "threads":["n",1,1],"sizes":[{"n":[2,3]}],"supports":{"n":[1,64]},"general":true}|} in
  List.iter (fun backend ->
    reports "safety not proven" (fun () -> C.compile_verified ~backend ~group:(4,1,1) race);
    let x = B.of_array C.I32 [|Int32.max_int; 0l; -5l|] and y = B.create C.I32 3 in
    let groups = 1,1,1 and group = 4,1,1 in
    let safe = C.compile_verified ~backend ~group inc in
    C.launch_verified safe ~groups x y 3;
    reports "requirement" (fun () -> C.launch_verified safe ~groups x y 4);
    C.close_verified safe;
    let k = C.compile_specified ~backend ~group ~spec inc in
    C.launch_verified k ~groups x y 3;
    require (B.to_array C.I32 y = [|Int32.min_int;1l;-4l|]) "specified kernel";
    reports "outside the proven" (fun () -> C.launch_verified k ~groups x y 2);
    reports "outside the proven" (fun () -> C.launch_verified k ~groups:(2,1,1) x y 3);
    reports "output y" (fun () -> C.launch_verified k ~groups x x 3);
    C.close_verified k;
    reports "closed" (fun () -> C.launch_verified k ~groups x y 3)) backends;
  let%kernel rows ~bad (x : i32 input) (out : i32 output) (m : u32) (n : u32) =
    requires (group_count.y = 1 && group_count.z = 1);
    requires (m * n <= Array.length x && m <= Array.length out);
    let row = global_id.x in
    if row < m then begin
      let total = ref 0l in
      for k = 0 to n - 1 do
        invariant (!total = partial_i32 out [|row|] (k + [%comptime bad]));
        total := !total + x.(row*n+k)
      done;
      out.(row) <- !total
    end in
  let rows_spec = {|{"program":"sum(x, axis=1)","dtype":"i32","inputs":{"x":{"shape":["m","n"]}},
    "outputs":[{"name":"out","shape":["m"]}],"parameters":{"m":"m","n":"n"},
    "threads":["m",1,1],"sizes":[{"m":[2],"n":[3]}],
    "supports":{"m":[1,2000],"n":[1,2000]},"general":true}|} in
  let prove_rows backend bad =
    C.compile_specified ~backend ~group:(32,1,1) ~spec:rows_spec (rows ~bad) in
  List.iter (fun backend ->
    let k = prove_rows backend 0 in
    let x = B.of_array C.I32 [|1l;2l;3l;4l;5l;6l|] and y = B.create C.I32 2 in
    C.launch_verified k ~groups:(1,1,1) x y 2 3;
    require (B.to_array C.I32 y = [|6l;15l|]) "verified row sums";
    C.close_verified k) backends;
  reports "invariant holds" (fun () -> prove_rows Scone.CPU 1);
  (* Round-to-nearest would promote minNormal * nextDown(1) back to
     minNormal. Exact tensor arithmetic detects tininess before rounding. *)
  let%kernel exact_product (x : f32 input) (y : f32 input) (z : f32 output) =
    requires (group_count.y = 1 && group_count.z = 1);
    requires (Array.length x = Array.length z && Array.length y = Array.length z);
    let i = global_id.x in
    if i < Array.length z then begin
      let flush a =
        let raw = bits_u32 a in
        if raw land 0x7fffffff < 0x800000 then bits_f32 (raw land 0x80000000) else a in
      let sig24 a = (bits_u32 a land 0x7fffff) lor 0x800000 in
      let a = flush x.(i) in
      let b = flush y.(i) in
      let adjust = bits_u32 (bits_i32 (sig24 a * sig24 b) asr 31) in
      let p = a *. b in
      let raw = bits_u32 p in
      z.(i) <- (if (raw land 0x7fffffff) + adjust < 0x800000
                then bits_f32 (raw land 0x80000000) else p)
    end in
  let exact_spec = {|{"program":"x * y","dtype":"f32","tiny":"exact",
    "inputs":{"x":{"shape":["n"]},"y":{"shape":["n"]}},
    "outputs":[{"name":"z","shape":["n"]}],"threads":["n",1,1],
    "sizes":[{"n":8}],"supports":{"n":[1,1024]},"general":true}|} in
  List.iter (fun backend ->
    let k = C.compile_specified ~backend ~group:(32,1,1) ~spec:exact_spec exact_product in
    let least = Int32.float_of_bits 0x00800000l and almost = Int32.float_of_bits 0x3f7fffffl in
    let x = f32s [|least;-.least;least;-.0.;Int32.float_of_bits 1l;infinity;nan;2.|]
    and y = f32s [|almost;almost;1.;2.;-.2.;0.;1.;3.|] and z = B.create C.F32 8 in
    C.launch_verified k ~groups:(1,1,1) x y z;
    let result = B.to_array C.F32 z in
    require (Array.map Int32.bits_of_float (Array.sub result 0 5) =
             [|0l;Int32.min_int;0x00800000l;Int32.min_int;Int32.min_int|] &&
             Float.is_nan result.(5) && Float.is_nan result.(6) && result.(7) = 6.)
      "pre-round tininess, signed zeros and NaNs";
    C.close_verified k) backends;
  let wrong = String.map (function '+' -> '-' | c -> c) spec in
  reports "results not proven" (fun () ->
    C.compile_specified ~backend:Scone.CPU ~group:(4,1,1) ~spec:wrong inc);
  Printf.printf "Kernel syntax, specialization, results and diagnostics passed; Metal=%b\n"
    (List.length backends = 2)
