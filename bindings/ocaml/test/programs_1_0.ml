(* Programs that SconeML 1.0 accepts. Every later version 1.x accepts them as well, with the
   same results. So after the release of 1.0 nothing here changes, and programs with newer
   syntax get another file. docs/compatibility.md lists them, and test/abi/released.mli does
   the same for the functions of the library.

   The expected results were written down by hand, not printed by SconeML. *)
open Scone
module C = Compute

let strict = Array.exists ((=) "--require-metal") Sys.argv
let metal = metal_available ()
let checker = Sys.getenv_opt "SCONEML_METAL_CHECKER"
let require name ok = if not ok then failwith (name ^ ": another result")
let programs : (string * (unit -> unit)) list ref = ref []
let program name run = programs := (name,run) :: !programs

(* {1 Tensor programs} *)

let f32s shape values = tensor_f32 ~shape values
let f16s shape values = tensor_f16 ~shape values
let i32s shape values = tensor_i32 ~shape (Array.map Int32.of_int values)
let same a b = shape a = shape b && dtype a = dtype b && bits a = bits b
let everywhere name program inputs expected =
  List.iter (fun backend ->
    let found = execute_all ~backend program inputs in
    require name (Array.length found = Array.length expected && Array.for_all2 same found expected))
    (if metal then [CPU;Metal;Resident;Optimized] else [CPU]);
  close_program program
let signature inputs = Array.map (fun (n,x) -> n,shape x) inputs
let results name dtype inputs kernel expected =
  everywhere name (Kernel.compile dtype (signature inputs) kernel) inputs expected
let result name dtype inputs kernel expected = results name dtype inputs kernel [|expected|]
let x = f32s [|2;3|] [|1.;2.;3.;4.;5.;6.|]

let () = program "arithmetic" (fun () ->
  let formula = [%scone fun x y -> (x + 3) * y - x] in
  result "i32" I32 [|"x",i32s [|3|] [|1;2;3|]; "y",i32s [|3|] [|4;5;6|]|] formula (i32s [|3|] [|15;23;33|]);
  result "f32" F32 [|"y",f32s [|3|] [|4.;5.;6.|]; "x",f32s [|3|] [|1.;2.;3.|]|] formula
    (f32s [|3|] [|15.;23.;33.|]);
  result "f16" F16 [|"x",f16s [|3|] [|1.;2.;3.|]; "y",f16s [|3|] [|4.;5.;6.|]|] formula
    (f16s [|3|] [|15.;23.;33.|]);
  result "wrapping" I32 [|"x",i32s [||] [|0x7fffffff|]|] [%scone fun x -> x + 1l]
    (tensor_i32 ~shape:[||] [|Int32.min_int|]);
  result "broadcasting" F32 [|"x",x; "y",f32s [|2;1|] [|2.;4.|]|] [%scone fun x y -> x / y - -1]
    (f32s [|2;3|] [|1.5;2.;2.5;2.;2.25;2.5|]))

let () = program "literals" (fun () ->
  results "f32" F32 [|"x",f32s [||] [|2.|]|] [%scone fun x -> (x * 2.5 + 1e1 - 0.5, x + 1_000, -x)]
    [|f32s [||] [|14.5|]; f32s [||] [|1002.|]; f32s [||] [|-2.|]|];
  result "f16" F16 [|"x",f16s [||] [|2.|]|] [%scone fun x -> x * 1.5h] (f16s [||] [|3.|]);
  result "no input" I32 [||] [%scone -2147483648 - 1] (i32s [||] [|0x7fffffff|]))

let () = program "elementwise" (fun () ->
  let a = f32s [|3|] [|1.;-4.;0.|] and b = f32s [|3|] [|2.;-4.;-1.|] in
  let truth values = f32s [|3|] (Array.map float_of_int values) in
  results "comparisons" F32 [|"a",a; "b",b|]
    [%scone fun a b -> (a < b, a <= b, a > b, a >= b, a = b, a <> b, min a b, max a b,
      if a > b then a * 2 else b)]
    [|truth [|1;0;0|]; truth [|1;1;0|]; truth [|0;0;1|]; truth [|0;1;1|]; truth [|0;1;0|]; truth [|1;0;1|];
      f32s [|3|] [|1.;-4.;-1.|]; f32s [|3|] [|2.;-4.;0.|]; f32s [|3|] [|2.;-4.;0.|]|];
  results "functions" F32 [|"a",f32s [|2|] [|4.;0.25|]; "zero",f32s [||] [|0.|]|]
    [%scone fun a zero -> (sqrt a, exp zero, log (zero + 1), tanh zero)]
    [|f32s [|2|] [|2.;0.5|]; f32s [||] [|1.|]; f32s [||] [|0.|]; f32s [||] [|0.|]|])

let () = program "matmul" (fun () ->
  let w = f32s [|3;2|] [|1.;0.;0.;1.;1.;1.|] in
  result "layer" F32 [|"x",x; "w",w; "b",f32s [|2|] [|10.;20.|]|] [%scone fun x w b -> matmul x w + b]
    (f32s [|2;2|] [|14.;25.;20.;31.|]);
  result "batch" F32 [|"a",f32s [|2;1;2|] [|1.;2.;3.;4.|]; "w",f32s [|2;2|] [|0.;1.;1.;0.|]|]
    [%scone fun a w -> matmul a w] (f32s [|2;1;2|] [|2.;1.;4.;3.|]))

let () = program "reductions" (fun () ->
  results "sums" F32 [|"x",x|]
    [%scone fun x -> (sum x, sum ~axis:0 x, sum ~axis:(-1) ~keep:true x, sum x ~keep:true)]
    [|f32s [||] [|21.|]; f32s [|3|] [|5.;7.;9.|]; f32s [|2;1|] [|6.;15.|]; f32s [|1;1|] [|21.|]|];
  results "extrema" F32 [|"x",x|]
    [%scone fun x -> (min x, max x, min x ~axis:0, max ~axis:1 ~keep:true x)]
    [|f32s [||] [|1.|]; f32s [||] [|6.|]; f32s [|3|] [|1.;2.;3.|]; f32s [|2;1|] [|3.;6.|]|])

let () = program "views" (fun () ->
  results "shapes" F32 [|"x",x; "y",f32s [|1;2;3|] [|1.;2.;3.;4.;5.;6.|]|]
    [%scone fun x y -> (transpose x, transpose ~axes:[|2;0;1|] y, reshape ~shape:[|3;-1|] x,
      broadcast ~shape:[|2;2;1|] (sum ~axis:1 ~keep:true x))]
    [|f32s [|3;2|] [|1.;4.;2.;5.;3.;6.|]; f32s [|3;1;2|] [|1.;4.;2.;5.;3.;6.|];
      f32s [|3;2|] [|1.;2.;3.;4.;5.;6.|]; f32s [|2;2;1|] [|6.;15.;6.;15.|]|];
  results "parts" F32 [|"x",x|]
    [%scone fun x -> (slice ~axis:1 ~start:1 x, slice ~axis:0 ~stop:1 x, slice ~axis:(-1) ~start:(-2) ~stop:2 x,
      concat ~axis:1 [x; slice ~axis:1 ~stop:1 x])]
    [|f32s [|2;2|] [|2.;3.;5.;6.|]; f32s [|1;3|] [|1.;2.;3.|]; f32s [|2;1|] [|2.;5.|];
      f32s [|2;4|] [|1.;2.;3.;1.;4.;5.;6.;4.|]|];
  results "indices" F32 [|"x",x; "i",f32s [|2|] [|2.;0.|]; "u",f32s [|3|] [|10.;20.;30.|]; "j",f32s [|3|] [|2.;0.;2.|]|]
    [%scone fun x i u j -> (gather ~axis:1 x i, scatter_add ~axis:0 ~size:4 u j, range 3)]
    [|f32s [|2;2|] [|3.;1.;6.;4.|]; f32s [|4|] [|20.;0.;40.;0.|]; f32s [|3|] [|0.;1.;2.|]|])

let () = program "names" (fun () ->
  result "let" I32 [|"x",i32s [|2|] [|1;2|]|]
    [%scone fun x ->
      let a = x + 1 and b = x * 10 in
      let x = a * b in
      let _unused = sum x in
      let clamp lo hi v = min (max v lo) hi in
      let low, high = clamp 0 30 x, clamp 30 100 x in
      low + high] (i32s [|2|] [|50;90|]))

(* Functions, with host values that shape the program. *)
module Layers = struct
  type 'a weights = { w : 'a; b : 'a }
  let%tensor dense ~layer x = matmul x layer.w + layer.b
  let%tensor mean ~axis x =
    let%comptime count = dim x axis in
    sum ~axis x / [%comptime count]
  let%tensor scale ~factor x = x * [%comptime (factor : float)]
  let%tensor power ~times x = if%comptime times = 2 then x * x else x
  let%tensor halves x = slice ~axis:0 ~stop:1 x, slice ~axis:0 ~start:1 x
  let%tensor difference (a, b) = a - b
end
let () = program "functions" (fun () ->
  let x2 = f32s [|2;2|] [|1.;2.;3.;4.|] in
  result "calls" F32 [|"x",x2|]
    [%scone fun x ->
      let first, second = Layers.halves (Layers.power ~times:2 x) in
      Layers.scale ~factor:0.5 (Layers.difference (second, first)) + Layers.mean ~axis:0 x]
    (f32s [|1;2|] [|6.;9.|]);
  let%tensor stack ~layers x = [%comptime Array.length layers] + x in
  let count = 3 in
  result "host values" F32 [|"x",x2|]
    [%scone fun x -> stack ~layers:[|"a";"b"|] x + [%comptime count] + [%comptime (Array.length (dims x))]]
    (f32s [|2;2|] [|8.;9.;10.;11.|]);
  (* The same function on expressions of a builder, as a loop over layers does. *)
  let builder = create F32 [|"x",[|2;2|]; "w",[|2;2|]; "b",[|2|]|] in
  let layer = Layers.{ w = input builder 1; b = input builder 2 } in
  let twice = List.fold_left (fun x () -> Layers.dense ~layer x) (input builder 0) [();()] in
  let program = finish twice in
  close_builder builder;
  everywhere "layers" program [|"x",x2; "w",f32s [|2;2|] [|0.;1.;1.;0.|]; "b",f32s [|2|] [|1.;10.|]|]
    [|f32s [|2;2|] [|12.;13.;14.;15.|]|])

let () = program "gradients" (fun () ->
  results "grad" F32 [|"w",f32s [|1|] [|2.|]; "b",f32s [|1|] [|1.|]; "x",f32s [|2|] [|1.;2.|]|]
    [%scone fun w b x ->
      let y = w * x + b in
      let loss = sum (y * y) in
      let dw, db = grad loss (w, b) in
      loss, dw, db, grad loss x]
    [|f32s [||] [|34.|]; f32s [|1|] [|26.|]; f32s [|1|] [|16.|]; f32s [|2|] [|12.;20.|]|])

let () = program "types" (fun () ->
  let inputs = [|"tokens",any_tensor (i32s [|2|] [|2;0|]); "scale",any_tensor (f16s [||] [|0.5|]);
    "x",any_tensor (f32s [|3|] [|10.;20.;30.|])|] in
  let kernel = [%scone fun (tokens : i32) (scale : f16) x ->
    gather ~axis:0 x tokens * to_f32 scale, tokens + 1l, to_i32 (x / 4), to_f16 tokens + 1.5h] in
  everywhere "mixed" (Kernel.compile_any F32 (signature inputs) kernel) inputs
    [|any_tensor (f32s [|2|] [|15.;5.|]); any_tensor (i32s [|2|] [|3;1|]);
      any_tensor (i32s [|3|] [|2;5;7|]); any_tensor (f16s [|2|] [|3.5;1.5|])|])

let () = program "sessions" (fun () -> if metal then begin
  let program = Kernel.compile F32 [|"x",[|2;3|]; "w",[|3;1|]|] [%scone fun x w -> matmul x w * 2] in
  let w = f32s [|3;1|] [|1.;0.;1.|] and expected = f32s [|2;1|] [|8.;20.|] in
  let session = Session.create ~backend:Optimized program in
  close_program program;
  require "run" (same (Session.run session [|"x",x; "w",w|]) expected);
  let x = Device.of_tensor x and w = Device.of_tensor w in
  let once = Session.launch session [|"x",x; "w",w|] in
  require "launch" (same (Device.to_tensor once) expected);
  List.iter Device.close [x;w;once];
  Session.close session
end)

(* {1 Compute kernels} *)

let each ?group definition run =
  List.iter (fun backend ->
    let kernel = C.compile ~backend ?group definition in
    run kernel;
    C.close kernel) (if metal then [CPU;Metal] else [CPU])
let holds name element buffer expected = require name (C.Buffer.to_array element buffer = expected)

let%kernel saxpy (x : f32 input) (y : f32 output) (a : f32) =
  let i = global_id.x in
  if i < Array.length y then
    y.(i) <- a * x.(i) + y.(i)
let () = program "saxpy" (fun () -> each ~group:(4,1,1) saxpy (fun kernel ->
  let x = C.Buffer.of_array C.F32 [|1.;2.;3.;4.;5.|] and y = C.Buffer.of_array C.F32 (Array.make 5 1.) in
  C.launch kernel ~groups:(C.groups_for kernel ~threads:(5,1,1)) x y 2.;
  holds "saxpy" C.F32 y [|3.;5.;7.;9.;11.|]))

(* Shared memory, a barrier, loops and variables. *)
let%kernel group_sums (x : i32 input) (y : i32 output) =
  requires (Array.length y >= group_count.x);
  let parts = shared i32 8 in
  parts.(local_id.x) <- (if global_id.x < Array.length x then x.(global_id.x) else 0l);
  barrier ();
  if local_index = 0 then begin
    let total = ref 0l in
    for i = 7 downto 4 do total := !total + parts.(i) done;
    for i = 0 to 3 do total := !total + parts.(i) done;
    y.(group_id.x) <- !total
  end
let%kernel divisors (a : u32 input) (b : u32 input) (y : u32 output) =
  let m = ref a.(global_id.x) and n = ref b.(global_id.x) in
  while !n > 0 do
    let rest = !m mod !n in
    m := !n;
    n := rest
  done;
  y.(global_id.x) <- !m
let () = program "control" (fun () ->
  each ~group:(8,1,1) group_sums (fun kernel ->
    let x = C.Buffer.of_array C.I32 (Array.init 13 Int32.of_int) and y = C.Buffer.create C.I32 2 in
    C.launch kernel ~groups:(2,1,1) x y;
    holds "sums" C.I32 y [|28l;50l|]);
  each ~group:(3,1,1) divisors (fun kernel ->
    let numbers = C.Buffer.of_array C.U32 in
    let y = C.Buffer.create C.U32 3 in
    C.launch kernel ~groups:(1,1,1) (numbers [|12;35;7|]) (numbers [|18;14;0|]) y;
    holds "divisors" C.U32 y [|6;7;7|]))

let%kernel histogram (x : u32 input) (counts : u32 output) (extremes : i32 output) =
  let v = x.(global_id.x) in
  atomic_add counts (v mod Array.length counts) 1;
  let _before = atomic_max extremes 0 (to_i32 v) in
  atomic_min extremes 1 (- (to_i32 v));
  storage_barrier ()
let%kernel lanes (x : u32 input) (y : u32 output) =
  let v = x.(global_id.x) in
  ignore (global_count.x);
  let first = subgroup_prefix_sum 1 = 0 in
  let total = subgroup_sum v and least = subgroup_min v and most = subgroup_max v in
  let same = subgroup_shuffle v lane = v && subgroup_all (v <= most) && subgroup_any (v = least)
    && subgroup_broadcast lane 0 = 0 && lane < lane_count in
  if first && same then atomic_add y 0 total;
  if subgroup_id = 0 && lane = 0 then atomic_add y 1 1
let () = program "threads" (fun () ->
  each ~group:(8,1,1) histogram (fun kernel ->
    let counts = C.Buffer.create C.U32 3 and extremes = C.Buffer.create C.I32 2 in
    C.launch kernel ~groups:(1,1,1) (C.Buffer.of_array C.U32 [|0;1;2;3;4;5;6;9|]) counts extremes;
    holds "counts" C.U32 counts [|4;2;2|];
    holds "extremes" C.I32 extremes [|9l;-9l|]);
  each ~group:(32,1,1) lanes (fun kernel ->
    let y = C.Buffer.create C.U32 2 in
    C.launch kernel ~groups:(1,1,1) (C.Buffer.of_array C.U32 (Array.init 32 succ)) y;
    holds "lanes" C.U32 y [|528;1|]))

let%kernel numbers (f : f32 output) (u : u32 output) (i : i32 output) (h : f16 output) =
  f.(0) <- fma 2. 3. 1.;
  f.(1) <- floor (-1.5) +. sqrt 9. -. 1. *. 4. /. 2.;
  f.(2) <- abs (-2.) + exp 0. + log 1. + tanh 0.;
  f.(3) <- min 1. 2. - max 3. 4.;
  f.(4) <- minimum 1. 2. - maximum 3. 4.;
  f.(5) <- to_f32 7 / to_f32 (-2l);
  f.(6) <- bits_f32 0x3f800000;
  f.(7) <- (if not (1 <> 1) && (2 <= 1 || true) then -. f.(6) else 0.);
  u.(0) <- (12 land 10) lor (1 lsl 4) lxor 3;
  u.(1) <- lnot 0 lsr 28;
  u.(2) <- 17 / 5 * 10 + 17 mod 5;
  u.(3) <- to_u32 2.9 + bits_u32 1.0;
  i.(0) <- -17l asr 2;
  i.(1) <- to_i32 (-2.9) - 1l;
  h.(0) <- to_f16 0.5 + 1.5h;
  h.(1) <- (if true then 0.25h else 1.0h)
let%kernel vectors (x : f16x4 input) (factor : f16 input) (y : f16x4 output) (z : i32x2 output) =
  let i = global_id.x in
  y.(i) <- splat4 factor.(i) * x.(i) + vec4 0.0h 1.0h 2.0h 3.0h;
  let v = y.(i) in
  z.(i) <- vec2 (to_i32 (v.x + v.w)) (to_i32 v.y) + splat2 1l
let () = program "numbers" (fun () ->
  each ~group:(1,1,1) numbers (fun kernel ->
    let f = C.Buffer.create C.F32 8 and u = C.Buffer.create C.U32 4
    and i = C.Buffer.create C.I32 2 and h = C.Buffer.create C.F16 2 in
    C.launch kernel ~groups:(1,1,1) f u i h;
    holds "f32" C.F32 f [|7.;-1.;3.;-3.;-3.;-3.5;1.;-1.|];
    holds "u32" C.U32 u [|27;15;32;0x3f800002|];
    holds "i32" C.I32 i [|-5l;-3l|];
    holds "f16" C.F16 h [|2.;0.25|]);
  each ~group:(2,1,1) vectors (fun kernel ->
    let x = C.Buffer.of_array C.F16 (Array.init 8 float) and y = C.Buffer.create C.F16 8 in
    let view = C.Buffer.view C.(X4 F16) and z = C.Buffer.create C.(X2 I32) 2 in
    C.launch kernel ~groups:(1,1,1) (view x) (C.Buffer.of_array C.F16 [|2.;0.5|]) (view y) z;
    holds "vectors" C.F16 y [|0.;3.;6.;9.;2.;3.5;5.;6.5|];
    holds "components" C.(X2 I32) z [|[|10l;4l|];[|9l;4l|]|]))

(* Kernels that OCaml code specializes. *)
let%cube polynomial ~coefficients (x : f32) =
  let result = ref 0.0 in
  (for%comptime k = 0 to Array.length coefficients - 1 do
    result := fma !result x [%comptime (coefficients.(k) : float)]
  done);
  !result
let%cube put (y : f32 output) (i : u32) (v : f32) : unit = y.(i) <- v
let%kernel evaluate ~coefficients ~negate (x : f32 input) (y : f32 output) =
  let i = global_id.x in
  let stages = local f32 2 in
  stages.(0) <- polynomial ~coefficients x.(i);
  (if%comptime negate then stages.(1) <- - stages.(0) else stages.(1) <- stages.(0));
  let%comptime last = 1 in
  let twice a = a + a in
  let result, index = twice stages.([%comptime last]), i in
  put y index result
let%kernel chosen ~offset ~negative (y : i32 output) =
  if [%comptime (negative : bool)] || false then y.(global_id.x) <- - [%comptime (offset : int32)]
let filled (type a h) (element : (a,h) C.element) (value : h) =
  [%kernel fun (y : [%host element] output) -> y.(global_id.x) <- [%host C.number element value]]
let () = program "specialized" (fun () ->
  each ~group:(3,1,1) (evaluate ~coefficients:[|1.;-2.;0.5|] ~negate:true) (fun kernel ->
    let y = C.Buffer.create C.F32 3 in
    C.launch kernel ~groups:(1,1,1) (C.Buffer.of_array C.F32 [|0.;1.;3.|]) y;
    holds "polynomial" C.F32 y [|-1.;1.;-7.|]);
  each ~group:(2,1,1) (chosen ~offset:5l ~negative:true) (fun kernel ->
    let y = C.Buffer.create C.I32 2 in
    C.launch kernel ~groups:(1,1,1) y;
    holds "constants" C.I32 y [|-5l;-5l|]);
  each ~group:(2,1,1) (filled C.I32 7l) (fun kernel ->
    let y = C.Buffer.create C.I32 2 in
    C.launch kernel ~groups:(1,1,1) y;
    holds "element" C.I32 y [|7l;7l|]))

(* Kernels with proofs, for all launches and for the results. The prover needs z3. *)
let%kernel row_sums (x : i32 input) (y : i32 output) (m : u32) (n : u32) =
  requires (group_count.y = 1 && group_count.z = 1);
  requires (m * n <= Array.length x && m <= Array.length y);
  let row = global_id.x in
  if row < m then begin
    let total = ref 0l in
    for k = 0 to n - 1 do
      invariant (!total = partial_i32 y [|row|] k);
      total := !total + x.(row * n + k)
    done;
    y.(row) <- !total
  end
let row_sums_spec = {|{"program":"sum(x, axis=1)","dtype":"i32","inputs":{"x":{"shape":["m","n"]}},
  "outputs":[{"name":"y","shape":["m"]}],"parameters":{"m":"m","n":"n"},"threads":["m",1,1],
  "sizes":[{"m":[2],"n":[3]}],"supports":{"m":[1,2000],"n":[1,2000]},"general":true}|}
let%kernel product (a : f32 input) (b : f32 input) (c : f32 output) (m : u32) (k : u32) (n : u32) =
  requires (0 < m && 0 < k && 0 < n);
  requires (m * k <= Array.length a && k * n <= Array.length b);
  requires (m * n <= Array.length c && group_count.z = 1);
  let row = global_id.y and column = global_id.x in
  if row < m && column < n then begin
    let total = ref 0. in
    for t = 0 to k - 1 do
      invariant (bits_u32 !total = bits_u32 (partial_f32 c [|row;column|] t));
      total := !total + a.(row * k + t) * b.(t * n + column)
    done;
    c.(row * n + column) <- !total
  end
let () = program "proofs" (fun () ->
  let backend = if metal then Metal else CPU in
  let safe = C.compile_verified ~backend ~group:(32,1,1) row_sums in
  let x = C.Buffer.of_array C.I32 [|1l;2l;3l;4l;5l;6l|] and y = C.Buffer.create C.I32 3 in
  C.launch_verified safe ~groups:(1,1,1) x y 3 2;
  holds "safe" C.I32 y [|3l;7l;11l|];
  C.close_verified safe;
  let right = C.compile_specified ~backend ~group:(32,1,1) ~spec:row_sums_spec row_sums in
  let y = C.Buffer.create C.I32 2 in
  C.launch_verified right ~groups:(1,1,1) x y 2 3;
  holds "row sums" C.I32 y [|6l;15l|];
  C.close_verified right;
  let safe = C.compile_verified ~backend ~group:(4,4,1) product in
  let floats = C.Buffer.of_array C.F32 in
  let c = floats [|0.|] in
  C.launch_verified safe ~groups:(1,1,1) (floats [|1.;2.;3.;4.;5.|]) (floats [|1.;0.;1.;0.;0.5|]) c 1 5 1;
  holds "product" C.F32 c [|6.5|];
  C.close_verified safe)

(* {1 Checked plans} *)

let checked name dtype inputs source expected =
  Option.iter (fun checker ->
    List.iter (fun device ->
      let plan = Verified.compile_source ~checker ~map:device ~reduce:device dtype (signature inputs) source in
      Fun.protect ~finally:(fun () -> Verified.close plan) (fun () ->
        require name (same (Verified.execute plan inputs) expected)))
      Verified.(if metal then [Host;GPU] else [Host])) checker
let () = program "checked i32" (fun () ->
  checked "i32" I32 [|"x",i32s [|2;3|] [|1;2;3;4;5;6|]; "y",i32s [|2;1|] [|10;-20|]|]
    [%verified fun x y ->
      let square a = a * a in
      let _ = x * y in
      let rows = sum ~axis:1 ~keep:true (square x) and z = transpose ~axes:[|1;0|] (transpose x) in
      min (max (z - 2) 0l) 3 + rows + broadcast ~shape:[|2;3|] y + reshape ~shape:[|1;1|] (sum x)]
    (i32s [|2;3|] [|45;45;46;80;81;81|]))
let () = program "checked f32" (fun () ->
  checked "f32" F32 [|"x",x; "v",f32s [|3;2|] [|1.;0.;0.;1.;0.;0.|]; "w",f32s [|2;1|] [|2.;0.5|]; "b",f32s [|1|] [|0.25|]|]
    [%verified fun x v w b -> matmul (max (matmul x v - 2.) 0.) w + b * 2. - sum ~axis:0 b]
    (f32s [|2;1|] [|0.25;5.75|]))

let () =
  if strict && not metal then failwith "Metal is required, but there is no device";
  if strict && checker = None then failwith "SCONEML_METAL_CHECKER is required";
  List.iter (fun (name,run) ->
    (try run () with e -> failwith (Printf.sprintf "%s: %s" name (Printexc.to_string e)));
    Printf.printf "%s passed\n" name) (List.rev !programs)
