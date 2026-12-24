module Runtime = Scone
let operations = ref []
module Scone = struct
  include Runtime
  let add a b = operations := !operations @ ["add"]; Runtime.add a b
  let sub a b = operations := !operations @ ["sub"]; Runtime.sub a b
  let mul a b = operations := !operations @ ["mul"]; Runtime.mul a b
end
open Scone
let require b message = if not b then failwith message
let contains text part =
  let rec find i = i + String.length part <= String.length text &&
    (String.sub text i (String.length part) = part || find (i+1)) in
  find 0
let rejects f = match f () with
  | _ -> failwith "invalid PPX program accepted"
  | exception (Error _ | Invalid_argument _) -> ()
let strict = Array.exists ((=) "--require-metal") Sys.argv
(* This descriptor must generalize: it is instantiated for both dtypes below. *)
let polynomial = [%scone fun x -> let y = x*x in y+y+1]
let composed = [%scone fun x w b -> let y = matmul x w + b in sum ~axis:1 y]
let ordered = [%scone fun x -> (x*x)+(x-x)]
let shadowed = [%scone fun x -> (let x = x+1 in x*x)+x]
let hygiene = [%scone fun __scone_001 -> let __scone_002 = __scone_001+1 in __scone_002*__scone_002]
(* Functions over expressions, with host parameters, records and tuples. *)
type 'a pair = { left : 'a; right : 'a }
let%tensor normalized ~axis x =
  let weights = exp (x - max ~axis ~keep:true x) in
  weights / sum ~axis ~keep:true weights
let%tensor extremes ?(axis=0) x = min ~axis x, max ~axis x
let%tensor mix ~w (x,y) z = (x*w.left+y*w.right,z)
let%tensor repeated ~times x =
  let%comptime n = dim x 0 in
  let y = broadcast ~shape:(Array.append [|times|] (dims x)) x in
  if%comptime times > 1 then reshape ~shape:[|times*n|] y + [%comptime n]
  else reshape ~shape:[|n|] y * [%comptime (0.5 *. float times : float)]
module Layers = struct let%tensor twice x = x+x end
let args x = [|
  "b",tensor_f32 ~shape:[|4|] [|1.;2.;3.;4.|];
  "w",tensor_f32 ~shape:[|3;4|] [|1.;2.;3.;4.;5.;6.;7.;8.;9.;10.;11.;12.|];
  "x",tensor_f32 ~shape:[|2;3|] x|]
let () =
  operations := [];
  let p = Kernel.compile I32 [|"x",[|3|]|] polynomial in
  require (!operations = ["mul";"add";"add"]) "let sharing must construct its producer once";
  let input = [|"x",tensor_i32 ~shape:[|3|] [|1l;2l;3l|]|] in
  require (bits (execute p input) = [|3l;9l;19l|]) "PPX i32 independent values";
  close_program p;
  let p = Kernel.compile F32 [|"x",[|3|]|] polynomial in
  require (values_f32 (execute p [|"x",tensor_f32 ~shape:[|3|] [|1.;2.;3.|]|]) = [|3.;9.;19.|]) "generic descriptor f32";
  close_program p;
  operations := [];
  let p = Kernel.compile I32 [|"x",[|3|]|] ordered in
  require (!operations = ["mul";"sub";"add"]) "deterministic left-to-right construction";
  close_program p;
  let p = Kernel.compile I32 [|"x",[|1|]|] shadowed in
  require (bits (execute p [|"x",tensor_i32 ~shape:[|1|] [|2l|]|]) = [|11l|]) "lexical shadow restoration";
  close_program p;
  let p = Kernel.compile I32 [|"__scone_001",[|1|]|] hygiene in
  require (bits (execute p [|"__scone_001",tensor_i32 ~shape:[|1|] [|2l|]|]) = [|9l|]) "generated identifier hygiene";
  close_program p;
  let unused = [%scone fun x -> let _unused = x*x in x] in
  operations := [];
  let p = Kernel.compile I32 [|"x",[|1|]|] unused in
  require (!operations = ["mul"]) "unused computation must remain in graph";
  require (bits (execute p [|"x",tensor_i32 ~shape:[|1|] [|3l|]|]) = [|3l|]) "early graph result";
  if not (metal_available ()) then
    rejects (fun () -> execute ~backend:Metal p [|"x",tensor_i32 ~shape:[|1|] [|3l|]|]);
  close_program p;
  let axis0 = [%scone fun x -> sum x ~axis:0] in
  let p = Kernel.compile F32 [|"x",[|2;3|]|] axis0 in
  require (values_f32 (execute p [|"x",tensor_f32 ~shape:[|2;3|] [|1.;2.;3.;4.;5.;6.|]|]) = [|5.;7.;9.|]) "trailing axis label and axis zero";
  close_program p;
  let b = create I32 [||] in
  let foreign = i32 b 1l in
  let invalid = Kernel.make [||] (fun _ -> foreign) in
  rejects (fun () -> Kernel.compile I32 [||] invalid);
  close_builder b;
  let constant = [%scone -2147483648 - 1] in
  let p = Kernel.compile I32 [||] constant in
  require (bits (execute p [||]) = [|Int32.max_int|]) "constant-only wrapping program";
  close_program p;
  let tiny = [%scone -1e-45] in
  let p = Kernel.compile F32 [||] tiny in
  require (bits (execute p [||]) = [|Int32.min_int|]) "PPX constant signed FTZ";
  close_program p;
  let signature = [|"b",[|4|];"x",[|2;3|];"w",[|3;4|]|] in
  let p = Kernel.compile F32 signature composed in
  let inputs = args [|1.;2.;3.;4.;5.;6.|] in
  require (values_f32 (execute p inputs) = [|198.;432.|]) "PPX independent composed CPU result";
  let available = metal_available () in
  require (not strict || available) "real PPX Metal required";
  List.iter (fun backend ->
    if available then begin
      require (values_f32 (execute ~backend p inputs) = [|198.;432.|]) "PPX Metal result";
      require (values_f32 (execute ~backend ~kernel:Tiled16 p inputs) = [|198.;432.|]) "PPX tiled Metal result";
      require (values_f32 (execute ~backend p (args [|0.;0.;0.;0.;0.;0.|])) = [|10.;10.|]) "PPX changed Metal inputs"
    end else rejects (fun () -> execute ~backend p inputs)) [Metal;Resident;Optimized];
  close_program p;
  rejects (fun () -> Kernel.compile F32 [|"x",[|2;3|]|] composed);
  rejects (fun () -> Kernel.compile F32 [|"x",[|2;3|];"x",[|2;3|];"w",[|3;4|]|] composed);
  let bad_line = __LINE__ + 1 in
  let bad = [%scone fun x w -> matmul x w] in
  (match Kernel.compile F32 [|"x",[|2;3|];"w",[|2;4|]|] bad with
   | _ -> failwith "invalid shape accepted"
   | exception Error (_,message) ->
     require (contains message "ppx_contracts.ml" && contains message (Printf.sprintf ":%d:" bad_line)) "shape error source position");
  let backends = if available then [CPU;Metal;Resident;Optimized] else [CPU] in
  let check_f32 name kernel x expected =
    let p = Kernel.compile F32 [|"x",[|Array.length x|]|] kernel in
    List.iter (fun backend ->
      let result = values_f32 (execute ~backend p [|"x",tensor_f32 ~shape:[|Array.length x|] x|]) in
      if result <> expected then failwith name) backends;
    close_program p in
  check_f32 "conditional and unary minus" [%scone fun x -> if x < 0 then -x / 4 else x*x]
    [|-2.;0.;3.|] [|0.5;0.;9.|];
  check_f32 "local functions, shadowing and nesting"
    [%scone fun x ->
      let square y = y*y in
      let f y x = square y-x in
      let x = x+1 in f x (square 2)]
    [|1.;2.|] [|0.;5.|];
  check_f32 "clamp" [%scone fun x -> let clamp lo hi v = min (max v lo) hi in clamp (-1) 1 x]
    [|-3.;0.5;7.|] [|-1.;0.5;1.|];
  check_f32 "comparison values"
    [%scone fun x -> (x < 1)+2*(x <= 1)+4*(x > 1)+8*(x >= 1)+16*(x = 1)+32*(x <> 1)]
    [|0.;1.;2.;nan|] [|35.;26.;44.;32.|];
  check_f32 "simultaneous bindings" [%scone fun x -> let y = x+1 and x = x*2 in y-x]
    [|1.;5.|] [|0.;-4.|];
  operations := [];
  let twice = [%scone fun x -> let f y = y*y in let a = f (x+1) and b = f x in a-b] in
  let p = Kernel.compile I32 [|"x",[|2|]|] twice in
  require (!operations = ["add";"mul";"mul";"sub"]) "each call constructs its own nodes in order";
  List.iter (fun backend ->
    require (bits (execute ~backend p [|"x",tensor_i32 ~shape:[|2|] [|3l;-4l|]|]) = [|7l;-7l|])
      "generic local function i32") backends;
  close_program p;
  let i32_select = [%scone fun x -> if x then max x (-5) else 7] in
  let p = Kernel.compile I32 [|"x",[|3|]|] i32_select in
  List.iter (fun backend ->
    require (bits (execute ~backend p [|"x",tensor_i32 ~shape:[|3|] [|-9l;0l;4l|]|]) = [|-5l;7l;4l|])
      "i32 selection") backends;
  close_program p;
  (* Nonrecursive shadowing changes only the body, not the binding's RHS. *)
  let shared = [%scone fun x -> let x = x+1 in x*x] in
  let p = Kernel.compile I32 [|"x",[|1|]|] shared in
  require (bits (execute p [|"x",tensor_i32 ~shape:[|1|] [|2l|]|]) = [|9l|]) "nonrecursive let RHS scope";
  close_program p;
  (* Two heads of a 3x4 matrix: their Gram matrices add up to x * x^T. *)
  let gram = [%scone fun x ->
    let heads = transpose ~axes:[|1;0;2|] (reshape ~shape:[|-1;2;2|] x) in
    let scores = matmul heads (transpose heads ~axes:[|0;2;1|]) in
    reshape ~shape:[|-1|] (sum ~axis:0 scores) - transpose (reshape ~shape:[|9|] x * 0)] in
  rejects (fun () -> Kernel.compile F32 [|"x",[|3;4|]|] gram);
  let gram = [%scone fun x ->
    let heads = transpose ~axes:[|1;0;2|] (reshape ~shape:[|-1;2;2|] x) in
    let scores = matmul heads (transpose heads ~axes:[|0;2;1|]) in
    reshape ~shape:[|-1|] (sum ~axis:0 scores)] in
  let p = Kernel.compile F32 [|"x",[|3;4|]|] gram in
  List.iter (fun backend ->
    let result = execute ~backend p [|"x",tensor_f32 ~shape:[|3;4|] (Array.init 12 (fun i -> float (i+1)))|] in
    require (shape result = [|9|] && values_f32 result = [|30.;70.;110.;70.;174.;278.;110.;278.;446.|])
      "batched matmul over split heads") backends;
  close_program p;
  let softmax = [%scone fun x ->
    let e = exp x in
    let total = reshape ~shape:[|2;1|] (sum ~axis:1 e) in
    e / total + 0 * tanh (sqrt (log (e + 1)))] in
  let p = Kernel.compile F32 [|"x",[|2;4|]|] softmax in
  let probabilities backend = execute ~backend p
    [|"x",tensor_f32 ~shape:[|2;4|] [|0.;0.;0.;0.;-1.;0.;1.;2.|]|] in
  let reference = probabilities CPU in
  Array.iteri (fun i expected ->
    require (Float.abs ((values_f32 reference).(i) -. expected) < 1e-7) "softmax")
    [|0.25;0.25;0.25;0.25;0.0320586033;0.0871443187;0.2368828181;0.6439142599|];
  List.iter (fun backend ->
    require (bits (probabilities backend) = bits reference) "identical elementary bits") backends;
  close_program p;
  let run kernel inputs =
    let p = Kernel.compile F32 (Array.map (fun (n,t) -> n,shape t) inputs) kernel in
    let reference = execute_all p inputs in
    List.iter (fun backend ->
      require (Array.map bits (execute_all ~backend p inputs) = Array.map bits reference) "results differ between backends")
      backends;
    close_program p;
    Array.map (fun t -> shape t,values_f32 t) reference in
  let x = tensor_f32 ~shape:[|2;3|] [|4.;-1.;2.;0.;8.;-5.|] in
  let columns = 2 in
  require (run [%scone fun x ->
      let a,b = extremes ~axis:1 x in
      let c,_ = extremes x and d = slice ~axis:(-1) ~start:1 x in
      let half = concat ~axis:1 [d; slice ~axis:1 ~start:0 ~stop:(columns-1) x] in
      a,b,c,half,gather ~axis:1 x (range columns + 1),min x + max x,transpose ~axes:[|-1;0|] d] [|"x",x|]
    = [|[|2|],[|-1.;-5.|];[|2|],[|4.;8.|];[|3|],[|0.;-1.;-5.|];[|2;3|],[|-1.;2.;4.;8.;-5.;0.|];
        [|2;2|],[|-1.;2.;8.;-5.|];[||],[|3.|];[|2;2|],[|-1.;8.;2.;-5.|]|]) "tuples, movement and reductions";
  require (run [%scone fun x ->
      let positions = range columns in
      scatter_add ~axis:1 ~size:(columns+1) (gather ~axis:1 x positions) positions] [|"x",x|]
    = [|[|2;3|],[|4.;-1.;0.;0.;8.;0.|]|]) "scattered selection";
  let flat = tensor_f32 ~shape:[|2|] [|3.;4.|] in
  require (run [%scone fun x ->
      let y = x+1 in
      let a,b = mix ~w:{left=x;right=y} (x,2) (Layers.twice x) in
      a,b,repeated ~times:2 x,repeated ~times:1 x] [|"x",flat|]
    = [|[|2|],[|17.;26.|];[|2|],[|6.;8.|];[|4|],[|5.;6.;5.;6.|];[|2|],[|1.5;2.|]|]) "records, host values and calls";
  let point = tensor_f32 ~shape:[|1;2|] [|1.;-3.|] in
  let w = tensor_f32 ~shape:[|2;2|] [|1.;2.;3.;4.|] in
  require (run [%scone fun x w b ->
      let y = matmul x w + b in
      let loss = sum (y*y) in
      let dw,db = grad loss (w,b) in
      let size = sum (dw*dw) in
      loss,dw,db,grad size b,grad (sum (x*x)) w] [|"x",point;"w",w;"b",tensor_f32 ~shape:[||] [|1.|]|]
    = [|[||],[|130.|];[|2;2|],[|-14.;-18.;42.;54.|];[||],[|-32.|];[||],[|-1280.|];[|2;2|],Array.make 4 0.|])
    "gradients";
  require (run [%scone fun x -> let loss = sum (x*x) in grad loss x] [|"x",point|] = [|[|1;2|],[|2.;-6.|]|]) "one gradient";
  require (run [%scone fun x w -> grad (sum (exp (x*0) * x * x)) (x,w)] [|"x",point;"w",w|]
    = [|[|1;2|],[|2.;-6.|];[|2;2|],Array.make 4 0.|]) "gradients as results";
  let%tensor slope ~w x = grad (sum (matmul x w.left)) w.left in
  require (run [%scone fun x w -> slope ~w:{left=w;right=w} x] [|"x",point;"w",w|]
    = [|[|2;2|],[|1.;1.;-3.;-3.|]|]) "gradient of a record field";
  (match run [%scone fun x -> normalized ~axis:(-1) x] [|"x",tensor_f32 ~shape:[|1;4|] [|7.;7.;7.;7.|]|] with
   | [|[|1;4|],values|] -> require (values = Array.make 4 0.25) "softmax function"
   | _ -> failwith "softmax shape");
  (* A failure in a function names the line of its operation. *)
  let line = __LINE__ + 1 in
  let%tensor wrong ~axis x = sum ~axis x in
  List.iter (fun axis ->
    match Kernel.compile F32 [|"x",[|2|]|] [%scone fun x -> wrong ~axis x] with
    | _ -> failwith "invalid axis accepted"
    | exception (Error (_,message) | Invalid_argument message) ->
      require (contains message (Printf.sprintf "ppx_contracts.ml:%d:" line)) "function error position") [1;-2];
  rejects (fun () -> Kernel.compile F32 [|"x",[|2|]|] [%scone fun x -> x + [%comptime 0x80000000]]);
  print_endline (if available then "PPX sharing/order/hygiene, diagnostics and CPU/all Metal backends passed"
    else "PPX sharing/order/hygiene, diagnostics and CPU passed; SKIP real Metal")
