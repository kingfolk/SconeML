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
  (* Nonrecursive shadowing changes only the body, not the binding's RHS. *)
  let shared = [%scone fun x -> let x = x+1 in x*x] in
  let p = Kernel.compile I32 [|"x",[|1|]|] shared in
  require (bits (execute p [|"x",tensor_i32 ~shape:[|1|] [|2l|]|]) = [|9l|]) "nonrecursive let RHS scope";
  close_program p;
  print_endline (if available then "PPX sharing/order/hygiene, diagnostics and CPU/all Metal backends passed"
    else "PPX sharing/order/hygiene, diagnostics and CPU passed; SKIP real Metal")
