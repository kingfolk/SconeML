(* Training with a checked step. This process runs only programs with a proof. Another one runs
   the ordinary program, and both must have the same bits after each of 200 updates.
   Arguments: the checker, --require-metal. The other process gets `ordinary` and a backend. *)
open Scone
module V = Verified
let require b message = if not b then failwith message
let steps = 200

(* Inputs that do not change, and the first weights. *)
type model = { name : string; x : f32 tensor; target : f32 tensor; w : f32 tensor }
let models =
  let random = Random.State.make [|12|] in
  let tensor shape = tensor_f32 ~shape
    (Array.init (Array.fold_left ( * ) 1 shape) (fun _ -> Random.State.float random 2. -. 1.)) in
  let model name rows columns results scale =
    let x = tensor_f32 ~shape:[|rows;columns|] (Array.map (fun x -> x *. scale) (values_f32 (tensor [|rows;columns|]))) in
    { name;x;target=tensor [|rows;results|];w=tensor [|columns;results|] } in
  [ { name="the model of the Readme";
      x=tensor_f32 ~shape:[|4;2|] [|1.;0.;0.;1.;1.;1.;2.;1.|]; target=tensor_f32 ~shape:[|4;1|] [|2.;-3.;-1.;1.|];
      w=tensor_f32 ~shape:[|2;1|] [|0.;0.|] };
    model "three results" 13 5 3 1.; model "several groups of threads" 40 33 2 0.25 ]
let inputs m w = [|"x",m.x;"target",m.target;"w",w|]
let signature inputs = Array.map (fun (name,x) -> name,shape x) inputs
let line x = String.concat " " (Array.to_list (Array.map (Printf.sprintf "%08lx") (bits x)))

(* One line for the weights after each update. *)
let ordinary metal =
  let step = [%scone fun x target w ->
    let error = matmul x w - target in
    let loss = sum (error * error) in
    w - 0.05 * grad loss w] in
  List.iter (fun m ->
    let program = Kernel.compile F32 (signature (inputs m m.w)) step in
    let run,close = if not metal then execute ~backend:CPU program,ignore else
      let session = Session.create ~backend:Optimized program in
      Session.run session,(fun () -> Session.close session) in
    let w = ref m.w in
    for _ = 1 to steps do
      w := run (inputs m !w);
      print_endline (line !w)
    done;
    close (); close_program program) models

let checked checker metal =
  let expected backend =
    let channel = Unix.open_process_args_in Sys.executable_name [|Sys.executable_name;"ordinary";backend|] in
    let lines = In_channel.input_lines channel in
    require (Unix.close_process_in channel = Unix.WEXITED 0) ("the ordinary program failed on " ^ backend);
    lines in
  let updates = expected "CPU" in
  require (List.length updates = steps * List.length models) "the ordinary program made too few updates";
  if metal then require (expected "Metal" = updates) "the ordinary program has other bits on Metal";
  V.require_proofs ();
  let places = if metal then V.[Host,Host;GPU,GPU;GPU,Host;Host,GPU] else V.[Host,Host] in
  let choices = [true,true;true,false;false,true;false,false] in
  (* The placements run at the same time, since most of their time is waiting for the device. *)
  let compiled signature source f =
    let run (map,reduce) = List.map (fun (fuse,reuse) ->
      let plan = V.compile_source ~checker ~map ~reduce ~fuse ~reuse F32 signature source in
      Fun.protect ~finally:(fun () -> V.close plan) (fun () -> f plan)) choices in
    List.concat_map Domain.join (List.map (fun place -> Domain.spawn (fun () -> run place)) places) in
  let step = [%verified fun x target w ->
    let error = matmul x w - target in
    let loss = sum (error * error) in
    w - 0.05 * grad loss w] in
  let updates = Array.of_list updates in
  List.iteri (fun i m ->
    let last = compiled (signature (inputs m m.w)) step (fun plan ->
      let w = ref m.w in
      for k = 0 to steps-1 do
        w := V.execute plan (inputs m !w);
        require (line !w = updates.(i*steps+k)) (Printf.sprintf "%s differs after update %d" m.name (k+1))
      done;
      values_f32 !w) in
    (* The targets of the first model are those of the weights 2 and -3. *)
    if i = 0 then require (List.for_all (Array.for_all2 (fun a b -> Float.abs (a -. b) < 1e-3) [|2.;-3.|]) last)
      "the model did not learn") models;

  (* Sharing a value or writing it twice gives another last bit, and each of the two has its
     own backward pass. Both are proven, and neither stands for the other. *)
  let scalars = Array.map (fun (name,x) -> name,tensor_f32 ~shape:[||] [|x|]) [|"w",1.;"c",1.5;"s",1.;"t",0x1p-24|] in
  let shared = [%verified fun w c s t -> let a = w * c in grad (a * s + a * t) w]
  and repeated = [%verified fun w c s t -> grad ((w * c) * s + (w * c) * t) w] in
  let text source =
    let plan = V.compile_source ~checker F32 (signature scalars) source in
    let text = List.nth (V.evidence plan) 1 in
    V.close plan; text in
  List.iter (fun (name,source,expected,other) ->
    require (List.for_all ((=) [|expected|]) (compiled (signature scalars) source (fun plan -> bits (V.execute plan scalars))))
      (name ^ " has another gradient");
    match V.compile_source ~checker F32 (signature scalars) (V.source (text source) other) with
    | exception Invalid_argument message ->
      require (String.starts_with ~prefix:"independent checker rejected scone13 evidence: inconsistent" message) message
    | _ -> failwith (name ^ " was accepted with the backward pass of the other program")) [
    "the shared value",shared,0x3fc00000l,[%scone fun w c s t -> grad ((w * c) * s + (w * c) * t) w];
    "the value written twice",repeated,0x3fc00001l,[%scone fun w c s t -> let a = w * c in grad (a * s + a * t) w]];
  Printf.printf "Checked training: %d updates of %d models have the bits of the ordinary program, for %d plans each\n"
    steps (List.length models) (List.length places * List.length choices)

let () = match Sys.argv with
  | [|_;"ordinary";backend|] -> ordinary (backend = "Metal")
  | _ -> checked Sys.argv.(1) (Array.mem "--require-metal" Sys.argv)
