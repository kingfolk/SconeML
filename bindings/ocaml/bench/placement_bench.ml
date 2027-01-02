(* Observational time of checked plans whose devices are fixed for each kind of stage, or chosen by
   Verified.compile_automatic: the product with an energy beside it, and training steps whose state
   stays in the buffers. All plans of a program must return the same bits. *)
open Scone
module V = Verified
let now () = Unix.gettimeofday () *. 1000.
let median times = let times = Array.of_list times in Array.sort compare times; times.(Array.length times/2)
let random =
  let state = Random.State.make [|7|] in
  fun shape -> tensor_f32 ~shape (Array.init (Array.fold_left ( * ) 1 shape) (fun _ -> Random.State.float state 2. -. 1.))
let zeros shape = tensor_f32 ~shape (Array.make (Array.fold_left ( * ) 1 shape) 0.)

let example = [%verified fun x w y ->
  let product = matmul x w in
  let energy = sum (y * y) in
  product, energy]
let step = [%verified fun x target w b vw vb ->
  let error = matmul x w + b - target in
  let loss = sum (error * error) in
  let dw, db = grad loss (w, b) in
  let vw = 0.9 * vw - 0.01 * dw and vb = 0.9 * vb - 0.01 * db in
  loss, w + vw, b + vb, vw, vb]
let mixed = [%verified fun x target w b vw vb ->
  let product = matmul (to_f16 x) (to_f16 w) in
  let error = to_f32 product + b - target in
  let loss = sum (error * error) in
  let dw, db = grad loss (w, b) in
  let vw = 0.9 * vw - 0.01 * dw and vb = 0.9 * vb - 0.01 * db in
  loss, w + vw, b + vb, vw, vb]

(* The inputs that a run copies, and those of the state. *)
type program = { name : string; source : f32 V.source; inputs : (string * f32 tensor) array; state : (string * f32 tensor) array }
let branches m k n y = { name=Printf.sprintf "%dx%d times %dx%d beside %d" m k k n y;source=example;
  inputs=[|"x",random [|m;k|];"w",random [|k;n|];"y",random [|y|]|];state=[||] }
let training (m,k,n) =
  let inputs = [|"x",random [|m;k|];"target",random [|m;n|]|]
  and state = [|"w",zeros [|k;n|];"b",zeros [|n|];"vw",zeros [|k;n|];"vb",zeros [|n|]|] in
  List.map (fun (kind,source) -> { name=Printf.sprintf "%s step %dx%dx%d" kind m k n;source;inputs;state }) ["f32",step;"mixed",mixed]
(* The training steps of state_contracts.ml, and a larger one. *)
let programs = [branches 1024 1024 256 1000;branches 1024 1024 256 100_000] @
  List.concat_map training [4,2,1;13,5,3;40,33,2;64,784,10]

(* A function that makes one run, with its evidence. *)
let runner plan p =
  if p.state = [||] then (fun () -> V.execute_all_with_evidence plan p.inputs),ignore else
  let state = V.State.create plan ~next:(Array.mapi (fun i (name,_) -> name,i+1) p.state) p.state in
  (fun () -> V.State.step_with_evidence state p.inputs),(fun () -> V.State.close state)

(* What the events say: the bytes that the host copied into buffers or out of them, and those of all
   buffers, which exist until the end of the run. *)
let bytes evidence =
  let events = String.split_on_char ',' (List.nth evidence (if List.hd evidence = "steps" then 5 else 1)) in
  List.fold_left (fun (copied,space) event -> match String.split_on_char ':' event with
    | ("w" | "r") :: _ :: bytes :: _ -> copied + int_of_string bytes,space
    | "m" :: _ :: _ :: bytes :: _ -> copied,space + int_of_string bytes
    | _ -> copied,space) (0,0) events

let () =
  if Array.length Sys.argv < 2 || not (metal_available ()) then
    (prerr_endline "usage: placement_bench.exe CHECKER [SAMPLES], with a Metal device"; exit 1);
  let checker = Sys.argv.(1) in
  let samples = if Array.length Sys.argv > 2 then int_of_string Sys.argv.(2) else 41 in
  V.require_proofs ();
  let placements = [
    "automatic",(fun fuse reuse -> V.compile_automatic ~checker ?costs:None ~fuse ~reuse);
    "host",(fun fuse reuse -> V.compile_source ~checker ~map:Host ~reduce:Host ~fuse ~reuse);
    "gpu",(fun fuse reuse -> V.compile_source ~checker ~map:GPU ~reduce:GPU ~fuse ~reuse);
    "maps on gpu",(fun fuse reuse -> V.compile_source ~checker ~map:GPU ~reduce:Host ~fuse ~reuse);
    "sums on gpu",(fun fuse reuse -> V.compile_source ~checker ~map:Host ~reduce:GPU ~fuse ~reuse)] in
  let slower = ref [] in
  print_endline "program,fuse,reuse,placement,stages,gpu_stages,compile_ms,estimate_ms,run_ms,waits,copied_bytes,buffer_bytes";
  List.iter (fun p -> List.iter (fun (fuse,reuse) ->
    let signature = Array.map (fun (name,x) -> name,shape x) (Array.append p.inputs p.state) in
    let rows = List.map (fun (placement,compile) ->
      let compile () =
        let start = now () in
        let plan = compile fuse reuse F32 signature p.source in
        plan,now () -. start in
      (* The first plan of a process has to wait for a test of the GPU. *)
      let times = List.init 3 (fun _ -> let plan,time = compile () in V.close plan; time) in
      let plan,_ = compile () in
      placement,plan,median times,V.estimate plan /. 1000.,runner plan p,ref []) placements in
    (* The plans take turns, so changes of the device clock affect all of them. The first of two runs follows
       one of another plan and does not count. Slow plans would let the GPU rest, so they come after
       this. Large products would take seconds on the host and are not measured. *)
    let sample (_,_,_,_,(run,_),times) =
      ignore (run ());
      let start = now () in
      ignore (run ());
      times := now () -. start :: !times in
    let estimated from until = List.filter (fun (_,_,_,estimate,_,_) -> from <= estimate && estimate < until) rows in
    for i = -10 to samples - 1 do
      List.iter (fun (_,_,_,_,_,times as row) -> sample row; if i < 0 then times := []) (estimated 0. 10.)
    done;
    List.iter (fun row -> for _ = 1 to min samples 11 do sample row done) (estimated 10. 100.);
    let first = ref None in
    let rows = List.map (fun (placement,plan,compiled,estimate,(_,close),times) ->
      close ();
      let time = if !times = [] then infinity else median !times in
      let numbers = if !times = [] then "," else begin
        (* A block from the pool can be longer than necessary, so the pool is empty before each run.
           The second step of a state has the old state and the new one. *)
        let run,close = runner plan p in
        Device.trim_memory ();
        ignore (run ());
        Device.trim_memory ();
        let results,evidence = run () in
        close ();
        let results = Array.map bits results in
        if Option.value !first ~default:results <> results then failwith (p.name ^ ": the results differ");
        first := Some results;
        let copied,space = bytes evidence in
        Printf.sprintf "%d,%d" copied space
      end in
      let stages = V.stages plan in
      let on_gpu = Array.fold_left (fun n (s : V.stage) -> if s.device = GPU then n+1 else n) 0 stages in
      Printf.printf "%s,%b,%b,%s,%d,%d,%.1f,%.3f,%s,%d,%s\n%!" p.name fuse reuse placement (Array.length stages) on_gpu compiled
        estimate (if !times = [] then "" else Printf.sprintf "%.3f" time) (Array.length (V.waits plan)) numbers;
      let evidence = V.evidence plan in
      V.close plan;
      placement,time,evidence) rows in
    match rows with
    | [] -> ()
    | (_,time,plan) :: fixed ->
      let name,best,other = List.fold_left (fun (_,a,_ as x) (_,b,_ as y) -> if b < a then y else x) (List.hd fixed) fixed in
      if time > best && plan <> other then slower :=
        Printf.sprintf "%s, fuse %b, reuse %b: %.3f ms and not %.3f ms (%s)" p.name fuse reuse time best name :: !slower)
    [true,true;true,false;false,true;false,false]) programs;
  print_endline "The automatic placement is another plan than the fastest fixed one, and slower:";
  List.iter print_endline (List.rev !slower)
