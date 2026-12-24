(* Observational time of one update of the training example: loss, gradients and
   Adam for 8 texts of 64 tokens, on the device throughout; no timing gate. *)
open Scone
open Transformer
let now () = Unix.gettimeofday () *. 1000.
let () =
  if not (metal_available ()) then (prerr_endline "requires a Metal device"; exit 1);
  let samples = if Array.length Sys.argv > 1 then int_of_string Sys.argv.(1) else 9 in
  let config = { vocabulary = 4096; capacity = 64; width = 256; heads = 8; depth = 4 } in
  let batch = 8 and length = 64 and updates = 5 in
  let weights = random config 1 in
  let tokens seed =
    let state = Random.State.make [|seed|] in
    tensor_f32 ~shape:[|batch;length|]
      (Array.init (batch * length) (fun _ -> float (Random.State.int state config.vocabulary))) in
  let inputs = tokens 1 and targets = tokens 2 in
  print_endline "backend,kernel,compile_ms,ms_per_update";
  List.iter (fun (name,backend,kernel) ->
    let start = now () in
    let training = Training.start ~backend ~kernel config ~batch ~length ~rate:0.001 weights in
    let compiled = now () -. start in
    let run () =
      for _ = 1 to updates do Training.update training ~inputs ~targets done;
      ignore (Training.last_loss training) in
    run ();
    let times = Array.init samples (fun _ -> let start = now () in run (); (now () -. start) /. float updates) in
    Array.sort compare times;
    Printf.printf "%s,%.1f,%.2f\n%!" name compiled times.(samples / 2))
    ["resident,auto",Resident,Auto;"optimized,auto",Optimized,Auto;"optimized,fast",Optimized,Fast]
