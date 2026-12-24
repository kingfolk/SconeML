(* Observational latency of the Transformer example: reading a text of 64 tokens
   and greedy generation of 128 more, on the device throughout; no timing gate. *)
open Scone
open Transformer
let now () = Unix.gettimeofday () *. 1000.
let median samples f =
  let times = Array.init samples (fun _ -> let start = now () in f (); now () -. start) in
  Array.sort compare times;
  times.(samples / 2)
let () =
  if not (metal_available ()) then (prerr_endline "requires a Metal device"; exit 1);
  let samples = if Array.length Sys.argv > 1 then int_of_string Sys.argv.(1) else 9 in
  let config = { vocabulary = 4096; capacity = 256; width = 256; heads = 8; depth = 4 } in
  let weights = random config 1 in
  let prompt = Array.init 64 (fun i -> i * 61 mod config.vocabulary) in
  let count = 128 in
  print_endline "backend,kernel,compile_ms,read_64_ms,ms_per_token";
  List.iter (fun (name,backend,kernel) ->
    let start = now () in
    let model = load ~backend ~kernel config weights in
    ignore (model.first (Array.length prompt));
    let compiled = now () -. start in
    let run count () = ignore (text (generate model ~count prompt) ~length:1) in
    run count ();
    let read = median samples (run 1) in
    let all = median samples (run (count+1)) in
    Printf.printf "%s,%.1f,%.3f,%.4f\n%!" name compiled read ((all -. read) /. float count))
    ["resident,auto",Resident,Auto;"optimized,auto",Optimized,Auto;"optimized,fast",Optimized,Fast]
