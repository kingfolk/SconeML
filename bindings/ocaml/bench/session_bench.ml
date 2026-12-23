(* Observational end-to-end OCaml session latency; no timing gate. *)
open Scone
let now () = Unix.gettimeofday () *. 1000.
let median values =
  let v = Array.copy values in
  Array.sort compare v; v.(Array.length v / 2)
let random shape =
  tensor_f32 ~shape (Array.init (Array.fold_left ( * ) 1 shape)
    (fun _ -> Random.float 4. -. 2.))
let bench samples name inputs body =
  let signature = Array.map (fun (n, shape) -> n, shape) inputs in
  let builder = create F32 signature in
  let program = finish (body (Array.mapi (fun i _ -> input builder i) inputs)) in
  let session = Session.create ~backend:Optimized program in
  let args = Array.map (fun (n, shape) -> n, random shape) inputs in
  let expected = bits (Session.run session args) in
  let times = Array.init samples (fun _ ->
    let start = now () in
    let result = Session.run session args in
    let elapsed = now () -. start in
    if bits result <> expected then failwith "session result changed";
    elapsed) in
  Printf.printf "%s,%d,%.4f\n%!" name samples (median times);
  Session.close session; close_program program; close_builder builder
let () =
  Random.init 7;
  if not (metal_available ()) then (prerr_endline "requires a Metal device"; exit 1);
  let samples = if Array.length Sys.argv > 1 then int_of_string Sys.argv.(1) else 21 in
  print_endline "workload,samples,total_ms";
  let bench = bench samples in
  bench "matmul_64" [|"a",[|64;64|];"b",[|64;64|]|] (fun v -> matmul v.(0) v.(1));
  bench "matmul_512" [|"a",[|512;512|];"b",[|512;512|]|] (fun v -> matmul v.(0) v.(1));
  bench "matmul_1024" [|"a",[|1024;1024|];"b",[|1024;1024|]|] (fun v -> matmul v.(0) v.(1));
  bench "map_add_1m" [|"a",[|1024;1024|];"b",[|1024;1024|]|] (fun v -> add v.(0) v.(1));
  bench "sum_1m" [|"a",[|1024;1024|]|] (fun v -> sum v.(0));
  bench "tiny" [|"x",[|2;3|];"w",[|3;4|]|] (fun v -> sum (matmul v.(0) v.(1)))
