(* Observational latency of 32 dependent program calls on host tensors, with an
   upload and a readback each, and on device tensors; no timing gate. Both end
   with the result in host memory, and the results are equal. *)
open Scone
let now () = Unix.gettimeofday () *. 1000.
let steps = 32
let measure samples name f =
  let expected = f () in
  let times = Array.init samples (fun _ ->
    let start = now () in
    let result = f () in
    let elapsed = now () -. start in
    if bits result <> bits expected then failwith "result changed";
    elapsed) in
  Array.sort compare times;
  Printf.printf "%s,%d,%.4f\n%!" name samples times.(samples / 2);
  bits expected
let random shape = tensor_f32 ~shape (Array.init (Array.fold_left ( * ) 1 shape)
  (fun _ -> Random.float 0.02 -. 0.01))
let bench samples name n body =
  let shape = [|n;n|] in
  let program = Kernel.compile F32 [|"x",shape;"w",shape|] body in
  let session = Session.create ~backend:Optimized ~kernel:Auto program in
  let x = random shape and w = random shape in
  let host = measure samples (name ^ "_host") (fun () ->
    let x = ref x in
    for _ = 1 to steps do x := Session.run session [|"x", !x;"w",w|] done;
    !x) in
  let w = Device.of_tensor w in
  let a = Device.create F32 ~shape and b = Device.create F32 ~shape in
  let device = measure samples (name ^ "_device") (fun () ->
    let start = Device.of_tensor x in
    let last = ref (Session.launch ~into:a session [|"x",start;"w",w|]) in
    Device.close start;
    for _ = 2 to steps do
      let into = if !last == a then b else a in
      last := Session.launch ~into session [|"x", !last;"w",w|]
    done;
    Device.to_tensor !last) in
  if host <> device then failwith (name ^ ": device result differs");
  Session.close session; close_program program
let () =
  Random.init 7;
  if not (metal_available ()) then (prerr_endline "requires a Metal device"; exit 1);
  let samples = if Array.length Sys.argv > 1 then int_of_string Sys.argv.(1) else 21 in
  print_endline "workload,samples,total_ms";
  bench samples "add_16" 16 [%scone fun x w -> x + w];
  bench samples "add_1m" 1024 [%scone fun x w -> x + w];
  bench samples "tanh_layer_128" 128 [%scone fun x w -> tanh (matmul x w) + x];
  bench samples "tanh_layer_512" 512 [%scone fun x w -> tanh (matmul x w) + x]
