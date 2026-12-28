(* Observational time of whole runs of the layer matmul x w + b on tensors of
   OCaml: an ordinary session, and checked plans on the GPU and on the host. *)
open Scone
let now () = Unix.gettimeofday () *. 1000.
let () =
  if Array.length Sys.argv < 2 || not (metal_available ()) then
    (prerr_endline "usage: verified_bench.exe CHECKER [SAMPLES], with a Metal device"; exit 1);
  let checker = Sys.argv.(1) in
  let samples = if Array.length Sys.argv > 2 then int_of_string Sys.argv.(2) else 41 in
  let state = Random.State.make [|7|] in
  let random shape = tensor_f32 ~shape (Array.init (Array.fold_left ( * ) 1 shape)
    (fun _ -> Random.State.float state 2. -. 1.)) in
  print_endline "rows,inner,columns,samples,session_ms,gpu_ms,host_ms,gpu_compile_ms";
  List.iter (fun (m,k,n) ->
    let inputs = [|"x",random [|m;k|];"w",random [|k;n|];"b",random [|n|]|] in
    let signature = Array.map (fun (name,x) -> name,shape x) inputs in
    let program = Kernel.compile F32 signature [%scone fun x w b -> matmul x w + b] in
    let session = Session.create program in
    let start = now () in
    let compile device = Verified.compile_source ~checker ~map:device ~reduce:device F32 signature
      [%verified fun x w b -> matmul x w + b] in
    let plan = compile GPU in
    let compiled = now () -. start in
    let host = compile Host in
    let ordinary = Array.make samples 0. and checked = Array.make samples 0. in
    (* The host is slow and computes one element after another. *)
    let slow = Array.make (if m*k*n > 20_000_000 then 0 else min samples 5) 0. in
    let timed times sample f =
      let start = now () in
      let result = f () in
      if sample >= 0 then times.(sample) <- now () -. start;
      bits result in
    (* They take turns, so changes of the device clock affect both. *)
    for sample = -1 to samples - 1 do
      if timed ordinary sample (fun () -> Session.run session inputs)
        <> timed checked sample (fun () -> Verified.execute plan inputs) then failwith "the results differ"
    done;
    Array.iteri (fun sample _ -> ignore (timed slow sample (fun () -> Verified.execute host inputs))) slow;
    let median times = Array.sort compare times;
      if times = [||] then "" else Printf.sprintf "%.2f" times.(Array.length times/2) in
    Printf.printf "%d,%d,%d,%d,%s,%s,%s,%.1f\n%!" m k n samples (median ordinary) (median checked)
      (median slow) compiled;
    Verified.close plan; Verified.close host; Session.close session; close_program program)
    [1,1,1; 1,784,10; 64,784,10; 256,256,256; 784,784,100; 1024,1024,1024]
