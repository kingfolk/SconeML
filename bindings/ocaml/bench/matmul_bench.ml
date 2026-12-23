(* Observational time per matmul of the kernel policies, on device tensors: many
   launches and one wait, so the kernels and not the submissions dominate. *)
open Scone
let now () = Unix.gettimeofday () *. 1000.
let random shape = tensor_f32 ~shape (Array.init (Array.fold_left ( * ) 1 shape)
  (fun _ -> Random.float 4. -. 2.))
let () =
  Random.init 7;
  if not (metal_available ()) then (prerr_endline "requires a Metal device"; exit 1);
  let samples = if Array.length Sys.argv > 1 then int_of_string Sys.argv.(1) else 11 in
  print_endline "rows,inner,columns,kernel,launches,samples,ms_per_matmul,create_ms";
  List.iter (fun (m,k,n) ->
    let program = Kernel.compile F32 [|"a",[|m;k|];"b",[|k;n|]|] [%scone fun a b -> matmul a b] in
    let a = Device.of_tensor (random [|m;k|]) and b = Device.of_tensor (random [|k;n|]) in
    let launches = max 2 (min 64 (100_000_000 / (m*k*n))) in
    let policies = List.map (fun (name,kernel) ->
      let start = now () in
      let session = Session.create ~backend:Optimized ~kernel program in
      let created = now () -. start in
      let result = Device.create F32 ~shape:[|m;n|] in
      name, session, result, created, Array.make samples 0.)
      ["blocked",Blocked;"auto",Auto;"measured",Measured;"fast",Fast] in
    (* Policies take turns, so changes of the device clock affect all of them. *)
    for sample = -1 to samples - 1 do
      List.iter (fun (_,session,result,_,times) ->
        let start = now () in
        for _ = 1 to launches do ignore (Session.launch ~into:result session [|"a",a;"b",b|]) done;
        Device.synchronize ();
        if sample >= 0 then times.(sample) <- (now () -. start) /. float_of_int launches) policies
    done;
    let expected = ref None in
    List.iter (fun (name,session,result,created,times) ->
      let result = Device.to_tensor result in
      let first = Option.value ~default:result !expected in
      expected := Some first;
      (* Terms have magnitudes up to 4. *)
      let close x y = Float.abs (x -. y) <= 8. *. float_of_int (k+1) *. float_of_int k *. 0x1p-24 in
      if not (if name = "fast" then Array.for_all2 close (values_f32 first) (values_f32 result)
              else bits first = bits result) then failwith (name ^ ": result differs");
      Array.sort compare times;
      Printf.printf "%d,%d,%d,%s,%d,%d,%.4f,%.1f\n%!" m k n name launches samples times.(samples / 2) created;
      Session.close session) policies;
    close_program program)
    [32,32,32; 64,64,64; 128,128,128; 256,256,256; 512,512,512; 1024,1024,1024;
     10,784,128; 1,1024,1024; 1024,1024,1; 64,1024,64; 1024,64,1024]
