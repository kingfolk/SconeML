(* What f16 operands do to the time of a matmul, on device tensors. The weights of
   256x1024x4096 and beyond exceed the caches of an M1 as f32. The variants
   take turns in random order, one batch of launches at a time, so that other
   programs on the machine disturb all of them alike. *)
open Scone
let now () = Unix.gettimeofday () *. 1000.
let median values = let v = Array.copy values in Array.sort compare v; v.(Array.length v / 2)
let () =
  Random.init 7;
  if not (metal_available ()) then (prerr_endline "requires a Metal device"; exit 1);
  let samples = if Array.length Sys.argv > 1 then int_of_string Sys.argv.(1) else 21 in
  print_endline "rows,inner,columns,kernel,operands,launches,samples,ms_per_matmul,ratio_to_f32";
  List.iter (fun (m,k,n) ->
    let values shape = Array.init (Array.fold_left ( * ) 1 shape) (fun _ -> Random.float 4. -. 2.) in
    let a = values [|m;k|] and b = values [|k;n|] in
    let shapes = [|"a",[|m;k|];"b",[|k;n|]|] in
    let single shape x = Device.any (Device.of_tensor (tensor_f32 ~shape x))
    and half shape x = Device.any (Device.of_tensor (tensor_f16 ~shape x)) in
    let launches = max 2 (min 64 (100_000_000 / (m*k*n))) in
    List.iter (fun (kernel_name,kernel) ->
      let variant name program left right dtype =
        let session = Session.create ~backend:Optimized ~kernel program in
        name, session, [|"a",left;"b",right|], [|dtype ~shape:[|m;n|]|], Array.make samples 0. in
      let f32 ~shape = Device.any (Device.create F32 ~shape)
      and f16 ~shape = Device.any (Device.create F16 ~shape) in
      let variants = [|
        variant "f32 x f32 -> f32" (Kernel.compile_any F32 shapes [%scone fun a b -> matmul a b])
          (single [|m;k|] a) (single [|k;n|] b) f32;
        variant "f32 x f16 -> f32"
          (Kernel.compile_any F32 shapes [%scone fun a (b : f16) -> matmul a (to_f32 b)])
          (single [|m;k|] a) (half [|k;n|] b) f32;
        variant "f16 x f16 -> f16" (Kernel.compile_any F16 shapes [%scone fun a b -> matmul a b])
          (half [|m;k|] a) (half [|k;n|] b) f16|] in
      for sample = -1 to samples - 1 do
        let order = Array.init 3 (fun i -> Random.bits (), i) in
        Array.sort compare order;
        Array.iter (fun (_,i) ->
          let _,session,inputs,into,times = variants.(i) in
          let start = now () in
          for _ = 1 to launches do ignore (Session.launch_all ~into session inputs) done;
          Device.synchronize ();
          if sample >= 0 then times.(sample) <- (now () -. start) /. float_of_int launches) order
      done;
      let _,_,_,_,base = variants.(0) in
      Array.iter (fun (name,session,_,_,times) ->
        Printf.printf "%d,%d,%d,%s,%s,%d,%d,%.4f,%.3f\n%!" m k n kernel_name name launches samples
          (median times) (median (Array.map2 ( /. ) times base));
        Session.close session) variants) ["auto",Auto;"fast",Fast])
    [64,64,64; 256,256,256; 512,512,512; 1024,1024,1024; 64,768,3072; 256,1024,4096;
     512,2048,4096; 1,768,3072; 1,768,50257]
