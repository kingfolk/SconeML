open Scone
let require b message = if not b then failwith message
let rejects f = match f () with
  | _ -> failwith "invalid session request accepted"
  | exception (Error _ | Invalid_argument _) -> ()
let strict = Array.exists ((=) "--require-metal") Sys.argv
let computation = [%scone fun x w b -> let y = matmul x w+b in sum ~axis:1 (y+b)]
let prepare () = Kernel.compile F32 [|"x",[|2;3|];"w",[|3;4|];"b",[|4|]|] computation
let args value = [|
  "b",tensor_f32 ~shape:[|4|] [|1.;2.;3.;4.|];
  "x",tensor_f32 ~shape:[|2;3|] (Array.make 6 value);
  "w",tensor_f32 ~shape:[|3;4|] [|1.;2.;3.;4.;5.;6.;7.;8.;9.;10.;11.;12.|]|]
let zero_events (s : Session.run_statistics) =
  s.library_compilations=0L && s.pipeline_creations=0L && s.command_queue_creations=0L
let () =
  let identity = Kernel.compile F32 [|"a",[|4|]|] [%scone fun a -> a] in
  rejects (fun () -> Session.create ~backend:CPU identity);
  rejects (fun () -> Session.create ~backend:Metal identity);
  let session = Session.create identity in
  close_program identity;
  let created = Session.compilation_statistics session in
  require (created.pipeline_creations=0L && created.command_queue_creations=0L) "host-only creation";
  let special = [|1l;Int32.min_int;0x7fc12345l;0xff800000l|] in
  let result,stats = Session.run_with_statistics session [|"a",tensor_bits F32 ~shape:[|4|] special|] in
  require (bits result=special && zero_events stats && stats.buffer_allocations=0L) "host-only bits/resources";
  Session.close session;Session.close session;
  rejects (fun () -> Session.compilation_statistics session);
  rejects (fun () -> Session.run session [||]);
  Gc.full_major ();Gc.compact ();
  require (bits result=special) "result outlives session";
  let p = prepare () in
  let available = metal_available () in
  require (not strict || available) "actual session Metal required";
  if available then begin
    (* The process shares the queue that its first session creates. *)
    let queues = ref 1L in
    List.iter (fun backend -> List.iter (fun kernel ->
      let owner = Session.create ~backend ~kernel p in
      let initial = Session.compilation_statistics owner in
      (* Resident runs four stages, two of them with the same kernel. The sum of an
         optimized program computes both additions itself. *)
      let stages,count = if backend=Resident then 4L,3L else 2L,2L in
      require (initial.library_compilations=count && initial.pipeline_creations=count && initial.command_queue_creations= !queues) "compiled stage counts";
      queues := 0L;
      let saved = ref None in
      for i=0 to 39 do
        let result,stats = Session.run_with_statistics owner (args (float_of_int i)) in
        require (values_f32 result=Array.make 2 (float_of_int (78*i+20))) "independent changed input result";
        require (zero_events stats) "warm OCaml execution must not compile";
        require ((stats.buffer_allocations>0L)=(i=0) && stats.retained_buffer_bytes>0L &&
          stats.uploaded_bytes=88L && stats.readback_bytes=8L && stats.dispatches=stages && stats.command_buffers=1L) "retained buffer and command accounting";
        if i=0 then saved:=Some result
      done;
      rejects (fun () -> Session.run owner [||]);
      require (values_f32 (Session.run owner (args 1.))=[|98.;98.|]) "valid run after rejection";
      require ((Session.compilation_statistics owner).pipeline_creations=count) "creation snapshot remains stable";
      Session.close owner;
      require (values_f32 (Option.get !saved)=[|20.;20.|]) "owning outputs after close") [Baseline;Tiled16;Blocked;Auto]) [Resident;Optimized];
    let unfused = Session.create ~backend:Optimized ~fuse_maps:false ~reuse_temporaries:false p in
    require ((Session.compilation_statistics unfused).pipeline_creations=3L) "optimization policy fixed at creation";
    Session.close unfused;
    let independent = Session.create p in
    close_program p;
    Gc.full_major ();Gc.compact ();
    require (values_f32 (Session.run independent (args 2.))=[|176.;176.|]) "session survives program close and GC";
    Array.init 4 (fun _ -> Domain.spawn (fun () ->
      for _=1 to 10 do
        let result,stats=Session.run_with_statistics independent (args 2.) in
        require (values_f32 result=[|176.;176.|] && zero_events stats) "cross-domain retained execution"
      done)) |> Array.iter Domain.join;
    Array.init 4 (fun _ -> Domain.spawn (fun () -> Session.close independent)) |> Array.iter Domain.join;
    rejects (fun () -> Session.run independent (args 0.));
    for i=0 to 5 do
      let p=Kernel.compile I32 [|"a",[|3|]|] [%scone fun a -> sum (a+1)] in
      let s=Session.create p in close_program p;
      let result=Session.run s [|"a",tensor_i32 ~shape:[|3|] [|1l;2l;3l|]|] in
      require (bits result=[|9l|]) "i32 session";
      if i mod 2=0 then Session.close s
    done;
    Gc.full_major ();Gc.compact ()
  end else begin
    rejects (fun () -> Session.create p);
    close_program p
  end;
  print_endline (if available then "OCaml sessions: 160 zero-compilation repeats, domain/GC ownership and recovery passed"
    else "OCaml session host identities and no-device contracts passed; SKIP real Metal")
