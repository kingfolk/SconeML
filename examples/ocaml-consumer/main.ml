open Scone
let kernel = [%scone fun a -> sum (a+1)]
let input value = [|"a",tensor_i32 ~shape:[|3|] [|value;2l;3l|]|]
let () =
  let strict = Array.exists ((=) "--require-metal") Sys.argv in
  let backend = if strict then Resident else CPU in
  let program = Kernel.compile I32 [|"a",[|3|]|] kernel in
  Fun.protect ~finally:(fun () -> close_program program) (fun () ->
    let result = execute ~backend program (input 1l) in
    if shape result <> [||] || bits result <> [|9l|] then failwith "independent OCaml result differs";
    if strict then begin
      let session = Session.create program in
      Fun.protect ~finally:(fun () -> Session.close session) (fun () ->
        let first,stats = Session.run_with_statistics session (input 1l) in
        let second = Session.run session (input 4l) in
        if bits first <> [|9l|] || bits second <> [|12l|] || stats.pipeline_creations <> 0L then
          failwith "independent reusable session differs")
    end);
  let program = Kernel.compile I32 [|"a",[|3|]|] [%scone fun a -> a] in
  let session = Session.create program in close_program program;
  let result,stats = Fun.protect ~finally:(fun () -> Session.close session)
    (fun () -> Session.run_with_statistics session (input 1l)) in
  if bits result <> [|1l;2l;3l|] || stats.pipeline_creations <> 0L then
    failwith "independent host-only session differs";
  print_endline "Installed OCaml library/PPX/session consumer passed"
