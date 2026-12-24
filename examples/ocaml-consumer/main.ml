open Scone
let kernel = [%scone fun a -> sum (a+1)]
let%kernel double (x : i32 output) = x.(global_id.x) <- 2l * x.(global_id.x)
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
  let double = Compute.compile ~backend:(if strict then Metal else CPU) ~group:(3,1,1) double in
  let values = Compute.Buffer.of_array Compute.I32 [|1l;2l;3l|] in
  Compute.launch double ~groups:(1,1,1) values;
  if Compute.Buffer.to_array Compute.I32 values <> [|2l;4l;6l|] then
    failwith "independent compute kernel differs";
  if strict then begin
    let program = Kernel.compile I32 [|"a",[|3|]|] [%scone fun a -> a * a + 1] in
    let session = Session.create program in close_program program;
    let result = Session.launch session [|"a",Device.of_buffer ~shape:[|3|] values|] in
    Compute.launch double ~groups:(1,1,1) (Device.buffer result);
    if bits (Device.to_tensor result) <> [|10l;34l;74l|] then
      failwith "independent device tensors differ"
  end;
  let path = Filename.temp_file "sconeml" ".safetensors" in
  Fun.protect ~finally:(fun () -> Sys.remove path) (fun () ->
    Safetensors.write path ["a",any_tensor (tensor_i32 ~shape:[|2|] [|7l;-1l|])];
    if bits (Safetensors.tensor I32 (Safetensors.read path) "a") <> [|7l;-1l|] then
      failwith "independent model file differs");
  print_endline "Installed OCaml library/PPX/session consumer passed"
