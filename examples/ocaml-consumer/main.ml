open Scone
let kernel = [%scone fun a -> sum (a+1)]
let () =
  let backend = if Array.exists ((=) "--require-metal") Sys.argv then Resident else CPU in
  let program = Kernel.compile I32 [|"a",[|3|]|] kernel in
  Fun.protect ~finally:(fun () -> close_program program) (fun () ->
    let result = execute ~backend program [|"a",tensor_i32 ~shape:[|3|] [|1l;2l;3l|]|] in
    if shape result <> [||] || bits result <> [|9l|] then failwith "independent OCaml result differs";
    print_endline "Installed OCaml library/PPX consumer: sum(a+1) = 9")
