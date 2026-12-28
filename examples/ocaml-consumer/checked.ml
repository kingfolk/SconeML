(* A layer of a network in a checked plan. The first argument is the checker, a built
   sconeml-proof, and the second a new file for the evidence of the run. Later,
   xargs -0 CHECKER < FILE checks it again. *)
open Scone
let () =
  let checker,file = match Sys.argv with
    | [|_;checker;file|] -> checker,file
    | _ -> prerr_endline "usage: checked CHECKER FILE"; exit 2 in
  let device = if metal_available () then Verified.GPU else Verified.Host in
  let x = tensor_f32 ~shape:[|2;3|] [|1.;2.;3.;4.;5.;6.|]
  and w = tensor_f32 ~shape:[|3;2|] [|0.5;0.;0.;0.5;1.;-1.|]
  and b = tensor_f32 ~shape:[|2|] [|0.25;-0.25|] in
  let plan = Verified.compile_source ~checker ~map:device ~reduce:device
    F32 [|"x",shape x; "w",shape w; "b",shape b|]
    [%verified fun x w b -> matmul x w + b] in
  let result,evidence = Fun.protect ~finally:(fun () -> Verified.close plan) (fun () ->
    Verified.execute_with_evidence plan [|"x",x; "w",w; "b",b|]) in
  if values_f32 result <> [|3.75;-2.25;8.25;-3.75|] then failwith "independent checked plan differs";
  Out_channel.with_open_bin file (fun out ->
    List.iter (fun argument -> output_string out argument; output_char out '\000') evidence);
  print_endline "Checked plan passed"
