(* The digits example: a trained network has the bits of the ordinary program in a
   checked plan, and reads new images. Arguments: the checker, --require-metal. *)
open Scone
let require b message = if not b then failwith message
let checker = Sys.argv.(1) and metal = Array.mem "--require-metal" Sys.argv

let () =
  let random = Random.State.make [|1|] in
  let weights = Digits.train ~backend:(if metal then Optimized else CPU) ~steps:600 ~batch:128 random in
  let count = 1000 in
  let x,digits = Digits.images random count in
  let inputs = Array.append [|"x",x|] (Array.map2 (fun name w -> name,w) Digits.names weights) in
  let program = Kernel.compile F32 (Array.map (fun (name,x) -> name,shape x) inputs)
    [%scone fun x v c w b -> matmul (max (matmul x v + c) 0) w + b] in
  let expected = bits (execute program inputs) in
  close_program program;
  let right = ref 0 in
  List.iter (fun device ->
    let plan = Digits.compile ~checker ~map:device ~reduce:device ~batch:count () in
    let scores = Fun.protect ~finally:(fun () -> Verified.close plan) (fun () -> Digits.scores plan weights x) in
    require (bits scores = expected) "the scores differ from those of the ordinary program";
    right := 0;
    Array.iteri (fun i digit -> if digit = digits.(i) then incr right) (Digits.read scores))
    (if metal then Verified.[Host;GPU] else Verified.[Host]);
  require (!right >= 940) (Printf.sprintf "only %d of %d digits are right" !right count);
  Printf.printf "Digits: %d of %d are right in checked plans\n" !right count
