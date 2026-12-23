(* Scone.Tune over let%kernel variants, and measured sessions. *)
open Scone
module C = Compute
module B = Compute.Buffer
let require b message = if not b then failwith message
let rejects f = match f () with
  | _ -> failwith "invalid tuning request accepted"
  | exception (Error _ | Invalid_argument _) -> ()
let strict = Array.exists ((=) "--require-metal") Sys.argv

(* The group size and the number of additions of each thread are compile-time. *)
let%kernel add_all ~stride (y : u32 output) =
  let first = global_id.x * [%comptime stride] in
  (for%comptime i = 0 to stride - 1 do
    y.(first + [%comptime i]) <- y.(first + [%comptime i]) + 1
  done)

let kernels backend =
  let n = 4096 in
  let y = B.create C.U32 n in
  let candidates = List.map (fun stride ->
    Printf.sprintf "stride %d" stride,
    (n / stride, C.compile ~backend ~group:(4,1,1) (add_all ~stride))) [1;4;16] in
  let launches = ref 0 in
  let launch (threads, kernel) =
    incr launches;
    C.launch kernel ~groups:(C.groups_for kernel ~threads:(threads,1,1)) y in
  let key = Printf.sprintf "add_all %d %b" n (backend = Metal) in
  let best = Tune.fastest ~key candidates ~launch in
  require (List.exists (fun (_, c) -> c == best) candidates) "one of the candidates";
  require (!launches >= 3 && B.to_array C.U32 y = Array.make n !launches) "every launch ran";
  let measured = !launches in
  require (Tune.fastest ~key candidates ~launch == best && !launches = measured) "remembered choice";
  List.iter (fun (_, (_, kernel)) -> C.close kernel) candidates

let sessions () =
  let program = Kernel.compile F32 [|"a",[|48;17|];"b",[|17;5|]|] [%scone fun a b -> matmul a b + 1.] in
  let operand rows columns = tensor_f32 ~shape:[|rows;columns|]
    (Array.init (rows*columns) (fun i -> float_of_int (i * 7919 mod 1000 - 500) /. 16.)) in
  let inputs = [|"a",operand 48 17;"b",operand 17 5|] in
  let expected = bits (execute ~backend:CPU program inputs) in
  let compiled = List.map (fun backend ->
    let session = Session.create ~backend ~kernel:Measured program in
    require (bits (Session.run session inputs) = expected) "measured session result";
    let count = (Session.compilation_statistics session).pipeline_creations in
    Session.close session;
    count) [Resident;Resident] in
  require (match compiled with [first;second] -> first > 2L && second = 2L | _ -> false)
    "one measurement for a shape";
  rejects (fun () -> execute ~backend:Resident ~kernel:Measured program inputs);
  close_program program

let fast () =
  (* Small integers involve no rounding, so any order of terms gives equal bits. *)
  let operand rows columns = tensor_f32 ~shape:[|rows;columns|]
    (Array.init (rows*columns) (fun i -> float_of_int (i * 7919 mod 33 - 16))) in
  let program = Kernel.compile F32 [|"a",[|70;45|];"b",[|45;50|]|] [%scone fun a b -> matmul a b + 1] in
  let inputs = [|"a",operand 70 45;"b",operand 45 50|] in
  let expected = bits (execute ~backend:CPU program inputs) in
  List.iter (fun backend ->
    require (bits (execute ~backend ~kernel:Fast program inputs) = expected) "fast result")
    [CPU;Metal;Resident;Optimized];
  let session = Session.create ~backend:Optimized ~kernel:Fast program in
  require (bits (Session.run session inputs) = expected) "fast session";
  Session.close session;
  close_program program;
  let integers = Kernel.compile I32 [|"a",[|3|]|] [%scone fun a -> a * 2] in
  let session = Session.create ~backend:Optimized ~kernel:Fast integers in
  require (bits (Session.run session [|"a",tensor_i32 ~shape:[|3|] [|1l;2l;3l|]|]) = [|2l;4l;6l|])
    "fast is valid for i32";
  Session.close session;
  close_program integers

let files () =
  let path = Filename.temp_file "sconeml" ".tuning" in
  Sys.remove path;
  require (not (Tune.load path)) "missing file";
  Tune.save path;
  let text = In_channel.with_open_bin path In_channel.input_all in
  require (Tune.load path) "saved file";
  Out_channel.with_open_bin path (fun out ->
    String.split_on_char '\n' text |> List.iter (fun line -> match String.split_on_char '\t' line with
      | [device;"files";_] -> Printf.fprintf out "%s\tfiles\tb\n" device
      | _ -> if line <> "" then Printf.fprintf out "%s\n" line));
  require (Tune.load path) "edited file";
  require (Tune.fastest ~key:"files" ["a",1;"b",2] ~launch:(fun _ -> failwith "measured again") = 2) "loaded choice";
  Out_channel.with_open_bin path (fun out -> output_string out "something else");
  rejects (fun () -> Tune.load path);
  Sys.remove path;
  rejects (fun () -> Tune.save (Filename.concat path "missing"))

let () =
  let available = metal_available () in
  require (not strict || available) "actual tuning required";
  kernels CPU;
  if available then (kernels Metal; sessions (); fast ());
  (* Host time decides without device work; the first wins a tie. *)
  let choice = Tune.fastest ~key:"files" ["a",0.004;"b",0.] ~launch:Thread.delay in
  require (choice = 0.) "fastest host candidate";
  files ();
  rejects (fun () -> Tune.fastest ~key:"empty" [] ~launch:ignore);
  rejects (fun () -> Tune.fastest ~key:"" ["a",()] ~launch:ignore);
  rejects (fun () -> Tune.fastest ~key:"twice" ["a",();"a",()] ~launch:ignore);
  (match Tune.fastest ~key:"raise" ["a",();"b",()] ~launch:(fun () -> raise Exit) with
   | () -> failwith "exception lost" | exception Exit -> ());
  print_endline (if available then "OCaml tuning: kernels, measured and fast sessions, files and rejections passed"
    else "OCaml tuning: host contracts passed; SKIP real Metal")
