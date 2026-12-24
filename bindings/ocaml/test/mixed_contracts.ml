(* Programs of several types from OCaml: the PPX, tensors, sessions and device
   memory, and the errors for tensors of the wrong type. *)
open Scone
let require message ok = if not ok then failwith message
let rejects message f =
  match f () with
  | exception (Invalid_argument _ | Error _) -> ()
  | _ -> failwith ("accepted: " ^ message)

(* Rows of f16 weights chosen by i32 tokens, times f32 activations. *)
let lookup = [%scone fun (tokens : i32) (table : f16) x scale ->
  let rows = gather ~axis:0 table tokens in
  let y = to_f32 rows * x * scale + 0.5 in
  sum y ~axis:1, to_f16 y, tokens + 1l, rows * 2.0h, to_i32 y]
let shapes = [|"tokens",[|3|];"table",[|4;2|];"x",[|2|];"scale",[||]|]
let inputs = [|
  "tokens",any_tensor (tensor_i32 ~shape:[|3|] [|2l;0l;9l|]);
  "table",any_tensor (tensor_f16 ~shape:[|4;2|] [|1.;2.;3.;4.;5.;6.;7.;0x1p-24|]);
  "x",any_tensor (tensor_f32 ~shape:[|2|] [|10.;0.25|]);
  "scale",any_tensor (tensor_f32 ~shape:[||] [|3.|])|]
let check where results =
  match results with
  | [|sums;halves;next;doubled;integers|] ->
    let y = [|150.5;5.;30.5;2.;210.5;0.5|] in
    require (where ^ " f32") (values_f32 (typed_tensor F32 sums) = [|155.5;32.5;211.|]);
    require (where ^ " f16") (values_f16 (typed_tensor F16 halves) = y);
    require (where ^ " i32") (bits next = [|3l;1l;10l|] && dtype next = Dtype I32);
    require (where ^ " f16 arithmetic")
      (values_f16 (typed_tensor F16 doubled) = [|10.;12.;2.;4.;14.;0x1p-23|]);
    require (where ^ " truncation") (bits integers = [|150l;5l;30l;2l;210l;0l|])
  | _ -> failwith "result count"

let programs metal =
  let p = Kernel.compile_any F32 shapes lookup in
  let backends = if metal then [CPU;Metal;Resident;Optimized] else [CPU] in
  List.iter (fun backend -> check "program" (execute_all ~backend p inputs)) backends;
  let wrong = Array.map (function
    | "tokens",_ -> "tokens",any_tensor (tensor_f32 ~shape:[|3|] [|2.;0.;9.|])
    | other -> other) inputs in
  rejects "f32 tokens" (fun () -> execute_all p wrong);
  rejects "wrong result type" (fun () -> typed_tensor F32 (execute_all p inputs).(2));
  rejects "one type" (fun () -> Kernel.compile F32 shapes lookup);
  if metal then begin
    let session = Session.create ~backend:Optimized p in
    check "session" (Session.run_all session inputs);
    let on_device = Array.map (fun (name,t) -> name,Device.of_tensor t) inputs in
    let results = Session.launch_all session on_device in
    check "device" (Array.map Device.to_tensor results);
    let halves = Device.typed F16 results.(1) in
    require "f16 memory in a kernel"
      (Compute.Buffer.length (Device.buffer halves) = 6
       && Compute.Buffer.to_array Compute.F16 (Device.buffer halves) = [|150.5;5.;30.5;2.;210.5;0.5|]);
    rejects "device tensor type" (fun () -> Device.typed F32 results.(1));
    rejects "device token type" (fun () -> Session.launch_all session
      (Array.map (function
        | "tokens",_ -> "tokens",Device.any (Device.create F32 ~shape:[|3|])
        | other -> other) on_device));
    rejects "result types" (fun () ->
      Session.launch_all ~into:(Array.map (fun shape -> Device.any (Device.create F32 ~shape))
        (Session.result_shapes session)) session on_device);
    Session.close session
  end

(* A whole program in f16, and training f16 weights with f32 gradients. *)
let halves metal =
  let backends = if metal then [CPU;Metal;Resident;Optimized] else [CPU] in
  let a = tensor_f16 ~shape:[|2;2|] [|1.;2.;3.;4.|] in
  let p = Kernel.compile F16 [|"a",[|2;2|]|]
    [%scone fun a -> matmul a a + exp (a * 0.0h) - 1.0h, sum (a / 4.0h)] in
  List.iter (fun backend ->
    match execute_all ~backend p [|"a",a|] with
    | [|product;total|] ->
      require "f16 program" (values_f16 product = [|7.;10.;15.;22.|] && values_f16 total = [|2.5|])
    | _ -> failwith "result count") backends;
  let step = Kernel.compile_any F32 [|"w",[|2;1|];"x",[|1;2|]|]
    [%scone fun (w : f16) x ->
      let error = matmul x (to_f32 w) - 1.0 in
      let gradient = grad (sum (error * error)) w in
      w - 0.25h * gradient] in
  List.iter (fun backend ->
    let w = (execute_all ~backend step
      [|"w",any_tensor (tensor_f16 ~shape:[|2;1|] [|1.;1.|]);
        "x",any_tensor (tensor_f32 ~shape:[|1;2|] [|1.;0.5|])|]).(0) in
    require "gradient of f16 weights" (values_f16 (typed_tensor F16 w) = [|0.75;0.875|])) backends

let builders () =
  let b = create_mixed F32 [|"i",Dtype I32,[|2|];"x",Dtype F32,[|2|]|] in
  rejects "input type" (fun () -> input b 0);
  let i = input_as I32 b 0 and x = input b 1 in
  rejects "mixed operands" (fun () -> add (any i) (any x));
  rejects "typed" (fun () -> typed F32 (any i));
  rejects "one type of inputs" (fun () -> finish x);
  let p = finish_any [|any (add x (to_f32 (add i (range (using I32 b) 2))));any (typed I32 (any i))|] in
  let results = execute_all p
    [|"i",any_tensor (tensor_i32 ~shape:[|2|] [|5l;-7l|]);"x",any_tensor (tensor_f32 ~shape:[|2|] [|0.5;1.|])|] in
  require "builder" (values_f32 (typed_tensor F32 results.(0)) = [|5.5;-5.|] && bits results.(1) = [|5l;-7l|]);
  (* Bits of f16 tensors. *)
  let t = tensor_bits F16 ~shape:[|3|] [|0x3c00l;0xfc00l;0x0001l|] in
  require "f16 bits" (values_f16 t = [|1.;neg_infinity;0x1p-24|] && bits t = [|0x3c00l;0xfc00l;1l|]);
  require "f16 rounding" (bits (tensor_f16 ~shape:[|2|] [|65519.;65520.|]) = [|0x7bffl;0x7c00l|])

let () =
  let strict = Array.exists ((=) "--require-metal") Sys.argv in
  let metal = metal_available () in
  require "real Metal required" (metal || not strict);
  builders ();
  programs metal;
  halves metal;
  print_endline "OCaml programs of i32, f32 and f16, sessions, device tensors and type errors passed"
