(* Device tensors: chains of sessions and kernels without host copies, equal to
   the same program on host tensors; ownership, reuse and rejections. *)
open Scone
module C = Compute
module B = Compute.Buffer
let require b message = if not b then failwith message
let rejects f = match f () with
  | _ -> failwith "invalid device request accepted"
  | exception (Error _ | Invalid_argument _) -> ()
let strict = Array.exists ((=) "--require-metal") Sys.argv

let host_only () =
  let program = Kernel.compile F32 [|"a",[|2;2|]|] [%scone fun a -> a] in
  let session = Session.create program in
  close_program program;
  require (Session.result_shape session = [|2;2|]) "result shape";
  let special = tensor_bits F32 ~shape:[|2;2|] [|1l;Int32.min_int;0x7fc12345l;0xff800000l|] in
  let a = Device.of_tensor special in
  let b = Session.launch session [|"a",a|] in
  require (bits (Device.to_tensor b) = bits special && Device.shape b = [|2;2|]) "identity bits";
  let zero = Device.create F32 ~shape:[|2;2|] in
  require (values_f32 (Device.to_tensor zero) = Array.make 4 0.) "initially zero";
  let same = Session.launch ~into:zero session [|"a",b|] in
  require (same == zero && bits (Device.to_tensor zero) = bits special) "reused result";
  (* One memory, two views. *)
  let flat = Device.of_buffer ~shape:[|4|] (Device.buffer a) in
  B.write C.F32 (Device.buffer a) [|5.;6.;7.;8.|];
  require (values_f32 (Device.to_tensor flat) = [|5.;6.;7.;8.|]) "shared memory";
  rejects (fun () -> Device.of_buffer ~shape:[|5|] (Device.buffer a));
  rejects (fun () -> Session.launch session [|"a",flat|]);
  rejects (fun () -> Session.launch session [|"b",a|]);
  rejects (fun () -> Session.launch session [||]);
  rejects (fun () -> Session.launch ~into:a session [|"a",a|]);
  rejects (fun () -> Session.launch ~into:flat session [|"a",b|]);
  Device.close b; Device.close b;
  rejects (fun () -> Device.to_tensor b);
  rejects (fun () -> Session.launch session [|"a",b|]);
  Session.close session;
  rejects (fun () -> Session.launch session [|"a",a|]);
  Device.synchronize ()

let%kernel halve (x : f32 output) =
  let i = global_id.x in
  if i < Array.length x then x.(i) <- 0.5 * x.(i)

let step = [%scone fun x w -> tanh (matmul x w) + x]
let chains () =
  let n = 32 in
  let program = Kernel.compile F32 [|"x",[|n;n|];"w",[|n;n|]|] step in
  let session = Session.create ~backend:Optimized ~kernel:Auto program in
  let half = C.compile ~backend:Metal ~group:(64,1,1) halve in
  Random.init 5;
  let random () = tensor_f32 ~shape:[|n;n|] (Array.init (n*n) (fun _ -> Random.float 2. -. 1.)) in
  let x = random () and w = random () in
  let on_host steps =
    let x = ref x in
    for _ = 1 to steps do
      let y = values_f32 (Session.run session [|"x", !x;"w",w|]) in
      x := tensor_f32 ~shape:[|n;n|] (Array.map (fun v -> 0.5 *. v) y)
    done;
    bits !x in
  let weights = Device.of_tensor w in
  let on_device steps =
    let x = ref (Device.of_tensor x) in
    for _ = 1 to steps do
      x := Session.launch session [|"x", !x;"w",weights|];
      C.launch half ~groups:(C.groups_for half ~threads:(n*n,1,1)) (Device.buffer !x)
    done;
    bits (Device.to_tensor !x) in
  let expected = on_host 20 in
  require (on_device 20 = expected) "device chain equals host chain";
  (* Dropped intermediates return to the pool at collections. *)
  Gc.full_major ();
  let before = (Device.memory_statistics ()).allocations in
  for _ = 1 to 20 do
    require (on_device 20 = expected) "repeated device chain";
    Gc.full_major ()
  done;
  let used = (Device.memory_statistics ()).allocations - before in
  require (used <= 25) (Printf.sprintf "%d allocations for 400 results" used);
  (* Two tensors in turn need no further memory at all. *)
  let front = ref (Device.of_tensor x) and back = ref (Device.create F32 ~shape:[|n;n|]) in
  Device.synchronize ();
  let before = (Device.memory_statistics ()).allocations in
  for _ = 1 to 20 do
    let result = Session.launch ~into: !back session [|"x", !front;"w",weights|] in
    C.launch half ~groups:(C.groups_for half ~threads:(n*n,1,1)) (Device.buffer result);
    back := !front;
    front := result
  done;
  require (bits (Device.to_tensor !front) = expected) "double buffering";
  require ((Device.memory_statistics ()).allocations = before) "double buffering allocated";
  (* Domains share the session, the weights and the pool. *)
  Array.init 4 (fun _ -> Domain.spawn (fun () ->
    for _ = 1 to 5 do require (on_device 20 = expected) "cross-domain chain" done))
  |> Array.iter Domain.join;
  Session.close session; C.close half; close_program program;
  Device.synchronize ()

(* The text of a profile that does not depend on the device. *)
let profile_table () =
  let step ?(dtype=Dtype F32) operation shape sources gpu_ms = { Session.operation; dtype; shape; sources; gpu_ms } in
  let print profile = Format.asprintf "%a" Session.pp_profile profile in
  let text = print { run_ms = 2.5; steps = [|
    step "matmul" [|8;16|] ["src/model.ml:3:5"] 0.5;
    step "map" [|8;16|] ["src/model.ml:4:5";"src/model.ml:4:9";"src/model.ml:2:1";"other.ml:7:1"] 0.25;
    step "matmul" [|8;16|] ["src/model.ml:3:5"] 1.;
    step "matmul" [|16;8|] ["src/model.ml:3:5"] 0.125;
    step "matmul" [|8;16|] ["src/model.ml:3:5 (gradient)"] 0.75;
    step ~dtype:(Dtype I32) "sum" [||] ["block 1"] 0.25;
    step ~dtype:(Dtype F16) "tanh" [|2|] [] 0.125 |] } in
  let expected = String.concat "\n" [
    "7 steps, 3.000 ms one by one, 2.500 ms in one run";
    "       ms      %  steps  operation    shape      source";
    "    1.500   50.0      2  matmul       f32[8,16]  model.ml:3";
    "    0.750   25.0      1  matmul       f32[8,16]  model.ml:3 (gradient)";
    "    0.250    8.3      1  map          f32[8,16]  model.ml:2,4  other.ml:7";
    "    0.250    8.3      1  sum          i32[]      block 1";
    "    0.125    4.2      1  matmul       f32[16,8]  model.ml:3";
    "    0.125    4.2      1  tanh         f16[2]"] in
  require (text = expected) ("profile table:\n" ^ text);
  require (print { run_ms = 0.; steps = [||] } = "0 steps, 0.000 ms one by one, 0.000 ms in one run") "empty profile"

let host_profile () =
  let program = Kernel.compile F32 [|"a",[|2|]|] [%scone fun a -> a] in
  let session = Session.create program in
  close_program program;
  let a = Device.create F32 ~shape:[|2|] in
  require (Session.profile session [|"a",a|] = { run_ms = 0.; steps = [||] }) "no device steps";
  rejects (fun () -> Session.profile ~runs:0 session [|"a",a|]);
  rejects (fun () -> Session.profile session [||]);
  rejects (fun () -> Session.profile session [|"a",Device.create F32 ~shape:[|3|]|]);
  Session.close session;
  rejects (fun () -> Session.profile session [|"a",a|])

(* Steps name the lines of the operations, also of a function that several calls
   share, and of gradients. *)
let product_line = __LINE__ + 1
let%tensor product x w = matmul x w
let profiles () =
  let n = 8 in
  let line = __LINE__ in
  let network = [%scone fun x w v ->
    let hidden = tanh (product x w) in
    let loss = sum (product hidden v) in
    loss,grad loss w] in
  let program = Kernel.compile F32 [|"x",[|n;n|];"w",[|n;n|];"v",[|n;n|]|] network in
  let session = Session.create ~backend:Optimized program in
  close_program program;
  let inputs = Array.map (fun name -> name,Device.of_tensor (tensor_f32 ~shape:[|n;n|] (Array.make (n*n) 0.25))) [|"x";"w";"v"|] in
  let before = Array.map (fun t -> bits (Device.to_tensor t)) (Session.launch_all session inputs) in
  let { Session.run_ms; steps } = Session.profile ~runs:2 session inputs in
  require (run_ms > 0. && Array.for_all (fun s -> s.Session.gpu_ms > 0.) steps) "device times";
  let sources operation = Array.to_list steps
    |> List.filter (fun s -> s.Session.operation = operation) |> List.map (fun s -> s.Session.sources) in
  let at ?(suffix="") line label =
    (* The column is that of the operation. *)
    match String.split_on_char ':' label with
    | [file;l;rest] -> Filename.basename file = "device_contracts.ml" && int_of_string l = line &&
      (match String.index_opt rest ' ' with
       | None -> suffix = "" && int_of_string rest > 0
       | Some i -> String.sub rest i (String.length rest - i) = suffix)
    | _ -> false in
  let matmuls = List.map (function [label] -> label | _ -> failwith "one position for a matmul") (sources "matmul") in
  let forward,backward = List.partition (at product_line) matmuls in
  require (List.length forward = 2 && List.length backward = 2 &&
    List.for_all (at ~suffix:" (gradient)" product_line) backward) "positions of matmuls";
  require (List.exists (List.exists (at (line+2))) (sources "tanh" @ sources "map")) "position of tanh";
  require (List.exists (List.exists (at (line+3))) (sources "sum")) "position of the sum";
  require (Array.for_all (fun s -> s.Session.dtype = Dtype F32 && s.shape <> [||] || s.operation = "sum") steps) "shapes";
  let after = Array.map (fun t -> bits (Device.to_tensor t)) (Session.launch_all session inputs) in
  require (before = after) "a run after a profile";
  Session.close session

let () =
  host_only ();
  profile_table ();
  host_profile ();
  let available = metal_available () in
  require (not strict || available) "actual device tensors required";
  if available then (chains (); profiles ());
  Gc.full_major ();
  Device.trim_memory ();
  require ((Device.memory_statistics ()).pooled_bytes = 0) "trimmed pool";
  print_endline (if available then "OCaml device tensors: host equality, reuse, domains and rejections passed"
    else "OCaml device tensors: host contracts passed; SKIP real Metal")
