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

let () =
  host_only ();
  let available = metal_available () in
  require (not strict || available) "actual device tensors required";
  if available then chains ();
  Gc.full_major ();
  Device.trim_memory ();
  require ((Device.memory_statistics ()).pooled_bytes = 0) "trimmed pool";
  print_endline (if available then "OCaml device tensors: host equality, reuse, domains and rejections passed"
    else "OCaml device tensors: host contracts passed; SKIP real Metal")
