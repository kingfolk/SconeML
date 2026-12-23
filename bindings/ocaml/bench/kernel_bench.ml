(* Observational latency of let%kernel launches; no timing gate. Each sample waits
   for the device, except in "queued": the time per launch of 1000 small launches
   and one wait. Matmul is compared with the built-in kernels. *)
module C = Scone.Compute
module B = Scone.Compute.Buffer
let now () = Unix.gettimeofday () *. 1000.
let measure ?(repeat=1) samples name launch =
  let launch () = for _ = 1 to repeat do launch () done; Scone.Device.synchronize () in
  launch ();
  let times = Array.init samples (fun _ -> let start = now () in launch (); now () -. start) in
  Array.sort compare times;
  Printf.printf "%s,%d,%.4f\n%!" name samples (times.(samples / 2) /. float_of_int repeat)
let random n = Array.init n (fun _ -> Random.float 4. -. 2.)

let%kernel saxpy (x : f32 input) (y : f32 output) (a : f32) =
  let i = global_id.x in
  y.(i) <- a * x.(i) + y.(i)
let%kernel total (x : f32 input) (y : f32 output) =
  let sum = shared f32 32 in
  let part = subgroup_sum x.(global_id.x) in
  if lane = 0 then sum.(subgroup_id) <- part;
  barrier ();
  if local_index = 0 then begin
    let result = ref 0. in
    for i = 0 to (256 / lane_count) - 1 do result := !result + sum.(i) done;
    y.(group_id.x) <- !result
  end
(* Every group computes a tile of the result from shared copies of its operands. *)
let%kernel matmul ~tile (a : f32 input) (b : f32 input) (c : f32 output) (inner : u32) (columns : u32) =
  let left = shared f32 [%comptime tile*tile] and right = shared f32 [%comptime tile*tile] in
  let cell = local_id.y * [%comptime tile] + local_id.x in
  let total = ref 0. in
  for block = 0 to inner / [%comptime tile] - 1 do
    let base = block * [%comptime tile] in
    left.(cell) <- a.(global_id.y * inner + base + local_id.x);
    right.(cell) <- b.((base + local_id.y) * columns + global_id.x);
    barrier ();
    (for%comptime p = 0 to tile - 1 do
      total := fma left.(local_id.y * [%comptime tile] + p) right.(p * [%comptime tile] + local_id.x) !total
    done);
    barrier ()
  done;
  c.(global_id.y * columns + global_id.x) <- !total

let () =
  Random.init 7;
  if not (Scone.metal_available ()) then (prerr_endline "requires a Metal device"; exit 1);
  let samples = if Array.length Sys.argv > 1 then int_of_string Sys.argv.(1) else 21 in
  print_endline "workload,samples,total_ms";
  let n = 1 lsl 20 in
  let x = B.of_array C.F32 (random n) and y = B.create C.F32 n in
  let empty = C.compile (let%kernel k (y : f32 output) = y.(0) <- 1. in k) in
  measure samples "one_thread" (fun () -> C.launch empty ~groups:(1,1,1) y);
  measure ~repeat:1000 samples "one_thread_queued" (fun () -> C.launch empty ~groups:(1,1,1) y);
  List.iter (fun checked ->
    let suffix = if checked then "" else "_unchecked" in
    let kernel = C.compile ~checked ~group:(256,1,1) saxpy in
    measure samples ("saxpy_1m"^suffix) (fun () -> C.launch kernel ~groups:(n/256,1,1) x y 0.5);
    let kernel = C.compile ~checked ~group:(256,1,1) total in
    measure samples ("partial_sums_1m"^suffix) (fun () -> C.launch kernel ~groups:(n/256,1,1) x y);
    List.iter (fun size ->
      let a = B.of_array C.F32 (random (size*size)) and b = B.of_array C.F32 (random (size*size)) in
      let c = B.create C.F32 (size*size) in
      List.iter (fun tile ->
        let kernel = C.compile ~checked ~group:(tile,tile,1) (matmul ~tile) in
        measure samples (Printf.sprintf "matmul_%d_tile%d%s" size tile suffix)
          (fun () -> C.launch kernel ~groups:(size/tile,size/tile,1) a b c size size)) [8;16]) [512;1024])
    [true;false]
