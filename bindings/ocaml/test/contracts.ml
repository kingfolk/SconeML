open Scone
let require b message = if not b then failwith message
let rejects f =
  match f () with
  | _ -> failwith "invalid OCaml graph request accepted"
  | exception (Error _ | Invalid_argument _) -> ()
let strict = Array.exists ((=) "--require-metal") Sys.argv
let build_f32 () =
  let b = create F32 [|"x",[|2;3|]; "w",[|3;4|]; "b",[|4|]|] in
  Fun.protect ~finally:(fun () -> close_builder b) (fun () ->
    let x = input b 0 and w = input b 1 and bias = input b 2 in
    finish (sum ~axis:1 (add (matmul x w) bias)))
let f32_inputs x = [|
  "b",tensor_f32 ~shape:[|4|] [|1.;2.;3.;4.|];
  "x",tensor_f32 ~shape:[|2;3|] x;
  "w",tensor_f32 ~shape:[|3;4|] [|1.;2.;3.;4.;5.;6.;7.;8.;9.;10.;11.;12.|]|]
let () =
  require (abi_version () = 1) "ABI version";
  let b = create I32 [|"a",[|3|]|] in
  let a = input b 0 in
  let p = finish (sum (add a (i32 b 1l))) in
  close_builder b; close_builder b;
  rejects (fun () -> input b 0);
  rejects (fun () -> finish a);
  verify p;
  Gc.full_major (); Gc.compact ();
  let result = execute p [|"a",tensor_i32 ~shape:[|3|] [|1l;2l;3l|]|] in
  require (shape result = [||] && bits result = [|9l|]) "i32 independent result";
  require (bits (execute p [|"a",tensor_i32 ~shape:[|3|] [|10l;2l;3l|]|]) = [|18l|]) "changed inputs";
  close_program p; close_program p;
  require (bits result = [|9l|]) "result survives program close";
  rejects (fun () -> verify p);
  rejects (fun () -> execute p [||]);
  let a = create I32 [|"a",[|3|]|] and b = create I32 [|"a",[|3|]|] in
  rejects (fun () -> add (input a 0) (input b 0));
  rejects (fun () -> input a (-1));
  rejects (fun () -> sum ~axis:2 (input a 0));
  close_builder a; close_builder b;
  rejects (fun () -> create F32 [|"a\000hidden",[|3|]|]);
  rejects (fun () -> create F32 [|"a",[|3|];"a",[|3|]|]);
  rejects (fun () -> create F32 [|"a",[|-1|]|]);
  rejects (fun () -> create F32 [|"a",[|0;4294967296|]|]);
  rejects (fun () -> tensor_i32 ~shape:[|2|] [|1l|]);
  let b = create I32 [||] in
  let p = finish (sub (i32 b Int32.min_int) (i32 b 1l)) in
  require (bits (execute p [||]) = [|Int32.max_int|]) "i32 wrapping";
  close_program p; close_builder b;
  let b = create F32 [||] in
  rejects (fun () -> constant_bits b 1l);
  rejects (fun () -> f32 b infinity);
  let p = finish (f32 b (-1e-45)) in
  require (bits (execute p [||]) = [|Int32.min_int|]) "constant signed FTZ";
  close_program p; close_builder b;
  let p = build_f32 () in
  verify p;
  let args = f32_inputs [|1.;2.;3.;4.;5.;6.|] in
  let expected = [|198.;432.|] in
  let saved = execute p args in
  require (values_f32 saved = expected && shape saved = [|2|]) "f32 independent CPU result";
  rejects (fun () -> execute p [|"x",tensor_f32 ~shape:[|6|] [|1.;2.;3.;4.;5.;6.|]|]);
  let available = metal_available () in
  require (not strict || available) "real Metal required";
  List.iter (fun backend ->
    if available then begin
      let got = execute ~backend p args in
      require (values_f32 got = expected) "f32 independent Metal result";
      require (values_f32 (execute ~backend ~kernel:Tiled16 p args) = expected) "tiled Metal result";
      require (values_f32 (execute ~backend p (f32_inputs [|0.;0.;0.;0.;0.;0.|])) = [|10.;10.|]) "Metal changed inputs"
    end else rejects (fun () -> execute ~backend p args)) [Metal;Resident;Optimized];
  close_program p;
  let b = create I32 [|"x",[|2;1;3|]|] in
  let x = input b 0 in
  let y = add (transpose x) (reshape ~shape:[|1;-1;1|] (transpose ~axes:[|1;0;2|] (sum ~axis:2 x |> reshape ~shape:[|1;2;1|]))
    |> transpose ~axes:[|0;2;1|]) in
  rejects (fun () -> transpose ~axes:[|0;1|] x);
  rejects (fun () -> transpose ~axes:[|0;1;1|] x);
  rejects (fun () -> transpose ~axes:[||] x);
  rejects (fun () -> reshape ~shape:[|4;-1|] x);
  rejects (fun () -> reshape ~shape:(Array.make 9 1) x);
  rejects (fun () -> tensor_i32 ~shape:(Array.make 9 1) [|1l|]);
  let p = finish y in
  close_builder b;
  List.iter (fun backend ->
    let r = execute ~backend p [|"x",tensor_i32 ~shape:[|2;1;3|] [|1l;2l;3l;4l;5l;6l|]|] in
    require (shape r = [|3;1;2|] && bits r = [|7l;19l;8l;20l;9l;21l|]) "rank-3 movement")
    (if available then [CPU;Metal;Resident;Optimized] else [CPU]);
  close_program p;
  Gc.full_major (); Gc.compact ();
  require (values_f32 saved = expected) "result owns data after GC";
  (* Repeated explicit close and GC-only fallback exercise owner finalizers. *)
  for i = 1 to 100 do
    let b = create I32 [||] in
    let p = finish (i32 b (Int32.of_int i)) in
    if i mod 2 = 0 then (close_program p; close_builder b)
  done;
  Gc.full_major (); Gc.compact ();
  let builder = create I32 [||] in
  let shared = finish (i32 builder 7l) in
  close_builder builder;
  Array.init 4 (fun _ -> Domain.spawn (fun () ->
    for _ = 1 to 100 do
      require (bits (execute shared [||]) = [|7l|]) "concurrent program use"
    done)) |> Array.iter Domain.join;
  Array.init 4 (fun _ -> Domain.spawn (fun () -> close_program shared))
    |> Array.iter Domain.join;
  rejects (fun () -> verify shared);
  print_endline (if available then "OCaml typed graph, ownership/GC, CPU and all Metal backends passed"
    else "OCaml typed graph, ownership/GC and CPU passed; SKIP real Metal")
