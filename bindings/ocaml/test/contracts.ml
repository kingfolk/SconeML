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
  (* Movement, reductions and several results, on every backend. *)
  let backends = if available then [CPU;Metal;Resident;Optimized] else [CPU] in
  let i32s = List.map Int32.of_int in
  let check message build expected =
    let b = create I32 [|"x",[|2;3|]|] in
    let results = build b (input b 0) in
    require (Array.map dims results = Array.map fst expected) (message ^ " shapes");
    let p = finish_all results in
    close_builder b;
    let x = tensor_i32 ~shape:[|2;3|] [|5l;-1l;7l;0l;9l;-3l|] in
    let expected = Array.map (fun (s,values) -> s,Array.of_list (i32s values)) expected in
    let got results = Array.map (fun t -> shape t,bits t) results = expected in
    List.iter (fun backend ->
      require (got (execute_all ~backend p [|"x",x|])) message;
      if backend = Resident || backend = Optimized then begin
        let session = Session.create ~backend p in
        require (Session.result_shapes session = Array.map fst expected) (message ^ " session shapes");
        require (got (Session.run_all session [|"x",x|])) (message ^ " session");
        let device = Session.launch_all session [|"x",Device.of_tensor x|] in
        require (got (Array.map Device.to_tensor device)) (message ^ " device");
        let again = Session.launch_all ~into:device session [|"x",Device.of_tensor x|] in
        require (again == device && got (Array.map Device.to_tensor again)) (message ^ " reused device");
        if Array.length results > 1 then begin
          rejects (fun () -> Session.run session [|"x",x|]);
          rejects (fun () -> Session.launch session [|"x",Device.of_tensor x|]);
          rejects (fun () -> Session.result_shape session);
          rejects (fun () -> Session.launch_all ~into:[||] session [|"x",Device.of_tensor x|]);
          rejects (fun () -> Session.launch_all ~into:(Array.make (Array.length results) device.(0)) session [|"x",Device.of_tensor x|])
        end;
        Session.close session
      end;
      if Array.length results > 1 then rejects (fun () -> execute ~backend p [|"x",x|])) backends;
    close_program p in
  check "reductions" (fun _ x ->
    [|reduce_min x;reduce_max ~axis:(-1) x;reduce_max ~axis:0 ~keep:true x;sum ~keep:true x;sum ~axis:1 ~keep:true x|])
    [|[||],[-3];[|2|],[7;9];[|1;3|],[5;9;7];[|1;1|],[17];[|2;1|],[11;6]|];
  check "slices" (fun _ x ->
    [|slice ~axis:1 ~start:1 x;slice ~axis:(-1) ~stop:(-1) x;slice ~axis:0 ~start:(-1) x;slice ~axis:1 ~start:1 ~stop:1 x|])
    [|[|2;2|],[-1;7;9;-3];[|2;2|],[5;-1;0;9];[|1;3|],[0;9;-3];[|2;0|],[]|];
  check "joining and selection" (fun b x ->
    [|concat ~axis:(-1) [x;slice ~axis:1 ~start:0 ~stop:1 x];gather ~axis:1 x (sub (range b 2) (i32 b 1l));
      gather ~axis:0 x (i32 b 1l);broadcast ~shape:[|2;2;1|] (slice ~axis:1 ~start:0 ~stop:1 x);range b 3|])
    [|[|2;4|],[5;-1;7;5;0;9;-3;0];[|2;2|],[5;5;0;0];[|3|],[0;9;-3];[|2;2;1|],[5;0;5;0];[|3|],[0;1;2]|];
  check "scattered sums" (fun b x ->
    [|scatter_add ~axis:1 ~size:2 x (i32 b 1l |> broadcast ~shape:[|3|]);
      scatter_add ~axis:(-1) ~size:4 x (range b 3);
      scatter_add ~axis:0 ~size:2 (slice ~axis:0 ~stop:1 x |> reshape ~shape:[|3|]) (i32 b 5l)|])
    [|[|2;2|],[0;11;0;6];[|2;4|],[5;-1;7;0;0;9;-3;0];[|2;3|],[0;0;0;5;-1;7]|];
  check "many operands and repeated results" (fun _ x ->
    let row i = slice ~axis:0 ~start:(i mod 2) ~stop:(i mod 2+1) x in
    [|sum ~axis:0 (concat ~axis:0 (List.init 70 row));x;x|])
    [|[|3|],[175;280;140];[|2;3|],[5;-1;7;0;9;-3];[|2;3|],[5;-1;7;0;9;-3]|];
  let b = create I32 [|"x",[|2;3|]|] and other = create I32 [||] in
  let x = input b 0 and foreign = i32 other 1l in
  require (dim x 1 = 3 && dim x (-2) = 2) "extents";
  List.iter rejects [
    (fun () -> ignore (dim x 2)); (fun () -> ignore (dim x (-3)));
    (fun () -> ignore (sum ~axis:(-3) x)); (fun () -> ignore (reduce_min ~axis:2 x));
    (fun () -> ignore (reduce_max (slice ~axis:0 ~stop:0 x)));
    (fun () -> ignore (slice ~axis:0 ~stop:3 x)); (fun () -> ignore (slice ~axis:0 ~start:(-3) x));
    (fun () -> ignore (concat ~axis:0 [])); (fun () -> ignore (concat ~axis:0 [x;foreign]));
    (fun () -> ignore (concat ~axis:0 [x;i32 b 1l])); (fun () -> ignore (gather ~axis:0 x foreign));
    (fun () -> ignore (scatter_add ~axis:1 ~size:2 x x)); (fun () -> ignore (scatter_add ~axis:0 ~size:0 x x));
    (fun () -> ignore (gather ~axis:2 x x)); (fun () -> ignore (range b (-1)));
    (fun () -> ignore (broadcast ~shape:[|3;3|] x)); (fun () -> ignore (finish_all [||]));
    (fun () -> ignore (finish_all [|x;foreign|]))];
  close_builder b; close_builder other;
  (* Gradients of sum (w * w) + b / 2, also as an operand of the next ones. *)
  let b = create F32 [|"w",[|3|];"b",[||]|] and other = create F32 [||] in
  let w = input b 0 and bias = input b 1 and foreign = f32 other 1. in
  let loss = add (sum (mul w w)) (div bias (f32 b 2.)) in
  let first = gradients loss [|w;bias;w|] in
  let second = gradients (sum (mul first.(0) w)) [|w|] in
  require (gradients loss [||] = [||]) "no gradients";
  List.iter rejects [
    (fun () -> ignore (gradients w [|w|])); (fun () -> ignore (gradients loss [|w;foreign|]));
    (fun () -> ignore (gradients foreign [|w|])); (fun () -> ignore (gradients loss (Array.make 1025 w)))];
  let p = finish_all (Array.append first second) in
  close_builder b; close_builder other;
  let results = execute_all p [|"w",tensor_f32 ~shape:[|3|] [|1.;-2.;0.5|];"b",tensor_f32 ~shape:[||] [|3.|]|] in
  require (Array.map values_f32 results
    = [|[|2.;-4.;1.|];[|0.5|];[|2.;-4.;1.|];[|4.;-8.;2.|]|]) "gradients";
  close_program p;
  (* As many inputs and results as a program takes. *)
  let names = Array.init 1024 (Printf.sprintf "x%d") in
  let p = Kernel.compile I32 (Array.map (fun n -> n,[|1|]) names)
    (Kernel.make_all names (fun b -> Array.init 1024 (fun i -> add (input b i) (i32 b 1l)))) in
  let results = execute_all p (Array.mapi (fun i n -> n,tensor_i32 ~shape:[|1|] [|Int32.of_int i|]) names) in
  Array.iteri (fun i r -> require (bits r = [|Int32.of_int (i+1)|]) "1024 results") results;
  close_program p;
  rejects (fun () -> create I32 (Array.init 1025 (fun i -> string_of_int i,[|1|])));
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
