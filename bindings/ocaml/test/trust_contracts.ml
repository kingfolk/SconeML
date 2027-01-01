(* A test for each assumption of docs/trusted-base.md. The proofs do not cover
   these points, so the tests compare results with plain OCaml. *)
open Scone
module V = Verified

let require ok what = if not ok then failwith what
let reject what f = match f () with
  | exception (Invalid_argument _ | Error _ | Unix.Unix_error _) -> ()
  | _ -> failwith ("accepted " ^ what)
let checker = Sys.argv.(1)
let metal = metal_available ()
let devices = if metal then V.[Host;GPU] else V.[Host]
let vector values = tensor_i32 ~shape:[|Array.length values|] values
let scalar value = tensor_i32 ~shape:[||] [|value|]
let signature inputs = Array.map (fun (name,x) -> name,shape x) inputs
let run ?fuse ?reuse ?(device=V.Host) source inputs =
  let plan = V.compile_source ~checker ~map:device ~reduce:device ?fuse ?reuse I32 (signature inputs) source in
  Fun.protect ~finally:(fun () -> V.close plan) (fun () -> bits (V.execute plan inputs))

(* The same for f32. NaNs are one number, whichever bits they have. *)
let floats values = tensor_f32 ~shape:[|Array.length values|] (Array.map Int32.float_of_bits values)
let same a b =
  a = b || (Float.is_nan (Int32.float_of_bits a) && Float.is_nan (Int32.float_of_bits b))
let f32_run ?fuse ~device source inputs =
  let plan = V.compile_source ~checker ~map:device ~reduce:device ?fuse F32 (signature inputs) source in
  Fun.protect ~finally:(fun () -> V.close plan) (fun () -> bits (V.execute plan inputs))

(* What the checker reads is what was written, for each form of the language. *)
let texts = [
  [%verified fun x y -> x + y*2 - 3], "(program (x y) (sub (add (var x) (mul (var y) (int 2))) (int 3)))";
  [%verified fun x y -> x - (y - x)], "(program (x y) (sub (var x) (sub (var y) (var x))))";
  [%verified fun x y -> (* no * y *) x*1_000l + y*(-2147483648)],
    "(program (x y) (add (mul (var x) (int 1000)) (mul (var y) (int -2147483648))))";
  [%verified fun x y -> let a = y and b = x in a - b],
    "(program (x y) (let ((a (var y)) (b (var x))) (sub (var a) (var b))))";
  [%verified fun x y -> let _ = y in let x = x*x in x],
    "(program (x y) (let ((_ (var y))) (let ((x (mul (var x) (var x)))) (var x))))";
  [%verified fun x y -> let f a b = a*b - x in f y (f x y)],
    "(program (x y) (fun f (a b) (sub (mul (var a) (var b)) (var x)) (call f (var y) (call f (var x) (var y)))))";
  [%verified fun x y -> sum x * y], "(program (x y) (mul (sum (var x)) (var y)))";
  [%verified fun x y -> let sum a = a + y in sum x],
    "(program (x y) (fun sum (a) (add (var a) (var y)) (call sum (var x))))";
  [%verified fun x y -> let ( + ) a b = a - b in x + y],
    "(program (x y) (fun + (a b) (sub (var a) (var b)) (call + (var x) (var y))))";
  [%verified fun x y -> transpose x + transpose ~axes:[|-1|] y],
    "(program (x y) (add (transpose (var x)) (transpose (-1) (var y))))";
  [%verified fun x y -> reshape ~shape:[|2;-1|] x * broadcast ~shape:[|2;2|] (reshape ~shape:[||] (sum y))],
    "(program (x y) (mul (reshape (2 -1) (var x)) (broadcast (2 2) (reshape () (sum (var y))))))";
  [%verified fun x y -> let reshape a = a + y in reshape x],
    "(program (x y) (fun reshape (a) (add (var a) (var y)) (call reshape (var x))))";
  [%verified fun x y -> sum ~axis:0 x - sum ~keep:false y], "(program (x y) (sub (sum (0) (var x)) (sum (var y))))";
  [%verified fun x y -> sum ~keep:true ~axis:(-1) x * sum ~keep:true (let _ = y in x)],
    "(program (x y) (mul (sum (-1) keep (var x)) (sum keep (let ((_ (var y))) (var x)))))"]
let text () =
  let ones = [|"x",vector [|1l;1l|];"y",vector [|1l;1l|]|] in
  List.iter (fun (source,expected) ->
    let plan = V.compile_source ~checker I32 (signature ones) source in
    let found = List.nth (V.evidence plan) 1 in
    V.close plan;
    require (found = expected) (Printf.sprintf "the text is %s, not %s" found expected)) texts;
  let ones = [|"x",tensor_f32 ~shape:[|2|] [|1.;1.|]|] in
  List.iter (fun (source,expected) ->
    let plan = V.compile_source ~checker F32 (signature ones) source in
    let found = List.nth (V.evidence plan) 1 in
    V.close plan;
    require (found = expected) (Printf.sprintf "the text is %s, not %s" found expected)) [
    [%verified fun x -> x*0.1 + 1e3 - (-0.)],
      "(program (x) (sub (add (mul (var x) (f32 3dcccccd)) (f32 447a0000)) (f32 80000000)))";
    [%verified fun x -> matmul (reshape ~shape:[|2;1|] x) (reshape ~shape:[|1;2|] (x - 1.))],
      "(program (x) (matmul (reshape (2 1) (var x)) (reshape (1 2) (sub (var x) (f32 3f800000)))))";
    [%verified fun x -> to_f32 (to_f16 (x * 2.)) - x],
      "(program (x) (sub (cast f32 (cast f16 (mul (var x) (f32 40000000)))) (var x)))";
    [%verified fun x -> let to_f16 a = a - x in to_f32 (to_f16 x)],
      "(program (x) (fun to_f16 (a) (sub (var a) (var x)) (cast f32 (call to_f16 (var x)))))";
    [%verified fun x -> max 0. (min x 6.)],
      "(program (x) (maximum (f32 00000000) (minimum (var x) (f32 40c00000))))";
    [%verified fun x -> let f a = sum (a*x) in x - grad (f x) x],
      "(program (x) (fun f (a) (sum (mul (var a) (var x))) (sub (var x) (grad (call f (var x)) x))))";
    (* The smallest normal number, the largest one, and one with 9 digits. *)
    [%verified fun x -> 0x1p-126 - x*3.40282347e+38 + 1.000_000_12],
      "(program (x) (add (sub (f32 00800000) (mul (var x) (f32 7f7fffff))) (f32 3f800001)))"]

(* Only the exact words with the number of the request are an acceptance. The
   scripts take the place of a checker. The first ones show that they can. *)
let checkers () =
  let source = [%verified fun x -> x + 1] and x = [|"x",vector [|1l;2l|]|] in
  let compile checker = V.compile_source ~checker I32 (signature x) source in
  let with_script script f =
    let path = Filename.temp_file "scone-checker" ".sh" in
    Fun.protect ~finally:(fun () -> Sys.remove path) (fun () ->
      Out_channel.with_open_text path (fun out -> output_string out ("#!/bin/sh\n" ^ script ^ "\n"));
      Unix.chmod path 0o700;
      f path) in
  V.close (compile checker);
  reject "a missing checker" (fun () -> compile "/nonexistent/sconeml-proof");
  reject "a program that reads nothing" (fun () -> compile "/usr/bin/true");
  let words = "read id sizes; echo \"$id scone16 accepted\"" in
  with_script (words ^ "; cat >/dev/null") (fun path -> V.close (compile path));
  (* It accepts the plan, and is gone when the run needs it. The next one accepts no run. *)
  with_script words (fun path ->
    let plan = compile path in
    for _ = 1 to 3 do reject "a run without a verdict" (fun () -> V.execute plan x) done;
    V.close plan);
  List.iter (fun script -> with_script script (fun path -> reject script (fun () -> compile path)))
    ["exit 0"; "read id sizes"; "read id sizes; echo scone16 accepted"; "read id sizes; echo \"$id queue accepted\"";
     "read id sizes; echo \"$id scone16 accepted.\""; "read id sizes; echo \" $id scone16 accepted\"";
     "read id sizes; echo \"$id scone16 accepted\" >&2"; "read id sizes; printf \"$id scone16 accepted\"";
     "read id sizes; echo \"$((id+1)) scone16 accepted\"";
     "read id sizes; kill -9 $$"];
  (* A checker accepts the plan, and a run then sends its events with the name of the plan. Only if
     it does not know the plan, it gets that again. These are its answers, and how many arguments
     each request had. *)
  let talk answers accepted sizes =
    let cases = String.concat " " (List.mapi (fun i words -> Printf.sprintf "%d) echo \"$id %s\";;" (i+1) words) ("scone16 accepted" :: answers)) in
    with_script ("k=0; while read id sizes; do set -- $sizes; echo $# >>\"$0.log\"; n=0; for s in $sizes; do n=$((n+s)); done; \
      head -c $n >/dev/null; k=$((k+1)); case $k in " ^ cases ^ " esac; done") (fun path ->
      let what = String.concat ", " answers in
      Fun.protect ~finally:(fun () -> Sys.remove (path ^ ".log")) (fun () ->
        let plan = compile path in
        let length = List.length (V.evidence plan) + 2 in
        (match V.execute plan x with
         | result -> require (accepted && bits result = [|2l;3l|]) ("accepted after " ^ what)
         | exception Invalid_argument reason ->
           require (not accepted && String.starts_with ~prefix:"independent checker rejected queue evidence: " reason) (what ^ ": " ^ reason));
        V.close plan;
        let found = In_channel.with_open_text (path ^ ".log") In_channel.input_all in
        let expected = List.map (fun size -> if size = `Plan then length else 4) (`Plan :: sizes) in
        require (List.map int_of_string (String.split_on_char '\n' (String.trim found)) = expected)
          (Printf.sprintf "after %s the requests had %s arguments" what (String.concat " " (String.split_on_char '\n' found))))) in
  talk ["queue accepted"] true [`Run];
  talk ["unknown plan";"scone16 accepted";"queue accepted"] true [`Run;`Plan;`Run];
  talk ["scone16 accepted"] false [`Run];
  talk ["inconsistent plan or queue trace"] false [`Run];
  talk ["unknown plan";"scone16 accepted";"unknown plan"] false [`Run;`Plan;`Run];
  talk ["unknown plan";"queue accepted"] false [`Run;`Plan];
  talk ["unknown plan";"unknown plan"] false [`Run;`Plan];
  (* More plans than a checker keeps, and runs of all of them in turn. Each has another size, so the
     events of one are wrong for all others. *)
  let plans = List.init 70 (fun k ->
    let source = V.source (Printf.sprintf "(program (x) (add (var x) (int %d)))" k)
      (Kernel.make [|"x"|] (fun b -> add (input b 0) (i32 b (Int32.of_int k)))) in
    let x = [|"x",vector (Array.init (k+1) Int32.of_int)|] in
    k,x,V.compile_source ~checker I32 (signature x) source) in
  for _ = 1 to 2 do
    List.iter (fun (k,x,plan) -> require (bits (V.execute plan x) = Array.init (k+1) (fun i -> Int32.of_int (i+k))) "a plan among many") plans
  done;
  List.iter (fun (_,_,plan) -> V.close plan) plans;
  (* One checker answers many runs, also after it rejected something. After a
     fork the new process starts its own. *)
  let plan = compile checker in
  let runs () = for k = 1 to 20 do
    require (bits (V.execute plan x) = [|2l;3l|]) "a run with a checker that is in use";
    if k mod 5 = 0 then
      let wrong = V.source "(program (x) (add (var x) (int 2)))" (Kernel.make [|"x"|] (fun b -> add (input b 0) (i32 b 1l))) in
      reject "another program" (fun () -> V.compile_source ~checker I32 (signature x) wrong)
  done in
  runs ();
  (* A checker that ended between two runs is replaced. *)
  let null = Unix.openfile "/dev/null" [Unix.O_WRONLY] 0 in
  let killer = Unix.create_process "pkill"
    [|"pkill";"-KILL";"-P";string_of_int (Unix.getpid ());Filename.basename checker|] Unix.stdin null null in
  Unix.close null;
  require (snd (Unix.waitpid [] killer) = Unix.WEXITED 0) "no checker is waiting";
  Unix.sleepf 0.5;
  runs ();
  (* Metal does not work in a forked process. *)
  if not metal then (match Unix.fork () with
    | 0 -> Unix._exit (match runs () with () -> 0 | exception _ -> 1)
    | child -> runs (); require (snd (Unix.waitpid [] child) = Unix.WEXITED 0) "a forked process");
  V.close plan

(* All operations on all pairs of critical words, alone and nested in one stage,
   and passes over odd lengths. *)
let edges = [|0l;1l;-1l;2l;-2l;3l;Int32.max_int;Int32.min_int;Int32.add Int32.min_int 1l;
  65535l;65536l;46341l;-46341l|]
let forms device () =
  let n = Array.length edges in
  let xs = Array.init (n*n) (fun i -> edges.(i/n)) and ys = Array.init (n*n) (fun i -> edges.(i mod n)) in
  let ( + ),( - ),( * ) = Int32.(add,sub,mul) in
  Array.iter (fun s ->
    let inputs = [|"x",vector xs;"y",vector ys;"s",scalar s|] in
    List.iter (fun (what,source,expected) ->
      require (run ~device source inputs = Array.map2 expected xs ys) (what ^ " differs from Int32")) [
      "addition", [%verified fun x y s -> let _ = s in x + y], (fun x y -> x + y);
      "subtraction", [%verified fun x y s -> let _ = s in x - y], (fun x y -> x - y);
      "multiplication", [%verified fun x y s -> let _ = s in x * y], (fun x y -> x * y);
      "a minimum", [%verified fun x y s -> let _ = s in min x y], Int32.min;
      "a maximum", [%verified fun x y s -> let _ = s in max x y], Int32.max;
      "a clamp", [%verified fun x y s -> min (max x s) y], (fun x y -> Int32.min (Int32.max x s) y);
      "a nested expression", [%verified fun x y s -> (x*s - y)*(-2147483648) + (s - x*2147483647)*(y + (-1))],
        (fun x y -> (x*s - y)*Int32.min_int + (s - x*Int32.max_int)*(y + (-1l)))])
    [|0l;-1l;Int32.max_int;Int32.min_int|];
  List.iter (fun length ->
    let xs = Array.init length (fun i -> edges.(i mod n)) in
    require (run ~device [%verified fun x -> sum x] [|"x",vector xs|] = [|Array.fold_left Int32.add 0l xs|])
      (Printf.sprintf "the sum of %d elements" length)) [0;1;2;3;5;31;33;63;65;1025]

(* m / 2^s, rounded to the nearest integer, and to the even one of two. *)
let rounded m s =
  let q = m asr s and rest = m land (1 lsl s - 1) and half = 1 lsl s / 2 in
  if s > 0 && (rest > half || (rest = half && q land 1 = 1)) then q+1 else q
let fields negative exponent digits =
  Int64.(logor (if negative then min_int else 0L) (add (shift_left (of_int exponent) 52) (of_int digits)))
(* The bits of the float that is closest to m * 2^k, computed with integers. *)
let closest negative m k =
  let rec width n = if n = 0 then 0 else 1 + width (n lsr 1) in
  if m = 0 then fields negative 0 0 else
    let s = max 0 (width m - 53) in
    let q = rounded m s in
    let left = 53 - width q in
    let q = if left >= 0 then q lsl left else q asr 1 in
    fields negative (k + s - left + 1075) (q - 1 lsl 52)

(* A single operation of OCaml on f32 numbers a * 2^i and b * 2^j. A difference of d in the
   exponents leaves w digits for a, so that the exact sum is an integer of OCaml. *)
let doubles () =
  let state = Random.State.make [|89|] in
  let int = Random.State.int state in
  let digits w = (1 lsl (w-1) + int (1 lsl (w-1))) * (if Random.State.bool state then -1 else 1) in
  let float m k = Int64.float_of_bits (closest (m < 0) (abs m) k) in
  let check what x y found expected =
    if Int64.bits_of_float found <> expected then
      failwith (Printf.sprintf "%h %s %h is %h, not %h" x what y found (Int64.float_of_bits expected)) in
  for i = 1 to 200_000 do
    let d = i mod 61 in
    let w = min 24 (61-d) in
    let a = digits (1 + int w) and b = digits (1 + int 24) and k = int 200 - 149 in
    let x = float a (k+d) and y = float b k in
    let sum m = closest (m < 0) (abs m) k in
    let a' = a * 1 lsl d in
    check "+" x y (Sys.opaque_identity x +. Sys.opaque_identity y) (sum (a' + b));
    check "-" x y (Sys.opaque_identity x -. Sys.opaque_identity y) (sum (a' - b));
    check "-" y x (Sys.opaque_identity y -. Sys.opaque_identity x) (sum (b - a'));
    let b = digits 24 and k = int 200 - 149 and l = int 200 - 149 in
    let x = float a k and y = float b l in
    check "*" x y (Sys.opaque_identity x *. Sys.opaque_identity y) (closest ((a < 0) <> (b < 0)) (abs (a*b)) (k+l))
  done;
  (* What the sequence needs of the other functions. The bits of numbers that are not negative
     are in the order of the numbers. *)
  let numbers = [|0.;0x1p-1000;0x1.fffffep-127;0x1p-126;0x1.000002p-126;1.;0x1.fffffep127;infinity|] in
  let numbers = Array.append numbers (Array.map Float.neg numbers) in
  let rank x =
    let bits = Int64.bits_of_float x in
    if bits < 0L then Int64.(sub (-1L) (logand bits max_int)) else bits in
  Array.iter (fun x ->
    let x = Sys.opaque_identity x in
    require (Int64.bits_of_float (Float.abs x) = Int64.(logand (bits_of_float x) max_int)) "Float.abs";
    require (Int64.bits_of_float (Float.copy_sign 0. x) = Int64.(logand (bits_of_float x) min_int)) "Float.copy_sign";
    require (Float.is_nan (Float.min x nan) && Float.is_nan (Float.min nan x)
      && Float.is_nan (Float.max x nan) && Float.is_nan (Float.max nan x)) "a NaN in Float.min and Float.max";
    require (not (Float.abs (Sys.opaque_identity nan) < 0x1p-126)) "a NaN is not tiny";
    Array.iter (fun y ->
      let y = Sys.opaque_identity y in
      let same a b = Int64.bits_of_float a = Int64.bits_of_float b in
      require (same (Float.min x y) (if rank x < rank y then x else y)) "Float.min";
      require (same (Float.max x y) (if rank x < rank y then y else x)) "Float.max";
      require (Float.abs x < Float.abs y = (rank (Float.abs x) < rank (Float.abs y))) "the order of floats") numbers) numbers

(* The proofs say which bits a program returns, if a single instruction follows the rules. This
   compares the host and the device with ordinary programs, whose CPU backend rounds and
   flushes with integers. Numbers near the smallest normal one and products that meet it tell
   the rules apart. *)
let f32_edges = [|0l;1l;0x007fffffl;0x00800000l;0x00800001l;0x00ffffffl;0x01000000l;0x1fffffffl;0x20000000l;
  0x20000001l;0x33800000l;0x34000000l;0x3effffffl;0x3f000000l;0x3f7fffffl;0x3f800000l;0x3f800001l;0x4b800001l;
  0x7f7fffffl;0x7f800000l;0x7fc00000l;0x7f800001l|]
external set_flushing : bool -> unit = "trust_set_flushing"
(* Calls f while the processor itself takes small numbers as zeros. *)
let flushing f =
  set_flushing true;
  Fun.protect ~finally:(fun () -> set_flushing false) (fun () ->
    require (Sys.opaque_identity 0x1p-1000 *. Sys.opaque_identity 0x1p-60 = 0.) "small numbers are not zero";
    f ())

(* Both conversions between bits and floats, against integers. In the other mode a number
   below 2^-126 may become a zero of the same sign, which `flush` makes of it anyway. *)
let conversions () =
  let state = Random.State.make [|14|] in
  let widen bits =
    let b = Int32.to_int bits land 0xffffffff in
    let e = b lsr 23 land 0xff and m = b land 0x7fffff and negative = b lsr 31 = 1 in
    if e = 255 then fields negative 2047 (m lsl 29)
    else if e = 0 then closest negative m (-149) else closest negative (m lor 0x800000) (e-150) in
  let narrow b =
    let e = Int64.(to_int (shift_right_logical b 52)) land 2047 and m = Int64.to_int b land (1 lsl 52 - 1) in
    let positive =
      if e = 2047 then if m = 0 then 0x7f800000 else 0x7fc00000
      else if e = 0 then 0
      else
        (* The last digit of the result counts 2^unit. *)
        let unit = max (-149) (e-1075+29) in
        let s = unit - (e-1075) in
        min 0x7f800000 ((unit+149) lsl 23 + if s > 54 then 0 else rounded (m lor 1 lsl 52) s) in
    Int32.of_int (if b < 0L then positive lor 0x80000000 else positive) in
  let zero x = Int32.logand x 0x80000000l in
  let check exact =
    let agrees small found expected zero = found = expected || (not exact && small && found = zero) in
    let bits x =
      let found = Int64.bits_of_float (Int32.float_of_bits (Sys.opaque_identity x)) in
      let small = Int32.logand x 0x7f800000l = 0l in
      if not (agrees small found (widen x) (fields (x < 0l) 0 0) || same x 0x7fc00000l && Float.is_nan (Int64.float_of_bits found))
      then failwith (Printf.sprintf "the float with the bits %08lx is %h" x (Int64.float_of_bits found)) in
    let float b =
      let found = Int32.bits_of_float (Int64.float_of_bits (Sys.opaque_identity b)) and expected = narrow b in
      let small = Int64.(logand b max_int < bits_of_float 0x1p-126) in
      if not (agrees small found expected (zero expected) || (expected = Int32.logor 0x7fc00000l (zero expected) && same found expected))
      then failwith (Printf.sprintf "the bits of %h are %08lx, not %08lx" (Int64.float_of_bits b) found expected) in
    (* An array of f32 numbers converts in the same way, when it is written and when it is read. *)
    let single = Bigarray.(Array1.create Float32 c_layout 1) in
    let float b =
      float b;
      single.{0} <- Int64.float_of_bits (Sys.opaque_identity b);
      let found = Int64.bits_of_float (Sys.opaque_identity single).{0} in
      let small = Int64.(logand b max_int < bits_of_float 0x1p-126) in
      if not (agrees small found (widen (narrow b)) (Int64.logand b Int64.min_int) ||
        Float.is_nan (Int64.float_of_bits b) && Float.is_nan (Int64.float_of_bits found))
      then failwith (Printf.sprintf "%h is %h in an array" (Int64.float_of_bits b) (Int64.float_of_bits found)) in
    Array.iter (fun x -> bits x; bits (Int32.logor 0x80000000l x)) f32_edges;
    for _ = 1 to 100_000 do bits (Random.State.bits32 state) done;
    List.iter (fun x -> float (Int64.bits_of_float x); float (Int64.bits_of_float (-.x)))
      [0.;0x1p-1074;0x1p-150;0x1.0000000000001p-150;0x1p-149;0x1.8p-149;0x1.fffffefffffffp-127;0x1.ffffffp-127;0x1p-126;
       1.;0x1.fffffep127;0x1.fffffefffffffp127;0x1.ffffffp127;0x1p128;max_float;infinity;nan];
    for i = 1 to 200_000 do
      (* The digits past the 24th are any, none, half a unit, or next to it. *)
      let past = match i mod 5 with
        | 0 -> Random.State.int state (1 lsl 29) | 1 -> 0 | k -> 1 lsl 28 + k - 3 in
      float (fields (Random.State.bool state) (1023 - 155 + Random.State.int state 290)
        (Random.State.int state (1 lsl 23) lsl 29 + past))
    done in
  check true; flushing (fun () -> check false)

let f32_rules () =
  (* The host has its rules also if the processor itself makes small numbers zero. *)
  let in_other_mode source inputs =
    let plan = V.compile_source ~checker F32 (signature inputs) source in
    Fun.protect ~finally:(fun () -> V.close plan) (fun () -> bits (flushing (fun () -> V.execute plan inputs))) in
  let runs = in_other_mode :: List.map (fun device source -> f32_run ~device source) devices in
  let edges = Array.append f32_edges (Array.map (Int32.logor 0x80000000l) f32_edges) in
  let n = Array.length edges and more = 20_000 and state = Random.State.make [|72|] in
  let int = Random.State.int state in
  let number exponent = Int32.logor (Int32.shift_left (Int32.of_int (max 0 (min 254 exponent))) 23)
    (Int32.logand (Random.State.bits32 state) 0x807fffffl) in
  let pairs = Array.init (n*n+more) (fun i ->
    if i < n*n then edges.(i/n),edges.(i mod n) else match i mod 4 with
      | 0 -> Random.State.bits32 state,Random.State.bits32 state
      | 1 -> let e = 1 + int 126 in number e,number (127-e + int 3)   (* a product near 2^-126 *)
      | 2 -> number (int 4),number (int 4)                            (* a sum near it *)
      | _ -> let e = int 255 in number e,number (e + int 50 - 25)) in
  let x = floats (Array.map fst pairs) and y = floats (Array.map snd pairs) in
  let inputs = [|"x",x;"y",y;"s",tensor_f32 ~shape:[||] [|-3.|]|] in
  List.iter (fun (what,source,definition) ->
    let p = Kernel.compile F32 (signature inputs) definition in
    let expected = bits (execute p inputs) in
    close_program p;
    List.iter (fun run ->
      Array.iteri (fun i found ->
        if not (same found expected.(i)) then
          let x,y = pairs.(i) in
          failwith (Printf.sprintf "%s of %08lx and %08lx is %08lx, not %08lx" what x y found expected.(i)))
        (run source inputs)) runs) [
    "the sum",[%verified fun x y s -> let _ = s in x + y],[%scone fun x y s -> let _ = s in x + y];
    "the difference",[%verified fun x y s -> let _ = s in x - y],[%scone fun x y s -> let _ = s in x - y];
    "the product",[%verified fun x y s -> let _ = s in x * y],[%scone fun x y s -> let _ = s in x * y];
    "the minimum",[%verified fun x y s -> let _ = s in min x y],[%scone fun x y s -> let _ = s in min x y];
    "the maximum",[%verified fun x y s -> let _ = s in max x y],[%scone fun x y s -> let _ = s in max x y];
    "the positive part",[%verified fun x y s -> let _ = y in let _ = s in max x 0.],
      [%scone fun x y s -> let _ = y in let _ = s in max x 0.];
    "the negative part of a product",[%verified fun x y s -> let _ = s in min 0. (x*y)],
      [%scone fun x y s -> let _ = s in min 0. (x*y)];
    (* Nothing is contracted, moved or left out. *)
    "a product and a sum",[%verified fun x y s -> x*y + s],[%scone fun x y s -> x*y + s];
    "a product less a product",[%verified fun x y s -> x*y - x*s],[%scone fun x y s -> x*y - x*s];
    "sums from both sides",[%verified fun x y s -> (x + y) + s - (x + (y + s))],
      [%scone fun x y s -> (x + y) + s - (x + (y + s))];
    "neutral operands",[%verified fun x y s -> let _ = s in (x + 0.)*1. - (0. - y)*(-1.)],
      [%scone fun x y s -> let _ = s in (x + 0.)*1. - (0. - y)*(-1.)];
    (* Each of these changes a subnormal number to zero, and no other number but its sign. *)
    "one times a number",[%verified fun x y s -> let _ = y in let _ = s in 1.*x],[%scone fun x y s -> let _ = y in let _ = s in 1.*x];
    "a number times -1",[%verified fun x y s -> let _ = y in let _ = s in x*(-1.)],[%scone fun x y s -> let _ = y in let _ = s in x*(-1.)];
    "a number plus -0",[%verified fun x y s -> let _ = y in let _ = s in x + (-0.)],[%scone fun x y s -> let _ = y in let _ = s in x + (-0.)];
    "a number less 0",[%verified fun x y s -> let _ = y in let _ = s in x - 0.],[%scone fun x y s -> let _ = y in let _ = s in x - 0.];
    "-0 less a number",[%verified fun x y s -> let _ = y in let _ = s in (-0.) - x],[%scone fun x y s -> let _ = y in let _ = s in (-0.) - x];
    (* A compiler that computes with literals itself follows other rules. *)
    "literals",[%verified fun x y s -> let _ = y in let _ = s in x*0. + 1e-30*1e-10],
      [%scone fun x y s -> let _ = y in let _ = s in x*0. + 1e-30*1e-10];
    "a factor of literals",[%verified fun x y s -> let _ = y in let _ = s in x*(2. - 1.)],
      [%scone fun x y s -> let _ = y in let _ = s in x*(2. - 1.)]];
  (* The terms of a matrix product are near 2^-126, or of any size. *)
  let rows = 48 and terms = 5 and columns = 40 in
  let matrix shape exponent = tensor_f32 ~shape (Array.init (shape.(0)*shape.(1)) (fun _ ->
    Int32.float_of_bits (if int 40 = 0 then edges.(int n) else number (exponent ())))) in
  List.iter (fun (what,left,right) ->
    let inputs = [|"x",matrix [|rows;terms|] left;"y",matrix [|terms;columns|] right|] in
    let p = Kernel.compile F32 (signature inputs) [%scone fun x y -> matmul x y] in
    let expected = bits (execute p inputs) in
    close_program p;
    List.iter (fun run ->
      Array.iteri (fun i found -> if not (same found expected.(i)) then
        failwith (Printf.sprintf "element %d of a product of %s is %08lx, not %08lx" i what found expected.(i)))
        (run [%verified fun x y -> matmul x y] inputs)) runs) [
    "small numbers",(fun () -> 62 + int 4),(fun () -> 63 + int 4);
    "all numbers",(fun () -> 1 + int 254),(fun () -> 1 + int 254);
    "similar numbers",(fun () -> 126 + int 3),(fun () -> 126 + int 3)];
  (* A view keeps a small number, whatever the processor does with one. *)
  require (Array.for_all2 same (in_other_mode [%verified fun x -> reshape ~shape:[|1;-1|] x] [|"x",floats edges|]) edges)
    "a view changes small numbers in another mode of the processor";
  (* The sum 2^-126 - 1.5 * 2^-126 is too small and becomes -0, but no product has
     this element. *)
  let inputs = [|"x",tensor_f32 ~shape:[|1;2|] [|0x1p-126;-0x1.8p-126|];"y",tensor_f32 ~shape:[|2;1|] [|1.;1.|]|] in
  List.iter (fun device ->
    require (f32_run ~device [%verified fun x y -> matmul x y] inputs = [|0l|]) "a product has the element -0") devices

(* The bits of the f16 number that is closest to an f32 number, and back, with integers. *)
let to_half x =
  let b = Int32.to_int x land 0xffffffff in
  let e = b lsr 23 land 255 and m = b land 0x7fffff in
  (b lsr 31) lsl 15 lor
    if e = 255 then if m = 0 then 0x7c00 else 0x7e00
    else if e = 0 then 0
    else
      (* The last digit of the result counts 2^unit. *)
      let unit = max (-24) (e-137) in
      let s = unit - (e-150) in
      min 0x7c00 ((unit+24) lsl 10 + if s > 25 then 0 else rounded (m lor 0x800000) s)
let of_half h =
  let e = h lsr 10 land 31 and m = h land 1023 in
  let positive =
    if e = 31 then if m = 0 then infinity else nan
    else Float.ldexp (float_of_int (if e = 0 then m else m+1024)) (max e 1 - 25) in
  Int32.bits_of_float (if h lsr 15 = 1 then -.positive else positive)
let through_half x = of_half (to_half x)

(* Every f16 number, and the f32 numbers in the middle of two of them and next to it. They go
   through both conversions in one stage and through a buffer, where two threads store
   neighbours. Other conversions are between operations that a compiler could exchange. *)
let half_rules () =
  let state = Random.State.make [|160|] in
  let halves = Array.init 0x7c01 Fun.id in
  let singles = Array.map of_half halves in
  let ties = Array.concat (List.init 0x7c00 (fun h ->
    (* No middle needs more than one digit more than an f16 number. *)
    let next = if h = 0x7bff then 65536. else Int32.float_of_bits singles.(h+1) in
    let middle = Int32.bits_of_float ((Int32.float_of_bits singles.(h) +. next) /. 2.) in
    [|Int32.pred middle;middle;Int32.succ middle|])) in
  let positive = Array.concat [singles;ties;f32_edges] in
  let xs = Array.concat [positive;Array.map (Int32.logor 0x80000000l) positive;
    Array.init 20_001 (fun _ -> Random.State.bits32 state)] in
  require (through_half 0x477fefffl = 0x477fe000l && through_half 0x477ff000l = 0x7f800000l && through_half 0x45003000l = 0x45004000l)
    "known conversions differ";
  let inputs = [|"x",floats xs|] in
  let agrees what expected found = Array.iteri (fun i found ->
    if not (same found expected.(i)) then
      failwith (Printf.sprintf "%s of %08lx is %08lx, not %08lx" what xs.(i) found expected.(i))) found in
  let in_other_mode ~fuse source inputs =
    let plan = V.compile_source ~checker ~fuse F32 (signature inputs) source in
    Fun.protect ~finally:(fun () -> V.close plan) (fun () -> bits (flushing (fun () -> V.execute plan inputs))) in
  let runs = (fun fuse source -> in_other_mode ~fuse source) :: List.map (fun device fuse source -> f32_run ~fuse ~device source) devices in
  let both = Array.map through_half xs in
  List.iter (fun run -> List.iter (fun fuse ->
    agrees "the conversion" both (run fuse [%verified fun x -> to_f32 (to_f16 x)] inputs)) [true;false]) runs;
  List.iter (fun (what,source,definition) ->
    let p = Kernel.compile F32 (signature inputs) definition in
    let expected = bits (execute p inputs) in
    close_program p;
    List.iter (fun run -> List.iter (fun fuse -> agrees what expected (run fuse source inputs)) [true;false]) runs) [
    "the conversion of a product",[%verified fun x -> to_f32 (to_f16 (x * 3.)) - x],[%scone fun x -> to_f32 (to_f16 (x * 3.)) - x];
    "a factor after a conversion",[%verified fun x -> to_f32 (to_f16 (to_f32 (to_f16 x) * 0.5)) * 2.],
      [%scone fun x -> to_f32 (to_f16 (to_f32 (to_f16 x) * 0.5)) * 2.];
    "the rounding of a sum",[%verified fun x -> to_f32 (to_f16 (x + 2049.)) - 2049.],[%scone fun x -> to_f32 (to_f16 (x + 2049.)) - 2049.];
    "converted literals",[%verified fun x -> min x (to_f32 (to_f16 65520.)) + to_f32 (to_f16 2049.)],
      [%scone fun x -> min x (to_f32 (to_f16 65520.)) + to_f32 (to_f16 2049.)];
    (* Each number with 1 and with three others, as a sum of f32 numbers that is rounded once. *)
    "f16 products of one term",[%verified fun x -> reshape ~shape:[|-1|] (to_f32 (matmul (to_f16 (reshape ~shape:[|-1;1|] x)) (to_f16 (reshape ~shape:[|1;1|] 1.))))],
      [%scone fun x -> reshape ~shape:[|-1|] (to_f32 (matmul (to_f16 (reshape ~shape:[|-1;1|] x)) (to_f16 (reshape ~shape:[|1;1|] 1.))))];
    "the extrema of converted numbers",[%verified fun x -> max (to_f32 (to_f16 x)) (min x (to_f32 (to_f16 (x * 2.))))],
      [%scone fun x -> max (to_f32 (to_f16 x)) (min x (to_f32 (to_f16 (x * 2.))))]]

(* The bits of the results of plans are those that the checker computes by the definition,
   for the graph in the evidence of the plan. *)
let definition () =
  let edges = Array.append f32_edges (Array.map (Int32.logor 0x80000000l) f32_edges) in
  let n = Array.length edges in
  let matrix rows columns = tensor_f32 ~shape:[|rows;columns|] (Array.init (rows*columns) (fun i ->
    Int32.float_of_bits edges.((if rows = n then i/columns + 7*(i mod columns) else i mod columns + 11*(i/columns)) mod n))) in
  let hex x = String.concat "" (Array.to_list (Array.map (Printf.sprintf "%08lx") (bits x))) in
  let column = matrix n 1 and row = matrix 1 n in
  List.iter (fun (what,source,x,y) ->
    let inputs = [|"x",x;"y",y|] in
    List.iter (fun (map,reduce) ->
      let plan = V.compile_source ~checker ~map ~reduce F32 (signature inputs) source in
      let result = hex (V.execute plan inputs) and graph = List.nth (V.evidence plan) 2 in
      V.close plan;
      let input = Unix.open_process_args_in checker [|checker;"value";graph;hex x;hex y|] in
      let expected = In_channel.input_all input in
      require (Unix.close_process_in input = Unix.WEXITED 0) ("no value of " ^ what);
      let expected = String.sub expected 6 (String.length result) in
      for i = 0 to String.length result / 8 - 1 do
        let word s = Int32.of_string ("0x" ^ String.sub s (8*i) 8) in
        if not (same (word result) (word expected)) then
          failwith (Printf.sprintf "element %d of %s is %08lx, not %08lx" i what (word result) (word expected))
      done) (if metal then V.[Host,Host;GPU,GPU;Host,GPU;GPU,Host] else V.[Host,Host])) [
    "the sums",[%verified fun x y -> x + y],column,row;
    "the differences",[%verified fun x y -> x - y],column,row;
    "the products",[%verified fun x y -> x * y],column,row;
    "the minima",[%verified fun x y -> min x y],column,row;
    "the maxima",[%verified fun x y -> max x y],column,row;
    "a view",[%verified fun x y -> let _ = y in reshape ~shape:[|1;-1|] x],column,row;
    "products between conversions",[%verified fun x y -> to_f32 (to_f16 (to_f32 (to_f16 x) * y))],column,row;
    "f16 products",[%verified fun x y -> to_f32 (matmul (to_f16 (x * 0x1p15)) (to_f16 y))],matrix n 3,matrix 3 n;
    "a sum of matrix products",[%verified fun x y -> sum ~axis:1 (matmul x y * 2. - 1.)],matrix n 5,matrix 5 n;
    "a sum of all elements",[%verified fun x y -> sum (max x (-1.)) + min 1. (sum (y * y))],matrix n 3,matrix 3 n]

(* The checker decides what is right, not the agreement of the host and the device. One word
   is changed in the answers of the host, of the device, or of both to the same number. A copy
   of the checker has no verdict yet. *)
external change_answers : int -> int -> unit = "trust_change_answers"
external answers : unit -> int = "trust_answers"
let agreement () =
  let inputs = [|"x",[|2|]|] in
  let contents = In_channel.with_open_bin checker In_channel.input_all in
  let first ?(source=[%verified fun x -> x * 2.]) ?(words=44*44) devices expected =
    let path = Filename.temp_file "scone-checker" "" in
    Fun.protect ~finally:(fun () -> change_answers 0 0; Sys.remove path) (fun () ->
      Out_channel.with_open_bin path (fun out -> output_string out contents);
      Unix.chmod path 0o700;
      let compile () = V.close (V.compile_source ~checker:path ~map:V.GPU F32 inputs source) in
      let message () = match compile () with
        | () -> "accepted"
        | exception Invalid_argument message -> message in
      (* The answers for all pairs of 44 numbers, or for the conversions of 56 numbers, twice each. *)
      change_answers words devices;
      let found = message () and count = answers () in
      require (count >= 2 && count mod 2 = 0) "the host and the device differ without a change";
      require (found = expected) (Printf.sprintf "changed answers %d: %s" devices found);
      change_answers 0 0;
      require (message () = expected) "the verdict was not kept") in
  first 0 "accepted";
  first 1 "this processor does not follow the f32 rules of verified plans";
  first 2 "this GPU does not follow the f32 rules of verified plans; use ~map:Host ~reduce:Host";
  first 3 "this processor does not follow the f32 rules of verified plans";
  (* The products of f16 numbers for all pairs of 56 numbers. *)
  first ~source:[%verified fun x -> to_f32 (to_f16 x)] ~words:(56*56) 2
    "this GPU does not follow the f32 rules of verified plans; use ~map:Host ~reduce:Host";
  let first = first ~source:[%verified fun x -> to_f32 (to_f16 x)] ~words:112 in
  first 0 "accepted";
  first 1 "this processor does not follow the f32 rules of verified plans";
  first 2 "this GPU does not follow the f32 rules of verified plans; use ~map:Host ~reduce:Host"

(* Every index is a sum of quotients, remainders and products. Here they are for
   all orders of four axes, for repeated axes, and for more elements than fit in
   16 bits. *)
let views () =
  let n = [|3;4;2;5|] and value = Array.fold_left (fun k i -> 10*k + i) 1 in
  let place shape i =
    let rest = ref i and result = Array.map (fun _ -> 0) shape in
    for axis = Array.length shape-1 downto 0 do
      result.(axis) <- !rest mod shape.(axis); rest := !rest/shape.(axis)
    done;
    result in
  let tensor shape f =
    tensor_i32 ~shape (Array.init (Array.fold_left ( * ) 1 shape) (fun i -> Int32.of_int (f (place shape i)))) in
  let rec orders = function
    | [] -> [[]]
    | axes -> List.concat_map (fun a -> List.map (List.cons a) (orders (List.filter ((<>) a) axes))) axes in
  let compile what inputs define text expected =
    let names = Array.map fst inputs in
    let source = V.source text (Kernel.make names define) in
    List.iter (fun device -> require (run ~device source inputs = bits expected) what) devices in
  List.iter (fun order ->
    let axes = Array.of_list order in
    let numbers = String.concat " " (List.map string_of_int order) in
    compile ("the order of axes " ^ numbers) [|"x",tensor n value|] (fun b -> transpose ~axes (input b 0))
      (Printf.sprintf "(program (x) (transpose (%s) (var x)))" numbers)
      (tensor (Array.map (Array.get n) axes) (fun at ->
        let from = Array.make 4 0 in
        Array.iteri (fun i axis -> from.(axis) <- at.(i)) axes;
        value from))) (orders [0;1;2;3]);
  for repeated = 0 to 15 do
    let one axis = repeated lsr axis land 1 = 1 in
    let shape = Array.mapi (fun axis n -> if one axis then 1 else n) n in
    compile (Printf.sprintf "repeated axes %d" repeated) [|"x",tensor n value;"y",tensor shape value|]
      (fun b -> sub (input b 0) (input b 1)) "(program (x y) (sub (var x) (var y)))"
      (tensor n (fun at -> value at - value (Array.mapi (fun axis i -> if one axis then 0 else i) at)))
  done;
  (* Sums along each axis, of the tensor and of all of its transposes. *)
  let sums shape axis f = tensor (Array.of_list (List.filteri (fun i _ -> i <> axis) (Array.to_list shape))) (fun at ->
    let total = ref 0 in
    for k = 0 to shape.(axis)-1 do
      total := !total + f (Array.init (Array.length shape) (fun i ->
        if i < axis then at.(i) else if i = axis then k else at.(i-1)))
    done;
    !total) in
  for axis = 0 to 3 do
    compile (Printf.sprintf "the sum along axis %d" axis) [|"x",tensor n value|] (fun b -> sum ~axis (input b 0))
      (Printf.sprintf "(program (x) (sum (%d) (var x)))" axis) (sums n axis value);
    List.iteri (fun i order -> if i mod 4 = axis then
      let axes = Array.of_list order in
      compile (Printf.sprintf "the sum along axis %d of a transpose" axis) [|"x",tensor n value|]
        (fun b -> sum ~axis (transpose ~axes (input b 0)))
        (Printf.sprintf "(program (x) (sum (%d) (transpose (%s) (var x))))" axis
          (String.concat " " (List.map string_of_int order)))
        (sums (Array.map (Array.get n) axes) axis (fun at ->
          let from = Array.make 4 0 in
          Array.iteri (fun i axis -> from.(axis) <- at.(i)) axes;
          value from))) (orders [0;1;2;3])
  done;
  let rows = 257 and columns = 1031 in
  for axis = 0 to 1 do
    let value at = (at.(0)*100_003 + at.(1)*7) land 0xffff in
    compile (Printf.sprintf "many terms along axis %d" axis) [|"x",tensor [|rows;columns|] value|]
      (fun b -> sum ~axis (input b 0)) (Printf.sprintf "(program (x) (sum (%d) (var x)))" axis)
      (sums [|rows;columns|] axis value)
  done;
  compile "a large transpose" [|"x",tensor [|rows;columns|] (fun at -> at.(0)*100_000 + at.(1))|]
    (fun b -> transpose (input b 0)) "(program (x) (transpose (var x)))"
    (tensor [|columns;rows|] (fun at -> at.(1)*100_000 + at.(0)))

(* The host computes up to 256 elements or terms at once. Here are lengths around this number,
   indices that begin again in the middle of a block, and formulas that need many blocks. *)
let blocks () =
  let value k i = Int32.of_int (i*i*(k+3) + 1009*k - 777*i) in
  let sizes = [1;3;255;256;257;600] in
  List.iter (fun n -> List.iter (fun m ->
    let x i j = value 0 (i*m+j) and y i j = value 1 (i*n+j) and b j = value 2 j in
    let inputs = [|"x",tensor_i32 ~shape:[|n;m|] (Array.init (n*m) (value 0));
      "y",tensor_i32 ~shape:[|m;n|] (Array.init (m*n) (value 1));"b",vector (Array.init m (value 2))|] in
    let agree what source count expected =
      require (run source inputs = Array.init count expected) (Printf.sprintf "%s of %d and %d elements" what n m) in
    let total count term =
      let sum = ref 0l in
      for k = 0 to count-1 do sum := Int32.add !sum (term k) done;
      !sum in
    let open Int32 in
    agree "a difference" [%verified fun x y b -> (x - transpose y)*3 + b] (Stdlib.( * ) n m) (fun k ->
      let i = k/m and j = k mod m in add (mul (sub (x i j) (y j i)) 3l) (b j));
    agree "the sums of rows" [%verified fun x y b -> let _ = b in sum ~axis:1 (x * transpose y)] n (fun i ->
      total m (fun j -> mul (x i j) (y j i)));
    agree "the sums of columns" [%verified fun x y b -> sum ~axis:0 (b - x * transpose y)] m (fun j ->
      total n (fun i -> sub (b j) (mul (x i j) (y j i))));
    agree "a sum across rows" [%verified fun x y b -> let _ = b in sum ~axis:0 (reshape ~shape:[|-1;1|] (transpose x * y))] 1 (fun _ ->
      total (Stdlib.( * ) n m) (fun k -> let j = k/n and i = k mod n in mul (x i j) (y j i)))) sizes) sizes;
  let state = Random.State.make [|256|] in
  List.iter (fun n ->
    let xs = Array.init n (value 0) in
    require (run [%verified fun x -> let f a = x - a*3 in f (f (f (f (f (f (f (f x)))))))] [|"x",vector xs|] =
        Array.map (fun x -> let f a = Int32.(sub x (mul a 3l)) in f (f (f (f (f (f (f (f x)))))))) xs)
      (Printf.sprintf "operands in nine blocks, %d elements" n);
    (* A move keeps all bits on the host, also those of a NaN, and also if the processor makes small
       numbers zero. *)
    let x = tensor_f32 ~shape:[|n;3|] (Array.init (3*n) (fun i ->
      let any = Random.State.bits32 state in
      Int32.(float_of_bits (match i mod 3 with 0 -> any | 1 -> logor 0x7f800000l any | _ -> logand 0x807fffffl any)))) in
    let expected = Array.init (3*n) (fun k -> (bits x).(k mod n*3 + k/n)) in
    let plan = V.compile_source ~checker F32 [|"x",[|n;3|]|] [%verified fun x -> transpose x] in
    let moved () = bits (V.execute plan [|"x",x|]) = expected in
    require (moved () && flushing moved) (Printf.sprintf "a move of %d numbers changes their bits" (3*n));
    V.close plan;
    (* Products with n terms for each element, and with n elements in a row. *)
    let number _ = Random.State.float state 2. -. 1. in
    let inputs = [|"x",tensor_f32 ~shape:[|3;n|] (Array.init (3*n) number);"y",tensor_f32 ~shape:[|n;3|] (Array.init (3*n) number)|] in
    List.iter (fun (what,source,definition) ->
      let p = Kernel.compile F32 (signature inputs) definition in
      let expected = bits (execute p inputs) in
      close_program p;
      require (Array.for_all2 same (f32_run ~device:V.Host source inputs) expected) (Printf.sprintf "%s of %d" what n)) [
      "a product with terms",[%verified fun x y -> matmul x y],[%scone fun x y -> matmul x y];
      "a product with rows",[%verified fun x y -> matmul y x],[%scone fun x y -> matmul y x]]) sizes

(* No two of eight sources can be exchanged, and a scalar is not a vector. *)
let sources () =
  let value k i = Int32.of_int ((k+1)*1009 + i*i*(k+3)) in
  let data = Array.init 8 (fun k -> Array.init 40 (value k)) in
  let inputs = Array.mapi (fun k name -> name,if k = 3 then scalar (value k 0) else vector data.(k))
    [|"a";"b";"c";"d";"e";"f";"g";"h"|] in
  let at k i = if k = 3 then value k 0 else value k i in
  let expected = Array.init 40 (fun i ->
    let result = ref (at 0 i) in
    for k = 1 to 7 do result := Int32.sub (Int32.mul !result 3l) (at k i) done;
    !result) in
  List.iter (fun device ->
    require (run ~device [%verified fun a b c d e f g h ->
      let next x y = x*3 - y in next (next (next (next (next (next (next a b) c) d) e) f) g) h] inputs = expected)
      "exchanged sources") devices

(* A long chain in which each stage needs the one before, in few buffers. The
   order of the stages and every thread of them matter. *)
let order () =
  let steps = 60 and n = 50_003 in
  let xs = Array.init n Int32.of_int and ys = Array.init n (fun i -> Int32.of_int (7*i+1)) in
  let expected =
    let a = ref (Array.copy xs) and b = ref (Array.copy ys) in
    for _ = 1 to steps do
      let next = Array.map2 (fun a b -> Int32.sub (Int32.mul b 3l) a) !a !b in
      a := !b; b := next
    done;
    !b in
  let define builder =
    let a = ref (input builder 0) and b = ref (input builder 1) in
    for _ = 1 to steps do
      let next = sub (mul !b (i32 builder 3l)) !a in
      a := !b; b := next
    done;
    !b in
  let rec chain k a b =
    if k = steps then Printf.sprintf "(var %s)" b
    else Printf.sprintf "(let ((v%d (sub (mul (var %s) (int 3)) (var %s)))) %s)" k b a
      (chain (k+1) b (Printf.sprintf "v%d" k)) in
  let source = V.source ("(program (x y) " ^ chain 0 "x" "y" ^ ")") (Kernel.make [|"x";"y"|] define) in
  let inputs = [|"x",vector xs;"y",vector ys|] in
  List.iter (fun device ->
    let plan = V.compile_source ~checker ~map:device ~fuse:false I32 (signature inputs) source in
    for _ = 1 to 3 do
      require (bits (V.execute plan inputs) = expected) "a chain of dependent stages"
    done;
    V.close plan) devices

(* The rules of f32 need the rounding to nearest on the host. C code can change it
   for a thread. Then the host stops instead of computing other numbers, and the GPU
   gives the same bits as before. *)
external set_rounding : int -> unit = "trust_set_rounding"
let f32_rounding () =
  let one x = tensor_f32 ~shape:[|1;1|] [|x|] in
  let inputs = [|"x",one 1.;"w",one 1.;"b",tensor_f32 ~shape:[|1|] [|0x1p-30|]|] in
  let source = [%verified fun x w b -> matmul x w + b] in
  let layer device = V.compile_source ~checker ~map:device ~reduce:device F32 (signature inputs) source in
  let expected = [|0x3f800000l|] in
  let refused what f = match f () with
    | exception Invalid_argument message when message = "f32 stages on the host need the rounding mode to nearest" -> ()
    | exception e -> failwith (what ^ " failed with " ^ Printexc.to_string e)
    | _ -> failwith (what ^ " ran with another rounding") in
  let integers = [|"x",vector [|1l;2l|]|] in
  let host = layer V.Host in
  let other mode f = set_rounding mode; Fun.protect ~finally:(fun () -> set_rounding 0) f in
  List.iter (fun mode -> other mode (fun () ->
    refused "a host plan" (fun () -> V.execute host inputs);
    (* No f32 plan has used the device yet, so this one has to compare it with the host. *)
    if metal then refused "the comparison with the device" (fun () -> V.close (layer V.GPU));
    require (run [%verified fun x -> x + 1] integers = [|2l;3l|]) "i32 needs no rounding")) [1;2;3];
  require (bits (V.execute host inputs) = expected) "the host differs after another rounding";
  V.close host;
  if metal then begin
    let device = layer V.GPU in
    let mixed = V.compile_source ~checker ~map:V.Host ~reduce:V.GPU F32 (signature inputs) source in
    List.iter (fun mode -> other mode (fun () ->
      refused "a plan with one host stage" (fun () -> V.execute mixed inputs);
      require (bits (V.execute device inputs) = expected) "the device depends on the rounding of the host")) [1;2;3];
    require (bits (V.execute mixed inputs) = expected) "a mixed plan differs after another rounding";
    V.close device; V.close mixed
  end

(* Copies keep every bit, for all lengths. *)
let copies () =
  let state = Random.State.make [|68|] in
  List.iter (fun n ->
    let xs = Array.init n (fun _ -> Random.State.bits32 state) in
    List.iter (fun device ->
      (* No operation, so subnormal f32 numbers stay. *)
      require (Array.for_all2 same (f32_run ~device [%verified fun x -> reshape ~shape:[|1;-1|] x] [|"x",floats xs|]) xs)
        (Printf.sprintf "a copy of %d f32 elements" n);
      (* The f16 numbers in the middle have a buffer, whose last bytes can be half of a word. *)
      require (Array.for_all2 same (f32_run ~fuse:false ~device [%verified fun x -> to_f32 (to_f16 x)] [|"x",floats xs|])
          (Array.map through_half xs))
        (Printf.sprintf "a copy of %d f16 elements" n);
      require (run ~device [%verified fun x -> x + 0] [|"x",vector xs|] = xs)
        (Printf.sprintf "a copy of %d elements" n)) devices) [0;1;3;64;1023;65_537]

(* Runs at the same time do not disturb each other, nor does other work that
   takes and returns memory of the same size. *)
let isolation () =
  let n = 1000 in
  let verified k device = Domain.spawn (fun () ->
    let source = [%verified fun x s -> let y = x*s in sum (y*y) - y] in
    let xs = Array.init n (fun i -> Int32.of_int (i*k-300)) and s = Int32.of_int (k+2) in
    let inputs = [|"x",vector xs;"s",scalar s|] in
    let ys = Array.map (Int32.mul s) xs in
    let total = Array.fold_left (fun t y -> Int32.add t (Int32.mul y y)) 0l ys in
    let expected = Array.map (Int32.sub total) ys in
    let plan = V.compile_source ~checker ~map:device ~reduce:device ~fuse:false I32 (signature inputs) source in
    for _ = 1 to 12 do
      require (bits (V.execute plan inputs) = expected) "a run disturbed by another"
    done;
    V.close plan) in
  let stop = Atomic.make false in
  let other = Domain.spawn (fun () ->
    let p = Kernel.compile I32 [|"x",[|n|]|] [%scone fun x -> x*5 + 1] in
    let x = vector (Array.make n 9l) in
    let run,close = if metal then begin
        let session = Session.create p in
        (fun () -> Device.to_tensor (Session.launch session [|"x",Device.of_tensor x|])),
        (fun () -> Session.close session)
      end else (fun () -> execute p [|"x",x|]),ignore in
    while not (Atomic.get stop) do
      require (bits (run ()) = Array.make n 46l) "other work disturbed by a run"
    done;
    close (); close_program p) in
  let runs = List.concat_map (fun device -> [verified 1 device;verified 5 device]) devices in
  Fun.protect ~finally:(fun () -> Atomic.set stop true; Domain.join other) (fun () -> List.iter Domain.join runs)

let%kernel double (x : i32 input) (y : i32 output) =
  requires (group_count.y = 1 && group_count.z = 1);
  let i = global_id.x in
  if i < Array.length x && i < Array.length y then y.(i) <- x.(i) + x.(i)

(* Must be last, since a process cannot go back. *)
let only_proofs () =
  let x = vector [|1l;2l;3l|] in
  let inputs = [|"x",x|] in
  let p = Kernel.compile I32 [|"x",[|3|]|] [%scone fun x -> x + 1] in
  let graph = V.compile ~checker p in
  let kernel = Compute.compile ~backend:CPU double in
  let safe = Compute.compile_verified ~backend:CPU double in
  let source = [%verified fun x -> x + 1] in
  let plan = V.compile_source ~checker I32 [|"x",[|3|]|] source in
  let buffers () = Compute.Buffer.(of_array I32 [|1l|],create I32 1) in
  let entries = [
    "execute",(fun () -> ignore (execute p inputs));
    "execute_all",(fun () -> ignore (execute_all p inputs));
    "Compute.launch",(fun () -> let a,b = buffers () in Compute.launch kernel ~groups:(1,1,1) a b);
    "Compute.launch_verified",(fun () -> let a,b = buffers () in Compute.launch_verified safe ~groups:(1,1,1) a b);
    "Verified.compile",(fun () -> V.close (V.compile ~checker p));
    "a plan of a graph",(fun () -> ignore (V.execute graph inputs))] in
  (* Sessions need Metal. *)
  let sessions,close = if not metal then [],ignore else begin
      let session = Session.create p and device = [|"x",Device.of_tensor x|] in
      ["Session.create",(fun () -> Session.close (Session.create p));
       "Session.run",(fun () -> ignore (Session.run session inputs));
       "Session.run_with_statistics",(fun () -> ignore (Session.run_with_statistics session inputs));
       "Session.run_all",(fun () -> ignore (Session.run_all session inputs));
       "Session.launch",(fun () -> ignore (Session.launch session device));
       "Session.launch_all",(fun () -> ignore (Session.launch_all session device));
       "Session.profile",(fun () -> ignore (Session.profile ~runs:1 session device))],
      (fun () -> Session.close session)
    end in
  let entries = entries @ sessions in
  List.iter (fun (_,run) -> run ()) entries;
  require (not (V.proofs_required ())) "proofs were required too early";
  V.require_proofs ();
  V.require_proofs ();
  require (V.proofs_required ()) "proofs are not required";
  List.iter (fun (name,run) -> match run () with
    | exception Invalid_argument message when message = "this process runs only programs with a proof" -> ()
    | exception e -> failwith (name ^ " failed with " ^ Printexc.to_string e)
    | () -> failwith (name ^ " ran without a proof")) entries;
  require (bits (V.execute plan inputs) = [|2l;3l;4l|] && run source inputs = [|2l;3l;4l|])
    "a proven program was stopped";
  let ones shape = tensor_f32 ~shape (Array.make (Array.fold_left ( * ) 1 shape) 1.) in
  List.iter (fun device ->
    let layer = f32_run ~device [%verified fun x w b -> matmul x w + b]
      [|"x",ones [|2;3|];"w",ones [|3;1|];"b",ones [|1|]|] in
    require (layer = Array.make 2 (Int32.bits_of_float 4.)) "a proven layer was stopped") devices;
  List.iter V.close [graph;plan];
  close (); Compute.close kernel; Compute.close_verified safe; close_program p

let () =
  if Array.mem "--require-metal" Sys.argv then require metal "Metal unavailable";
  List.iter (fun (name,test) -> test (); Printf.printf "%s passed\n%!" name) ([
    "text",text; "checkers",checkers; "host_forms",forms V.Host]
    @ (if metal then ["metal_forms",forms V.GPU] else [])
    @ ["doubles",doubles; "conversions",conversions; "f32_rounding",f32_rounding; "f32_rules",f32_rules; "half_rules",half_rules; "definition",definition]
    @ (if metal then ["agreement",agreement] else [])
    @ ["views",views; "blocks",blocks;
      "sources",sources; "order",order; "copies",copies; "isolation",isolation; "only_proofs",only_proofs]);
  Printf.printf "Assumptions of the proofs, %s passed\n" (if metal then "CPU and Metal" else "CPU only")
