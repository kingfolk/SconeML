(* Written by proof/Scone/Host.lean, which also proves what it computes. *)
type operation = Plus | Minus | Times
type formula =
  | Load of int * bool (* element i of a source, or the only one of a scalar *)
  | Word of int32
  | Apply of operation * formula * formula
  | Padded of bool * int (* element 2i or 2i+1, or zero past the length *)

let rec text = function
  | Load (k,scalar) -> "(load x" ^ (string_of_int k) ^ (if scalar then " (u32 0))" else " (global_id 0))")
  | Word bits -> "(i32 " ^ (Int32.to_string bits) ^ ")"
  | Apply (Plus,a,b) -> "(add " ^ (text a) ^ " " ^ (text b) ^ ")"
  | Apply (Minus,a,b) -> "(sub " ^ (text a) ^ " " ^ (text b) ^ ")"
  | Apply (Times,a,b) -> "(mul " ^ (text a) ^ " " ^ (text b) ^ ")"
  | Padded (right,n) ->
    let j = if right then "(add (mul (global_id 0) (u32 2)) (u32 1))" else "(mul (global_id 0) (u32 2))" in
    "(select (lt " ^ j ^ " (u32 " ^ (string_of_int n) ^ ")) (load x0 " ^ j ^ ") (i32 0))"

let rec eval sources i = function
  | Load (k,scalar) -> sources.(k).(if scalar then 0 else i)
  | Word bits -> bits
  | Apply (Plus,a,b) -> Int32.add (eval sources i a) (eval sources i b)
  | Apply (Minus,a,b) -> Int32.sub (eval sources i a) (eval sources i b)
  | Apply (Times,a,b) -> Int32.mul (eval sources i a) (eval sources i b)
  | Padded (right,n) ->
    let j = if right then ((2 * i) + 1) else (2 * i) in
    if j < n then sources.(0).(j) else 0l

let code guard formula = "host " ^ string_of_int guard ^ " " ^ text formula
let stage sources guard formula = Array.init guard (fun i -> eval sources i formula)
