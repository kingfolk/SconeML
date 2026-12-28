(* Written by proof/Scone/Host.lean, which also proves what it computes. *)
type operation = Plus | Minus | Times
type index =
  | Thread (* i, the element of the output *)
  | Number of int
  | Sum of index * index
  | Product of index * int
  | Quotient of index * int
  | Remainder of index * int
type formula =
  | Load of int * index (* an element of a source *)
  | Word of int32
  | Apply of operation * formula * formula
  | Padded of index * int (* one of the first source, or zero past the length *)

let rec place = function
  | Thread -> "(global_id 0)"
  | Number n -> "(u32 " ^ (string_of_int n) ^ ")"
  | Sum (a,b) -> "(add " ^ (place a) ^ " " ^ (place b) ^ ")"
  | Product (a,n) -> "(mul " ^ (place a) ^ " (u32 " ^ (string_of_int n) ^ "))"
  | Quotient (a,n) -> "(div " ^ (place a) ^ " (u32 " ^ (string_of_int n) ^ "))"
  | Remainder (a,n) -> "(rem " ^ (place a) ^ " (u32 " ^ (string_of_int n) ^ "))"

let rec index i = function
  | Thread -> i
  | Number n -> n
  | Sum (a,b) -> (index i a) + (index i b)
  | Product (a,n) -> (index i a) * n
  | Quotient (a,n) -> (index i a) / n
  | Remainder (a,n) -> (index i a) mod n

let rec text = function
  | Load (k,at) -> "(load x" ^ (string_of_int k) ^ " " ^ (place at) ^ ")"
  | Word bits -> "(i32 " ^ (Int32.to_string bits) ^ ")"
  | Apply (Plus,a,b) -> "(add " ^ (text a) ^ " " ^ (text b) ^ ")"
  | Apply (Minus,a,b) -> "(sub " ^ (text a) ^ " " ^ (text b) ^ ")"
  | Apply (Times,a,b) -> "(mul " ^ (text a) ^ " " ^ (text b) ^ ")"
  | Padded (at,n) ->
    let j = place at in
    "(select (lt " ^ j ^ " (u32 " ^ (string_of_int n) ^ ")) (load x0 " ^ j ^ ") (i32 0))"

let rec eval sources i = function
  | Load (k,at) -> sources.(k).(index i at)
  | Word bits -> bits
  | Apply (Plus,a,b) -> Int32.add (eval sources i a) (eval sources i b)
  | Apply (Minus,a,b) -> Int32.sub (eval sources i a) (eval sources i b)
  | Apply (Times,a,b) -> Int32.mul (eval sources i a) (eval sources i b)
  | Padded (at,n) ->
    let j = index i at in
    if j < n then sources.(0).(j) else 0l

let code guard formula = "host " ^ string_of_int guard ^ " " ^ text formula
let stage sources guard formula = Array.init guard (fun i -> eval sources i formula)
