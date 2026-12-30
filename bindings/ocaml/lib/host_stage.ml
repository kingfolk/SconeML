(* Written by proof/Scone/Host.lean, which also proves what it computes. *)
type operation = Plus | Minus | Times | Minimum | Maximum
type index =
  | Thread (* i, the element of the output *)
  | Term (* the position in a sum *)
  | Number of int
  | Sum of index * index
  | Product of index * int
  | Quotient of index * int
  | Remainder of index * int
type formula =
  | Load of int * index (* an element of a source *)
  | Word of int32 (* the number with these bits *)
  | Apply of operation * formula * formula
  | Padded of index * int (* one of the first source, or zero past the length *)

(* The elements of a tensor, as the bits of the numbers. Nothing converts them. *)
type words = (int32, Bigarray.int32_elt, Bigarray.c_layout) Bigarray.Array1.t
let get (words : words) i = words.{i}

(* The operations on them. *)
type numbers = {
  float : bool;
  add : int32 -> int32 -> int32;
  sub : int32 -> int32 -> int32;
  mul : int32 -> int32 -> int32;
  minimum : int32 -> int32 -> int32;
  maximum : int32 -> int32 -> int32;
}

let i32 =
  { float = false; add = Int32.add; sub = Int32.sub; mul = Int32.mul;
    minimum = Int32.min; maximum = Int32.max }

(* An operation on f32 numbers is one on OCaml floats, which have enough digits: rounding to
   them first changes no result. Exact numbers below 2^-126 become zeros, before and after it.
   A conversion on a processor that does this for all f32 numbers changes nothing more. *)
let flush x = if Float.abs x < 0x1p-126 then Float.copy_sign 0. x else x
let apply op a b =
  let x = Int32.float_of_bits a and y = Int32.float_of_bits b in
  Int32.bits_of_float (flush (op (flush x) (flush y)))
let f32 =
  { float = true; add = apply ( +. ); sub = apply ( -. ); mul = apply ( *. );
    minimum = apply Float.min; maximum = apply Float.max }

let rec place = function
  | Thread -> "(global_id 0)"
  | Term -> "term"
  | Number n -> "(u32 " ^ (string_of_int n) ^ ")"
  | Sum (a,b) -> "(add " ^ (place a) ^ " " ^ (place b) ^ ")"
  | Product (a,n) -> "(mul " ^ (place a) ^ " (u32 " ^ (string_of_int n) ^ "))"
  | Quotient (a,n) -> "(div " ^ (place a) ^ " (u32 " ^ (string_of_int n) ^ "))"
  | Remainder (a,n) -> "(rem " ^ (place a) ^ " (u32 " ^ (string_of_int n) ^ "))"

let rec index i term = function
  | Thread -> i
  | Term -> term
  | Number n -> n
  | Sum (a,b) -> (index i term a) + (index i term b)
  | Product (a,n) -> (index i term a) * n
  | Quotient (a,n) -> (index i term a) / n
  | Remainder (a,n) -> (index i term a) mod n

let rec text float gpu = function
  | Load (k,at) -> "(load x" ^ (string_of_int k) ^ " " ^ (place at) ^ ")"
  | Word bits -> if float then (if gpu then ("(bits f32 (add (u32 " ^ (Printf.sprintf "%lu" bits) ^ ") (sub (group_count 1) (u32 1))))") else ("(f32 0x" ^ (Printf.sprintf "%08lx" bits) ^ ")")) else ("(i32 " ^ (Int32.to_string bits) ^ ")")
  | Apply (Plus,a,b) -> "(add " ^ (text float gpu a) ^ " " ^ (text float gpu b) ^ ")"
  | Apply (Minus,a,b) -> "(sub " ^ (text float gpu a) ^ " " ^ (text float gpu b) ^ ")"
  | Apply (Times,a,b) -> "(mul " ^ (text float gpu a) ^ " " ^ (text float gpu b) ^ ")"
  | Apply (Minimum,a,b) -> "(minimum " ^ (text float gpu a) ^ " " ^ (text float gpu b) ^ ")"
  | Apply (Maximum,a,b) -> "(maximum " ^ (text float gpu a) ^ " " ^ (text float gpu b) ^ ")"
  | Padded (at,n) ->
    let j = place at in
    "(select (lt " ^ j ^ " (u32 " ^ (string_of_int n) ^ ")) (load x0 " ^ j ^ (if float then (if gpu then ") (bits f32 (add (u32 0) (sub (group_count 1) (u32 1)))))" else ") (f32 0x00000000))") else ") (i32 0))")

let rec eval numbers sources i term = function
  | Load (k,at) -> get sources.(k) (index i term at)
  | Word bits -> bits
  | Apply (Plus,a,b) -> numbers.add (eval numbers sources i term a) (eval numbers sources i term b)
  | Apply (Minus,a,b) -> numbers.sub (eval numbers sources i term a) (eval numbers sources i term b)
  | Apply (Times,a,b) -> numbers.mul (eval numbers sources i term a) (eval numbers sources i term b)
  | Apply (Minimum,a,b) -> numbers.minimum (eval numbers sources i term a) (eval numbers sources i term b)
  | Apply (Maximum,a,b) -> numbers.maximum (eval numbers sources i term a) (eval numbers sources i term b)
  | Padded (at,n) ->
    let j = index i term at in
    if j < n then (get sources.(0) j) else 0l

let code numbers guard terms formula =
  "host " ^ (if numbers.float then "f32" else "i32") ^ " " ^ string_of_int guard ^ " "
  ^ (match terms with None -> "" | Some n -> "sum " ^ string_of_int n ^ " ")
  ^ text numbers.float false formula

let sum numbers n f =
  let rec from term total =
    if term < n then from (term + 1) (numbers.add total (f term))
    else numbers.add total 0l
  in
  from 0 0l

let stage numbers sources guard terms formula =
  Bigarray.(Array1.init Int32 C_layout) guard (fun i ->
      match terms with
      | None -> eval numbers sources i 0 formula
      | Some n -> sum numbers n (fun term -> eval numbers sources i term formula))
