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
  | Half of formula (* the closest f16 number, which is an f32 number too *)
  | Full of formula (* an f16 number as an f32 number *)

(* From the bits of an f32 number to those of the closest f16 number, and back. *)
let narrow word =
  let bits = Int32.to_int word land 0xffffffff in
  let sign = (bits / 0x80000000) * 32768 in
  let a = bits mod 0x80000000 in
  if 0x7f800000 < a then 32256
  else if 0x477fefff < a then (sign + 31744)
  else if a < 0x33000000 then sign
  else let e = a / 0x00800000 in
  let d = 0x00800000 + (a mod 0x00800000) in
  let k = if e < 113 then 113
  else e in
  let step = 1 lsl ((k + 13) - e) in
  let q = d / step in
  let r = 2 * (d mod step) in
  let up = if step < r then 1
  else if r < step then 0
  else q mod 2 in
  (sign + ((k - 113) * 1024)) + (q + up)
let widen bits =
  let sign = (bits / 32768) * 0x80000000 in
  let e = (bits / 1024) mod 32 in
  let d = bits mod 1024 in
  let a = if 30 < e then (if d < 1 then 0x7f800000 else 0x7fc00000)
  else if e < 1 then (Int32.to_int (Int32.bits_of_float (Float.of_int d *. 0x1p-24)))
  else ((e + 112) * 0x00800000) + (d * 8192) in
  Int32.of_int (sign + a)

(* The elements of a tensor, as the bits of the numbers. All f16 numbers are converted to
   f32 when they are read, and a number is rounded when it is stored as f16. *)
type words = (int32, Bigarray.int32_elt, Bigarray.c_layout) Bigarray.Array1.t
type halves = (int, Bigarray.int16_unsigned_elt, Bigarray.c_layout) Bigarray.Array1.t
type elements = Words of words | Halves of halves
let get elements i = match elements with
  | Words words -> words.{i}
  | Halves halves -> widen halves.{i}

(* The operations on them. *)
type numbers = {
  float : bool;
  add : int32 -> int32 -> int32;
  sub : int32 -> int32 -> int32;
  mul : int32 -> int32 -> int32;
  minimum : int32 -> int32 -> int32;
  maximum : int32 -> int32 -> int32;
  half : int32 -> int32;
}

let i32 =
  { float = false; add = Int32.add; sub = Int32.sub; mul = Int32.mul;
    minimum = Int32.min; maximum = Int32.max; half = Fun.id }

(* An operation on f32 numbers is one on OCaml floats, which have enough digits: rounding to
   them first changes no result. Exact numbers below 2^-126 become zeros, before and after it.
   A conversion on a processor that does this for all f32 numbers changes nothing more. *)
let flush x = if Float.abs x < 0x1p-126 then Float.copy_sign 0. x else x
let apply op a b =
  let x = Int32.float_of_bits a and y = Int32.float_of_bits b in
  Int32.bits_of_float (flush (op (flush x) (flush y)))
let f32 =
  { float = true; add = apply ( +. ); sub = apply ( -. ); mul = apply ( *. );
    minimum = apply Float.min; maximum = apply Float.max;
    half = fun word -> widen (narrow word) }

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
  | Half a -> "(convert f16 " ^ (text float gpu a) ^ ")"
  | Full a -> "(convert f32 " ^ (text float gpu a) ^ ")"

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
  | Half a -> numbers.half (eval numbers sources i term a)
  | Full a -> eval numbers sources i term a

(* With `half` the output has f16 numbers. Only f32 stages have such an output. *)
let code numbers half guard terms formula =
  "host " ^ (if numbers.float then "f" else "i") ^ (if half then "16 " else "32 ")
  ^ string_of_int guard ^ " "
  ^ (match terms with None -> "" | Some n -> "sum " ^ string_of_int n ^ " ")
  ^ text numbers.float false formula

let sum numbers n f =
  let rec from term total =
    if term < n then from (term + 1) (numbers.add total (f term))
    else numbers.add total 0l
  in
  from 0 0l

let stage numbers half sources guard terms formula =
  let value i = match terms with
    | None -> eval numbers sources i 0 formula
    | Some n -> sum numbers n (fun term -> eval numbers sources i term formula)
  in
  if half then
    Halves (Bigarray.(Array1.init Int16_unsigned C_layout) guard (fun i -> narrow (value i)))
  else Words (Bigarray.(Array1.init Int32 C_layout) guard value)
