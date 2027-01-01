(* Written by proof/Scone/Blocks.lean, which also proves what it computes. *)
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

let rec place = function
  | Thread -> "(global_id 0)"
  | Term -> "term"
  | Number n -> "(u32 " ^ (string_of_int n) ^ ")"
  | Sum (a,b) -> "(add " ^ (place a) ^ " " ^ (place b) ^ ")"
  | Product (a,n) -> "(mul " ^ (place a) ^ " (u32 " ^ (string_of_int n) ^ "))"
  | Quotient (a,n) -> "(div " ^ (place a) ^ " (u32 " ^ (string_of_int n) ^ "))"
  | Remainder (a,n) -> "(rem " ^ (place a) ^ " (u32 " ^ (string_of_int n) ^ "))"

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

(* With `half` the output has f16 numbers. Only f32 stages have such an output. *)
let code float half guard terms formula =
  "host " ^ (if float then "f" else "i") ^ (if half then "16 " else "32 ")
  ^ string_of_int guard ^ " "
  ^ (match terms with None -> "" | Some n -> "sum " ^ string_of_int n ^ " ")
  ^ text float false formula

(* From the bits of an f32 number to those of the closest f16 number, and back. *)
let[@inline] narrow word =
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
let[@inline] widen bits =
  let sign = (bits / 32768) * 0x80000000 in
  let e = (bits / 1024) mod 32 in
  let d = bits mod 1024 in
  let a = if 30 < e then (if d < 1 then 0x7f800000 else 0x7fc00000)
  else if e < 1 then (Int32.to_int (Int32.bits_of_float (Float.of_int d *. 0x1p-24)))
  else ((e + 112) * 0x00800000) + (d * 8192) in
  Int32.of_int (sign + a)

(* An operation on f32 numbers is one on OCaml floats, which have enough digits: rounding to
   them first changes no result. Exact numbers below 2^-126 become zeros, before and after it.
   A conversion on a processor that does this for all f32 numbers changes nothing more. *)
let[@inline] flush x = if Float.abs x < 0x1p-126 then Float.copy_sign 0. x else x

(* The elements of a tensor. All f16 numbers are converted to f32 when they are read, and a
   number is rounded when it is stored as f16. *)
type words = (int32, Bigarray.int32_elt, Bigarray.c_layout) Bigarray.Array1.t
type singles = (float, Bigarray.float32_elt, Bigarray.c_layout) Bigarray.Array1.t
type halves = (int, Bigarray.int16_unsigned_elt, Bigarray.c_layout) Bigarray.Array1.t
type elements = Words of words | Singles of singles | Halves of halves

(* The numbers of a block from `into` on. `s` is the memory for blocks, and `y` the output. *)
let load s x into start by limit count = match s,x with
  | Words s,Words x ->
    for j = 0 to count - 1 do
      let k = start + (j * by) in
      s.{into + j} <- if k < limit then x.{k} else 0l
    done
  | Singles s,Singles x ->
    for j = 0 to count - 1 do
      let k = start + (j * by) in
      s.{into + j} <- if k < limit then x.{k} else (Int32.float_of_bits 0l)
    done
  | Singles s,Halves x ->
    for j = 0 to count - 1 do
      let k = start + (j * by) in
      s.{into + j} <- if k < limit then (Int32.float_of_bits (widen x.{k})) else (Int32.float_of_bits 0l)
    done
  | _ -> invalid_arg "load"
let fill s into bits count = match s with
  | Words s ->
    for j = 0 to count - 1 do
      s.{into + j} <- bits
    done
  | Singles s ->
    for j = 0 to count - 1 do
      s.{into + j} <- (Int32.float_of_bits bits)
    done
  | _ -> invalid_arg "fill"
let plus s into by start count = match s with
  | Words s ->
    for j = 0 to count - 1 do
      let k = into + (j * by) in
      s.{k} <- Int32.add s.{k} s.{start + j}
    done
  | Singles s ->
    for j = 0 to count - 1 do
      let k = into + (j * by) in
      s.{k} <- flush (flush s.{k} +. flush s.{start + j})
    done
  | _ -> invalid_arg "plus"
let minus s into by start count = match s with
  | Words s ->
    for j = 0 to count - 1 do
      let k = into + (j * by) in
      s.{k} <- Int32.sub s.{k} s.{start + j}
    done
  | Singles s ->
    for j = 0 to count - 1 do
      let k = into + (j * by) in
      s.{k} <- flush (flush s.{k} -. flush s.{start + j})
    done
  | _ -> invalid_arg "minus"
let times s into by start count = match s with
  | Words s ->
    for j = 0 to count - 1 do
      let k = into + (j * by) in
      s.{k} <- Int32.mul s.{k} s.{start + j}
    done
  | Singles s ->
    for j = 0 to count - 1 do
      let k = into + (j * by) in
      s.{k} <- flush (flush s.{k} *. flush s.{start + j})
    done
  | _ -> invalid_arg "times"
let minimum s into by start count = match s with
  | Words s ->
    for j = 0 to count - 1 do
      let k = into + (j * by) in
      s.{k} <- Int32.min s.{k} s.{start + j}
    done
  | Singles s ->
    for j = 0 to count - 1 do
      let k = into + (j * by) in
      s.{k} <- flush (Float.min (flush s.{k}) (flush s.{start + j}))
    done
  | _ -> invalid_arg "minimum"
let maximum s into by start count = match s with
  | Words s ->
    for j = 0 to count - 1 do
      let k = into + (j * by) in
      s.{k} <- Int32.max s.{k} s.{start + j}
    done
  | Singles s ->
    for j = 0 to count - 1 do
      let k = into + (j * by) in
      s.{k} <- flush (Float.max (flush s.{k}) (flush s.{start + j}))
    done
  | _ -> invalid_arg "maximum"
let round s into count = match s with
  | Words s ->
    for j = 0 to count - 1 do
      s.{into + j} <- s.{into + j}
    done
  | Singles s ->
    for j = 0 to count - 1 do
      s.{into + j} <- Int32.float_of_bits (widen (narrow (Int32.bits_of_float s.{into + j})))
    done
  | _ -> invalid_arg "round"
let store s y into start count = match s,y with
  | Words s,Words y ->
    for j = 0 to count - 1 do
      y.{into + j} <- s.{start + j}
    done
  | Singles s,Singles y ->
    for j = 0 to count - 1 do
      y.{into + j} <- s.{start + j}
    done
  | Singles s,Halves y ->
    for j = 0 to count - 1 do
      y.{into + j} <- narrow (Int32.bits_of_float s.{start + j})
    done
  | _ -> invalid_arg "store"

let rec index i term = function
  | Thread -> i
  | Term -> term
  | Number n -> n
  | Sum (a,b) -> (index i term a) + (index i term b)
  | Product (a,n) -> (index i term a) * n
  | Quotient (a,n) -> (index i term a) / n
  | Remainder (a,n) -> (index i term a) mod n

(* How much the index grows from one element of the block to the next one. It is negative if this
   is not the same for all of them. *)
let rec step i term di dt count = function
  | Thread -> di
  | Term -> dt
  | Number n -> n * 0
  | Sum (a,b) ->
    let s = step i term di dt count a in
    let t = step i term di dt count b in
    if s < 0 then s else (if t < 0 then t else (s + t))
  | Product (a,n) ->
    let s = step i term di dt count a in
    if s < 0 then s else (s * n)
  | Quotient (a,n) ->
    let s = step i term di dt count a in
    if s < 0 then s else (if (s mod n) < 1 then (s / n) else (if (((index i term a) mod n) + (s * (count - 1))) < n then 0 else (0 - 1)))
  | Remainder (a,n) ->
    let s = step i term di dt count a in
    if s < 0 then s else (if (s mod n) < 1 then 0 else (if (((index i term a) mod n) + (s * (count - 1))) < n then s else (0 - 1)))

let pick s x limit i term di dt count into at =
  if count < 2 then begin
    let start = index i term at in
    load s x into start 0 limit count
  end else begin
    let by = step i term di dt count at in
    if by < 0 then begin
      for j = 0 to count - 1 do
        let start = index (i + (j * di)) (term + (j * dt)) at in
        load s x (into + j) start 0 limit 1
      done
    end else begin
      let start = index i term at in
      load s x into start by limit count
    end
  end

(* Element j of a block is for thread i + j*di and term + j*dt. The right operand of an operation
   is in the block above the left one. *)
let rec block s sources i term di dt count into = function
  | Load (k,at) ->
    pick s sources.(k) max_int i term di dt count into at
  | Word bits ->
    fill s into bits count
  | Apply (Plus,a,b) ->
    block s sources i term di dt count into a;
    block s sources i term di dt count (into + 256) b;
    plus s into 1 (into + 256) count
  | Apply (Minus,a,b) ->
    block s sources i term di dt count into a;
    block s sources i term di dt count (into + 256) b;
    minus s into 1 (into + 256) count
  | Apply (Times,a,b) ->
    block s sources i term di dt count into a;
    block s sources i term di dt count (into + 256) b;
    times s into 1 (into + 256) count
  | Apply (Minimum,a,b) ->
    block s sources i term di dt count into a;
    block s sources i term di dt count (into + 256) b;
    minimum s into 1 (into + 256) count
  | Apply (Maximum,a,b) ->
    block s sources i term di dt count into a;
    block s sources i term di dt count (into + 256) b;
    maximum s into 1 (into + 256) count
  | Padded (at,n) ->
    pick s sources.(0) n i term di dt count into at
  | Half a ->
    block s sources i term di dt count into a;
    round s into count
  | Full a ->
    block s sources i term di dt count into a

let elements s y sources formula guard =
  for b = 0 to ((guard + 255) / 256) - 1 do
    let i = b * 256 in
    let count = if (guard - i) < 256 then (guard - i) else 256 in
    block s sources i 0 1 0 count 0 formula;
    store s y i 0 count
  done

let sums s y sources formula guard n =
  for i = 0 to guard - 1 do
    fill s 0 0l 1;
    for b = 0 to ((n + 255) / 256) - 1 do
      let term = b * 256 in
      let count = if (n - term) < 256 then (n - term) else 256 in
      block s sources i term 0 1 count 1 formula;
      plus s 0 0 1 count
    done;
    fill s 1 0l 1;
    plus s 0 0 1 1;
    store s y i 0 1
  done

let rec depth = function
  | Load _ | Word _ | Padded _ -> 1
  | Apply (_,a,b) -> max (depth a) (depth b + 1)
  | Half a | Full a -> depth a

let zeros kind zero n =
  let a = Bigarray.(Array1.create kind C_layout n) in
  Bigarray.Array1.fill a zero; a
let numbers single n = if single then Singles (zeros Float32 0. n) else Words (zeros Int32 0l n)

(* If the sources are `Singles` and not `Words`. A stage that only moves f32 numbers moves their
   bits, which are then the same in every mode of the processor. *)
let single float half terms = function
  | Load _ | Word _ | Padded _ -> float && (half || terms <> None)
  | Apply _ | Half _ | Full _ -> float

let stage float half sources guard terms formula =
  let single = single float half terms formula in
  let s = numbers single (256 * depth formula + 1) in
  let y = if half then Halves (zeros Int16_unsigned 0 guard) else numbers single guard in
  (match terms with
  | None -> elements s y sources formula guard
  | Some n -> sums s y sources formula guard n);
  y
