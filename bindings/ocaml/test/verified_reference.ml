(* What the operations of checked plans mean, on a shape and its elements in
   row-major order as 32-bit words. The tests compare the implementations with it. *)
let count = Array.fold_left ( * ) 1
let coordinates shape i =
  let rest = ref i and result = Array.make (Array.length shape) 0 in
  for axis = Array.length shape-1 downto 0 do
    result.(axis) <- !rest mod shape.(axis);
    rest := !rest/shape.(axis)
  done;
  result
let tabulate shape f = shape,Array.init (count shape) (fun i -> f (coordinates shape i))
let at (shape,elements) place =
  let missing = Array.length place - Array.length shape and position = ref 0 in
  Array.iteri (fun axis n ->
    position := !position*n + if n = 1 then 0 else place.(axis+missing)) shape;
  elements.(!position)
let meet a b =
  let rank = max (Array.length a) (Array.length b) in
  let extent s i = let i = i - rank + Array.length s in if i < 0 then 1 else s.(i) in
  let result = Array.init rank (fun i -> let m = extent a i in if m = 1 then extent b i else m) in
  let fits s = Array.for_all Fun.id (Array.init rank (fun i -> List.mem (extent s i) [1;result.(i)])) in
  if fits a && fits b then Some result else None
let transposed axes (shape,elements) =
  tabulate (Array.map (Array.get shape) axes) (fun place ->
    let source = Array.make (Array.length axes) 0 in
    Array.iteri (fun i axis -> source.(axis) <- place.(i)) axes;
    at (shape,elements) source)

let without axis items =
  Array.of_list (List.filteri (fun i _ -> i <> axis) (Array.to_list items))
let along added axis (shape,elements) =
  tabulate (without axis shape) (fun place ->
    let rest = Array.to_list place in
    let before = List.filteri (fun i _ -> i < axis) rest and after = List.filteri (fun i _ -> i >= axis) rest in
    added (Array.init shape.(axis) (fun k -> at (shape,elements) (Array.of_list (before @ k :: after)))))

let product_of arithmetic a b =
  let shape = fst a in
  tabulate [|shape.(0);(fst b).(1)|] (fun place ->
    let total = ref 0l in
    for k = 0 to shape.(1)-1 do
      total := arithmetic.(0) !total (arithmetic.(2) (at a [|place.(0);k|]) (at b [|k;place.(1)|]))
    done;
    arithmetic.(0) !total 0l)

(* Addition, subtraction, multiplication, the lesser and the greater number, and the
   sum of any number of terms. *)
let i32_arithmetic =
  let before a b = Int32.compare a b < 0 in
  [|Int32.add;Int32.sub;Int32.mul;(fun a b -> if before b a then b else a);(fun a b -> if before a b then b else a)|]
let i32_sum = Array.fold_left Int32.add 0l
let value = Int32.float_of_bits
let f32_arithmetic =
  let flush x = if Float.abs x < 0x1p-126 then Float.copy_sign 0. x else x in
  let rounded op a b = Int32.bits_of_float (flush (op (flush (value a)) (flush (value b)))) in
  (* All zeros are equal and a NaN has no order, so both are cases of their own. *)
  let before a b = a < b || (a = b && Float.sign_bit a && not (Float.sign_bit b)) in
  let chosen f a b = if Float.is_nan a then a else if Float.is_nan b then b else f a b in
  [|rounded ( +. );rounded ( -. );rounded ( *. );
    rounded (chosen (fun a b -> if before b a then b else a));
    rounded (chosen (fun a b -> if before a b then b else a))|]
(* The closest f16 number, which is an f32 number too, by exact arithmetic on OCaml floats. *)
let f32_half word =
  let x = value word in
  if Float.is_nan x then word
  else if Float.abs x >= 65520. then Int32.bits_of_float (Float.copy_sign Float.infinity x)
  else
    let _,e = Float.frexp x in
    let unit = Float.ldexp 1. (max (e-11) (-24)) in
    let q = Float.abs x /. unit in
    let below = Float.floor q in
    let up = q -. below > 0.5 || q -. below = 0.5 && Float.rem below 2. = 1. in
    Int32.bits_of_float (Float.copy_sign ((if up then below +. 1. else below) *. unit) x)
(* As docs/sum-execution.md says it: chunks of 256 with zeros at the end, eight
   levels in each, no small number and no -0, until one number is left. *)
let rec f32_sum words =
  let clean word = if Float.abs (value word) < 0x1p-126 then 0l else word in
  let n = Array.length words in
  let partial chunk =
    let items = ref (Array.init 256 (fun i ->
      let i = chunk*256 + i in if i < n then clean words.(i) else 0l)) in
    while Array.length !items > 1 do
      items := Array.init (Array.length !items/2) (fun i ->
        clean (f32_arithmetic.(0) !items.(2*i) !items.(2*i+1)))
    done;
    !items.(0) in
  if n <= 256 then partial 0 else f32_sum (Array.init ((n+255)/256) partial)

(* The product of matrices of f16 numbers. Only the sums are rounded to f16. *)
let half_product arithmetic a b =
  let shape,elements = product_of arithmetic a b in
  shape,Array.map f32_half elements
