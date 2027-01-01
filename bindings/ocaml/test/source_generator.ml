(* Random programs as OCaml text, for the parser and both PPX. Names repeat and
   hide each other, operators and operations, as the rules of OCaml allow it. The
   expected results are computed from the tree that was written, without Scone.
   Usage: source_generator SEED > generated_sources.ml *)
open Verified_reference
type term =
  | Name of string
  | Literal of string * int32 (* as written, and its bits *)
  | Infix of int * term * term
  | Extremum of int * term * term (* 3 for min, and 4 for max *)
  | Product of term * term
  | Sum of int option * bool option * term
  | Transpose of int array option * term
  | Reshape of int array * term
  | Broadcast of int array * term
  | Converted of bool * term (* to f16 and back to f32, with a transpose between both or without one *)
  | Half_product of term * term (* the product of two matrices as f16 numbers, and back to f32 *)
  | Let of (string * term) list * term
  | Function of string * string list * term * term
  | Call of string * term list
  | Tuple of term list (* as the value of a Split, and at the end of a function or the program *)
  | Split of string list * term * term

let state = Random.State.make [|int_of_string Sys.argv.(1)|]
let int = Random.State.int state
let pick items = items.(int (Array.length items))
let chance n = int n = 0
let operators = [|"+";"-";"*"|]
let operation op = if op < 3 then operators.(op) else if op = 3 then "min" else "max"
let names = [|"x";"y";"a";"b";"x'";"_x";"int";"i32";"f32";"var";"add";"program";"let_";"fun'";
  "keep";"axis";"shape";"call";"scone";"sum";"transpose";"reshape";"broadcast";"matmul";
  "min";"max";"to_f16";"to_f32"|]
let rec different n =
  let found = List.init n (fun _ -> pick names) in
  if List.length (List.sort_uniq compare found) = n then found else different n

(* What the operations give. A program that needs too much is not used. *)
exception Unsuitable
type meaning = Tensor of (int array * int32 array) | Closure of string list * term * (string * meaning) list
let float = ref false
let nodes = ref 0 and stages = ref 0
let used ?(passes=1) shape =
  incr nodes; stages := !stages + passes;
  if !nodes > 100 || !stages > 60 || count shape > 5000 then raise Unsuitable
let insert axis n shape =
  Array.concat [Array.sub shape 0 axis;[|n|];Array.sub shape axis (Array.length shape-axis)]
let from_end rank axis = if axis < 0 then axis+rank else axis
let rec eval env term = match evals env term with
  | [value] -> value
  | _ -> failwith "one term has several values"
and evals env term =
  let arithmetic = if !float then f32_arithmetic else i32_arithmetic in
  let added = if !float then f32_sum else i32_sum in
  let bind names values = List.filter (fun (x,_) -> x <> "_") (List.map2 (fun x t -> x,Tensor t) names values) @ env in
  match term with
  | Let (bindings,body) ->
    let values = List.map (fun (_,a) -> eval env a) bindings in
    evals (bind (List.map fst bindings) values) body
  | Split (names,a,body) -> let values = evals env a in evals (bind names values) body
  | Tuple terms -> List.map (eval env) terms
  | Function (f,parameters,body,rest) -> evals ((f,Closure (parameters,body,env)) :: env) rest
  | Call (f,arguments) -> (match List.assoc f env with
    | Closure (parameters,body,outside) ->
      let arguments = List.map (fun a -> Tensor (eval env a)) arguments in
      evals (List.combine parameters arguments @ outside) body
    | Tensor _ -> assert false)
  | _ -> [match term with
  | Name x -> (match List.assoc x env with Tensor t -> t | Closure _ -> assert false)
  | Literal (_,bits) -> used [||]; [||],[|bits|]
  | Infix (op,a,b) | Extremum (op,a,b) ->
    let a = eval env a in let b = eval env b in
    let shape = Option.get (meet (fst a) (fst b)) in
    used shape;
    tabulate shape (fun place -> arithmetic.(op) (at a place) (at b place))
  | Product (a,b) ->
    let a = eval env a in let b = eval env b in
    used [|(fst a).(0);(fst b).(1)|];
    product_of arithmetic a b
  | Sum (axis,keep,a) ->
    let shape,elements as a = eval env a in
    used ~passes:12 shape;
    let ones = Array.map (fun _ -> 1) shape in
    (match axis with
     | None -> (if keep = Some true then ones else [||]),[|added elements|]
     | Some axis ->
       let axis = from_end (Array.length shape) axis in
       let rest,elements = along added axis a in
       (if keep = Some true then insert axis 1 rest else rest),elements)
  | Transpose (axes,a) ->
    let shape,_ as a = eval env a in
    let rank = Array.length shape in
    used shape;
    transposed (match axes with
      | None -> Array.init rank (fun i -> rank-1-i)
      | Some axes -> Array.map (from_end rank) axes) a
  | Reshape (shape,a) ->
    let old,elements = eval env a in
    used old;
    let known = Array.fold_left (fun n extent -> if extent < 0 then n else n*extent) 1 shape in
    Array.map (fun extent -> if extent < 0 then count old/known else extent) shape,elements
  | Broadcast (shape,a) -> let a = eval env a in used shape; tabulate shape (at a)
  | Converted (turned,a) ->
    let shape,elements = eval env a in
    used ~passes:3 shape;
    let a = shape,Array.map f32_half elements in
    if turned then transposed (Array.init (Array.length shape) (fun i -> Array.length shape-1-i)) a else a
  | Half_product (a,b) ->
    let half a = let shape,elements = eval env a in used shape; shape,Array.map f32_half elements in
    let a = half a in let b = half b in
    used ~passes:2 [|(fst a).(0);(fst b).(1)|];
    half_product arithmetic a b
  | Let _ | Split _ | Tuple _ | Function _ | Call _ -> assert false]

(* A term with the given shape. Names in scope have a shape, or are functions. *)
type kind = Value of int array | Callable of int array list * int array
let extent () = if chance 25 then 0 else pick [|1;2;3;3;4;5;5|]
let some_shape () = Array.init (pick [|0;1;1;2;2;2;3|]) (fun _ -> extent ())
(* A shape that is repeated to the given one. *)
let narrowed shape =
  let rank = Array.length shape in
  let shape = Array.map (fun n -> if chance 4 then 1 else n) shape in
  let drop = if chance 3 then int (rank+1) else 0 in
  Array.sub shape drop (rank-drop)
let permutation n =
  let a = Array.init n Fun.id in
  for i = n-1 downto 1 do let j = int (i+1) in let x = a.(i) in a.(i) <- a.(j); a.(j) <- x done;
  a
let rec literal () =
  let written text = if text.[0] = '-' then "(" ^ text ^ ")" else text in
  if not !float then
    let n = match int 4 with 0 -> pick Int32.[|min_int;max_int|] | 1 -> Random.State.bits32 state | _ -> Int32.of_int (int 21-10) in
    let digits = Int32.to_string n in
    let digits = if String.length digits > 4 && chance 2 then
        String.sub digits 0 3 ^ "_" ^ String.sub digits 3 (String.length digits-3) else digits in
    Literal (written (if chance 5 then digits ^ "l" else digits),n)
  else
    let text = match int 4 with
      | 0 -> Printf.sprintf "%h" (value (Random.State.bits32 state))
      | 1 -> Printf.sprintf "%.8e" (value (Random.State.bits32 state))
      | 2 -> pick [|"0.";"-0.";"1e-3";"0.1";"1_0.5";"-2.";"0x1p-126";"3.40282347e+38"|]
      | _ -> Printf.sprintf "%.2f" (Random.State.float state 8. -. 4.) in
    let x = value (Int32.bits_of_float (float_of_string text)) in
    (* The PPX rejects the others. *)
    if not (Float.is_finite x) || Float.abs x < 0x1p-126 && float_of_string text <> 0. then literal ()
    else Literal (written (if String.exists (fun c -> c = '.' || c = 'e' || c = 'p') text then text else text ^ "."),
      Int32.bits_of_float (float_of_string text))
let rec term scope shape fuel =
  let rank = Array.length shape in
  let free operation = not (List.mem_assoc operation scope) in
  let visible = List.filteri (fun i (x,_) -> not (List.exists (fun (y,_) -> x = y) (List.filteri (fun j _ -> j < i) scope))) scope in
  let values = List.filter_map (function x,Value s when s = shape -> Some x | _ -> None) visible in
  let functions = List.filter_map (function f,Callable (p,s) when s = shape -> Some (f,p) | _ -> None) visible in
  (* Often the shape of a name, so that there is something to use. *)
  let some_shape () =
    let known = List.filter_map (function _,Value s -> Some s | _ -> None) visible in
    if known <> [] && int 4 > 0 then pick (Array.of_list known) else some_shape () in
  let rec some_axes () = let s = some_shape () in if s = [||] then (if chance 2 then [|extent ()|] else some_axes ()) else s in
  let sub = term scope in
  let part () = fuel/2 in
  let leaf () =
    if values <> [] && not (shape = [||] && chance 3) then Name (pick (Array.of_list values))
    else if shape = [||] then literal ()
    else if free "broadcast" then
      let fits = List.filter (function
        | _,Value s -> let missing = rank - Array.length s in
          missing >= 0 && s <> shape && Array.for_all Fun.id (Array.mapi (fun i n -> n = 1 || n = shape.(i+missing)) s)
        | _ -> false) visible in
      Broadcast (shape,if fits <> [] && int 4 > 0 then Name (fst (pick (Array.of_list fits))) else literal ())
    else raise Unsuitable in
  let rec choose tries =
    if tries = 0 then leaf () else
    match int 23 with
    | (0 | 1 | 2 | 18) as case when case = 18 || Array.exists free operators ->
      let op = if case = 18 then 3 + int 2 else int 3 in
      if not (free (operation op)) then choose (tries-1) else begin
        let left = narrowed shape in
        let missing = rank - Array.length left in
        let right = Array.mapi (fun i n ->
          if i >= missing && left.(i-missing) = n && chance 5 then 1 else n) shape in
        let left,right = if chance 2 then left,right else right,left in
        let left = sub left (part ()) in
        let right = sub right (part ()) in
        if op < 3 then Infix (op,left,right) else Extremum (op,left,right)
      end
    | 3 when !float && rank = 2 && free "matmul" ->
      let k = extent () in
      let left = sub [|shape.(0);k|] (part ()) in
      let right = sub [|k;shape.(1)|] (part ()) in
      if free "to_f16" && free "to_f32" && chance 2 then Half_product (left,right) else Product (left,right)
    | 19 | 20 when !float && free "to_f16" && free "to_f32" ->
      let turned = free "transpose" && chance 2 in
      Converted (turned,sub (if turned then Array.init rank (fun i -> shape.(rank-1-i)) else shape) (part ()))
    | 4 | 5 when free "sum" ->
      let ones = List.filter (fun i -> shape.(i) = 1) (List.init rank Fun.id) in
      let without = pick [|None;Some false|] in
      if shape = [||] && chance 2 then Sum (None,without,sub (some_axes ()) (part ()))
      else if List.length ones = rank && rank > 0 && chance 2 then
        Sum (None,Some true,sub (Array.map (fun _ -> extent ()) shape) (part ()))
      else if ones <> [] && chance 2 then begin
        let axis = pick (Array.of_list ones) and operand = Array.copy shape in
        operand.(axis) <- extent ();
        Sum (Some (if chance 2 then axis-rank else axis),Some true,sub operand (part ()))
      end else if rank > 3 then choose (tries-1) else
        let axis = int (rank+1) in
        Sum (Some (if chance 2 then axis-rank-1 else axis),without,sub (insert axis (extent ()) shape) (part ()))
    | 6 when free "transpose" && rank > 0 ->
      if chance 2 then Transpose (None,sub (Array.init rank (fun i -> shape.(rank-1-i))) (part ())) else begin
        let axes = permutation rank and operand = Array.make rank 0 in
        Array.iteri (fun i axis -> operand.(axis) <- shape.(i)) axes;
        Transpose (Some (Array.map (fun axis -> if chance 3 then axis-rank else axis) axes),sub operand (part ()))
      end
    | 7 when free "reshape" ->
      let operand = match int 3 with
        | 0 -> [|count shape|]
        | 1 when rank > 1 -> let i = int (rank-1) in
          Array.concat [Array.sub shape 0 i;[|shape.(i)*shape.(i+1)|];Array.sub shape (i+2) (rank-i-2)]
        | _ -> if rank < 4 then insert (int (rank+1)) 1 shape else shape in
      let written = Array.copy shape in
      if count shape > 0 && rank > 0 && chance 2 then written.(int rank) <- -1;
      Reshape (written,sub operand (part ()))
    | 8 when free "broadcast" -> Broadcast (shape,sub (narrowed shape) (part ()))
    | 9 | 10 ->
      let bound = List.map (fun x -> (if chance 8 then "_" else x),if chance 2 then narrowed shape else some_shape ())
        (different (1 + int 3)) in
      let bindings = List.map (fun (x,s) -> x,sub s (part ())) bound in
      let inner = List.filter_map (fun (x,s) -> if x = "_" then None else Some (x,Value s)) bound in
      Let (bindings,term (inner @ scope) shape (fuel-1))
    | 11 ->
      let f,arity = if chance 3 then pick operators,2 else pick names,1 + int 3 in
      let parameters = List.map (fun x -> x,if chance 2 then narrowed shape else some_shape ()) (different arity) in
      let result = if chance 3 then some_shape () else shape in
      let body = term (List.map (fun (x,s) -> x,Value s) parameters @ scope) result (part ()) in
      Function (f,List.map fst parameters,body,
        term ((f,Callable (List.map snd parameters,result)) :: scope) shape (fuel-1))
    | 12 | 13 ->
      let parts = List.map (fun x -> (if chance 8 then "_" else x),if chance 2 then narrowed shape else some_shape ())
        (different (2 + int 2)) in
      let value = several scope (List.map snd parts) (part ()) in
      let inner = List.filter_map (fun (x,s) -> if x = "_" then None else Some (x,Value s)) parts in
      Split (List.map fst parts,value,term (inner @ scope) shape (fuel-1))
    | _ when functions <> [] ->
      let f,parameters = pick (Array.of_list functions) in
      Call (f,List.map (fun s -> sub s (part ())) parameters)
    | _ -> choose (tries-1) in
  if fuel <= 0 then leaf () else choose 5
(* A term with a value for each of these shapes. The PPX finds the results of a program only if its
   last term is a tuple, and not a call. *)
and several ?(last=false) scope shapes fuel =
  let inner = List.map (fun (x,s) -> x,Value s) and again = several ~last in
  match if fuel <= 0 then 9 else int 8 with
  | 0 ->
    let x = pick names and s = List.hd shapes in
    let value = term scope s (fuel/2) in
    Let ([x,value],again (inner [x,s] @ scope) shapes (fuel/2))
  | 1 ->
    let parts = List.map2 (fun x s -> x,s) (different (List.length shapes)) shapes in
    let value = several scope shapes (fuel/2) in
    Split (List.map fst parts,value,again (inner parts @ scope) (if last then shapes else List.map snd parts) (fuel/2))
  | 2 when not last ->
    let f = pick names and parameters = List.map2 (fun x s -> x,s) (different (List.length shapes)) shapes in
    let body = several (inner parameters @ scope) shapes (fuel/2) in
    Function (f,List.map fst parameters,body,
      (* No other term calls it: its shape is none. *)
      Call (f,List.map (fun (_,s) -> term ((f,Callable ([],[|-1|])) :: scope) s (fuel/2)) parameters))
  | _ -> Tuple (List.map (fun s -> term scope s (fuel / List.length shapes)) shapes)

(* The text. Parentheses are left out in some of the places that do not need them. *)
let numbers items = "[|" ^ String.concat ";" (Array.to_list (Array.map string_of_int items)) ^ "|]"
let bound x = if Array.mem x operators then "( " ^ x ^ " )" else x
let rec show level term =
  let within own text = if level > own || chance 4 then "(" ^ text ^ ")" else text in
  let infix op a b = let own = if op = "*" then 2 else 1 in
    within own (Printf.sprintf "%s %s %s" (show own a) op (show (own+1) b)) in
  let apply f labels operands = within 3 (String.concat " " (f :: labels @ List.map (show 4) operands)) in
  match term with
  | Name x -> bound x
  | Literal (text,_) -> text
  | Infix (op,a,b) -> infix operators.(op) a b
  | Extremum (op,a,b) -> apply (operation op) [] [a;b]
  | Product (a,b) -> apply "matmul" [] [a;b]
  | Sum (axis,keep,a) ->
    let axis = match axis with None -> [] | Some n -> [Printf.sprintf (if n < 0 then "~axis:(%d)" else "~axis:%d") n]
    and keep = match keep with None -> [] | Some b -> [Printf.sprintf "~keep:%b" b] in
    apply "sum" (if chance 2 then axis @ keep else keep @ axis) [a]
  | Transpose (axes,a) -> apply "transpose" (match axes with None -> [] | Some axes -> ["~axes:" ^ numbers axes]) [a]
  | Reshape (shape,a) -> apply "reshape" ["~shape:" ^ numbers shape] [a]
  | Broadcast (shape,a) -> apply "broadcast" ["~shape:" ^ numbers shape] [a]
  | Converted (turned,a) ->
    let inner = "(to_f16 " ^ show 4 a ^ ")" in
    within 3 ("to_f32 " ^ if turned then "(transpose " ^ inner ^ ")" else inner)
  | Half_product (a,b) ->
    within 3 (Printf.sprintf "to_f32 (matmul (to_f16 %s) (to_f16 %s))" (show 4 a) (show 4 b))
  | Let (bindings,body) ->
    within 0 (Printf.sprintf "let %s in %s" (String.concat " and " (List.map (fun (x,a) -> bound x ^ " = " ^ show 0 a) bindings))
      (show 0 body))
  | Function (f,parameters,body,rest) ->
    within 0 (Printf.sprintf "let %s %s = %s in %s" (bound f) (String.concat " " parameters) (show 0 body) (show 0 rest))
  | Call (f,[a;b]) when Array.mem f operators -> infix f a b
  | Call (f,arguments) -> apply f [] arguments
  | Tuple terms -> within 0 (String.concat ", " (List.map (show 1) terms))
  | Split (names,a,body) -> within 0 (Printf.sprintf "let %s = %s in %s" (String.concat ", " (List.map bound names)) (show 0 a) (show 0 body))

let word () = if not !float then (if chance 2 then Int32.of_int (int 21-10) else Random.State.bits32 state)
  else match int 6 with
    | 0 -> pick [|0l;0x80000000l;0x00800000l;0x7f7fffffl;0x7f800000l;1l|]
    | 1 -> Random.State.bits32 state
    | _ -> Int32.bits_of_float (Random.State.float state 20. -. 10.)
let words items = "[|" ^ String.concat ";" (Array.to_list (Array.map (Printf.sprintf "0x%lxl") items)) ^ "|]"
let rec program () =
  (* The names of inputs have no quotes and are no words of the tensor language. *)
  let rec plain n = let xs = different n in
    if List.exists (fun x -> String.contains x '\'' || List.mem x ["sum";"axis";"matmul";"min";"max";"to_f16";"to_f32"]) xs then plain n else xs in
  let inputs = List.map (fun x -> x,some_shape ()) (plain (1 + int 4)) in
  let data = List.map (fun (_,shape) -> Array.init (count shape) (fun _ -> word ())) inputs in
  nodes := 0; stages := 0;
  match
    let result _ = if chance 2 then snd (List.nth inputs (int (List.length inputs))) else some_shape () in
    let results = List.init (if chance 3 then 2 + int 3 else 1) result and fuel = 3 + int 14 in
    let scope = List.map (fun (x,shape) -> x,Value shape) inputs in
    let term = match results with [result] -> term scope result fuel | _ -> several ~last:true scope results (2*fuel) in
    let values = evals (List.map2 (fun (x,shape) elements -> x,Tensor (shape,elements)) inputs data) term in
    if List.map fst values <> results then failwith "a term has another shape than intended";
    if !nodes < 4 then raise Unsuitable;
    term,values
  with
  | exception Unsuitable -> program ()
  | term,values ->
    let text = Printf.sprintf "fun %s -> %s" (String.concat " " (List.map fst inputs)) (show 0 term) in
    Printf.printf "  Case { dtype = %s; text = %S;\n    signature = [|%s|];\n    inputs = [|%s|];\n    expected = [|%s|];\n"
      (if !float then "F32" else "I32") text
      (String.concat ";" (List.map (fun (x,shape) -> Printf.sprintf "%S,%s" x (numbers shape)) inputs))
      (String.concat ";" (List.map words data))
      (String.concat ";" (List.map (fun (shape,elements) -> numbers shape ^ "," ^ words elements) values));
    Printf.printf "    verified = [%%verified %s];\n    definition = [%%scone %s] };\n" text text

let () =
  print_string "(* Written by source_generator.ml. *)\nopen Scone\n\
    type case = Case : { dtype : 'p dtype; text : string; signature : (string * int array) array;\n\
    \  inputs : int32 array array; expected : (int array * int32 array) array;\n\
    \  verified : 'p Verified.source; definition : 'p Kernel.t } -> case\n\
    let seed = "; print_string Sys.argv.(1); print_string "\nlet cases = [\n";
  for i = 1 to 160 do float := i mod 2 = 0; program () done;
  print_string "]\n"
