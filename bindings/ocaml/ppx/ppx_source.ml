(* The syntax tree of a [%verified ...] program as text, for the Lean checker.

   The checker trusts this file and the OCaml parser to say what was written. It
   trusts neither the translation in ppx_scone.ml nor the graph that it builds. So
   this function has no rewriting: each case writes down one form of the language.
   proof/Scone/Source.lean defines what the forms mean. *)
open Ppxlib
let fail ~loc message = Location.raise_errorf ~loc "scone: %s" message
let list items = "(" ^ String.concat " " items ^ ")"

let name pattern = match pattern.ppat_desc with
  | Ppat_var n -> n.txt
  | Ppat_any -> "_"
  | _ -> fail ~loc:pattern.ppat_loc "a verified program binds single names"
let parameter p = match p.pparam_desc with
  | Pparam_val (Nolabel,None,{ppat_desc=Ppat_var n;_}) -> n.txt
  | _ -> fail ~loc:p.pparam_loc "a verified program has untyped, unlabelled parameters"

(* Decimal digits only: Int32.of_string would read 0xffffffff as -1. *)
let integer ~loc text =
  let digits = String.concat "" (String.split_on_char '_' text) in
  let start = if String.starts_with ~prefix:"-" digits then 1 else 0 in
  let decimal = ref (String.length digits > start) in
  String.iteri (fun i c -> if i >= start && (c < '0' || c > '9') then decimal := false) digits;
  if not !decimal then fail ~loc "expected a signed decimal i32 literal";
  match Int32.of_string_opt digits with
  | Some n -> Int32.to_string n
  | None -> fail ~loc "integer literal outside signed i32 range"

(* The bits of the f32 number that is nearest to a decimal one. OCaml rounds to
   a float first. Where a second rounding could give another result, and for
   numbers that f32 programs do not have, there is no text. *)
let float ~loc text =
  let x = float_of_string text in
  let bits = Int32.bits_of_float x in
  let nearest = Int32.float_of_bits bits in
  let halfway step = x -. nearest = Int32.float_of_bits (Int32.add bits step) -. x in
  if halfway 1l || halfway (-1l) then
    fail ~loc "this literal is halfway between two f32 numbers; write one of them";
  if not (Float.is_finite nearest) || (x <> 0. && Float.abs nearest < 0x1p-126) then
    fail ~loc "a verified program has f32 literals that are zero, or finite and not subnormal";
  Printf.sprintf "%08lx" bits

(* Axes and extents. They are part of the operation, so they are literals. *)
let integers e = match e.pexp_desc with
  | Pexp_array items -> list (List.map (fun item -> match item.pexp_desc with
    | Pexp_constant (Pconst_integer (digits,None)) -> integer ~loc:item.pexp_loc digits
    | _ -> fail ~loc:item.pexp_loc "expected an integer literal") items)
  | _ -> fail ~loc:e.pexp_loc "expected an array of integer literals, such as [|2;3|]"

let sum_label ~loc axis keep = function
  | Labelled "axis",({pexp_desc=Pexp_constant (Pconst_integer (digits,None));_}) when axis = None ->
    Some (integer ~loc digits),keep
  | Labelled "keep",({pexp_desc=Pexp_construct ({txt=Lident ("true" | "false" as b);_},None);_})
    when keep = None -> axis,Some (b = "true")
  | _,e -> fail ~loc:e.pexp_loc "expected ~axis with an integer literal, or ~keep with true or false"

(* The names in scope come before the operations of the same name. *)
let rec term scope e =
  let loc = e.pexp_loc in
  match e.pexp_desc with
  | Pexp_ident {txt=Lident x;_} when List.mem x scope -> list ["var";x]
  | Pexp_constant (Pconst_integer (digits,(None | Some 'l'))) ->
    list ["int";integer ~loc digits]
  | Pexp_constant (Pconst_float (text,None)) -> list ["f32";float ~loc text]
  | Pexp_let (Nonrecursive,[{pvb_pat;pvb_constraint=None;pvb_expr={pexp_desc=Pexp_function (params,None,Pfunction_body body);_};_}],rest) ->
    let f = name pvb_pat and params = List.map parameter params in
    list ["fun";f;list params;term (params @ scope) body;term (f :: scope) rest]
  (* A tuple of names is there only for a gradient, and gets one for each input. *)
  | Pexp_let (Nonrecursive,[{pvb_pat={ppat_desc=Ppat_tuple results;_};pvb_constraint=None;pvb_expr=
      {pexp_desc=Pexp_apply ({pexp_desc=Pexp_ident {txt=Lident "grad";_};_},
        [Nolabel,loss;Nolabel,{pexp_desc=Pexp_tuple inputs;_}]);pexp_loc;_};_}],body)
    when not (List.mem "grad" scope) ->
    let results = List.map name results in
    let inputs = List.map (fun e -> match e.pexp_desc with
      | Pexp_ident {txt=Lident x;_} when List.mem x scope -> x
      | _ -> fail ~loc:e.pexp_loc "a verified program takes gradients for its inputs by name, such as grad loss (w, b)") inputs in
    if List.length results <> List.length inputs then
      fail ~loc:pexp_loc "expected one name for each gradient, such as let dw, db = grad loss (w, b)";
    list ["grads";list results;term scope loss;list inputs;term (results @ scope) body]
  | Pexp_let (Nonrecursive,bindings,body) when List.for_all (fun b -> b.pvb_constraint = None) bindings ->
    let names = List.map (fun b -> name b.pvb_pat) bindings in
    list ["let";list (List.map (fun b -> list [name b.pvb_pat;term scope b.pvb_expr]) bindings);
      term (names @ scope) body]
  | Pexp_ident {txt=Lident x;_} -> fail ~loc ("not a name of the program: " ^ x)
  | Pexp_apply ({pexp_desc=Pexp_ident {txt=Lident ("transpose" | "reshape" | "broadcast" as f);_};_},
      [Labelled label,numbers;Nolabel,a]) when not (List.mem f scope) ->
    if label <> (if f = "transpose" then "axes" else "shape") then
      fail ~loc:numbers.pexp_loc ("not an argument of " ^ f ^ ": " ^ label);
    list [f;integers numbers;term scope a]
  | Pexp_apply ({pexp_desc=Pexp_ident {txt=Lident "sum";_};_},args)
    when not (List.mem "sum" scope) && List.length args > 1 ->
    let labels,operands = List.partition (fun (label,_) -> label <> Nolabel) args in
    let axis,keep = List.fold_left (fun (axis,keep) label -> sum_label ~loc axis keep label)
      (None,None) labels in
    (match operands with
     | [_,a] -> list ("sum" :: Option.fold ~none:[] ~some:(fun n -> [list [n]]) axis
         @ (if keep = Some true then ["keep"] else []) @ [term scope a])
     | _ -> fail ~loc "sum has one operand")
  | Pexp_apply ({pexp_desc=Pexp_ident {txt=Lident f;_};_},args) ->
    let args = List.map (function
      | Nolabel,a -> a
      | _,a -> fail ~loc:a.pexp_loc "a verified program has no labelled arguments") args in
    (match f,args with
     | _ when List.mem f scope -> list ("call" :: f :: List.map (term scope) args)
     | "+",[a;b] -> list ["add";term scope a;term scope b]
     | "-",[a;b] -> list ["sub";term scope a;term scope b]
     | "*",[a;b] -> list ["mul";term scope a;term scope b]
     | "min",[a;b] -> list ["minimum";term scope a;term scope b]
     | "max",[a;b] -> list ["maximum";term scope a;term scope b]
     | "matmul",[a;b] -> list ["matmul";term scope a;term scope b]
     | "sum",[a] -> list ["sum";term scope a]
     | "transpose",[a] -> list ["transpose";term scope a]
     | "grad",[loss;{pexp_desc=Pexp_ident {txt=Lident w;_};_}] when List.mem w scope ->
       list ["grad";term scope loss;w]
     | "grad",[_;{pexp_desc=Pexp_tuple _;_}] ->
       fail ~loc "a verified program names several gradients at once, such as let dw, db = grad loss (w, b) in"
     | "grad",_ -> fail ~loc "a verified program takes the gradient for its inputs by name, such as grad loss w"
     | _ -> fail ~loc ("a verified program has +, -, *, min and max of two tensors, matmul, sum, transpose, reshape, broadcast, grad and its own functions, not " ^ f))
  | _ -> fail ~loc "a verified program consists of names, i32 or f32 literals, +, -, *, operations on tensors, let and local functions"

let program e = match e.pexp_desc with
  | Pexp_function (params,None,Pfunction_body body) when params <> [] ->
    let params = List.map parameter params in
    list ["program";list params;term params body]
  | _ -> fail ~loc:e.pexp_loc "a verified program is a function of its inputs"
