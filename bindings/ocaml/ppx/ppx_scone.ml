(* [%scone ...] and let%tensor: OCaml syntax over Scone tensor expressions.

   The body becomes OCaml code that builds the graph when it runs. Names bound in
   the body stay OCaml names of expressions. Labelled arguments, such as ~axis and
   ~shape, and [%comptime ...] are OCaml code that runs while the graph is built. *)
open Ppxlib
module B = Ast_builder.Default
module Names = Set.Make(String)
let fail ~loc message = Location.raise_errorf ~loc "scone: %s" message
let ident ~loc name = B.pexp_ident ~loc {txt=Longident.parse name;loc}
let call ~loc name args = B.pexp_apply ~loc (ident ~loc name) args
let plain ~loc name args = call ~loc name (List.map (fun e -> Nolabel,e) args)
let var ~loc name = B.ppat_var ~loc {txt=name;loc}
let bind ~loc name value body =
  B.pexp_let ~loc Nonrecursive [B.value_binding ~loc ~pat:(var ~loc name) ~expr:value] body
let thunk ~loc body = B.pexp_fun ~loc Nolabel None (B.ppat_construct ~loc {txt=Lident "()";loc} None) body
let located ~loc body =
  let p = loc.loc_start in
  plain ~loc "Scone.Kernel.at" [B.estring ~loc p.pos_fname; B.eint ~loc p.pos_lnum;
    B.eint ~loc (p.pos_cnum-p.pos_bol+1); thunk ~loc body]
let integer ~loc text =
  let decimal = String.for_all (function '0'..'9' | '_' | '-' | '+' -> true | _ -> false) text in
  if not decimal then fail ~loc "integer literals must be signed decimal i32 values";
  try ignore (Int32.of_string text) with _ -> fail ~loc "integer literal outside signed i32 range"
let distinct ~message names =
  ignore (List.fold_left (fun seen n ->
    if Names.mem n.txt seen then fail ~loc:n.loc message else Names.add n.txt seen) Names.empty names)
let parameters ?(typed=ignore) ~what params =
  let names = List.map (fun p -> match p.pparam_desc with
    | Pparam_val(Nolabel,None,{ppat_desc=Ppat_var n;_}) -> n
    | Pparam_val(Nolabel,None,{ppat_desc=Ppat_constraint ({ppat_desc=Ppat_var n;_},
        {ptyp_desc=Ptyp_constr ({txt=Lident ("i32" | "f32" | "f16" as t);_},[]);_});_})
      when what = "kernel" -> typed (n.txt,t); n
    | _ -> fail ~loc:p.pparam_loc (what ^ " inputs must be unlabelled variable parameters")) params in
  distinct ~message:("duplicate " ^ what ^ " input name") names;
  names

(* Names in scope: a tensor, a local function with its arity, or a host value. *)
type kind = Tensor | Function of int | Host
(* The names of a variable or a tuple of variables. *)
let rec variables pattern = match pattern.ppat_desc with
  | Ppat_var n -> [n]
  | Ppat_any -> []
  | Ppat_tuple patterns -> List.concat_map variables patterns
  | _ -> fail ~loc:pattern.ppat_loc "expected a variable pattern or a tuple of them"
let pattern_names pattern =
  let names = ref [] in
  let collector = object
    inherit Ast_traverse.iter as super
    method! pattern p =
      (match p.ppat_desc with
       | Ppat_var n | Ppat_alias (_,n) -> names := n.txt :: !names
       | _ -> ());
      super#pattern p
  end in
  collector#pattern pattern;
  !names
let scope kind names env = List.fold_left (fun env n -> (n,kind)::env) env names
let tensors names = scope Tensor (List.map (fun n -> n.txt) names)

let binary_operators = [
  "+","add";"-","sub";"*","mul";"/","div";"matmul","matmul";"min","minimum";"max","maximum";
  "<","less";"<=","less_equal";"=","equal";"<>","not_equal"]
let swapped_operators = [">","less";">=","less_equal"]
let unary_operators = [
  "~-","neg";"sqrt","square_root";"exp","exponential";"log","logarithm";"tanh","hyperbolic_tangent";
  "to_i32","to_i32";"to_f32","to_f32";"to_f16","to_f16"]
(* Operations with labels: function, number of operands, required and optional labels. *)
let labelled_operators = [
  "sum",("sum",1,[],["axis";"keep"]);
  "min",("reduce_min",1,[],["axis";"keep"]);
  "max",("reduce_max",1,[],["axis";"keep"]);
  "transpose",("transpose",1,[],["axes"]);
  "reshape",("reshape",1,["shape"],[]);
  "broadcast",("broadcast",1,["shape"],[]);
  "slice",("slice",1,["axis"],["start";"stop"]);
  "gather",("gather",2,["axis"],[]);
  "scatter_add",("scatter_add",2,["axis";"size"],[]);
  "concat",("concat",1,["axis"],[]);
  "range",("range",1,[],[])]
let operands ~loc name (_,count,required,optional) args =
  let labels = List.filter_map (function Labelled l,_ -> Some l | _ -> None) args in
  let positional = List.filter_map (function Nolabel,e -> Some e | _ -> None) args in
  let expected =
    Printf.sprintf "%s expects %s%s%s" name (if count = 1 then "one operand" else "two operands")
      (String.concat "" (List.map (fun l -> " and ~" ^ l) required))
      (match optional with
       | [] -> ""
       | labels -> " and optionally " ^ String.concat ", " (List.map (fun l -> "~" ^ l) labels)) in
  if List.length positional <> count || List.length labels + count <> List.length args
     || List.length (List.sort_uniq compare labels) <> List.length labels
     || List.exists (fun l -> not (List.mem l labels)) required
     || List.exists (fun l -> not (List.mem l (required @ optional))) labels
  then fail ~loc expected;
  positional, List.filter (fun (label,_) -> label <> Nolabel) args

(* Host code sees the shapes of tensors: dim x 0 and dims x. *)
let host env =
  let mapper = object
    inherit Ast_traverse.map as super
    method! expression e = match e.pexp_desc with
      | Pexp_apply ({pexp_desc=Pexp_ident {txt=Lident ("dim" | "dims" as name);loc};_} as f,args)
        when not (List.mem_assoc name env) ->
        {e with pexp_desc=Pexp_apply ({f with pexp_desc=Pexp_ident {txt=Longident.parse ("Scone." ^ name);loc}},
          List.map (fun (label,a) -> label,super#expression a) args)}
      | _ -> super#expression e
  end in
  mapper#expression

(* Returns names that the expression does not contain. *)
let fresh_names expression =
  let occupied = ref Names.empty in
  let collector = object
    inherit Ast_traverse.iter as super
    method! pattern p = (match p.ppat_desc with Ppat_var n -> occupied := Names.add n.txt !occupied | _ -> ()); super#pattern p
    method! expression e = (match e.pexp_desc with Pexp_ident {txt=Lident n;_} -> occupied := Names.add n !occupied | _ -> ()); super#expression e
  end in
  collector#expression expression;
  let rec next () =
    let n = gen_symbol ~prefix:"__scone_" () in
    if Names.mem n !occupied then next () else (occupied := Names.add n !occupied; n)
  in next

let translate ~fresh ~builder =
  let builder_expr loc = ident ~loc builder in
  (* Evaluates the values in source order, then calls the function on their names. *)
  let in_order ~loc values body =
    let names = List.map (fun _ -> fresh ()) values in
    List.fold_right2 (fun name value body -> bind ~loc name value body) names values
      (body (List.map (ident ~loc) names)) in
  let rec translate env e =
    let loc = e.pexp_loc in
    let scalar fn literal = located ~loc (plain ~loc fn [builder_expr loc;literal]) in
    let tensors_of = List.map (translate env) in
    let operation ?(labels=[]) fn values =
      located ~loc (call ~loc ("Scone." ^ fn) (labels @ List.map (fun e -> Nolabel,e) values)) in
    match e.pexp_desc with
    | Pexp_ident {txt=Lident n;_} ->
      (match List.assoc_opt n env with
       | Some Tensor -> e
       | Some (Function _) -> fail ~loc ("local function " ^ n ^ " must be applied to all its arguments")
       | Some Host -> fail ~loc (n ^ " is a host value; write [%comptime " ^ n ^ "]")
       | None -> fail ~loc ("free value " ^ n ^ "; declare it as a kernel input, or write [%comptime " ^ n ^ "]"))
    (* A tensor of a host record, such as a layer's weights. *)
    | Pexp_field (record,_) when (match record.pexp_desc with Pexp_ident _ | Pexp_field _ -> true | _ -> false) -> e
    | Pexp_constant (Pconst_integer (text,suffix)) ->
      integer ~loc text;
      let literal = B.pexp_constant ~loc (Pconst_integer(text,Some 'l')) in
      (match suffix with
       | None -> scalar "Scone.Kernel.integer" literal
       | Some 'l' -> scalar "Scone.i32" literal
       | _ -> fail ~loc "only unsuffixed decimal integers and i32 literals are supported")
    | Pexp_constant (Pconst_float (_,None)) -> scalar "Scone.f32" e
    | Pexp_constant (Pconst_float (text,Some 'h')) ->
      scalar "Scone.f16" (B.pexp_constant ~loc (Pconst_float (text,None)))
    | Pexp_tuple values -> in_order ~loc (tensors_of values) (B.pexp_tuple ~loc)
    | Pexp_extension ({txt="comptime";_},_) ->
      (match Ppx_kernel.comptime_payload e with
       | Some {pexp_desc=Pexp_let (Nonrecursive,bindings,body);_} ->
         let names = List.concat_map (fun b -> pattern_names b.pvb_pat) bindings in
         B.pexp_let ~loc Nonrecursive
           (List.map (fun b -> {b with pvb_expr=host env b.pvb_expr}) bindings)
           (translate (scope Host names env) body)
       | Some {pexp_desc=Pexp_ifthenelse (condition,yes,Some no);_} ->
         B.pexp_ifthenelse ~loc (host env condition) (translate env yes) (Some (translate env no))
       | Some ({pexp_desc=Pexp_constraint (_,{ptyp_desc=Ptyp_constr ({txt=Lident "float";_},[]);_});_} as value) ->
         scalar "Scone.f32" (host env value)
       | Some value -> scalar "Scone.Kernel.host" (host env value)
       | None -> fail ~loc "[%comptime ...] contains one OCaml expression")
    | Pexp_let (Nonrecursive,[{pvb_expr={pexp_desc=Pexp_function(params,None,Pfunction_body inner);_} as f;_} as binding],body)
      when params <> [] ->
      (* An OCaml function over expressions: each call builds its own nodes. *)
      let n = match binding.pvb_pat.ppat_desc with
        | Ppat_var n -> n
        | _ -> fail ~loc:binding.pvb_pat.ppat_loc "a local function needs one name" in
      let names = parameters ~what:"local function" params in
      let value = {f with pexp_desc=Pexp_function(params,None,Pfunction_body (translate (tensors names env) inner))} in
      B.pexp_let ~loc Nonrecursive [{binding with pvb_expr=value}]
        (translate ((n.txt,Function (List.length params))::env) body)
    | Pexp_let (Nonrecursive,bindings,body) ->
      let names = List.concat_map (fun b -> variables b.pvb_pat) bindings in
      distinct ~message:"duplicate let binding name" names;
      let values = tensors_of (List.map (fun b -> b.pvb_expr) bindings) in
      let bound values = B.pexp_let ~loc Nonrecursive
        (List.map2 (fun b value -> {b with pvb_expr=value}) bindings values)
        (translate (tensors names env) body) in
      (match values with
       | [_] -> bound values
       | _ -> in_order ~loc values bound)
    | Pexp_ifthenelse (condition,yes,Some no) ->
      in_order ~loc (tensors_of [condition;yes;no]) (operation "select")
    | Pexp_ifthenelse (_,_,None) -> fail ~loc "if requires an else branch"
    | Pexp_apply ({pexp_desc=Pexp_ident {txt=Lident name;_};_},args) when List.mem_assoc name env ->
      (match List.assoc name env with
       | Tensor -> fail ~loc "tensor values cannot be called as functions"
       | Host -> applied env e
       | Function arity ->
         if List.length args <> arity || List.exists (fun (label,_) -> label <> Nolabel) args then
           fail ~loc (Printf.sprintf "local function %s expects %d unlabelled argument%s" name arity
             (if arity = 1 then "" else "s"));
         applied env e)
    | Pexp_apply ({pexp_desc=Pexp_ident {txt=Lident name;_};_},args) ->
      (match args with
       | [Nolabel,a;Nolabel,b] when List.mem_assoc name binary_operators ->
         in_order ~loc (tensors_of [a;b]) (operation (List.assoc name binary_operators))
       | [Nolabel,a;Nolabel,b] when List.mem_assoc name swapped_operators ->
         in_order ~loc (tensors_of [a;b])
           (fun values -> operation (List.assoc name swapped_operators) (List.rev values))
       | [Nolabel,a] when List.mem_assoc name unary_operators ->
         in_order ~loc (tensors_of [a]) (operation (List.assoc name unary_operators))
       | _ when List.mem_assoc name labelled_operators ->
         let (fn,_,_,_) as rule = List.assoc name labelled_operators in
         let values,labels = operands ~loc name rule args in
         let labels = List.map (fun (label,value) -> label,host env value) labels in
         (match name,values with
          | "range",[count] -> located ~loc (plain ~loc "Scone.range" [builder_expr loc;host env count])
          | "concat",[list] ->
            let rec items e = match e.pexp_desc with
              | Pexp_construct ({txt=Lident "[]";_},None) -> []
              | Pexp_construct ({txt=Lident "::";_},Some {pexp_desc=Pexp_tuple [item;rest];_}) -> item::items rest
              | _ -> fail ~loc:e.pexp_loc "concat expects a list of tensors, such as [a; b]" in
            in_order ~loc (tensors_of (items list)) (fun values -> operation ~labels fn [B.elist ~loc values])
          | _ -> in_order ~loc (tensors_of values) (operation ~labels fn))
       | _ when name = "grad" ->
         (* The derivatives by one name, or by a tuple of names. *)
         let named e = match e.pexp_desc with
           | Pexp_ident _ | Pexp_field _ -> translate env e
           | _ -> fail ~loc:e.pexp_loc "grad expects the names of tensors, such as grad loss (w, b)" in
         let gradients loss values =
           located ~loc (plain ~loc "Scone.gradients" [loss;B.pexp_array ~loc values]) in
         let get array i = plain ~loc "Stdlib.Array.get" [array;B.eint ~loc i] in
         (match args with
          | [Nolabel,loss;Nolabel,{pexp_desc=Pexp_tuple values;_}] ->
            let count = List.length values and result = fresh () in
            bind ~loc result (gradients (translate env loss) (List.map named values))
              (B.pexp_tuple ~loc (List.init count (get (ident ~loc result))))
          | [Nolabel,loss;Nolabel,value] -> get (gradients (translate env loss) [named value]) 0
          | _ -> fail ~loc "grad expects a loss and a tensor or a tuple of tensors")
       | _ when List.mem_assoc name binary_operators || List.mem_assoc name swapped_operators
             || List.mem_assoc name unary_operators -> fail ~loc ("wrong operands of " ^ name)
       | _ -> applied env e)
    | Pexp_apply ({pexp_desc=Pexp_ident _;_},_) -> applied env e
    | _ -> fail ~loc "unsupported expression; use tensors, literals, arithmetic, comparisons, if, let, tuples, tensor operations and functions"
  (* A function over expressions: labelled arguments are host values. *)
  and applied env e = match e.pexp_desc with
    | Pexp_apply (f,args) ->
      let loc = e.pexp_loc in
      let values = List.filter_map (function
        | Nolabel,({pexp_desc=Pexp_construct ({txt=Lident "()";_},None);_}) -> None
        | Nolabel,value -> Some (translate env value)
        | _ -> None) args in
      in_order ~loc values (fun values ->
        let remaining = ref values in
        B.pexp_apply ~loc f (List.map (function
          | Nolabel,({pexp_desc=Pexp_construct ({txt=Lident "()";_},None);_} as unit_) -> Nolabel,unit_
          | Nolabel,_ -> let value = List.hd !remaining in remaining := List.tl !remaining; Nolabel,value
          | label,value -> label,host env value) args))
    | _ -> assert false
  in
  translate

(* The tuple at the end of a translated body, as the results of a program. *)
let rec results ~each e = match e.pexp_desc with
  | Pexp_let (flag,bindings,body) ->
    Option.map (fun body -> {e with pexp_desc=Pexp_let (flag,bindings,body)}) (results ~each body)
  | Pexp_tuple values -> Some (B.pexp_array ~loc:e.pexp_loc (List.map each values))
  | _ -> None

let expand ~loc:_ ~path:_ expression =
  let fresh = fresh_names expression in
  let builder = fresh () in
  let types = ref [] in
  let names,body = match expression.pexp_desc with
    | Pexp_function(params,None,Pfunction_body body) when params <> [] ->
      let names = parameters ~typed:(fun t -> types := t :: !types) ~what:"kernel" params in
      List.iter (fun n ->
        if not (String.for_all (function 'a'..'z'|'A'..'Z'|'0'..'9'|'_' -> true | _ -> false) n.txt)
        then fail ~loc:n.loc "input names must use ASCII letters, digits and underscores") names;
      if List.length names > 1024 then fail ~loc:expression.pexp_loc "kernel input limit exceeded";
      names,body
    | _ -> [],expression
  in
  let body = translate ~fresh ~builder (tensors names []) body in
  let mixed = !types <> [] in
  let any e = plain ~loc:e.pexp_loc "Scone.any" [e] in
  let constructor,body = match results ~each:(if mixed then any else Fun.id) body with
    | Some body when mixed -> "Scone.Kernel.Mixed",body
    | None when mixed -> "Scone.Kernel.Mixed",B.pexp_array ~loc:body.pexp_loc [any body]
    | Some body -> "Scone.Kernel.Results",body
    | None -> "Scone.Kernel.Definition",body in
  let dtype ~loc name = Option.map (fun t ->
    B.pexp_construct ~loc {txt=Longident.parse ("Scone." ^ String.uppercase_ascii t);loc} None)
    (List.assoc_opt name !types) in
  let body = List.fold_right (fun (index,n) body ->
    let loc = n.loc in
    let arguments = [ident ~loc builder;B.eint ~loc index] in
    bind ~loc n.txt (located ~loc (match dtype ~loc n.txt with
      | Some t -> plain ~loc "Scone.input_as" (t :: arguments)
      | None -> plain ~loc "Scone.input" arguments)) body)
    (List.mapi (fun i n -> i,n) names) body in
  let loc = expression.pexp_loc in
  let declared n =
    let loc = n.loc in
    let name = B.estring ~loc n.txt in
    if not mixed then name
    else B.pexp_tuple ~loc [name;match dtype ~loc n.txt with
      | Some t ->
        let dtype = B.pexp_construct ~loc {txt=Longident.parse "Scone.Dtype";loc} (Some t) in
        B.pexp_construct ~loc {txt=Lident "Some";loc} (Some dtype)
      | None -> B.pexp_construct ~loc {txt=Lident "None";loc} None] in
  B.pexp_construct ~loc {txt=Longident.parse constructor;loc}
    (Some (B.pexp_tuple ~loc [B.elist ~loc (List.map declared names);
      B.pexp_fun ~loc Nolabel None (var ~loc builder) body]))

(* [%verified ...]: the same definition, and its syntax tree for the checker. *)
let expand_verified ~loc ~path e =
  let source = B.estring ~loc (Ppx_source.program e) in
  plain ~loc "Scone.Verified.source" [source;expand ~loc ~path e]

(* let%tensor: an OCaml function over expressions. Labelled parameters are host
   values; the others are tensors or tuples of them. *)
let tensor_function e = match e.pexp_desc with
  | Pexp_function (params,constraint_,Pfunction_body body) when params <> [] ->
    let fresh = fresh_names e in
    let builder = fresh () in
    let env = List.fold_left (fun env p -> match p.pparam_desc with
      | Pparam_val (Nolabel,None,{ppat_desc=Ppat_construct ({txt=Lident "()";_},None);_}) -> env
      | Pparam_val (Nolabel,None,pattern) ->
        let names = variables pattern in
        distinct ~message:"duplicate parameter name" names;
        tensors names env
      | Pparam_val (_,_,pattern) -> scope Host (pattern_names pattern) env
      | Pparam_newtype _ -> env) [] params in
    let tensor = List.find_map (fun p -> match p.pparam_desc with
      | Pparam_val (Nolabel,None,({ppat_desc=Ppat_var _ | Ppat_tuple _;_} as pattern)) ->
        List.nth_opt (variables pattern) 0
      | _ -> None) params in
    (match tensor with
     | None -> fail ~loc:e.pexp_loc "a tensor function needs an unlabelled tensor parameter"
     | Some n ->
       let loc = body.pexp_loc in
       let body = bind ~loc builder (plain ~loc "Scone.Kernel.builder" [ident ~loc n.txt])
         (translate ~fresh ~builder env body) in
       {e with pexp_desc=Pexp_function (params,constraint_,Pfunction_body body)})
  | _ -> fail ~loc:e.pexp_loc "let%tensor defines a function"
let tensor_binding b = match b.pvb_pat.ppat_desc with
  | Ppat_var _ -> {b with pvb_expr=tensor_function b.pvb_expr}
  | _ -> fail ~loc:b.pvb_pat.ppat_loc "expected one name"
let expand_tensor ~loc:_ ~path:_ e = match e.pexp_desc with
  | Pexp_let (Nonrecursive,bindings,body) ->
    {e with pexp_desc=Pexp_let (Nonrecursive,List.map tensor_binding bindings,body)}
  | _ -> tensor_function e
let expand_tensor_structure ~loc ~path:_ flag bindings = match flag with
  | Nonrecursive -> B.pstr_value ~loc Nonrecursive (List.map tensor_binding bindings)
  | Recursive -> fail ~loc "tensor functions have no recursion"

let rules = List.map Context_free.Rule.extension [
  Extension.declare "scone" Extension.Context.expression
    Ast_pattern.(single_expr_payload __) expand;
  Extension.declare "verified" Extension.Context.expression
    Ast_pattern.(single_expr_payload __) expand_verified;
  Extension.declare "tensor" Extension.Context.expression
    Ast_pattern.(single_expr_payload __) expand_tensor;
  Extension.declare "tensor" Extension.Context.structure_item
    Ast_pattern.(pstr (pstr_value __ __ ^:: nil)) expand_tensor_structure]
let () = Driver.register_transformation "sconeml" ~rules:(rules @ Ppx_kernel.rules)
