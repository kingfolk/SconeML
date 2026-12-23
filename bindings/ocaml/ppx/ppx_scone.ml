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
let literal_array ~what e = match e.pexp_desc with
  | Pexp_array items ->
    B.pexp_array ~loc:e.pexp_loc (List.map (fun item -> match item.pexp_desc with
      | Pexp_constant (Pconst_integer (text,None)) when int_of_string_opt text <> None -> item
      | _ -> fail ~loc:item.pexp_loc (what ^ " must be an array of integer literals")) items)
  | _ -> fail ~loc:e.pexp_loc (what ^ " must be an array of integer literals")
let variable binding = match binding.pvb_pat.ppat_desc with
  | Ppat_var n -> n
  | _ -> fail ~loc:binding.pvb_pat.ppat_loc "let bindings require one variable pattern"
let distinct ~message names =
  ignore (List.fold_left (fun seen n ->
    if Names.mem n.txt seen then fail ~loc:n.loc message else Names.add n.txt seen) Names.empty names)
let parameters ~what params =
  let names = List.map (fun p -> match p.pparam_desc with
    | Pparam_val(Nolabel,None,{ppat_desc=Ppat_var n;_}) -> n
    | _ -> fail ~loc:p.pparam_loc (what ^ " inputs must be unlabelled variable parameters")) params in
  distinct ~message:("duplicate " ^ what ^ " input name") names;
  names
(* env maps each name in scope to None for a tensor, or a local function's arity. *)
let expand ~loc:_ ~path:_ expression =
  let occupied = ref Names.empty in
  let collector = object
    inherit Ast_traverse.iter as super
    method! pattern p = (match p.ppat_desc with Ppat_var n -> occupied := Names.add n.txt !occupied | _ -> ()); super#pattern p
    method! expression e = (match e.pexp_desc with Pexp_ident {txt=Lident n;_} -> occupied := Names.add n !occupied | _ -> ()); super#expression e
  end in
  collector#expression expression;
  let fresh () =
    let rec next () =
      let n = gen_symbol ~prefix:"__scone_" () in
      if Names.mem n !occupied then next () else (occupied := Names.add n !occupied; n)
    in next () in
  let builder = fresh () in
  let builder_expr loc = ident ~loc builder in
  let rec translate env e =
    let loc = e.pexp_loc in
    let scalar fn literal = located ~loc (plain ~loc fn [builder_expr loc;literal]) in
    let binary ?(swap=false) fn a b =
      let left = fresh () and right = fresh () in
      bind ~loc left (translate env a)
        (bind ~loc right (translate env b)
          (located ~loc (plain ~loc fn (if swap then [ident ~loc right;ident ~loc left] else [ident ~loc left;ident ~loc right])))) in
    let unary fn labelled operand =
      let value = fresh () in
      bind ~loc value (translate env operand)
        (located ~loc (call ~loc fn (labelled @ [Nolabel,ident ~loc value]))) in
    match e.pexp_desc with
    | Pexp_ident {txt=Lident n;_} when List.mem_assoc n env ->
      (match List.assoc n env with
       | None -> e
       | Some _ -> fail ~loc ("local function " ^ n ^ " must be applied to all its arguments"))
    | Pexp_ident {txt=Lident n;_} -> fail ~loc ("free value " ^ n ^ "; declare it as a kernel input")
    | Pexp_constant (Pconst_integer (text,suffix)) ->
      integer ~loc text;
      let literal = B.pexp_constant ~loc (Pconst_integer(text,Some 'l')) in
      (match suffix with
       | None -> scalar "Scone.Kernel.integer" literal
       | Some 'l' -> scalar "Scone.i32" literal
       | _ -> fail ~loc "only unsuffixed decimal integers and i32 literals are supported")
    | Pexp_constant (Pconst_float (_,None)) -> scalar "Scone.f32" e
    | Pexp_let (Nonrecursive,[binding],body) ->
      let n = variable binding in
      let value,kind = match binding.pvb_expr with
        | {pexp_desc=Pexp_function(params,None,Pfunction_body inner);_} as f when params <> [] ->
          (* An OCaml function over expressions: each call builds its own nodes. *)
          let names = parameters ~what:"local function" params in
          let scope = List.fold_left (fun env n -> (n.txt,None)::env) env names in
          {f with pexp_desc=Pexp_function(params,None,Pfunction_body (translate scope inner))},
          Some (List.length params)
        | value -> translate env value,None in
      let body = translate ((n.txt,kind)::env) body in
      B.pexp_let ~loc Nonrecursive [{binding with pvb_expr=value}] body
    | Pexp_let (Nonrecursive,bindings,body) ->
      (* Construct right-hand sides in source order, then bind them together. *)
      let names = List.map variable bindings in
      distinct ~message:"duplicate let binding name" names;
      let values = List.map (fun b -> translate env b.pvb_expr) bindings in
      let fresh_names = List.map (fun _ -> fresh ()) bindings in
      let body = translate (List.fold_left (fun env n -> (n.txt,None)::env) env names) body in
      let body = B.pexp_let ~loc Nonrecursive
        (List.map2 (fun b name -> {b with pvb_expr=ident ~loc:b.pvb_loc name}) bindings fresh_names) body in
      List.fold_right2 (fun name value body -> bind ~loc name value body) fresh_names values body
    | Pexp_ifthenelse (condition,yes,Some no) ->
      let names = [fresh ();fresh ();fresh ()] in
      List.fold_right2 (fun name value body -> bind ~loc name value body) names
        [translate env condition;translate env yes;translate env no]
        (located ~loc (plain ~loc "Scone.select" (List.map (ident ~loc) names)))
    | Pexp_ifthenelse (_,_,None) -> fail ~loc "if requires an else branch"
    | Pexp_apply ({pexp_desc=Pexp_ident {txt=Lident name;_};_},args) ->
      (match List.assoc_opt name env with
       | Some None -> fail ~loc "tensor values cannot be called as functions"
       | Some (Some arity) ->
         if List.length args <> arity || List.exists (fun (label,_) -> label <> Nolabel) args then
           fail ~loc (Printf.sprintf "local function %s expects %d unlabelled argument%s" name arity
             (if arity = 1 then "" else "s"));
         let names = List.map (fun _ -> fresh ()) args in
         List.fold_right2 (fun fresh (_,value) body -> bind ~loc fresh (translate env value) body)
           names args (plain ~loc name (List.map (ident ~loc) names))
       | None ->
       match name,args with
       | "+",[Nolabel,a;Nolabel,b] -> binary "Scone.add" a b
       | "-",[Nolabel,a;Nolabel,b] -> binary "Scone.sub" a b
       | "*",[Nolabel,a;Nolabel,b] -> binary "Scone.mul" a b
       | "/",[Nolabel,a;Nolabel,b] -> binary "Scone.div" a b
       | "matmul",[Nolabel,a;Nolabel,b] -> binary "Scone.matmul" a b
       | "min",[Nolabel,a;Nolabel,b] -> binary "Scone.minimum" a b
       | "max",[Nolabel,a;Nolabel,b] -> binary "Scone.maximum" a b
       | "<",[Nolabel,a;Nolabel,b] -> binary "Scone.less" a b
       | "<=",[Nolabel,a;Nolabel,b] -> binary "Scone.less_equal" a b
       | ">",[Nolabel,a;Nolabel,b] -> binary ~swap:true "Scone.less" a b
       | ">=",[Nolabel,a;Nolabel,b] -> binary ~swap:true "Scone.less_equal" a b
       | "=",[Nolabel,a;Nolabel,b] -> binary "Scone.equal" a b
       | "<>",[Nolabel,a;Nolabel,b] -> binary "Scone.not_equal" a b
       | "~-",[Nolabel,a] ->
         unary "Scone.neg" [] a
       | "sqrt",[Nolabel,a] -> unary "Scone.square_root" [] a
       | "exp",[Nolabel,a] -> unary "Scone.exponential" [] a
       | "log",[Nolabel,a] -> unary "Scone.logarithm" [] a
       | "tanh",[Nolabel,a] -> unary "Scone.hyperbolic_tangent" [] a
       | "transpose",_ ->
         let operand,axes = match args with
           | [Nolabel,a] -> a,[]
           | [Labelled "axes",axes;Nolabel,a] | [Nolabel,a;Labelled "axes",axes] ->
             a,[Labelled "axes",literal_array ~what:"axes" axes]
           | _ -> fail ~loc "transpose expects one operand and an optional literal ~axes" in
         unary "Scone.transpose" axes operand
       | "reshape",_ ->
         let operand,shape = match args with
           | [Labelled "shape",shape;Nolabel,a] | [Nolabel,a;Labelled "shape",shape] -> a,shape
           | _ -> fail ~loc "reshape expects one operand and a literal ~shape" in
         unary "Scone.reshape" [Labelled "shape",literal_array ~what:"shape" shape] operand
       | "sum",_ ->
         let operand,axis = match args with
           | [Nolabel,a] -> a,None
           | [Labelled "axis",axis;Nolabel,a]
           | [Nolabel,a;Labelled "axis",axis] -> a,Some axis
           | _ -> fail ~loc "sum expects one operand and an optional literal ~axis" in
         let axis = match axis with
           | None -> []
           | Some ({pexp_desc=Pexp_constant(Pconst_integer(text,None));pexp_loc;_}) ->
             let value = try int_of_string text with _ -> fail ~loc:pexp_loc "axis must be a nonnegative integer literal" in
             if value < 0 then fail ~loc:pexp_loc "axis must be a nonnegative integer literal";
             [Labelled "axis",B.eint ~loc:pexp_loc value]
           | Some axis -> fail ~loc:axis.pexp_loc "axis must be a nonnegative integer literal" in
         unary "Scone.sum" axis operand
       | _ -> fail ~loc "unsupported call; use +, -, *, /, comparisons, min, max, sqrt, exp, log, tanh, matmul, transpose, reshape, sum or a local function")
    | _ -> fail ~loc "unsupported expression; use tensors, literals, arithmetic, comparisons, if, matmul, transpose, reshape, sum and nonrecursive let"
  in
  let names,body = match expression.pexp_desc with
    | Pexp_function(params,None,Pfunction_body body) when params <> [] ->
      let names = parameters ~what:"kernel" params in
      List.iter (fun n ->
        if not (String.for_all (function 'a'..'z'|'A'..'Z'|'0'..'9'|'_' -> true | _ -> false) n.txt)
        then fail ~loc:n.loc "input names must use ASCII letters, digits and underscores") names;
      if List.length names > 64 then fail ~loc:expression.pexp_loc "kernel input limit exceeded";
      names,body
    | _ -> [],expression
  in
  let env = List.fold_left (fun env n -> (n.txt,None)::env) [] names in
  let body = translate env body in
  let body = List.fold_right (fun (index,n) body ->
    bind ~loc:n.loc n.txt (located ~loc:n.loc (plain ~loc:n.loc "Scone.input" [builder_expr n.loc;B.eint ~loc:n.loc index])) body)
    (List.mapi (fun i n -> i,n) names) body in
  let loc = expression.pexp_loc in
  B.pexp_construct ~loc {txt=Longident.parse "Scone.Kernel.Definition";loc}
    (Some (B.pexp_tuple ~loc [B.elist ~loc (List.map (fun n -> B.estring ~loc:n.loc n.txt) names);
      B.pexp_fun ~loc Nolabel None (var ~loc builder) body]))

let extension = Extension.declare "scone" Extension.Context.expression
  Ast_pattern.(single_expr_payload __) expand
let () = Driver.register_transformation "sconeml" ~rules:(Context_free.Rule.extension extension::Ppx_kernel.rules)
