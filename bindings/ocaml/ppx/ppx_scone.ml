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
    let binary fn a b =
      let left = fresh () and right = fresh () in
      bind ~loc left (translate env a)
        (bind ~loc right (translate env b)
          (located ~loc (plain ~loc fn [ident ~loc left;ident ~loc right]))) in
    match e.pexp_desc with
    | Pexp_ident {txt=Lident n;_} when Names.mem n env -> e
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
      (match binding.pvb_pat.ppat_desc with
       | Ppat_var n ->
         let value = translate env binding.pvb_expr in
         let body = translate (Names.add n.txt env) body in
         B.pexp_let ~loc Nonrecursive [{binding with pvb_expr=value}] body
       | _ -> fail ~loc:binding.pvb_pat.ppat_loc "let bindings require one variable pattern")
    | Pexp_apply ({pexp_desc=Pexp_ident {txt=Lident name;_};_},args) ->
      if Names.mem name env then fail ~loc "tensor values cannot be called as functions";
      (match name,args with
       | "+",[Nolabel,a;Nolabel,b] -> binary "Scone.add" a b
       | "-",[Nolabel,a;Nolabel,b] -> binary "Scone.sub" a b
       | "*",[Nolabel,a;Nolabel,b] -> binary "Scone.mul" a b
       | "matmul",[Nolabel,a;Nolabel,b] -> binary "Scone.matmul" a b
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
         let value = fresh () in
         bind ~loc value (translate env operand)
           (located ~loc (call ~loc "Scone.sum" (axis @ [Nolabel,ident ~loc value])))
       | _ -> fail ~loc "unsupported call; use +, -, *, matmul or sum")
    | _ -> fail ~loc "unsupported expression; use tensors, literals, arithmetic, matmul, sum and nonrecursive let"
  in
  let names,body = match expression.pexp_desc with
    | Pexp_function(params,None,Pfunction_body body) when params <> [] ->
      let names = List.map (fun p -> match p.pparam_desc with
        | Pparam_val(Nolabel,None,{ppat_desc=Ppat_var n;_}) ->
          if not (String.for_all (function 'a'..'z'|'A'..'Z'|'0'..'9'|'_' -> true | _ -> false) n.txt)
          then fail ~loc:n.loc "input names must use ASCII letters, digits and underscores";
          n
        | _ -> fail ~loc:p.pparam_loc "kernel inputs must be unlabelled variable parameters") params in
      let seen = ref Names.empty in
      List.iter (fun n -> if Names.mem n.txt !seen then fail ~loc:n.loc "duplicate kernel input name";
        seen := Names.add n.txt !seen) names;
      if List.length names > 64 then fail ~loc:expression.pexp_loc "kernel input limit exceeded";
      names,body
    | _ -> [],expression
  in
  let env = List.fold_left (fun env n -> Names.add n.txt env) Names.empty names in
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
let () = Driver.register_transformation "sconeml" ~rules:[Context_free.Rule.extension extension]
