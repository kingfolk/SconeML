(* let%kernel and let%cube: OCaml syntax over Scone.Compute.

   A kernel body becomes OCaml code that builds the kernel when it runs. Names
   bound in the body stay OCaml names of kernel values, so the type checker sees
   the program that the user wrote. *)
open Ppxlib
module B = Ast_builder.Default
let fail ~loc message = Location.raise_errorf ~loc "kernel: %s" message
let ident ~loc name = B.pexp_ident ~loc {txt=Longident.parse name;loc}
let compute ~loc name = ident ~loc ("Scone.Compute."^name)
let apply ~loc f args = B.pexp_apply ~loc f (List.map (fun e -> Nolabel,e) args)
let op ~loc name args = apply ~loc (compute ~loc name) args
let unit_ ~loc = B.pexp_construct ~loc {txt=Lident "()";loc} None
let thunk ~loc body = B.pexp_fun ~loc Nolabel None (B.punit ~loc) body
let named ~loc name f args =
  B.pexp_apply ~loc (compute ~loc f)
    ((Labelled "name",B.estring ~loc name)::List.map (fun e -> Nolabel,e) args)
let compute_name ~loc name = {txt=Longident.parse ("Scone.Compute."^name);loc}
(* Element types: a number type, or a vector of two or four, such as f16x4. *)
let elements = List.concat_map (fun n -> [n,(n,None);n^"x2",(n,Some "x2");n^"x4",(n,Some "x4")])
  ["f32";"f16";"i32";"u32"]
let expected_element = "expected an element type: f32, f16, i32, u32 or a vector such as f32x4"
let element_expression ~loc name =
  let construct name = B.pexp_construct ~loc (compute_name ~loc (String.uppercase_ascii name)) in
  let number,vector = List.assoc name elements in
  let number = construct number None in
  match vector with None -> number | Some v -> construct v (Some number)
let element_type ~loc name =
  let number,vector = List.assoc name elements in
  let number = B.ptyp_constr ~loc (match number with
    | "f32" | "i32" -> {txt=Longident.parse ("Scone."^number);loc}
    | _ -> compute_name ~loc number) [] in
  match vector with None -> number | Some v -> B.ptyp_constr ~loc (compute_name ~loc v) [number]

(* Names of the body: kernel values, functions, arrays and references are used as
   they are; host values only inside compile-time code, except loop counters. *)
type kind = Kernel | Host | Counter

(* Builtins that build a value without running a statement. *)
let pure = [
  "+","add";"-","sub";"*","mul";"/","div";"mod","rem";"~-","neg";
  "land","logand";"lor","logor";"lxor","logxor";"lnot","lognot";
  "lsl","shift_left";"lsr","shift_right_logical";"asr","shift_right";
  "<","less";"<=","less_equal";">","greater";">=","greater_equal";
  "=","equal";"<>","not_equal";"not","not_";
  "min","min";"max","max";"minimum","minimum";"maximum","maximum";"abs","abs";"fma","fma";"floor","floor";
  "sqrt","square_root";"exp","exponential";"log","logarithm";"tanh","hyperbolic_tangent";
  "vec2","vec2";"vec4","vec4";"splat2","splat2";"splat4","splat4"]
let dotted = ["+.","add";"-.","sub";"*.","mul";"/.","div";"~-.","neg"]
(* to_T and bits_T for every element type T. *)
let conversions = List.concat_map (fun (n,_) ->
  ["to_"^n,("convert",n);"bits_"^n,("reinterpret",n)]) elements
let components = ["x",0;"y",1;"z",2;"w",3]
let atomics = ["atomic_add";"atomic_min";"atomic_max"]
let subgroups = ["subgroup_sum";"subgroup_min";"subgroup_max";"subgroup_prefix_sum";
  "subgroup_any";"subgroup_all";"subgroup_shuffle"]
let indices = ["local_index";"lane";"lane_count";"subgroup_id"]
let positions = ["global_id";"local_id";"group_id";"group_count";"global_count"]

let comptime_payload = function
  | {pexp_desc=Pexp_extension ({txt="comptime";_},PStr [{pstr_desc=Pstr_eval (e,_);_}]);_} -> Some e
  | _ -> None
let host_payload = function
  | {pexp_desc=Pexp_extension ({txt="host";_},PStr [{pstr_desc=Pstr_eval (e,_);_}]);_} -> Some e
  | _ -> None
let is_array_operation name = function
  | {pexp_desc=Pexp_ident {txt=Ldot (Lident "Array",n);_};_} -> n = name || n = "unsafe_"^name
  | _ -> false
let builtin env name = not (List.mem_assoc name env)

let rec quiet env e = match e.pexp_desc with
  | Pexp_ident _ | Pexp_constant _ | Pexp_construct (_,None) -> true
  | Pexp_field (e,_) -> quiet env e
  | Pexp_constraint (e,_) -> quiet env e
  | Pexp_extension ({txt="host";_},_) -> true
  | Pexp_extension ({txt="comptime";_},_) ->
    (match comptime_payload e with
     | Some {pexp_desc=(Pexp_let _ | Pexp_for _ | Pexp_ifthenelse _);_} -> false
     | _ -> true)
  | Pexp_apply ({pexp_desc=Pexp_ident {txt=Lident ("partial_i32"|"partial_f32" as n);_};_},
                [Nolabel,out;Nolabel,{pexp_desc=Pexp_array coords;_};Nolabel,count]) when builtin env n ->
    List.for_all (quiet env) (out::count::coords)
  | Pexp_apply (f,args) ->
    (match f.pexp_desc with
     | Pexp_ident {txt=Lident n;_} ->
       builtin env n && (List.mem_assoc n pure || List.mem_assoc n dotted ||
         List.mem_assoc n conversions || List.mem n ["!";"&&";"||"])
     | _ -> is_array_operation "get" f || is_array_operation "length" f)
    && List.for_all (fun (_,a) -> quiet env a) args
  | _ -> false

(* Whether a body in tail position runs statements instead of giving a value. *)
let rec is_statement e = match e.pexp_desc with
  | Pexp_sequence (_,b) | Pexp_let (_,_,b) -> is_statement b
  | Pexp_for _ | Pexp_while _ | Pexp_ifthenelse (_,_,None) | Pexp_construct ({txt=Lident "()";_},None) -> true
  | Pexp_ifthenelse (_,a,Some b) -> is_statement a || is_statement b
  | Pexp_constraint (_,{ptyp_desc=Ptyp_constr ({txt=Lident "unit";_},[]);_}) -> true
  | Pexp_apply ({pexp_desc=Pexp_ident {txt=Lident (":="|"barrier"|"storage_barrier"|"requires"|"invariant"|"ignore");_};_},_) -> true
  | Pexp_apply (f,_) -> is_array_operation "set" f
  | Pexp_extension ({txt="comptime";_},_) ->
    (match comptime_payload e with Some e -> is_statement e | None -> false)
  | _ -> false

let rec kernel_type t =
  let loc = t.ptyp_loc in
  let constr name args = B.ptyp_constr ~loc {txt=Longident.parse name;loc} args in
  let scalar = function
    | {ptyp_desc=Ptyp_constr ({txt=Lident n;_},[]);_} when List.mem_assoc n elements -> Some (element_type ~loc n)
    | {ptyp_desc=Ptyp_constr ({txt=Lident "bool";_},[]);_} -> Some (constr "bool" [])
    | {ptyp_desc=Ptyp_var _;_} as t -> Some t
    | _ -> None in
  match scalar t with
  | Some t -> constr "Scone.Compute.exp" [t]
  | None ->
    match t.ptyp_desc with
    | Ptyp_constr ({txt=Lident "unit";_},[]) -> t
    | Ptyp_constr ({txt=Lident n;_},[a]) when List.mem n ["input";"output";"shared";"local";"ref"] ->
      (match scalar a with
       | Some a -> constr ("Scone.Compute."^if n = "ref" then "var" else n) [a]
       | None -> fail ~loc:a.ptyp_loc expected_element)
    | Ptyp_tuple items -> {t with ptyp_desc=Ptyp_tuple (List.map kernel_type items)}
    | _ -> fail ~loc "expected an element type such as f32, bool or an array such as f32 input"

let element e = match e.pexp_desc with
  | Pexp_ident {txt=Lident n;_} when List.mem_assoc n elements -> element_expression ~loc:e.pexp_loc n
  | _ -> match host_payload e with
    | Some e -> e
    | None -> fail ~loc:e.pexp_loc (expected_element^", or [%host element]")

let at ~loc e =
  let p = loc.loc_start in
  B.pexp_sequence ~loc (op ~loc "at" [B.estring ~loc p.pos_fname; B.eint ~loc p.pos_lnum;
    B.eint ~loc (p.pos_cnum-p.pos_bol+1)]) e

let fresh () = gen_symbol ~prefix:"__kernel" ()
let let_ ~loc pattern value body =
  B.pexp_let ~loc Nonrecursive [B.value_binding ~loc ~pat:pattern ~expr:value] body

(* A host value as a kernel literal. *)
let lift e =
  let loc = e.pexp_loc in
  match e.pexp_desc with
  | Pexp_constraint (_,{ptyp_desc=Ptyp_constr ({txt=Lident t;_},[]);_}) ->
    (match t with
     | "int" -> op ~loc "u32" [e] | "int32" -> op ~loc "i32" [e]
     | "float" -> op ~loc "f32" [e] | "bool" -> op ~loc "bool" [e]
     | _ -> fail ~loc "a compile-time value is an int, int32, float or bool")
  | _ -> op ~loc "u32" [e]
let host_integer env e = match comptime_payload e, e.pexp_desc with
  | Some e,_ -> e
  | None,Pexp_constant (Pconst_integer (_,None)) -> e
  | None,Pexp_ident {txt=Lident n;_} when List.assoc_opt n env = Some Counter -> e
  | _ -> fail ~loc:e.pexp_loc "expected an integer literal or [%comptime n]"

let rec value env e =
  let loc = e.pexp_loc in
  match e.pexp_desc with
  | Pexp_ident {txt=Lident n;_} ->
    (match List.assoc_opt n env with
     | Some Kernel -> e
     | Some Counter -> op ~loc "u32" [e]
     | Some Host -> fail ~loc (n^" is a host value; use [%comptime "^n^"]")
     | None when List.mem n indices -> compute ~loc n
     | None when List.mem n positions -> fail ~loc (n^" has three axes; use "^n^".x, .y or .z")
     | None -> fail ~loc ("free value "^n^"; declare a parameter or use [%comptime "^n^"]"))
  | Pexp_constant (Pconst_integer (text,None)) ->
    (match int_of_string_opt text with
     | Some n when n >= 0 && n <= 0xffffffff -> op ~loc "u32" [e]
     | Some n when n < 0 -> fail ~loc "an unsuffixed integer is u32; write i32 values as -1l"
     | _ -> fail ~loc "integer literal outside the u32 range")
  | Pexp_constant (Pconst_integer (_,Some 'l')) -> op ~loc "i32" [e]
  | Pexp_constant (Pconst_float (_,None)) -> op ~loc "f32" [e]
  | Pexp_constant (Pconst_float (text,Some 'h')) ->
    op ~loc "f16" [B.pexp_constant ~loc (Pconst_float (text,None))]
  | Pexp_construct ({txt=Lident ("true"|"false");_},None) -> op ~loc "bool" [e]
  | Pexp_constraint (inner,t) -> {e with pexp_desc=Pexp_constraint (value env inner,kernel_type t)}
  | Pexp_tuple items ->
    sequence ~loc env (List.map (fun i -> i,true) items) (fun items -> {e with pexp_desc=Pexp_tuple items})
  | Pexp_sequence (a,b) -> B.pexp_sequence ~loc (statement env a) (value env b)
  | Pexp_let (Nonrecursive,bindings,body) -> let_bindings env ~loc bindings (fun env -> value env body)
  | Pexp_ifthenelse (c,a,Some b) ->
    op ~loc "choose" [value env c;thunk ~loc (value env a);thunk ~loc (value env b)]
  | Pexp_ifthenelse (_,_,None) -> fail ~loc "a value needs an else branch"
  | Pexp_field ({pexp_desc=Pexp_ident {txt=Lident n;_};_},{txt=Lident axis;_})
    when builtin env n && List.mem n positions ->
    (match axis with
     | "x" | "y" | "z" -> op ~loc n
       [B.pexp_construct ~loc {txt=Longident.parse ("Scone.Compute."^String.uppercase_ascii axis);loc} None]
     | _ -> fail ~loc "the axes are x, y and z")
  | Pexp_field (v,{txt=Lident n;_}) when List.mem_assoc n components ->
    let index = List.assoc n components and v = value env v in
    let v = if index < 2 then v else
      let any = B.ptyp_any ~loc in
      let four = B.ptyp_constr ~loc (compute_name ~loc "x4") [any] in
      B.pexp_constraint ~loc v (B.ptyp_constr ~loc (compute_name ~loc "exp") [four]) in
    op ~loc "component" [v;B.eint ~loc index]
  | Pexp_field _ -> fail ~loc "the components of a vector are x, y, z and w"
  | Pexp_extension ({txt="host";_},_) ->
    (match host_payload e with Some e -> e | None -> fail ~loc "[%host] expects an expression")
  | Pexp_extension ({txt="comptime";_},_) ->
    (match comptime_payload e with
     | Some {pexp_desc=Pexp_ifthenelse (c,a,b);_} ->
       let b = match b with Some b -> b | None -> fail ~loc "a value needs an else branch" in
       B.pexp_ifthenelse ~loc c (value env a) (Some (value env b))
     | Some ({pexp_desc=Pexp_let (rec_,bindings,body);_} as inner) ->
       {inner with pexp_desc=Pexp_let (rec_,bindings,value (host_names env bindings) body)}
     | Some e -> lift e
     | None -> fail ~loc "[%comptime] expects an expression")
  | Pexp_apply (f,args) -> call env ~loc f args
  | Pexp_function _ -> fail ~loc "a function must be bound by let or passed with [%host ...]"
  | Pexp_let (Recursive,_,_) -> fail ~loc "kernels have no recursion"
  | Pexp_for _ | Pexp_while _ -> fail ~loc "a loop has no value"
  | _ -> fail ~loc "unsupported expression in a kernel"

(* Operands in source order. If one of them runs statements, the operands before
   it are evaluated first. *)
and sequence ~loc env operands build =
  let translated (e,_) = value env e in
  if List.for_all (fun (e,_) -> quiet env e) operands then build (List.map translated operands)
  else
    let rec go done_ = function
      | [] -> build (List.rev done_)
      | ((e,bindable) as operand)::rest ->
        let name = fresh () in
        let simple = match e.pexp_desc with
          | Pexp_ident _ | Pexp_constant _ | Pexp_construct _ | Pexp_extension _ -> true | _ -> false in
        let late = List.exists (fun (e,_) -> not (quiet env e)) rest in
        let v = translated operand in
        let v = if bindable && late && not simple then op ~loc "bind" [v] else v in
        let_ ~loc (B.pvar ~loc name) v (go (B.evar ~loc name::done_) rest) in
    go [] operands

and call env ~loc f args =
  let unlabelled count = 
    if List.length args <> count || List.exists (fun (l,_) -> l <> Nolabel) args then
      fail ~loc (Printf.sprintf "expected %d unlabelled argument%s" count (if count = 1 then "" else "s"));
    List.map snd args in
  let values count build = sequence ~loc env (List.map (fun e -> e,true) (unlabelled count)) build in
  let array count build = match unlabelled count with
    | a::rest -> sequence ~loc env ((a,false)::List.map (fun e -> e,true) rest) build
    | [] -> assert false in
  match f.pexp_desc with
  | Pexp_ident {txt=Lident n;_} when builtin env n &&
      (List.mem_assoc n pure || List.mem_assoc n dotted || List.mem_assoc n conversions ||
       List.mem n atomics || List.mem n subgroups || List.mem n ["partial_i32";"partial_f32"] ||
       List.mem n ["!";"&&";"||";"subgroup_broadcast";":=";"ref";"shared";"local";"barrier";"storage_barrier";"requires";"invariant";"ignore"]) ->
    (match n with
     | "!" -> op ~loc "get" (List.map (value env) (unlabelled 1))
     | "&&" | "||" ->
       (match unlabelled 2 with
        | [a;b] when quiet env b -> op ~loc (if n = "&&" then "both" else "either") [value env a;value env b]
        | [a;b] ->
          let constant b = thunk ~loc (op ~loc "bool" [B.ebool ~loc b]) in
          let b = thunk ~loc (value env b) in
          op ~loc "choose" (value env a :: if n = "&&" then [b;constant false] else [constant true;b])
        | _ -> assert false)
     | "partial_i32" | "partial_f32" ->
       (match unlabelled 3 with
        | [out;{pexp_desc=Pexp_array coords;_};count] ->
          op ~loc n [value env out; B.pexp_array ~loc (List.map (value env) coords); value env count]
        | _ -> fail ~loc "expected an output, an array of coordinates and a count")
     | "subgroup_broadcast" ->
       (match unlabelled 2 with
        | [e;lane] -> op ~loc n [value env e;host_integer env lane]
        | _ -> assert false)
     | "ref" -> fail ~loc "ref is only allowed as let r = ref e in ..."
     | "shared" | "local" -> fail ~loc (n^" is only allowed as let a = "^n^" f32 16 in ...")
     | ":=" | "barrier" | "storage_barrier" | "requires" | "invariant" | "ignore" -> fail ~loc (n^" has no value")
     | _ when List.mem n atomics -> array 3 (op ~loc n)
     | _ when List.mem n subgroups -> values (if n = "subgroup_shuffle" then 2 else 1) (op ~loc n)
     | _ ->
       match List.assoc_opt n conversions with
       | Some (f,element) -> values 1 (fun args -> op ~loc f (element_expression ~loc element::args))
       | None ->
         let count = match n with
           | "~-" | "~-." | "lnot" | "not" | "abs" | "floor" | "sqrt" | "exp" | "log" | "tanh"
           | "splat2" | "splat4" -> 1
           | "fma" -> 3 | "vec4" -> 4 | _ -> 2 in
         match List.assoc_opt n dotted with
         | None -> values count (op ~loc (List.assoc n pure))
         | Some name -> values count (fun args ->
           let f32 = kernel_type (B.ptyp_constr ~loc {txt=Lident "f32";loc} []) in
           op ~loc name (List.map (fun a -> B.pexp_constraint ~loc a f32) args)))
  | _ when is_array_operation "get" f -> array 2 (op ~loc "load")
  | _ when is_array_operation "length" f -> array 1 (op ~loc "length")
  | _ when is_array_operation "set" f -> fail ~loc "an assignment has no value"
  | Pexp_ident {txt;_} ->
    (match txt with
     | Lident n when List.assoc_opt n env = Some Counter -> fail ~loc (n^" is not a function")
     | _ -> ());
    (* A function over kernel values. Labelled arguments are host values. *)
    let simple e = match e.pexp_desc with
      | Pexp_ident _ | Pexp_constant _ | Pexp_construct _ | Pexp_extension _ -> true | _ -> false in
    let rec go done_ = function
      | [] -> B.pexp_apply ~loc f (List.rev done_)
      | (Nolabel,{pexp_desc=Pexp_construct ({txt=Lident "()";_},None);_} as unit_)::rest -> go (unit_::done_) rest
      | (Nolabel,a)::rest when simple a -> go ((Nolabel,value env a)::done_) rest
      | (Nolabel,a)::rest ->
        let name = fresh () in
        let_ ~loc (B.pvar ~loc name) (op ~loc "bind" [value env a]) (go ((Nolabel,B.evar ~loc name)::done_) rest)
      | labelled::rest -> go (labelled::done_) rest in
    go [] args
  | _ -> fail ~loc "only a named function can be called"

and statement env e =
  let loc = e.pexp_loc in
  match e.pexp_desc with
  | Pexp_construct ({txt=Lident "()";_},None) -> e
  | Pexp_sequence (a,b) -> B.pexp_sequence ~loc (statement env a) (statement env b)
  | Pexp_constraint (e,{ptyp_desc=Ptyp_constr ({txt=Lident "unit";_},[]);_}) -> statement env e
  | Pexp_let (Nonrecursive,bindings,body) -> let_bindings env ~loc bindings (fun env -> statement env body)
  | Pexp_ifthenelse (c,a,b) ->
    let a = thunk ~loc (statement env a) in
    at ~loc (match b with
      | None -> op ~loc "when_" [value env c;a]
      | Some b -> op ~loc "if_" [value env c;a;thunk ~loc (statement env b)])
  | Pexp_while (c,body) -> at ~loc (op ~loc "while_" [thunk ~loc (value env c);thunk ~loc (statement env body)])
  | Pexp_for (pattern,first,last,direction,body) ->
    let name,env' = match pattern.ppat_desc with
      | Ppat_var n -> n.txt,(n.txt,Kernel)::env
      | Ppat_any -> "i",env
      | _ -> fail ~loc:pattern.ppat_loc "a loop needs a variable" in
    at ~loc (sequence ~loc env [first,true;last,true] (fun bounds ->
      named ~loc name (match direction with Upto -> "for_" | Downto -> "for_down")
        (bounds@[B.pexp_fun ~loc Nolabel None pattern (statement env' body)])))
  | Pexp_extension ({txt="comptime";_},_) ->
    (match comptime_payload e with
     | Some ({pexp_desc=Pexp_for (({ppat_desc=(Ppat_var _ | Ppat_any);_} as pattern),first,last,direction,body);_} as inner) ->
       let env = match pattern.ppat_desc with Ppat_var n -> (n.txt,Counter)::env | _ -> env in
       {inner with pexp_desc=Pexp_for (pattern,first,last,direction,statement env body)}
     | Some {pexp_desc=Pexp_ifthenelse (c,a,b);_} ->
       B.pexp_ifthenelse ~loc c (statement env a) (Option.map (statement env) b)
     | Some ({pexp_desc=Pexp_let (rec_,bindings,body);_} as inner) ->
       {inner with pexp_desc=Pexp_let (rec_,bindings,statement (host_names env bindings) body)}
     | _ -> fail ~loc "expected for%comptime, if%comptime or let%comptime")
  | Pexp_apply ({pexp_desc=Pexp_ident {txt=Lident n;_};_},args) when builtin env n &&
      List.mem n [":=";"barrier";"storage_barrier";"requires";"invariant";"ignore"] ->
    (match n,args with
     | ":=",[Nolabel,r;Nolabel,v] -> at ~loc (sequence ~loc env [r,false;v,true] (op ~loc "assign"))
     | ("barrier"|"storage_barrier"),[Nolabel,{pexp_desc=Pexp_construct ({txt=Lident "()";_},None);_}] ->
       at ~loc (op ~loc n [unit_ ~loc])
     | "invariant",[Nolabel,v] ->
       if not (quiet env v) then fail ~loc "an invariant runs no statements";
       at ~loc (op ~loc n [value env v])
     | "requires",[Nolabel,v] ->
       if not (quiet env v) then fail ~loc "a requirement runs no statements";
       at ~loc (op ~loc n [value env v])
     | "ignore",[Nolabel,v] -> at ~loc (apply ~loc (ident ~loc "Stdlib.ignore") [value env v])
     | _ -> fail ~loc (n^" has other arguments"))
  | Pexp_apply ({pexp_desc=Pexp_ident {txt=Lident n;_};_} as f,args) when builtin env n && List.mem n atomics ->
    (* The previous value may be dropped. *)
    at ~loc (apply ~loc (ident ~loc "Stdlib.ignore") [call env ~loc f args])
  | Pexp_apply (f,[Nolabel,a;Nolabel,i;Nolabel,v]) when is_array_operation "set" f ->
    at ~loc (sequence ~loc env [a,false;i,true;v,true] (op ~loc "store"))
  | Pexp_apply (f,_) when quiet env e ->
    ignore f; fail ~loc "this value is not used"
  | Pexp_apply (f,args) -> at ~loc (B.pexp_constraint ~loc (call env ~loc f args) (B.ptyp_constr ~loc {txt=Lident "unit";loc} []))
  | Pexp_let (Recursive,_,_) -> fail ~loc "kernels have no recursion"
  | _ -> fail ~loc "expected a statement"

and body env e = if is_statement e then statement env e else value env e

and host_names env bindings =
  List.fold_left (fun env b ->
    let names = object
      inherit [string list] Ast_traverse.fold as super
      method! pattern p names = super#pattern p (match p.ppat_desc with Ppat_var n -> n.txt::names | _ -> names)
    end in
    List.map (fun n -> n,Host) (names#pattern b.pvb_pat []) @ env) env bindings

(* let binds the value of an expression once. References, arrays, functions and
   other names are bound as they are. *)
and let_bindings env ~loc bindings continue =
  let bound = List.map (binding env) bindings in
  let env = List.fold_left (fun env (names,_,_) -> List.map (fun n -> n,Kernel) names @ env) env bound in
  match bound with
  | [_,pattern,wrap] -> at ~loc (wrap (fun v -> B.pexp_let ~loc Nonrecursive
      [B.value_binding ~loc ~pat:pattern ~expr:v] (continue env)))
  | _ ->
    let names = List.map (fun _ -> fresh ()) bound in
    at ~loc (List.fold_right2 (fun name (_,_,wrap) rest -> wrap (fun v -> let_ ~loc (B.pvar ~loc name) v rest))
      names bound
      (B.pexp_let ~loc Nonrecursive (List.map2 (fun name (_,pattern,_) ->
        B.value_binding ~loc ~pat:pattern ~expr:(B.evar ~loc name)) names bound) (continue env)))

and binding env b =
  let loc = b.pvb_loc in
  let pattern,annotation = match b.pvb_pat.ppat_desc,b.pvb_constraint with
    | Ppat_constraint (p,t),None -> p,Some t
    | _,Some (Pvc_constraint {typ;_}) -> b.pvb_pat,Some typ
    | _ -> b.pvb_pat,None in
  let typed v = match annotation with
    | None -> v
    | Some t -> B.pexp_constraint ~loc v (kernel_type t) in
  let whole names v = names,pattern,(fun continue -> continue (typed v)) in
  let expression = b.pvb_expr in
  match pattern.ppat_desc with
  | Ppat_construct ({txt=Lident "()";_},None) -> [],pattern,(fun continue -> continue (statement env expression))
  | Ppat_any -> whole [] (value env expression)
  | Ppat_tuple items ->
    let names = List.map (fun p -> match p.ppat_desc with
      | Ppat_var n -> n.txt
      | _ -> fail ~loc:p.ppat_loc "a tuple pattern contains only variables") items in
    let temporary = List.map (fun _ -> fresh ()) names in
    names,pattern,(fun continue ->
      let_ ~loc (B.ppat_tuple ~loc (List.map (B.pvar ~loc) temporary)) (typed (value env expression))
        (List.fold_right2 (fun name t rest -> let_ ~loc (B.pvar ~loc t) (named ~loc name "bind" [B.evar ~loc t]) rest)
          names temporary (continue (B.pexp_tuple ~loc (List.map (B.evar ~loc) temporary)))))
  | Ppat_var {txt=name;_} ->
    (match expression.pexp_desc with
     | Pexp_function (params,constraint_,Pfunction_body inner) ->
       whole [name] (cube env expression params constraint_ inner)
     | Pexp_ident _ | Pexp_extension ({txt="host";_},_) -> whole [name] (value env expression)
     | Pexp_apply ({pexp_desc=Pexp_ident {txt=Lident "ref";_};_},[Nolabel,e]) when builtin env "ref" ->
       whole [name] (named ~loc name "var" [value env e])
     | Pexp_apply ({pexp_desc=Pexp_ident {txt=Lident ("shared"|"local" as n);_};_},args) when builtin env n ->
       (match args with
        | [Nolabel,t;Nolabel,count] -> whole [name] (named ~loc name n [element t;host_integer env count])
        | _ -> fail ~loc (n^" expects an element type and a count"))
     | _ -> whole [name] (named ~loc name "bind" [value env expression]))
  | _ -> fail ~loc:pattern.ppat_loc "let needs a variable, a tuple of variables or ()"

(* A function over kernel values; labelled parameters are host values. *)
and cube env whole params constraint_ inner =
  let env,params = List.fold_left_map (fun env p -> match p.pparam_desc with
    | Pparam_newtype _ -> env,p
    | Pparam_val (Nolabel,default,pattern) ->
      let name,pattern' = match pattern.ppat_desc with
        | Ppat_constraint ({ppat_desc=Ppat_var n;_} as v,t) -> [n.txt],{pattern with ppat_desc=Ppat_constraint (v,kernel_type t)}
        | Ppat_var n -> [n.txt],pattern
        | Ppat_any | Ppat_construct ({txt=Lident "()";_},None) -> [],pattern
        | _ -> fail ~loc:pattern.ppat_loc "a parameter is a variable" in
      List.map (fun n -> n,Kernel) name @ env,{p with pparam_desc=Pparam_val (Nolabel,default,pattern')}
    | Pparam_val ((Labelled _ | Optional _),_,pattern) ->
      host_names env [B.value_binding ~loc:pattern.ppat_loc ~pat:pattern ~expr:(unit_ ~loc:pattern.ppat_loc)],p) env params in
  let constraint_,unit_result = match constraint_ with
    | Some (Pconstraint t) -> Some (Pconstraint (kernel_type t)),
      (match t.ptyp_desc with Ptyp_constr ({txt=Lident "unit";_},[]) -> true | _ -> false)
    | other -> other,false in
  let inner = if unit_result then statement env inner else body env inner in
  {whole with pexp_desc=Pexp_function (params,constraint_,Pfunction_body inner)}

(* A definition: labelled parameters become arguments of the definition. *)
let definition name e =
  let loc = e.pexp_loc in
  match e.pexp_desc with
  | Pexp_function (params,constraint_,Pfunction_body inner) ->
    (match constraint_ with
     | None | Some (Pconstraint {ptyp_desc=Ptyp_constr ({txt=Lident "unit";_},[]);_}) -> ()
     | _ -> fail ~loc "a kernel returns unit");
    let host,device = List.partition (fun p -> match p.pparam_desc with
      | Pparam_newtype _ | Pparam_val (Labelled _,_,_) -> true
      | Pparam_val (Nolabel,None,_) -> false
      | Pparam_val _ -> fail ~loc:p.pparam_loc "kernel parameters cannot be optional") params in
    let env = List.fold_left (fun env p -> match p.pparam_desc with
      | Pparam_val (_,_,pattern) ->
        host_names env [B.value_binding ~loc ~pat:pattern ~expr:(unit_ ~loc)]
      | Pparam_newtype _ -> env) [] host in
    let parameters = List.filter_map (fun p -> match p.pparam_desc with
      | Pparam_val (_,_,{ppat_desc=Ppat_constraint ({ppat_desc=Ppat_var n;_},t);_}) ->
        if not (String.for_all (function 'a'..'z'|'A'..'Z'|'0'..'9'|'_' -> true | _ -> false) n.txt) then
          fail ~loc:n.loc "parameter names use ASCII letters, digits and underscores";
        let element t = match t.ptyp_desc with
          | Ptyp_constr ({txt=Lident name;_},[]) when List.mem_assoc name elements ->
            element_expression ~loc:t.ptyp_loc name
          | Ptyp_extension ({txt="host";_},PStr [{pstr_desc=Pstr_eval (e,_);_}]) -> e
          | _ -> fail ~loc:t.ptyp_loc (expected_element^", or [%host element]") in
        Some (n,match t.ptyp_desc with
          | Ptyp_constr ({txt=Lident "input";_},[t]) -> "Input",element t
          | Ptyp_constr ({txt=Lident "output";_},[t]) -> "Output",element t
          | _ -> "Parameter",element t)
      | Pparam_val (_,_,{ppat_desc=Ppat_construct ({txt=Lident "()";_},None);_}) when List.length device = 1 -> None
      | _ -> fail ~loc:p.pparam_loc "a kernel parameter needs a type: (x : f32 input), (y : f32 output) or (n : u32)") device in
    ignore (List.fold_left (fun seen (n,_) ->
      if List.mem n.txt seen then fail ~loc:n.loc "duplicate kernel parameter" else n.txt::seen) [] parameters);
    let construct name argument = B.pexp_construct ~loc {txt=Longident.parse ("Scone.Compute."^name);loc} argument in
    let signature = List.fold_right (fun (n,(kind,element)) rest ->
      construct kind (Some (B.pexp_tuple ~loc:n.loc [B.estring ~loc:n.loc n.txt;element;rest]))) parameters (construct "Returning" None) in
    let env = List.fold_left (fun env (n,_) -> (n.txt,Kernel)::env) env parameters in
    let inner = statement env inner in
    let function_ = List.fold_right (fun (n,_) rest ->
      B.pexp_fun ~loc Nolabel None (B.ppat_var ~loc:n.loc n) rest) parameters inner in
    let result = op ~loc "define" [B.estring ~loc name;signature;function_] in
    if host = [] then result else {e with pexp_desc=Pexp_function (host,None,Pfunction_body result)}
  | _ -> fail ~loc "expected a function, such as fun (x : f32 input) (y : f32 output) -> ..."

let expand_binding extension b = match b.pvb_pat.ppat_desc,extension with
  | Ppat_var n,`Kernel -> {b with pvb_expr=definition n.txt b.pvb_expr}
  | Ppat_var _,`Cube ->
    (match b.pvb_expr.pexp_desc with
     | Pexp_function (params,constraint_,Pfunction_body inner) ->
       {b with pvb_expr=cube [] b.pvb_expr params constraint_ inner}
     | _ -> fail ~loc:b.pvb_expr.pexp_loc "let%cube defines a function")
  | _ -> fail ~loc:b.pvb_pat.ppat_loc "expected one name"
let expand_expression extension ~loc ~path:_ e = match e.pexp_desc,extension with
  | Pexp_let (Nonrecursive,bindings,body),_ ->
    {e with pexp_desc=Pexp_let (Nonrecursive,List.map (expand_binding extension) bindings,body)}
  | Pexp_function _,`Kernel -> definition "kernel" e
  | Pexp_function (params,constraint_,Pfunction_body inner),`Cube -> cube [] e params constraint_ inner
  | _ -> fail ~loc "expected a function or a nonrecursive let"
let expand_structure extension ~loc ~path:_ rec_ bindings = match rec_ with
  | Nonrecursive -> B.pstr_value ~loc Nonrecursive (List.map (expand_binding extension) bindings)
  | Recursive -> fail ~loc "kernels have no recursion"
let rules = List.concat_map (fun (name,extension) -> [
    Extension.declare name Extension.Context.expression
      Ast_pattern.(single_expr_payload __) (expand_expression extension);
    Extension.declare name Extension.Context.structure_item
      Ast_pattern.(pstr (pstr_value __ __ ^:: nil)) (expand_structure extension)])
  ["kernel",`Kernel;"cube",`Cube] |> List.map Context_free.Rule.extension
