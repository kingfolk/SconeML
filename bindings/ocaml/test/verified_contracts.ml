open Scone
open Verified_reference
module V = Verified

let require ok msg = if not ok then failwith msg
let reject what f = match f () with
  | exception (Invalid_argument _ | Error _) -> ()
  | _ -> failwith ("accepted " ^ what)
let checker = Sys.argv.(1)
let metal = metal_available ()
let configs = if metal then V.[Host,Host;GPU,GPU;GPU,Host;Host,GPU] else V.[Host,Host]
let options = [true,true;false,false;true,false;false,true]
let vector values = tensor_i32 ~shape:[|Array.length values|] values
let scalar value = tensor_i32 ~shape:[||] [|value|]
(* The numbers of both types as their bits. NaNs of f32 are one number. *)
let tensor : type p. p dtype -> shape:int array -> int32 array -> p tensor = fun dtype ~shape words ->
  match dtype with
  | I32 -> tensor_i32 ~shape words
  | F32 -> tensor_f32 ~shape (Array.map Int32.float_of_bits words)
  | F16 -> invalid_arg "f16"
let agree : type p. p dtype -> int32 array -> int32 array -> bool = fun dtype a b ->
  let nan x = Float.is_nan (Int32.float_of_bits x) in
  a = b || Dtype dtype = Dtype F32 && Array.for_all2 (fun a b -> a = b || nan a && nan b) a b

(* Replay the exact arguments captured by the implementation, or a change of
   them that must be rejected. *)
let replay ?(what="evidence") args good =
  let null = Unix.openfile "/dev/null" [Unix.O_WRONLY] 0 in
  let pid = Fun.protect ~finally:(fun () -> Unix.close null) (fun () ->
    Unix.create_process checker (Array.append [|checker|] args) Unix.stdin null null) in
  let _,status = Unix.waitpid [] pid in
  require (if good then status = Unix.WEXITED 0
           else status = Unix.WEXITED 2 || status = Unix.WEXITED 3)
    (what ^ if good then " was rejected" else " was accepted after a change")

(* Every number of the graph, of each stage and of each text, one at a time. *)
let mutations text =
  let digit c = c >= '0' && c <= '9' in
  let rec numbers i =
    if i >= String.length text then []
    else if digit text.[i] then begin
      let rec stop j = if j < String.length text && digit text.[j] then stop (j+1) else j in
      let j = stop i in
      let changed = string_of_int (int_of_string (String.sub text i (j-i)) + 1) in
      (String.sub text 0 i ^ changed ^ String.sub text j (String.length text - j)) :: numbers j
    end else numbers (i+1) in
  numbers 0
(* Memory of a trace may be longer than it was. *)
let longer events changed =
  let rec pairs a b = match a,b with
    | x :: a,y :: b -> (x = y || match String.split_on_char ':' x,String.split_on_char ':' y with
        | ["m";slot;start;_;busy],["m";slot';start';_;busy'] -> (slot,start,busy) = (slot',start',busy')
        | _ -> false) && pairs a b
    | [],[] -> true
    | _ -> false in
  pairs (String.split_on_char ',' events) (String.split_on_char ',' changed)
let replay_mutations plan ~exempt =
  let args = Array.of_list (V.evidence plan) in
  replay args true;
  Array.iteri (fun i original ->
    List.iter (fun changed ->
      if not (exempt i changed) then begin
        args.(i) <- changed;
        replay ~what:(Printf.sprintf "argument %d as %S" i changed) args false
      end) (mutations original);
    args.(i) <- original) (Array.copy args)

(* The graph of a text by the definition in Forward.lean is the one that the binding built:
   the same nodes in the same order, whatever is shared or repeated. *)
let defined_graph text signature =
  let channel = Unix.open_process_args_in checker [|checker;"graph";text;signature|] in
  let answer = In_channel.input_all channel in
  match Unix.close_process_in channel with
  | Unix.WEXITED 0 when String.starts_with ~prefix:"graph " answer -> Some (String.sub answer 6 (String.length answer-7))
  | _ -> None
let same_graph text graph =
  let signature = match String.split_on_char ';' graph with
    | element :: inputs :: _ -> element ^ ";" ^ inputs
    | _ -> failwith "malformed graph" in
  let answer = Option.value ~default:"missing" (defined_graph text signature) in
  require (answer = graph) (Printf.sprintf "the graph of %s is %s, not %s" text answer graph)

(* Any device for each stage. *)
let chance = Random.State.make [|Generated_sources.seed;106|]
let scattered = Array.map (fun (_ : V.stage) -> if Random.State.bool chance then V.GPU else V.Host)
let uses_gpu = List.exists (fun (map,reduce) -> map = V.GPU || reduce = V.GPU)

(* Runs all placements and all ways to share stages and buffers. A program with a text also runs
   with a device for each stage by chance. Each expected result has a shape and its elements. *)
let check_all ?(configs=configs) ?(options=options) ?source dtype name program inputs expected =
  let first = ref (source <> None) in
  let signature = Array.map (fun (n,x) -> n,shape x) inputs in
  let fixed (map,reduce) ~fuse ~reuse = match source with
    | None -> V.compile ~checker ~map ~reduce ~fuse ~reuse program
    | Some source -> V.compile_source ~checker ~map ~reduce ~fuse ~reuse dtype signature source in
  let mixed = match source with
    | Some source when uses_gpu configs ->
      [fun ~fuse ~reuse -> V.compile_placed ~checker ~place:scattered ~fuse ~reuse dtype signature source]
    | _ -> [] in
  List.iter (fun compile ->
    List.iter (fun (fuse,reuse) ->
      let plan = compile ~fuse ~reuse in
      Fun.protect ~finally:(fun () -> V.close plan) (fun () ->
        if !first then (first := false; same_graph (List.nth (V.evidence plan) 1) (List.nth (V.evidence plan) 2));
        let results = if Array.length expected = 1 then [|V.execute plan inputs|] else V.execute_all plan inputs in
        require (Array.length results = Array.length expected && Array.for_all2 (fun result (expected_shape,expected) ->
            shape result = expected_shape && agree dtype (bits result) expected) results expected)
          (name ^ " differs: " ^ String.concat " " (V.evidence plan)))) options) (List.map fixed configs @ mixed)
let check ?configs ?options ?source dtype name program inputs expected_shape expected =
  check_all ?configs ?options ?source dtype name program inputs [|expected_shape,expected|]
let computed results = Array.map (fun x -> shape x,bits x) results

(* Twelve inputs do not fit into one stage. *)
let wide_program () =
  let names = Array.init 12 (Printf.sprintf "a%d") in
  let b = create I32 (Array.map (fun name -> name,[|33|]) names) in
  let total = List.fold_left (fun total i -> add total (input b i)) (input b 0) (List.init 11 succ) in
  let p = finish total in
  close_builder b;
  check I32 "twelve inputs" p
    (Array.mapi (fun i name -> name,vector (Array.init 33 (fun j -> Int32.of_int (i*100+j)))) names)
    [|33|] (Array.init 33 (fun j -> Int32.of_int (6600+12*j)));
  close_program p

let programs half () =
  let n = 65 in
  let x = Array.init n (fun i -> if i = 0 then Int32.max_int else if i = 1 then Int32.min_int
    else Int32.of_int (i*i*7919-73)) in
  let y = Array.init n (fun i -> Int32.of_int (41*i-500)) in
  let s = -7l in
  let inputs = [|"x",vector x;"y",vector y;"s",scalar s|] in
  let signature = [|"x",[|n|];"y",[|n|];"s",[||]|] in
  List.iteri (fun i (name,definition) -> if i mod 2 = half then
    let p = Kernel.compile I32 signature definition in
    let oracle = execute p inputs in
    check I32 name p inputs (shape oracle) (bits oracle);
    close_program p)
    ["polynomial", [%scone fun x y s -> (x+1)*3 - x*y*s];
     "several uses", [%scone fun x y s -> let d = x-y in d*d + d*s];
     "dot product", [%scone fun x y s -> sum (x*y) - s];
     "centered", [%scone fun x y s -> x*65 - sum x + y*s];
     "two sums", [%scone fun x y s -> (sum x - sum y)*(sum (x*s))];
     "nested sums", [%scone fun x y s -> sum ((x - sum y)*(y - sum x)) + s];
     "an input", [%scone fun x y s -> let _ = y+s in x];
     "a constant", [%scone fun x y s -> let _ = x+y+s in 5];
     "scalars", [%scone fun x y s -> let _ = x+y in s*s-s];
     "a constant on the left", [%scone fun x y s -> 3 - x + (0 - y)*s];
     (* On the host, the stage of c has no source that waits for the sums. *)
     "constants after sums", [%scone fun x y s -> let n = sum x * sum y in
       let c = broadcast ~shape:[|65|] (reshape ~shape:[|1|] 7 * 3) in sum (c*c) * n - (c - s)*c];
     (* The host writes no element where a pass of the sum has stored some. *)
     "an empty tensor after sums", [%scone fun x y s -> let _ = y in broadcast ~shape:[|0|] (sum x) + s];
     "unused work", [%scone fun x y s -> let _unused = sum (x*y) in x-s]];
  if half = 0 then wide_program ()

(* Random programs with sharing. Their values are computed beside the graph, not
   by a backend. Half of them come with a syntax tree, where each node has a name. *)
type 'p numbers = { dtype : 'p dtype; float : bool; literal : int32 -> string; product : 'p expr -> 'p expr -> 'p expr;
  constant : 'q. 'q builder -> int32 -> 'p expr; arithmetic : (int32 -> int32 -> int32) array;
  added : int32 array -> int32; (* a sum *) halve : 'p expr -> f16 expr; full : f16 expr -> 'p expr }
let words = { dtype = I32; float = false; literal = Printf.sprintf "(int %ld)"; constant = i32;
  product = (fun _ _ -> invalid_arg "i32 matmul"); halve = (fun _ -> invalid_arg "i32 conversion"); full = (fun _ -> invalid_arg "i32 conversion");
  arithmetic = i32_arithmetic; added = i32_sum }
let floats =
  { dtype = F32; float = true; literal = Printf.sprintf "(f32 %08lx)"; constant = (fun b x -> f32 b (Int32.float_of_bits x));
    product = matmul; halve = to_f16; full = to_f32;
    arithmetic = f32_arithmetic; added = f32_sum }
type made = Word of int32 | Total of int | Along of int * bool * int | Pair of int * int * int
  | Matrix of int * int | Transposed of int array option * int | Reshaped of int array * int | Repeated of int array * int
  (* To f16, where these values have numbers of their own, a transpose or a product of them, and back to f32. *)
  | Halved of int | Turned of int | Half_matrix of int * int | Full of int
let random_programs numbers total =
  let { dtype;float;literal;product;constant;arithmetic;added;halve;full } = numbers in
  let state = Random.State.make [|63+Generated_sources.seed|] in
  let int = Random.State.int state in
  let rec word () = if float then match int 6 with
    | 0 -> [|0l;0x80000000l;0x3f800000l;0xbf800000l;0x40000000l;0x00800000l;0x7f7fffffl|].(int 7)
    | 1 -> Random.State.bits32 state
    | 2 -> Int32.logand (Random.State.bits32 state) 0x81ffffffl (* near the smallest normal number *)
    | _ -> Int32.bits_of_float (Random.State.float state 20. -. 10.)
    else match int 4 with
    | 0 -> Int32.of_int (int 7 - 3)
    | 1 -> Int32.min_int
    | _ -> Random.State.bits32 state
  (* Literals of f32 are normal numbers or zeros. *)
  and literal_word () =
    let x = word () in
    let a = Float.abs (Int32.float_of_bits x) in
    if float && not (a = 0. || a >= 0x1p-126 && a < Float.infinity) then literal_word () else x in
  let shuffled n =
    let a = Array.init n Fun.id in
    for i = n-1 downto 1 do
      let j = int (i+1) in
      let x = a.(i) in a.(i) <- a.(j); a.(j) <- x
    done;
    a in
  let operations = [|"add",add,arithmetic.(0);"sub",sub,arithmetic.(1);"mul",mul,arithmetic.(2);
    "minimum",minimum,arithmetic.(3);"maximum",maximum,arithmetic.(4)|] in
  for index = 1 to total do
    let base = match if float then [|0;1;1;1;2|].(int 5) else int 3 with
      | 0 -> [|[|0;1;2;31;32;33;64;65|].(int 8)|]
      | 1 -> Array.init 2 (fun _ -> [|1;2;3;5;8;33|].(int 6))
      | _ -> Array.init (3 + int 2) (fun _ -> if int 20 = 0 then 0 else 1 + int 4) in
    let shapes = Array.init (1 + int 4) (fun i ->
      if i = 0 then base else match int 4 with
        | 0 -> [||]
        | 1 -> Array.map (fun n -> if int 2 = 0 then 1 else n) base
        | 2 -> let drop = int (Array.length base) in Array.sub base drop (Array.length base-drop)
        | _ -> base) in
    let name i = Printf.sprintf "v%d" i in
    let data = Array.map (fun shape -> Array.init (count shape) (fun _ -> word ())) shapes in
    let pool = ref (Array.map2 (fun shape x -> shape,x) shapes data) and made = ref [] and halves = ref [||] in
    let append node value = made := node :: !made; pool := Array.append !pool [|value|] in
    for _ = 1 to 1 + int 14 do
      let a = int (Array.length !pool) in
      let (shape,x) as value = !pool.(a) in
      let rank = Array.length shape in
      let held = Array.length !halves in
      match int (if float then 28 else 17) with
      | 21 | 22 -> made := Halved a :: !made; halves := Array.append !halves [|shape,Array.map f32_half x|]
      | (23 | 24) when held > 0 -> let h = int held in append (Full h) !halves.(h)
      | 25 when held > 0 ->
        let h = int held in
        let rank = Array.length (fst !halves.(h)) in
        made := Turned h :: !made;
        halves := Array.append !halves [|transposed (Array.init rank (fun i -> rank-1-i)) !halves.(h)|]
      | (26 | 27) when Array.exists (fun (shape,_) -> Array.length shape = 2) !halves ->
        (* With another matrix that fits, or with its own transpose. *)
        let matrices = List.filter (fun h -> Array.length (fst !halves.(h)) = 2) (List.init held Fun.id) in
        let h = List.nth matrices (int (List.length matrices)) in
        let shape = fst !halves.(h) in
        let fits b = match fst !halves.(b) with [|k;n|] -> k = shape.(1) && shape.(0)*n < 5000 | _ -> false in
        let fitting = List.filter fits matrices in
        let b = if fitting <> [] then List.nth fitting (int (List.length fitting)) else begin
          made := Turned h :: !made;
          halves := Array.append !halves [|transposed [|1;0|] !halves.(h)|];
          held
        end in
        made := Half_matrix (h,b) :: !made;
        halves := Array.append !halves [|half_product arithmetic !halves.(h) !halves.(b)|]
      | 0 -> let k = literal_word () in append (Word k) ([||],[|k|])
      | op when rank > 0 && (if float then op = 17 else op = 1 || op = 2) -> append (Total a) ([||],[|added x|])
      | op when rank > 0 && op >= (if float then 18 else 14) && op < 21 ->
        let axis = int rank and keep = int 3 = 0 in
        let summed,elements = along added axis value in
        let summed = if keep then Array.mapi (fun i n -> if i = axis then 1 else n) shape else summed in
        append (Along ((if int 3 = 0 then axis-rank else axis),keep,a)) (summed,elements)
      | (1 | 2 | 14 | 15 | 16) when rank = 2 && float ->
        (* With another matrix that fits, or with its own transpose. *)
        let fits b = match fst !pool.(b) with [|k;n|] -> k = shape.(1) && shape.(0)*n < 5000 | _ -> false in
        let fitting = List.filter fits (List.init (Array.length !pool) Fun.id) in
        let b = if fitting <> [] then List.nth fitting (int (List.length fitting)) else begin
          append (Transposed (None,a)) (transposed [|1;0|] value);
          Array.length !pool - 1
        end in
        let other = !pool.(b) in
        append (Matrix (a,b)) (product_of arithmetic value other)
      | 3 when rank > 0 ->
        let axes = shuffled rank in
        let written = Array.map (fun axis -> if int 3 = 0 then axis-rank else axis) axes in
        append (Transposed (Some written,a)) (transposed axes value)
      | 4 -> append (Transposed (None,a)) (transposed (Array.init rank (fun i -> rank-1-i)) value)
      | 5 | 6 ->
        (* Splits an axis, joins two or adds one. *)
        let shape = match int 3 with
          | 0 when rank > 1 ->
            let i = int (rank-1) in
            Array.concat [Array.sub shape 0 i;[|shape.(i)*shape.(i+1)|];Array.sub shape (i+2) (rank-i-2)]
          | 1 when rank > 0 && rank < 7 && shape.(rank-1) mod 2 = 0 ->
            Array.append (Array.sub shape 0 (rank-1)) [|2;shape.(rank-1)/2|]
          | _ when rank < 7 -> let i = int (rank+1) in
            Array.concat [Array.sub shape 0 i;[|1|];Array.sub shape i (rank-i)]
          | _ -> [|count shape|] in
        let written = Array.copy shape in
        if Array.for_all ((<>) 0) shape && int 2 = 0 then written.(int (Array.length shape)) <- -1;
        append (Reshaped (written,a)) (shape,x)
      | 7 when count shape < 500 && rank < 7 ->
        let wider = Array.map (fun n -> if n = 1 then 1 + int 3 else n) shape in
        let wider = if int 2 = 0 then Array.append [|1 + int 3|] wider else wider in
        append (Repeated (wider,a)) (tabulate wider (at value))
      | _ ->
        let b = int (Array.length !pool) and op = int 5 in
        let _,_,f = operations.(op) and other = !pool.(b) in
        match meet shape (fst other) with
        | Some shape when count shape < 5000 ->
          append (Pair (op,a,b)) (tabulate shape (fun place -> f (at value place) (at other place)))
        | _ -> ()
    done;
    (* Any values can be results, inputs and the same one twice too. *)
    let last = Array.length !pool - 1 in
    let roots = if index mod 3 > 0 then [|last|] else
      Array.init (2 + int 4) (fun _ -> if int 3 = 0 then last else int (last+1)) in
    let made = List.rev !made and expected = Array.map (Array.get !pool) roots in
    let define builder =
      let nodes,_ = List.fold_left (fun (nodes,halves) node -> match node with
        | Halved a -> nodes,Array.append halves [|halve nodes.(a)|]
        | Turned h -> nodes,Array.append halves [|transpose halves.(h)|]
        | Half_matrix (a,b) -> nodes,Array.append halves [|matmul halves.(a) halves.(b)|]
        | _ -> Array.append nodes [|match node with
        | Word k -> constant builder k
        | Total a -> sum nodes.(a)
        | Along (axis,keep,a) -> sum ~axis ~keep nodes.(a)
        | Pair (op,a,b) -> let _,f,_ = operations.(op) in f nodes.(a) nodes.(b)
        | Matrix (a,b) -> product nodes.(a) nodes.(b)
        | Transposed (axes,a) -> transpose ?axes nodes.(a)
        | Reshaped (shape,a) -> reshape ~shape nodes.(a)
        | Repeated (shape,a) -> broadcast ~shape nodes.(a)
        | Full h -> full halves.(h)
        | Halved _ | Turned _ | Half_matrix _ -> assert false|],halves)
        (Array.mapi (fun i _ -> input builder i) shapes,[||]) made in
      Array.map (Array.get nodes) roots in
    let names = Array.mapi (fun i _ -> name i) shapes in
    let numbers ns = "(" ^ String.concat " " (Array.to_list (Array.map string_of_int ns)) ^ ")" in
    let half i = Printf.sprintf "h%d" i in
    let _,_,text = List.fold_left (fun (i,h,text) node ->
      let i,h,x = match node with Halved _ | Turned _ | Half_matrix _ -> i,h+1,half h | _ -> i+1,h,name i in
      i,h,fun rest -> text (Printf.sprintf "(let ((%s %s)) %s)" x (match node with
        | Halved a -> Printf.sprintf "(cast f16 (var %s))" (name a)
        | Turned h -> Printf.sprintf "(transpose (var %s))" (half h)
        | Half_matrix (a,b) -> Printf.sprintf "(matmul (var %s) (var %s))" (half a) (half b)
        | Full h -> Printf.sprintf "(cast f32 (var %s))" (half h)
        | Word k -> literal k
        | Total a -> Printf.sprintf "(sum (var %s))" (name a)
        | Along (axis,keep,a) ->
          Printf.sprintf "(sum (%d) %s(var %s))" axis (if keep then "keep " else "") (name a)
        | Pair (op,a,b) -> let op,_,_ = operations.(op) in
          Printf.sprintf "(%s (var %s) (var %s))" op (name a) (name b)
        | Matrix (a,b) -> Printf.sprintf "(matmul (var %s) (var %s))" (name a) (name b)
        | Transposed (None,a) -> Printf.sprintf "(transpose (var %s))" (name a)
        | Transposed (Some axes,a) -> Printf.sprintf "(transpose %s (var %s))" (numbers axes) (name a)
        | Reshaped (shape,a) -> Printf.sprintf "(reshape %s (var %s))" (numbers shape) (name a)
        | Repeated (shape,a) -> Printf.sprintf "(broadcast %s (var %s))" (numbers shape) (name a)) rest))
      (Array.length shapes,0,Fun.id) made in
    let results = Array.to_list (Array.map (fun i -> Printf.sprintf "(var %s)" (name i)) roots) in
    let text = Printf.sprintf "(program (%s) %s)" (String.concat " " (Array.to_list names))
      (text (match results with [result] -> result | _ -> "(tuple " ^ String.concat " " results ^ ")")) in
    let definition = Kernel.make_all names define in
    let p = Kernel.compile dtype (Array.mapi (fun i shape -> name i,shape) shapes) definition in
    let source = if index mod 2 = 0 then Some (V.source text definition) else None in
    let configs = if metal && index mod 8 = 0 then [List.nth configs (index/8 mod 4)] else V.[Host,Host] in
    let inputs = Array.mapi (fun i shape -> name i,tensor dtype ~shape data.(i)) shapes in
    (try
      (* An ordinary program, which computes f32 in another way. *)
      if float then require (Array.for_all2 (fun x (_,expected) -> agree dtype (bits x) expected)
        (execute_all p inputs) expected) "the ordinary program differs";
      check_all ~configs ~options:[List.nth options (index mod 4)] ?source dtype (Printf.sprintf "random program %d" index)
        p inputs expected
     with exn -> failwith (Printf.sprintf "random program %d of seed %d, %s: %s" index Generated_sources.seed text
       (Printexc.to_string exn)));
    close_program p
  done

(* Programs with a gradient. The reverse pass of Gradient.lean and that of the builder in C++ add
   the same nodes in the same order, which `check` compares for each text, and a checked plan
   gives the bits of the ordinary program. The random programs have only operations that
   the definition covers. Any value of the program can be used several times. *)
let numbers = [|"w",1.;"c",1.5;"s",1.;"t",0x1p-24|]
let gradient_programs () =
  let text_of signature body = Printf.sprintf "(program (%s) %s)"
    (String.concat " " (Array.to_list (Array.map fst signature))) body in
  let used = ref 0 and repeated = ref 0 and several = ref 0 and complete = ref 0 and state = Random.State.make [|91+Generated_sources.seed|] in
  let int = Random.State.int state in
  let same ?(places=V.[Host,Host]) ?options name signature source definition =
    let p = Kernel.compile F32 signature definition in
    Fun.protect ~finally:(fun () -> close_program p) (fun () ->
      let inputs = Array.map (fun (name,shape) -> name,tensor_f32 ~shape
        (Array.init (Array.fold_left ( * ) 1 shape) (fun _ -> match int 40 with
          | 0 -> -0. | 1 -> 1e-30 | 2 -> 1e30
          | _ -> Float.of_int (int 2001 - 1000) /. 300.))) signature in
      check_all ~configs:places ?options ~source F32 name p inputs (computed (execute_all p inputs))) in
  let model = [|"x",[|4;3|];"target",[|4;1|];"w",[|3;1|]|] and scalars = Array.map (fun (x,_) -> x,[||]) numbers in
  List.iter (fun (name,signature,source,definition) -> same ~places:configs name signature source definition) [
    "a step of the linear model",model,
      [%verified fun x target w -> let error = matmul x w - target in let loss = sum (error*error) in w - 0.05*grad loss w],
      [%scone fun x target w -> let error = matmul x w - target in let loss = sum (error*error) in w - 0.05*grad loss w];
    "the same without names",model,
      [%verified fun x target w -> grad (sum ((matmul x w - target) * (matmul x w - target))) w],
      [%scone fun x target w -> grad (sum ((matmul x w - target) * (matmul x w - target))) w];
    "the gradient for a left operand",model,
      [%verified fun x target w -> let y = matmul x w in x - grad (sum ((y - target) * y)) x],
      [%scone fun x target w -> let y = matmul x w in x - grad (sum ((y - target) * y)) x];
    "an input without influence",model,
      [%verified fun x target w -> let _ = target in grad (sum x) w],[%scone fun x target w -> let _ = target in grad (sum x) w];
    "a gradient in a function",model,
      [%verified fun x target w -> let step f w = let e = f - target in w - grad (sum (e*e)) w in step (matmul x w) w],
      [%scone fun x target w -> let step f w = let e = f - target in w - grad (sum (e*e)) w in step (matmul x w) w];
    "other operations beside the input",model,
      [%verified fun x target w -> let y = max 0. (transpose ~axes:[|1;0|] (transpose x)) in
        grad (sum (matmul y w - target * sum ~axis:0 target)) w],
      [%scone fun x target w -> let y = max 0. (transpose ~axes:[|1;0|] (transpose x)) in
        grad (sum (matmul y w - target * sum ~axis:0 target)) w];
    "a shared value",scalars,
      [%verified fun w c s t -> let a = w*c in grad (a*s + a*t) w],[%scone fun w c s t -> let a = w*c in grad (a*s + a*t) w];
    "a value written twice",scalars,
      [%verified fun w c s t -> grad ((w*c)*s + (w*c)*t) w],[%scone fun w c s t -> grad ((w*c)*s + (w*c)*t) w]];
  (* A bias that all rows share. Its gradient is the sum of each column, in passes as any other
     sum, so the number of rows matters: none, one without an addition, and odd ones. *)
  List.iter (fun rows -> List.iter (fun bias ->
    let signature = [|"x",[|rows;3|];"target",[|rows;2|];"w",[|3;2|];"b",bias|] in
    same ~places:configs "the gradient of a bias" signature
      [%verified fun x target w b -> let e = matmul x w + b - target in b - 0.05*grad (sum (e*e)) b]
      [%scone fun x target w b -> let e = matmul x w + b - target in b - 0.05*grad (sum (e*e)) b];
    same ~places:configs "a bias on the left, used twice" signature
      [%verified fun x target w b -> let y = matmul x w in grad (sum ((b - y)*(b*target))) b]
      [%scone fun x target w b -> let y = matmul x w in grad (sum ((b - y)*(b*target))) b])
    [[|2|];[|1;2|];[||];[|1|]]) [0;1;2;3;5;8];
  (* One pass for several inputs. *)
  List.iter (fun rows -> List.iter (fun (name,source,definition) ->
    same ~places:configs name [|"x",[|rows;3|];"target",[|rows;2|];"w",[|3;2|];"b",[|2|]|] source definition) [
    "the prediction after a step of both",
      [%verified fun x target w b -> let e = matmul x w + b - target in let loss = sum (e*e) in
        let dw, db = grad loss (w, b) in matmul x (w - 0.05*dw) + (b - 0.05*db)],
      [%scone fun x target w b -> let e = matmul x w + b - target in let loss = sum (e*e) in
        let dw, db = grad loss (w, b) in matmul x (w - 0.05*dw) + (b - 0.05*db)];
    "the names in another order, and one of them not used",
      [%verified fun x target w b -> let e = matmul x w + b - target in
        let db, _, dx = grad (sum (e*e*b)) (b, target, x) in matmul dx w + db],
      [%scone fun x target w b -> let e = matmul x w + b - target in
        let db, _, dx = grad (sum (e*e*b)) (b, target, x) in matmul dx w + db];
    "an input without influence, and the loss once more",
      [%verified fun x target w b -> let y = matmul x w in let loss = sum (y*target) in
        let db, dw = grad loss (b, w) in let dw' = grad loss w in matmul x (dw - w*dw') + db],
      [%scone fun x target w b -> let y = matmul x w in let loss = sum (y*target) in
        let db, dw = grad loss (b, w) in let dw' = grad loss w in matmul x (dw - w*dw') + db]]) [0;1;3];
  (* Through conversions and f16 products. The gradient of each f16 value is an f16 value. *)
  let signature = [|"x",[|4;3|];"target",[|4;2|];"w",[|3;2|];"b",[|2|]|] in
  List.iter (fun (name,source,definition) -> same ~places:configs name signature source definition) [
    "a step with an f16 product",
      [%verified fun x target w b -> let e = to_f32 (matmul (to_f16 x) (to_f16 w)) + b - target in let loss = sum (e*e) in
        let dw, db = grad loss (w, b) in loss, w - 0.05*dw, b - 0.05*db],
      [%scone fun x target w b -> let e = to_f32 (matmul (to_f16 x) (to_f16 w)) + b - target in let loss = sum (e*e) in
        let dw, db = grad loss (w, b) in loss, w - 0.05*dw, b - 0.05*db];
    "gradients of both operands of an f16 product",
      [%verified fun x target w b -> let y = to_f32 (matmul (to_f16 (x*2.)) (to_f16 (w - b))) in
        let dx, dw = grad (sum ((y - target)*y)) (x, w) in matmul dx dw],
      [%scone fun x target w b -> let y = to_f32 (matmul (to_f16 (x*2.)) (to_f16 (w - b))) in
        let dx, dw = grad (sum ((y - target)*y)) (x, w) in matmul dx dw];
    "two f16 products in a row",
      [%verified fun x target w b -> let y = to_f32 (matmul (matmul (to_f16 x) (to_f16 w)) (to_f16 (matmul (transpose target) x))) in
        let dx, dw = grad (sum (y*y)) (x, w) in matmul dx dw + b],
      [%scone fun x target w b -> let y = to_f32 (matmul (matmul (to_f16 x) (to_f16 w)) (to_f16 (matmul (transpose target) x))) in
        let dx, dw = grad (sum (y*y)) (x, w) in matmul dx dw + b];
    "conversions without a product",
      [%verified fun x target w b -> let y = matmul x w + b in let e = to_f32 (to_f16 (y - target)) in
        let dw, db = grad (sum (e*y)) (w, b) in dw + db],
      [%scone fun x target w b -> let y = matmul x w + b in let e = to_f32 (to_f16 (y - target)) in
        let dw, db = grad (sum (e*y)) (w, b) in dw + db];
    (* An input that is converted twice has two conversions of its gradient, and their sum in f32. *)
    "two conversions of one input",
      [%verified fun x target w b -> let e = to_f32 (matmul (to_f16 x) (to_f16 w)) - target * to_f32 (matmul (to_f16 (x + 1.)) (to_f16 w)) in
        grad (sum (e*(e+b))) w],
      [%scone fun x target w b -> let e = to_f32 (matmul (to_f16 x) (to_f16 w)) - target * to_f32 (matmul (to_f16 (x + 1.)) (to_f16 w)) in
        grad (sum (e*(e+b))) w]];
  let halved = ref 0 and large = ref 0 in
  for index = 1 to 150 do
    let m = 1 + int 4 and n = 1 + int 4 in
    let shapes = [|[|m;n|];[|n;m|];[|m;n|];[||];[|n;n|];[|m|];[|n|];[|1;n|]|] in
    let signature = Array.init (2 + int 4) (fun i -> Printf.sprintf "v%d" i,if i = 0 then shapes.(0) else shapes.(int 8)) in
    (* Each value with its shape and the inputs that it uses. *)
    let pool = ref (Array.mapi (fun i (_,shape) -> shape,[i]) signature) and made = ref [] in
    let shape a = fst !pool.(a) and name a = Printf.sprintf "(var v%d)" a in
    let append text shape operands node =
      made := (text,node) :: !made;
      pool := Array.append !pool [|shape,List.concat_map (fun a -> snd !pool.(a)) operands|] in
    let pick fits = match List.filter fits (List.init (Array.length !pool) Fun.id) with
      | [] -> None | found -> Some (List.nth found (int (List.length found))) in
    let total a = append (Printf.sprintf "(sum %s)" (name a)) [||] [a] (fun _ nodes -> sum nodes.(a)) in
    for _ = 1 to 2 + int 15 do
      let count = Array.length !pool in
      let a = if int 3 = 0 then int count else count - 1 - int (min 3 count) in
      match int 15 with
      | 0 when shape a <> [||] -> total a
      | 8 -> append (Printf.sprintf "(cast f32 (cast f16 %s))" (name a)) (shape a) [a] (fun _ nodes -> to_f32 (to_f16 nodes.(a)))
      | (9 | 10 | 11) when Array.length (shape a) = 2 ->
        (* No f16 value has two uses, since their gradients would need a sum of f16. *)
        Option.iter (fun b ->
            incr halved;
            append (Printf.sprintf "(cast f32 (matmul (cast f16 %s) (cast f16 %s)))" (name a) (name b)) [|(shape a).(0);(shape b).(1)|] [a;b]
              (fun _ nodes -> let x = to_f16 nodes.(a) in to_f32 (matmul x (to_f16 nodes.(b)))))
          (pick (fun b -> match shape b with [|k;_|] -> k = (shape a).(1) | _ -> false))
      | 1 -> append "(f32 3f400000)" [||] [] (fun builder _ -> f32 builder 0.75)
      | 2 | 3 when Array.length (shape a) = 2 ->
        Option.iter (fun b ->
            append (Printf.sprintf "(matmul %s %s)" (name a) (name b)) [|(shape a).(0);(shape b).(1)|] [a;b]
              (fun _ nodes -> matmul nodes.(a) nodes.(b)))
          (pick (fun b -> match shape b with [|k;_|] -> k = (shape a).(1) | _ -> false))
      | _ ->
        let text,f = [|"add",add;"sub",sub;"mul",mul|].(int 3) in
        (* The other operand can be repeated, like a bias or a number. *)
        let fits b = let s = shape a and t = shape b in
          let more = Array.length s - Array.length t in
          more >= 0 && (let rest = List.filteri (fun i _ -> i >= more) (Array.to_list s) in
            let rec ones = function 1::t,_::s -> ones (t,s) | t,s -> t = s in ones (Array.to_list t,rest)) in
        Option.iter (fun b ->
          if shape b <> shape a then incr repeated;
          let x,y = if int 2 = 0 then a,b else b,a in
          append (Printf.sprintf "(%s %s %s)" text (name x) (name y)) (shape a) [a;b]
            (fun _ nodes -> f nodes.(x) nodes.(y))) (pick fits)
    done;
    let last = Array.length !pool - 1 in
    if shape last <> [||] then total last;
    let loss = Array.length !pool - 1 in
    let inputs = List.sort_uniq compare (snd !pool.(loss)) in
    let one () = if inputs = [] || int 8 = 0 then int (Array.length signature) else List.nth inputs (int (List.length inputs)) in
    (* Of several gradients the program uses one, and the checker looks for the others too. Or the
       loss and something from each of them are its results. *)
    let ws = Array.init (1 + int 3) (fun _ -> one ()) in
    let chosen = int (Array.length ws) in
    let w = ws.(chosen) in
    if List.mem w inputs then incr used;
    if Array.length ws > 1 then incr several;
    let all = Array.length ws > 1 && int 2 = 0 in
    if all then incr complete;
    let step = int 2 = 0 in
    let names = Array.map fst signature in
    let define builder =
      let nodes = List.fold_left (fun nodes (_,node) -> Array.append nodes [|node builder nodes|])
        (Array.mapi (fun i _ -> input builder i) signature) (List.rev !made) in
      let gs = gradients nodes.(loss) (Array.map (Array.get nodes) ws) in
      let result i = if step then sub nodes.(ws.(i)) gs.(i) else gs.(i) in
      if all then Array.append [|nodes.(loss)|] (Array.init (Array.length ws) result) else [|result chosen|] in
    let each f = String.concat " " (List.mapi f (Array.to_list ws)) in
    let gradient = Printf.sprintf "(grad (var v%d) %s)" loss (each (fun _ w -> Printf.sprintf "v%d" w)) in
    let result g w = if step then Printf.sprintf "(sub %s %s)" (name w) g else g in
    let body = if Array.length ws = 1 then result gradient w else
      let result i w = result (Printf.sprintf "(var g%d)" i) w in
      Printf.sprintf "(split (%s) %s %s)" (each (fun i _ -> Printf.sprintf "g%d" i)) gradient
        (if all then Printf.sprintf "(tuple (var v%d) %s)" loss (each result) else result chosen w) in
    let _,body = List.fold_left (fun (i,body) (text,_) -> i-1,Printf.sprintf "(let ((v%d %s)) %s)" i text body)
      (loss,body) !made in
    let places = if metal && index mod 8 = 0 then [List.nth configs (index/8 mod 4)] else V.[Host,Host] in
    let definition = Kernel.make_all names define in
    try same ~places ~options:[List.nth options (index mod 4)] "a random gradient" signature
      (V.source (text_of signature body) definition) definition
    with
    (* A few of the plans without reuse of buffers are larger than the limit. *)
    | Invalid_argument reason when reason = "a verified plan has at most 65 buffers" -> incr large
    | exn -> failwith (Printf.sprintf "random gradient %d of seed %d: %s" index Generated_sources.seed (Printexc.to_string exn))
  done;
  require (!used > 75) (Printf.sprintf "only %d losses use the input" !used);
  require (!large < 5) (Printf.sprintf "%d plans have too many buffers" !large);
  require (!halved > 60) (Printf.sprintf "only %d products of f16" !halved);
  require (!repeated > 75) (Printf.sprintf "only %d operands are repeated" !repeated);
  require (!several > 75) (Printf.sprintf "only %d programs have several gradients" !several);
  require (!complete > 30) (Printf.sprintf "only %d programs give all of their gradients" !complete)

(* Each rounding of a step with an f16 product, one at a time. The reference computes the step with
   floats of 64 bits and rounds them where the program says so. If it leaves out a single rounding, a
   number of the step is another one. So the bits of a checked plan show that it has all of them. *)
let rounding_points () =
  let state = Random.State.make [|104|] in
  let random count = Array.init count (fun _ -> Int32.float_of_bits (Int32.bits_of_float (Random.State.float state 4. -. 2.))) in
  let single x = Int32.float_of_bits (Int32.bits_of_float x) in
  let half x =
    let unit = Float.ldexp 1. (max (snd (Float.frexp x) - 11) (-24)) in
    let q = x /. unit in
    let below = Float.floor q in
    let up = q -. below > 0.5 || q -. below = 0.5 && Float.rem below 2. <> 0. in
    (if up then below +. 1. else below) *. unit in
  let points = [|"to_f16 x";"to_f16 w";"the sums of the product";"the product";"the error";"the gradient of the product";
    "the sums of the gradient";"the gradient of the f16 weights";"the scaled gradient"|] in
  (* These are always exact: the product of two f16 numbers as an f32 number, 1 * e, and e + e. The
     new weights are results, which cannot be anything but f32 numbers. *)
  let step skipped ((m,k,n),x,target,w) =
    let rounded round point x = if point = skipped then x else round x in
    let product ~sums ~result a b rows inner columns = Array.init (rows*columns) (fun i ->
      let total = ref 0. in
      for l = 0 to inner-1 do
        let term = a (i/columns) l *. b l (i mod columns) in
        require (Float.equal (single term) term || skipped <> -1) "a product of f16 numbers is rounded";
        total := rounded single sums (!total +. term)
      done;
      rounded half result !total) in
    let hx = Array.map (rounded half 0) x and hw = Array.map (rounded half 1) w in
    let p = product ~sums:2 ~result:3 (fun i l -> hx.(i*k+l)) (fun l j -> hw.(l*n+j)) m k n in
    let g = Array.map2 (fun p y -> let e = rounded single 4 (p -. y) in rounded half 5 (2. *. e)) p target in
    let dw = product ~sums:6 ~result:7 (fun l i -> hx.(i*k+l)) (fun i j -> g.(i*n+j)) k m n in
    let rate = single 0.05 in
    Array.map2 (fun w dw -> single (w -. rounded single 8 (rate *. dw))) w dw in
  (* Three f32 numbers are rounded to f16 as well, which hides most of their own roundings. But the
     exact 2^26 + 1 - 2^26 is 1, in the product and then in the gradient, and not 0. And twice the
     error 2049 + 2^-14 is next to the middle of two f16 numbers, which 4098 is. *)
  let data = [(7,5,2),random 35,random 14,random 10;
    (1,3,1),[|8192.;1.;-8192.|],[|0.25|],[|8192.;1.;8192.|];
    (3,1,1),[|8192.;1.;-8192.|],[|-4096.;-0.5;-4096.|],[|0.|];
    (1,1,1),[|1.|],[|-1.00006103515625|],[|2048.|]] in
  let words xs = Array.map Int32.bits_of_float xs in
  Array.iteri (fun point name ->
    require (List.exists (fun data -> words (step point data) <> words (step (-1) data)) data) (name ^ " makes no difference")) points;
  let definition = [%scone fun x target w -> let e = to_f32 (matmul (to_f16 x) (to_f16 w)) - target in let loss = sum (e*e) in
    w - 0.05*grad loss w] in
  List.iter (fun ((m,k,n),x,target,w as data) ->
    let inputs = [|"x",tensor_f32 ~shape:[|m;k|] x;"target",tensor_f32 ~shape:[|m;n|] target;"w",tensor_f32 ~shape:[|k;n|] w|] in
    let expected = words (step (-1) data) in
    let p = Kernel.compile F32 (Array.map (fun (name,x) -> name,shape x) inputs) definition in
    require (bits (execute p inputs) = expected) "the ordinary program rounds at other places";
    check ~source:[%verified fun x target w -> let e = to_f32 (matmul (to_f16 x) (to_f16 w)) - target in let loss = sum (e*e) in
      w - 0.05*grad loss w] F32 "a step with an f16 product" p inputs [|k;n|] expected;
    close_program p) data

(* Programs with several results: their order, shapes and values. *)
let several_results () =
  let same : type p. p dtype -> string -> (string * int array) array -> p V.source -> p Kernel.t -> unit =
    fun dtype name signature source definition ->
    let p = Kernel.compile dtype signature definition in
    Fun.protect ~finally:(fun () -> close_program p) (fun () ->
      let inputs = Array.map (fun (name,shape) -> name,tensor dtype ~shape (Array.init (count shape)
        (fun i -> if Dtype dtype = Dtype I32 then Int32.of_int (i*i - 7*i + 3) else Int32.bits_of_float (float (i*i mod 17 - 7) /. 3.)))) signature in
      check_all ~source dtype name p inputs (computed (execute_all p inputs))) in
  let ints name shapes source definition = same I32 name shapes source definition in
  let pair = [|"x",[|3;4|];"y",[|4|]|] in
  List.iter (fun (name,source,definition) -> ints name pair source definition) [
    "two stages",[%verified fun x y -> let a = x + y in a, a * 3 - x],[%scone fun x y -> let a = x + y in a, a * 3 - x];
    "the later value first",[%verified fun x y -> let a = x + y in a * 3 - x, a],[%scone fun x y -> let a = x + y in a * 3 - x, a];
    "three of one shape",[%verified fun x y -> x - y, x * y, y - x],[%scone fun x y -> x - y, x * y, y - x];
    "an input, a number and one value twice",[%verified fun x y -> let a = x * y in a, y, 5, x, a],
      [%scone fun x y -> let a = x * y in a, y, 5, x, a];
    "a number that is used",[%verified fun x y -> let k = 7 in let a = x * k in k, a + y],
      [%scone fun x y -> let k = 7 in let a = x * k in k, a + y];
    "views of an input and of a result",
      [%verified fun x y -> let a = x + y in transpose x, a, transpose a, reshape ~shape:[|2;-1|] a, broadcast ~shape:[|2;4|] y],
      [%scone fun x y -> let a = x + y in transpose x, a, transpose a, reshape ~shape:[|2;-1|] a, broadcast ~shape:[|2;4|] y];
    "sums and their terms",[%verified fun x y -> let a = x * y in sum a, a, sum ~axis:0 a, sum ~axis:1 ~keep:true a, sum (a - y)],
      [%scone fun x y -> let a = x * y in sum a, a, sum ~axis:0 a, sum ~axis:1 ~keep:true a, sum (a - y)];
    "a function with two values",[%verified fun x y -> let f a b = a + b, a - b in let p, q = f x y in let q, _ = f q p in q, p],
      [%scone fun x y -> let f a b = a + b, a - b in let p, q = f x y in let q, _ = f q p in q, p];
    "names for a tuple",[%verified fun x y -> let x, y = y, x in x * 2, y * x],[%scone fun x y -> let x, y = y, x in x * 2, y * x]];
  ints "no elements" [|"x",[|0;3|]|] [%verified fun x -> x + 1, sum x, sum ~axis:0 x] [%scone fun x -> x + 1, sum x, sum ~axis:0 x];
  (* A step for two parameters with momentum: the loss of the old ones, and the new state. *)
  List.iter (fun rows ->
    let signature = [|"x",[|rows;3|];"target",[|rows;2|];"w",[|3;2|];"b",[|2|];"vw",[|3;2|];"vb",[|2|]|] in
    same F32 "a step with momentum" signature
      [%verified fun x target w b vw vb ->
        let error = matmul x w + b - target in let loss = sum (error * error) in
        let dw, db = grad loss (w, b) in let vw = 0.9 * vw - 0.01 * dw and vb = 0.9 * vb - 0.01 * db in
        loss, w + vw, b + vb, vw, vb]
      [%scone fun x target w b vw vb ->
        let error = matmul x w + b - target in let loss = sum (error * error) in
        let dw, db = grad loss (w, b) in let vw = 0.9 * vw - 0.01 * dw and vb = 0.9 * vb - 0.01 * db in
        loss, w + vw, b + vb, vw, vb]) [1;2;5];
  same F32 "only the gradients" [|"x",[|4;3|];"w",[|3|]|]
    [%verified fun x w -> grad (sum (x*w*w)) (w, x)] [%scone fun x w -> grad (sum (x*w*w)) (w, x)];
  (* The checker compares the order with the text. Nothing else can: the shapes are equal. *)
  let signature = [|"x",[|4|]|] in
  let right = [%verified fun x -> let a = x + 1 in let b = sum (a * a) in a, x - b] in
  let compile ?map ?reduce ?fuse ?reuse source = V.compile_source ~checker ?map ?reduce ?fuse ?reuse I32 signature source in
  let plan = compile ~fuse:false right in
  let arguments = Array.of_list (V.evidence plan) in
  V.close plan;
  let text = arguments.(1) in
  List.iter (fun (what,definition) ->
    match V.close (compile (V.source text definition)) with
    | () -> failwith (what ^ " were accepted")
    | exception Invalid_argument reason ->
      require (String.starts_with ~prefix:"independent checker rejected scone16 evidence: inconsistent" reason) reason) [
    "swapped results",[%scone fun x -> let a = x + 1 in let b = sum (a * a) in x - b, a];
    "two equal results",[%scone fun x -> let a = x + 1 in let b = sum (a * a) in let _ = x - b in a, a];
    "more results",[%scone fun x -> let a = x + 1 in let b = sum (a * a) in a, x - b, a]];
  let changed i f = let args = Array.copy arguments in args.(i) <- f args.(i); args in
  let swap text = String.concat "," (List.rev (String.split_on_char ',' text)) in
  require (swap arguments.(3) <> arguments.(3)) "both results have one slot";
  replay arguments true;
  replay ~what:"results from swapped slots" (changed 3 swap) false;
  (* Without its first result the program can write the last stage where a was. The same stages are
     wrong if a is a result, although no stage reads it again. *)
  let single = compile ~fuse:false (V.source
    "(program (x) (let ((a (add (var x) (int 1)))) (let ((b (sum (mul (var a) (var a))))) (sub (var x) (var b)))))"
    [%scone fun x -> let a = x + 1 in let b = sum (a * a) in x - b]) in
  let reused = Array.of_list (V.evidence single) in
  V.close single;
  let steps = (Array.length reused - 5) / 3 in
  let slot step = List.nth (String.split_on_char ':' reused.(5+step)) 3 in
  let first = slot 0 and last = reused.(3) in
  require (last = slot (steps-1)) "the last stage has no result";
  let overwritten = List.exists (fun step -> slot step = first) (List.init (steps-1) succ) in
  require overwritten "the slot of a is not used again";
  let args = Array.copy reused in
  args.(1) <- text; args.(2) <- arguments.(2); args.(3) <- first ^ "," ^ last; args.(4) <- arguments.(4);
  replay reused true;
  replay ~what:"a result that is written again" args false;
  (* The evidence of a run has one read for each result, in their order. *)
  List.iter (fun (map,reduce) ->
    let plan = compile ~map ~reduce right in
    let x = [|"x",vector [|1l;2l;3l;4l|]|] in
    let results,evidence = V.execute_all_with_evidence plan x in
    require (Array.map bits results = [|[|2l;3l;4l;5l|];[|-53l;-52l;-51l;-50l|]|]) "two results differ";
    let args = Array.of_list evidence in
    replay args true;
    let events = Array.of_list (String.split_on_char ',' args.(1)) in
    let seal = Option.get (Array.find_index ((=) "s") events) in
    require (events.(seal-1).[0] = 'r' && events.(seal-2).[0] = 'r') "the results are not read at the end";
    let traced events = Array.mapi (fun i arg -> if i = 1 then String.concat "," (Array.to_list events) else arg) args in
    let swapped = Array.copy events in
    swapped.(seal-1) <- events.(seal-2); swapped.(seal-2) <- events.(seal-1);
    replay ~what:"swapped reads" (traced swapped) false;
    replay ~what:"a missing read" (traced (Array.append (Array.sub events 0 (seal-1)) (Array.sub events seal (Array.length events-seal)))) false;
    (* The functions for one result do not choose one of several. *)
    List.iter (fun run -> match run () with
      | exception Invalid_argument message -> require (message = "the program has several results; use execute_all") message
      | (_ : i32 tensor) -> failwith "one of several results")
      [(fun () -> V.execute plan x);(fun () -> fst (V.execute_with_evidence plan x));(fun () -> V.run plan (snd x.(0)))];
    V.close plan) configs;
  let one = compile [%verified fun x -> x * x] in
  require (Array.map bits (V.execute_all one [|"x",vector [|1l;2l;3l;4l|]|]) = [|[|1l;4l;9l;16l|]|]) "one result differs";
  V.close one

(* The evidence of a plan in parts, so that its stages can change places. *)
type parts = { head : string list; fields : int array array; codes : string array; metal : string array }
let parts plan =
  let args = Array.of_list (V.evidence plan) in
  let n = (Array.length args - 5)/3 in
  { head=Array.to_list (Array.sub args 0 5);
    fields=Array.map (fun text -> Array.of_list (List.map int_of_string (String.split_on_char ':' text))) (Array.sub args 5 n);
    codes=Array.sub args (5+n) n; metal=Array.sub args (5+2*n) n }
let joined p =
  let fields stage = String.concat ":" (List.map string_of_int (Array.to_list stage)) in
  Array.concat [Array.of_list p.head;Array.map fields p.fields;p.codes;p.metal]
let sources stage = List.init ((Array.length stage-8)/2) (fun k -> stage.(8+2*k),stage.(9+2*k))
let with_sources f stage = Array.mapi (fun i x -> if i < 8 then x else
  let slot,version = f (stage.(i - i mod 2),stage.(i - i mod 2 + 1)) in if i mod 2 = 0 then slot else version) stage

let thirds signature = Array.mapi (fun i (name,shape) -> name,tensor_f32 ~shape (Array.init (count shape)
  (fun j -> float ((j*j + 3*i + 1) mod 23 - 9) /. 3.))) signature
let ordinary signature definition inputs =
  let p = Kernel.compile F32 signature definition in
  Fun.protect ~finally:(fun () -> close_program p) (fun () -> computed (execute_all p inputs))

(* Where a run waited. Each launch has its ticket and its slots, with the output first. Before an
   access of the host, the trace must have the completions up to the last launch that this access
   conflicts with, and no others. All launches complete before the results are read. *)
type launch = { ticket : string; slots : string list }
let launch event = match String.split_on_char ':' event with
  | "g" :: ticket :: output :: _ :: _ :: _ :: _ :: _ :: _ :: sources ->
    Some { ticket;slots=output :: List.filteri (fun i _ -> i mod 2 = 0) sources }
  | _ -> None
let conflicts event launch = match String.split_on_char ':' event with
  | "r" :: slot :: _ -> slot = List.hd launch.slots
  | "w" :: slot :: _ -> List.mem slot launch.slots
  | _ -> false
let index f items = Array.find_index f items
let first_result ~results events = Option.get (index ((=) "s") events) - results
let require_waits name ~results events =
  let final = first_result ~results events and pending = ref [] and seen = ref [] and overlapped = ref 0 in
  let tickets = List.map (fun l -> l.ticket) in
  Array.iteri (fun i event ->
    match launch event,event.[0] with
    | Some launch,_ ->
      require (!seen = []) (name ^ " waits before a launch");
      pending := !pending @ [launch]
    | None,'c' -> seen := !seen @ [String.sub event 2 (String.length event-2)]
    | None,('r' | 'w' | 's') ->
      let rec until = function
        | [] -> []
        | l :: rest -> match until rest with
          | [] when not (i >= final || conflicts event l) -> []
          | needed -> l :: needed in
      let needed = until !pending in
      require (!seen = tickets needed) (Printf.sprintf "%s waits for [%s] and not for [%s] before %s" name
        (String.concat "," !seen) (String.concat "," (tickets needed)) event);
      pending := List.filteri (fun k _ -> k >= List.length needed) !pending;
      seen := [];
      if event.[0] = 'w' && !pending <> [] then incr overlapped
    | _ -> ()) events;
  !overlapped

(* The waits that the plan names are those of a run. A stage of the host ends with its write, and
   one of the GPU is a launch. *)
let require_named_waits name plan ~inputs events =
  let stages = V.stages plan in
  let rec skip i = if i < Array.length stages && stages.(i).device = V.GPU && stages.(i).elements = 0 then skip (i+1) else i in
  let stage = ref (skip 0) and launches = ref [] and last = ref None and writes = ref 0 and found = ref [] in
  Array.iter (fun event ->
    match launch event,event.[0] with
    | Some launch,_ -> launches := (launch.ticket,!stage) :: !launches; stage := skip (!stage+1)
    | None,'c' -> last := Some (List.assoc (String.sub event 2 (String.length event-2)) !launches)
    | None,'w' ->
      incr writes;
      if !writes > inputs then begin
        Option.iter (fun launch -> found := (!stage,launch) :: !found) !last;
        last := None; stage := skip (!stage+1)
      end
    | _ -> ()) events;
  require (!stage = Array.length stages) (name ^ " has another number of stages");
  require (V.waits plan = Array.of_list (List.rev !found)) (name ^ " waits for other stages")

(* A device for each stage: the example of two results that do not need each other, every place to
   divide a sum, and plans that are wrong in their order, their slots or their devices. *)
let placements () =
  let gpu = if metal then V.GPU else V.Host in
  let branches = [%verified fun x w y ->
    let product = matmul x w in
    let energy = sum (y * y) in
    product, energy] in
  let signature n = [|"x",[|5;3|];"w",[|3;4|];"y",[|n|]|] in
  let inputs = thirds (signature 7) in
  let expected = ordinary (signature 7) [%scone fun x w y -> matmul x w, sum (y * y)] inputs in
  let compile ?fuse ?reuse place = V.compile_placed ~checker ~place ?fuse ?reuse F32 (signature 7) branches in
  let right name plan =
    let results,evidence = V.execute_all_with_evidence plan inputs in
    require (computed results = expected) (name ^ " differs");
    let events = String.split_on_char ',' (List.nth evidence 1) in
    ignore (require_waits name ~results:2 (Array.of_list events));
    require_named_waits name plan ~inputs:3 (Array.of_list events);
    events in
  List.iter (fun (fuse,reuse) ->
    let plan = compile ~fuse ~reuse (Array.map (fun (s : V.stage) -> if s.results = [0] then gpu else V.Host)) in
    let stage work elements terms result device = V.{ work;elements;terms;results=[result];device } in
    require (V.stages plan = V.[|stage Loop 20 3 0 gpu;stage Map 7 1 1 Host;stage Pass 4 2 1 Host;
      stage Pass 2 2 1 Host;stage Pass 1 2 1 Host|]) "the stages of the example differ";
    let launches = List.filter (fun event -> event.[0] = 'g') (right "the example" plan) in
    require (List.length launches = if metal then 1 else 0) "the GPU has more than the product";
    let again = compile ~fuse ~reuse (fun _ -> Array.map (fun (s : V.stage) -> s.device) (V.stages plan)) in
    require (V.evidence again = V.evidence plan) "the same placement gives another plan";
    V.close again; V.close plan) options;
  List.iter (fun devices -> match compile (fun _ -> Array.make devices V.Host) with
    | exception Invalid_argument message ->
      require (message = Printf.sprintf "the placement has %d devices for 5 stages" devices) message
    | _ -> failwith "a placement of another length") [0;4;6];
  (match compile (fun _ -> raise Exit) with exception Exit -> () | _ -> failwith "an exception was lost");
  (* A stage that several results need, and one for each kind. *)
  let plan = V.compile_placed ~checker ~place:(Array.map (fun _ -> V.Host)) I32 [|"x",[|3;4|]|]
    [%verified fun x -> let a = x * x in sum ~axis:1 a, a, sum a, x] in
  require (Array.map (fun (s : V.stage) -> s.work,s.elements,s.terms,s.results) (V.stages plan) =
    V.[|Map,12,1,[0;1;2];Loop,3,4,[0];Pass,6,2,[2];Pass,3,2,[2];Pass,2,2,[2];Pass,1,2,[2]|]) "the stages of several results differ";
  V.close plan;
  (* All 32 placements. Each has the texts that its stages have when all are on one device. *)
  if metal then begin
    let on device = let plan = compile (Array.map (fun _ -> device)) in
      Fun.protect ~finally:(fun () -> V.close plan) (fun () -> parts plan) in
    let host = on V.Host and device = on V.GPU in
    for set = 0 to 31 do
      let has i = set land (1 lsl i) <> 0 in
      let choose a b = Array.mapi (fun i x -> if has i then b.(i) else x) a in
      let plan = compile (Array.mapi (fun i _ -> if has i then V.GPU else V.Host)) in
      let name = Printf.sprintf "placement %d" set in
      ignore (right name plan);
      let found = parts plan in
      require (found = { host with fields=choose host.fields device.fields; codes=choose host.codes device.codes;
        metal=choose host.metal device.metal }) (name ^ " has other texts");
      (* The device alone does not change. *)
      if set = 0b00101 then Array.iteri (fun i stage ->
        let stage = Array.copy stage in
        stage.(2) <- 1-stage.(2);
        replay ~what:"a device without its text" (joined { found with fields=Array.mapi (fun j s -> if i = j then stage else s) found.fields }) false)
        found.fields;
      V.close plan
    done
  end;
  (* A sum of 1000 numbers, whose bits depend on the order, has ten passes. It can go to the other
     device after each of them. *)
  let wide = [|"x",[|1000|]|] in
  let x = thirds wide in
  let total = ordinary wide [%scone fun x -> sum (x * x)] x in
  List.iter (fun (first,then_) -> for k = 0 to 11 do
    let plan = V.compile_placed ~checker ~place:(Array.mapi (fun i _ -> if i < k then first else then_)) F32 wide
      [%verified fun x -> sum (x * x)] in
    require (Array.length (V.stages plan) = 11) "the sum has another number of passes";
    require (computed (V.execute_all plan x) = total) (Printf.sprintf "a sum divided after stage %d differs" k);
    V.close plan
  done) (if metal then V.[GPU,Host;Host,GPU] else V.[Host,Host]);
  (* Each order of the four stages, with the versions of this order. The checker accepts those in
     which every stage comes after the ones that it reads. *)
  let plan = V.compile_placed ~checker ~place:(Array.mapi (fun i _ -> if i = 0 then gpu else V.Host)) ~reuse:false
    F32 (signature 3) branches in
  let p = parts plan in
  V.close plan;
  let n = Array.length p.fields in
  require (n = 4) "the small example has other stages";
  let rec orders = function
    | [] -> [[]]
    | items -> List.concat_map (fun x -> List.map (List.cons x) (orders (List.filter ((<>) x) items))) items in
  let accepted = List.filter (fun order ->
    let order = Array.of_list order in
    let moved a = Array.map (Array.get a) order in
    let place stage = Option.get (Array.find_index ((=) stage) order) in
    let after renumber = Array.map (with_sources (fun (slot,version) ->
      slot,if version = 0 || not renumber then version else place (version-1) + 1)) (moved p.fields) in
    let args renumber = joined { p with fields=after renumber;codes=moved p.codes;metal=moved p.metal } in
    let good = Array.for_all Fun.id (Array.mapi (fun i stage ->
      List.for_all (fun (_,version) -> version = 0 || place (version-1) < place i) (sources stage)) p.fields) in
    replay ~what:"another order" (args true) good;
    let old = after false in
    if good && old <> after true then replay ~what:"an order with old versions" (args false) false;
    good) (orders (List.init n Fun.id)) in
  require (List.length accepted = 4) "the product has four places among the stages of the sum";
  (* Each stage in the slot of each earlier one. This is right only if nobody needs the earlier value
     any more. The version can also be that of the new value. *)
  let results = List.map int_of_string (String.split_on_char ',' (List.nth p.head 3)) in
  let count = ref 0 in
  for i = 0 to n-2 do for j = i+1 to n-1 do
    let old = p.fields.(i).(3) and own = p.fields.(j).(3) in
    let needed = List.mem old results || Array.exists Fun.id (Array.mapi (fun k stage ->
      k >= j && List.mem_assoc old (sources stage)) p.fields) in
    let changed forged = joined { p with
      head=List.mapi (fun k text -> if k <> 3 then text else
        String.concat "," (List.map (fun slot -> string_of_int (if slot = own then old else slot)) results)) p.head;
      fields=Array.mapi (fun k stage ->
        let stage = with_sources (fun (slot,version) -> (if slot = own then old else slot),
          if forged && k > j && slot = old then j+1 else version) stage in
        if k = j then stage.(3) <- old;
        stage) p.fields } in
    replay ~what:"a slot that is written again" (changed false) (not needed);
    if needed then (incr count; replay ~what:"a slot with a forged version" (changed true) false)
  done done;
  require (!count = 5) "other slots are needed";
  (* A sum without one of its passes, and one that adds its terms in another number of passes. *)
  let without i =
    let others a = Array.of_list (List.filteri (fun k _ -> k <> i) (Array.to_list a)) in
    joined { p with codes=others p.codes;metal=others p.metal;fields=others (Array.map (with_sources (fun (slot,version) ->
      (if version = i+1 then fst (List.hd (sources p.fields.(i))) else slot),
      if version > i then version-1 else version)) p.fields) } in
  replay ~what:"a sum without its first pass" (without 2) false;
  replay ~what:"a sum without its terms" (without 1) false

(* The host works while the GPU does. The trace shows what it waited for, and the checker accepts
   the completion at every earlier place, but at no later one. *)
let overlaps () =
  let signature = [|"x",[|40;24|];"w",[|24;36|];"y",[|20|]|] in
  let inputs = thirds signature in
  let check name ?(fuse=true) ?(reuse=true) ~gpu ~overlapped source definition =
    let plan = V.compile_placed ~checker ~fuse ~reuse F32 signature source
      ~place:(Array.mapi (fun i _ -> if metal && i = gpu then V.GPU else V.Host)) in
    let results,evidence = V.execute_all_with_evidence plan inputs in
    require (computed results = ordinary signature definition inputs) (name ^ " differs");
    let record = Array.of_list evidence in
    replay record true;
    let events = Array.of_list (String.split_on_char ',' record.(1)) in
    require_named_waits name plan ~inputs:3 events;
    V.close plan;
    let found = require_waits name ~results:(Array.length results) events in
    require (found = if metal then overlapped else 0) (Printf.sprintf "%s has %d host stages beside the GPU" name found);
    if metal then begin
      let at = Option.get (index (fun event -> launch event <> None) events) in
      let product = Option.get (launch events.(at)) in
      let completion = "c:" ^ product.ticket in
      let others = Array.of_list (List.filter ((<>) completion) (Array.to_list events)) in
      let final = first_result ~results:(Array.length results) others in
      let needed = Option.get (Array.find_index Fun.id (Array.mapi (fun i event ->
        i > at && (i = final || conflicts event product)) others)) in
      let traced events = Array.mapi (fun i arg -> if i = 1 then String.concat "," (Array.to_list events) else arg) record in
      replay ~what:(name ^ " without a completion") (traced others) false;
      for place = 0 to Array.length others do
        let moved = Array.concat [Array.sub others 0 place;[|completion|];Array.sub others place (Array.length others-place)] in
        replay ~what:(Printf.sprintf "%s with the completion at %d" name place) (traced moved) (place > at && place <= needed)
      done;
      (* The host reads the product of this launch, and nothing else has its ticket. *)
      Array.iteri (fun i event -> match String.split_on_char ':' event with
        | ["r";slot;bytes;writer] ->
          List.iter (fun other -> if other <> writer then begin
            let stale = Array.copy events in
            stale.(i) <- String.concat ":" ["r";slot;bytes;other];
            replay ~what:(name ^ " with a stale ticket") (traced stale) false
          end) ["0";product.ticket;string_of_int (int_of_string product.ticket-1);string_of_int (int_of_string product.ticket+1)]
        | _ -> ()) events
    end;
    List.filter (fun event -> event.[0] <> 'm') (Array.to_list events) in
  List.iter (fun (fuse,reuse) ->
    (* The whole energy is computed beside the product. *)
    let events = check "another result" ~fuse ~reuse ~gpu:0 ~overlapped:6
      [%verified fun x w y -> let product = matmul x w in let energy = sum (y * y) in product, energy]
      [%scone fun x w y -> matmul x w, sum (y * y)] in
    if metal then begin
      let place prefix = Option.get (List.find_index (String.starts_with ~prefix) events) in
      let energy = List.fold_left (fun (i,last) event -> i+1,if event.[0] = 'w' then i else last) (0,0) events |> snd in
      require (place "g:" < energy && energy < place "c:") "the energy is not written while the product is computed"
    end;
    (* The host reads the energy first. The product must have completed even then. *)
    ignore (check "the other order of results" ~fuse ~reuse ~gpu:0 ~overlapped:6
      [%verified fun x w y -> let product = matmul x w in let energy = sum (y * y) in energy, product]
      [%scone fun x w y -> let product = matmul x w in sum (y * y), product]);
    (* The sum of the product itself has to wait for it. *)
    ignore (check "a sum of the product" ~fuse ~reuse ~gpu:0 ~overlapped:0
      [%verified fun x w y -> let product = matmul x w in let energy = sum product in product, energy, y]
      [%scone fun x w y -> let product = matmul x w in product, sum product, y]);
    (* Both devices read x and y at the same time. *)
    ignore (check "shared inputs" ~fuse ~reuse ~gpu:0 ~overlapped:(if fuse then 1 else 2)
      [%verified fun x w y -> let product = matmul x w in product, x * x + x, y]
      [%scone fun x w y -> matmul x w, x * x + x, y])) options;
  (* y * y goes to the slot of x * 2, which the product reads. So it waits if slots are used again. *)
  List.iter (fun reuse ->
    ignore (check "a slot that is used again" ~fuse:false ~reuse ~gpu:2 ~overlapped:(if reuse then 0 else 1)
      [%verified fun x w y -> let product = matmul (x + x) (w + w) in let square = y * y in product, square]
      [%scone fun x w y -> matmul (x + x) (w + w), y * y])) [true;false];
  (* f16 numbers in a slot that gets f32 numbers later. *)
  List.iter (fun reuse ->
    ignore (check "a slot of both types" ~fuse:false ~reuse ~gpu:2 ~overlapped:(if reuse then 0 else 1)
      [%verified fun x w y -> let product = matmul (to_f16 x) (to_f16 w) in let square = y * y in to_f32 product, square]
      [%scone fun x w y -> to_f32 (matmul (to_f16 x) (to_f16 w)), y * y])) [true;false]

(* Devices from estimated times. All of this depends only on the shapes and the costs, and not on the
   speed of the machine. *)
let automatic () =
  let devices plan = Array.map (fun (s : V.stage) -> s.device) (V.stages plan) in
  let gpu = if metal then V.GPU else V.Host in
  let branches = [%verified fun x w y -> let product = matmul x w in let energy = sum (y * y) in product, energy] in
  let sizes m k n y = [|"x",[|m;k|];"w",[|k;n|];"y",[|y|]|] in
  let with_plan ?costs ?fuse ?reuse source signature f =
    let plan = V.compile_automatic ~checker ?costs ?fuse ?reuse F32 signature source in
    Fun.protect ~finally:(fun () -> V.close plan) (fun () -> f plan) in
  (* The large product is on the GPU and the energy beside it on the host, and nothing waits. *)
  List.iter (fun (fuse,reuse) ->
    List.iter (fun costs -> with_plan ?costs ~fuse ~reuse branches (sizes 1024 1024 256 1000) (fun plan ->
      require (devices plan = Array.init 12 (fun i -> if i = 0 then gpu else V.Host)) "the example has other devices";
      require (V.waits plan = [||]) "the example waits")) [None;Some V.Costs.m1]) options;
  let m1 = V.Costs.m1 in
  let slow_host = { m1 with host_number=1e6 } and slow_gpu = { m1 with start=1e9 } in
  let small = sizes 5 3 4 7 in
  let inputs = thirds small in
  let expected = ordinary small [%scone fun x w y -> matmul x w, sum (y * y)] inputs in
  let run name plan =
    let results,evidence = V.execute_all_with_evidence plan inputs in
    require (computed results = expected) (name ^ " differs");
    replay (Array.of_list evidence) true;
    let events = Array.of_list (String.split_on_char ',' (List.nth evidence 1)) in
    ignore (require_waits name ~results:2 events);
    require_named_waits name plan ~inputs:3 events in
  List.iter (fun (fuse,reuse) ->
    with_plan ~costs:slow_host ~fuse ~reuse branches small (fun plan ->
      require (Array.for_all ((=) gpu) (devices plan)) "a slow host computes";
      run "a slow host" plan);
    with_plan ~costs:slow_gpu ~fuse ~reuse branches small (fun plan ->
      require (Array.for_all ((=) V.Host) (devices plan)) "a slow GPU computes";
      run "a slow GPU" plan)) options;
  (* The squares could have the buffer of x + x, but the product still reads it. They wait for the product if
     a buffer is expensive. Without [reuse] they never do. *)
  let squares = [%verified fun x w y -> let product = matmul (x + x) (w + w) in let square = y * y in product, square] in
  let expected_squares = ordinary small [%scone fun x w y -> matmul (x + x) (w + w), y * y] inputs in
  let free = V.Costs.{ stage=0.;launch=0.;command=0.;start=0.;dispatch=0.;wait=0.;buffer=0.;
    host_number=0.;host_copy=0.;gpu_copy=0.;gpu_term=0.;tiled_term=0. } in
  List.iter (fun (buffer,reuse,waits) ->
    (* A stage of the GPU takes 150 us. The host needs 360 us for the product and at most 60 us for another stage. *)
    let costs = { free with host_number=1000.;dispatch=150.;buffer } in
    with_plan ~costs ~fuse:false ~reuse squares small (fun plan ->
      require (devices plan = V.[|Host;Host;gpu;Host|]) "the product has another device";
      require (V.waits plan = if metal && waits then [|3,2|] else [||]) (Printf.sprintf "a buffer for %g us, reuse %b" buffer reuse);
      let results,evidence = V.execute_all_with_evidence plan inputs in
      require (computed results = expected_squares) "the squares differ";
      let events = Array.of_list (String.split_on_char ',' (List.nth evidence 1)) in
      require_named_waits "the squares" plan ~inputs:3 events)) [0.,true,false;1000.,true,true;1000.,false,false];
  (* No placement by kind is estimated to be more than one percent faster. A plan with the chosen devices
     computes the same. *)
  let state = Random.State.make [|109|] in
  for i = 1 to 20 do
    let any x = x *. exp (Random.State.float state 8. -. 4.) in
    let costs = V.Costs.{ stage=any m1.stage;launch=any m1.launch;command=any m1.command;start=any m1.start;
      dispatch=any m1.dispatch;wait=any m1.wait;buffer=any m1.buffer;host_number=any (30.*.m1.host_number);
      host_copy=any m1.host_copy;gpu_copy=any m1.gpu_copy;gpu_term=any (30.*.m1.gpu_term);tiled_term=any m1.tiled_term } in
    let fuse = i mod 2 = 0 in
    with_plan ~costs ~fuse branches small (fun plan ->
      let time = V.estimate ~costs plan in
      run (Printf.sprintf "costs %d" i) plan;
      with_plan ~costs ~fuse branches small (fun again -> require (V.evidence again = V.evidence plan) "the plan is another one");
      if metal then List.iter (fun (map,reduce) ->
        let fixed = V.compile_source ~checker ~map ~reduce ~fuse F32 small branches in
        let other = V.estimate ~costs fixed in
        V.close fixed;
        require (time <= 1.0001 *. other) (Printf.sprintf "costs %d: %g us and not %g us" i time other)) configs)
  done;
  List.iter (fun (what,costs) -> match with_plan ~costs branches small ignore with
    | exception Invalid_argument message -> require (message = "the costs of a placement are finite numbers from 0 on") message
    | () -> failwith (what ^ " is a cost")) ["a negative number",{ m1 with wait= -1. };"no number",{ m1 with stage=nan };"infinity",{ m1 with gpu_term=infinity }];
  (* A program without stages, and one of i32. *)
  let x = tensor_i32 ~shape:[|3|] [|1l;2l;3l|] in
  List.iter (fun (source,stages,result) ->
    let plan = V.compile_automatic ~checker I32 [|"x",[|3|]|] source in
    require (Array.length (V.stages plan) = stages && bits (V.run plan x) = result) "an i32 program differs";
    V.close plan) [[%verified fun x -> x],0,[|1l;2l;3l|];[%verified fun x -> x * 3],1,[|3l;6l;9l|]]

(* Backward passes that were written by hand, for the text of a gradient. The ones that the
   definition gives are accepted. The others are wrong in one place, or only add the
   contributions in another order, which can change the last bit. *)
let gradient_graphs () =
  let judge what signature source ~right wrong =
    let plan = V.compile_source ~checker F32 signature source in
    let text = List.nth (V.evidence plan) 1 in
    V.close plan;
    let compile definition = V.close (V.compile_source ~checker F32 signature (V.source text definition)) in
    compile right;
    List.iter (fun (name,definition) -> match compile definition with
      | () -> failwith (Printf.sprintf "%s with %s was accepted" what name)
      | exception Invalid_argument reason ->
        require (String.starts_with ~prefix:"independent checker rejected scone16 evidence: inconsistent" reason) reason) wrong in
  (* A square matrix fits with and without its transpose. *)
  let model = [|"x",[|3;3|];"y",[|3;1|];"w",[|3;1|]|] in
  let linear = [%verified fun x y w -> let e = matmul x w - y in let loss = sum (e*e) in w - 0.05*grad loss w] in
  judge "the linear model" model linear
    ~right:[%scone fun x y w -> let e = matmul x w - y in let _ = sum (e*e) in
      let g = broadcast ~shape:[|3;1|] 1. in w - 0.05*matmul (transpose x) (g*e + g*e)] [
    "one contribution",[%scone fun x y w -> let e = matmul x w - y in let _ = sum (e*e) in
      let g = broadcast ~shape:[|3;1|] 1. in w - 0.05*matmul (transpose x) (g*e)];
    "twice one contribution",[%scone fun x y w -> let e = matmul x w - y in let _ = sum (e*e) in
      let g = broadcast ~shape:[|3;1|] 1. in w - 0.05*matmul (transpose x) (2.*(g*e))];
    "no transpose",[%scone fun x y w -> let e = matmul x w - y in let _ = sum (e*e) in
      let g = broadcast ~shape:[|3;1|] 1. in let _ = transpose x in w - 0.05*matmul x (g*e + g*e)];
    "the identity as a transpose",[%scone fun x y w -> let e = matmul x w - y in let _ = sum (e*e) in
      let g = broadcast ~shape:[|3;1|] 1. in w - 0.05*matmul (transpose ~axes:[|0;1|] x) (g*e + g*e)];
    "another seed",[%scone fun x y w -> let e = matmul x w - y in let _ = sum (e*e) in
      let g = broadcast ~shape:[|3;1|] 2. in w - 0.05*matmul (transpose x) (g*e + g*e)];
    "a step upwards",[%scone fun x y w -> let e = matmul x w - y in let _ = sum (e*e) in
      let g = broadcast ~shape:[|3;1|] 1. in w + 0.05*matmul (transpose x) (g*e + g*e)];
    "the error for the input",[%scone fun x y w -> let e = matmul x w - y in let _ = sum (e*e) in
      let g = broadcast ~shape:[|3;1|] 1. in w - 0.05*matmul (transpose x) (g*y + g*y)];
    "the gradient for the other matrix",[%scone fun x y w -> let e = matmul x w - y in let _ = sum (e*e) in
      let g = broadcast ~shape:[|3;1|] 1. in let _ = transpose x in w - sum (matmul (g*e + g*e) (transpose w))]];
  (* A product of f16 numbers. Without one of the roundings of the backward pass, the gradients are
     closer to the exact ones, but they are not those of the definition. *)
  judge "an f16 product" model
    [%verified fun x y w -> let e = to_f32 (matmul (to_f16 x) (to_f16 w)) - y in let loss = sum (e*e) in w - 0.05*grad loss w]
    ~right:[%scone fun x y w -> let x = to_f16 x in let e = to_f32 (matmul x (to_f16 w)) - y in let _ = sum (e*e) in
      let g = broadcast ~shape:[|3;1|] 1. in w - 0.05*to_f32 (matmul (transpose x) (to_f16 (g*e + g*e)))] [
    "no rounding",[%scone fun x y w -> let x = to_f16 x in let e = to_f32 (matmul x (to_f16 w)) - y in let _ = sum (e*e) in
      let g = broadcast ~shape:[|3;1|] 1. in w - 0.05*matmul (transpose (to_f32 x)) (g*e + g*e)];
    "the f32 input",[%scone fun x y w -> let e = to_f32 (matmul (to_f16 x) (to_f16 w)) - y in let _ = sum (e*e) in
      let g = broadcast ~shape:[|3;1|] 1. in w - 0.05*matmul (transpose x) (g*e + g*e)];
    "no rounding of the gradient of the product",[%scone fun x y w -> let x = to_f16 x in let e = to_f32 (matmul x (to_f16 w)) - y in
      let _ = sum (e*e) in let g = broadcast ~shape:[|3;1|] 1. in
      w - 0.05*to_f32 (to_f16 (matmul (transpose (to_f32 x)) (g*e + g*e)))];
    "no rounding of the gradient of the weights",[%scone fun x y w -> let x = to_f16 x in let e = to_f32 (matmul x (to_f16 w)) - y in
      let _ = sum (e*e) in let g = broadcast ~shape:[|3;1|] 1. in
      w - 0.05*matmul (transpose (to_f32 x)) (to_f32 (to_f16 (g*e + g*e)))];
    "a rounding of each contribution",[%scone fun x y w -> let x = to_f16 x in let e = to_f32 (matmul x (to_f16 w)) - y in
      let _ = sum (e*e) in let g = broadcast ~shape:[|3;1|] 1. in let half = to_f32 (to_f16 (g*e)) in
      w - 0.05*to_f32 (matmul (transpose x) (to_f16 (half + half)))];
    "one more rounding",[%scone fun x y w -> let x = to_f16 x in let e = to_f32 (matmul x (to_f16 w)) - y in let _ = sum (e*e) in
      let g = broadcast ~shape:[|3;1|] 1. in w - to_f32 (to_f16 (0.05*to_f32 (matmul (transpose x) (to_f16 (g*e + g*e)))))];
    "the gradient without conversions",[%scone fun x y w -> let e = to_f32 (matmul (to_f16 x) (to_f16 w)) - y in let _ = sum (e*e) in
      let e' = matmul x w - y in let g = broadcast ~shape:[|3;1|] 1. in w - 0.05*matmul (transpose x) (g*e' + g*e')]];
  judge "a conversion alone" [|"y",[|3|];"w",[|3|]|] [%verified fun y w -> grad (sum (y * to_f32 (to_f16 w))) w]
    ~right:[%scone fun y w -> let _ = sum (y * to_f32 (to_f16 w)) in let g = broadcast ~shape:[|3|] 1. in to_f32 (to_f16 (g*y))] [
    "no rounding",[%scone fun y w -> let _ = sum (y * to_f32 (to_f16 w)) in let g = broadcast ~shape:[|3|] 1. in g*y]];
  (* Of a bias, each way to add its columns that gives the same number without rounding, and some
     that do not. *)
  judge "a bias" [|"y",[|3;3|];"b",[|3|]|] [%verified fun y b -> let e = y + b in grad (sum (e*e)) b]
    ~right:[%scone fun y b -> let e = y + b in let _ = sum (e*e) in
      let g = broadcast ~shape:[|3;3|] 1. in sum ~axis:0 (g*e + g*e)] [
    "the sums of the rows",[%scone fun y b -> let e = y + b in let _ = sum (e*e) in
      let g = broadcast ~shape:[|3;3|] 1. in sum ~axis:1 (g*e + g*e)];
    "a sum for each contribution",[%scone fun y b -> let e = y + b in let _ = sum (e*e) in
      let g = broadcast ~shape:[|3;3|] 1. in sum ~axis:0 (g*e) + sum ~axis:0 (g*e)];
    "the rows added by a product",[%scone fun y b -> let e = y + b in let _ = sum (e*e) in
      let g = broadcast ~shape:[|3;3|] 1. in
      reshape ~shape:[|3|] (matmul (broadcast ~shape:[|1;3|] 1.) (g*e + g*e))];
    "the sum of all elements",[%scone fun y b -> let e = y + b in let _ = sum (e*e) in
      let g = broadcast ~shape:[|3;3|] 1. in broadcast ~shape:[|3|] (sum (g*e + g*e))];
    "the error of all rows",[%scone fun y b -> let e = y + b in let _ = sum (e*e) in
      let g = broadcast ~shape:[|3;3|] 1. in sum ~axis:0 (g*y + g*y)]];
  (* Two gradients of one pass. The result has both, so each has to be right. *)
  let line = [|"x",[|3;3|];"y",[|3;3|];"w",[|3;3|];"b",[|3|]|] in
  judge "two gradients" line [%verified fun x y w b -> let e = matmul x w + b - y in
      let dw, db = grad (sum (e*e)) (w, b) in matmul dw w + db]
    ~right:[%scone fun x y w b -> let e = matmul x w + b - y in let _ = sum (e*e) in
      let g = broadcast ~shape:[|3;3|] 1. in let g = g*e + g*e in
      matmul (matmul (transpose x) g) w + sum ~axis:0 g] [
    "one for the other",[%scone fun x y w b -> let e = matmul x w + b - y in let _ = sum (e*e) in
      let g = broadcast ~shape:[|3;3|] 1. in let g = g*e + g*e in
      matmul (broadcast ~shape:[|3;3|] (sum ~axis:0 g)) w + matmul (transpose x) g];
    "half of the contributions to the bias",[%scone fun x y w b -> let e = matmul x w + b - y in let _ = sum (e*e) in
      let g = broadcast ~shape:[|3;3|] 1. in let half = g*e in
      matmul (matmul (transpose x) (half + half)) w + sum ~axis:0 half];
    "the gradient for the weights after a step of the bias",[%scone fun x y w b ->
      let e = matmul x w + b - y in let _ = sum (e*e) in let ones = broadcast ~shape:[|3;3|] 1. in
      let g = ones*e + ones*e in let db = sum ~axis:0 g in let e' = matmul x w + (b - db) - y in
      matmul (matmul (transpose x) (ones*e' + ones*e')) w + db]];
  judge "two gradients with a shared value" [|"w",[||];"b",[||];"s",[||]|]
    [%verified fun w b s -> let a = w*b in let dw, db = grad (a*s + a*b) (w, b) in dw - db]
    (* The last use of b adds first: g*a, and then what comes through a. *)
    ~right:[%scone fun w b s -> let a = w*b in let _ = a*s + a*b in let g = 1. in
      let h = g*b + g*s in h*b - (g*a + h*w)] [
    "the contributions to b in another order",[%scone fun w b s -> let a = w*b in let _ = a*s + a*b in let g = 1. in
      let h = g*b + g*s in h*b - (h*w + g*a)];
    "the contributions to a in another order",[%scone fun w b s -> let a = w*b in let _ = a*s + a*b in let g = 1. in
      let h = g*s + g*b in h*b - (g*a + h*w)];
    "a pass for each",[%scone fun w b s -> let a = w*b in let _ = a*s + a*b in let g = 1. in
      let h = g*b + g*s in h*b - (g*a + (g*b)*w + (g*s)*w)]];
  judge "two gradients with an input without influence" [|"w",[|2|];"b",[|2|];"s",[||]|]
    [%verified fun w b s -> let dw, db = grad (sum w * s) (w, b) in dw + db]
    ~right:[%scone fun w b s -> let _ = b in let _ = sum w * s in let g = 1. in
      broadcast ~shape:[|2|] (g*s) + broadcast ~shape:[|2|] 0.] [
    "only the first one",[%scone fun w b s -> let _ = b in let _ = sum w * s in let g = 1. in
      broadcast ~shape:[|2|] (g*s)];
    "a negative zero",[%scone fun w b s -> let _ = b in let _ = sum w * s in let g = 1. in
      broadcast ~shape:[|2|] (g*s) + broadcast ~shape:[|2|] (-0.)];
    "the input itself",[%scone fun w b s -> let _ = sum w * s in let g = 1. in
      broadcast ~shape:[|2|] (g*s) + b]];
  judge "a bias of one row" [|"y",[|1;3|];"b",[|3|]|] [%verified fun y b -> let e = y + b in grad (sum (e*e)) b]
    ~right:[%scone fun y b -> let e = y + b in let _ = sum (e*e) in
      let g = broadcast ~shape:[|1;3|] 1. in reshape ~shape:[|3|] (g*e + g*e)] [
    "a sum with a zero",[%scone fun y b -> let e = y + b in let _ = sum (e*e) in
      let g = broadcast ~shape:[|1;3|] 1. in sum ~axis:0 (g*e + g*e)]];
  let scalars = Array.map (fun (x,_) -> x,[||]) numbers in
  let shared = [%verified fun w c s t -> let a = w*c in grad (a*s + a*t) w]
  and repeated = [%verified fun w c s t -> grad ((w*c)*s + (w*c)*t) w] in
  judge "the shared value" scalars shared
    ~right:[%scone fun w c s t -> let a = w*c in let _ = a*s + a*t in let g = 1. in (g*t + g*s)*c] [
    "another order",[%scone fun w c s t -> let a = w*c in let _ = a*s + a*t in let g = 1. in (g*s + g*t)*c];
    "the gradient of the other program",[%scone fun w c s t -> let a = w*c in let _ = a*s + a*t in let g = 1. in (g*t)*c + (g*s)*c];
    "the other program",[%scone fun w c s t -> grad ((w*c)*s + (w*c)*t) w];
    "only the last use",[%scone fun w c s t -> let a = w*c in let _ = a*s + a*t in let g = 1. in (g*t)*c]];
  judge "the repeated value" scalars repeated
    ~right:[%scone fun w c s t -> let _ = (w*c)*s + (w*c)*t in let g = 1. in (g*t)*c + (g*s)*c] [
    "another order",[%scone fun w c s t -> let _ = (w*c)*s + (w*c)*t in let g = 1. in (g*s)*c + (g*t)*c];
    "the other program",[%scone fun w c s t -> let a = w*c in grad (a*s + a*t) w]];
  judge "a difference" scalars [%verified fun w c s t -> let _ = s+t in grad (c - w) w]
    ~right:[%scone fun w c s t -> let _ = s+t in let _ = c-w in let g = 1. in g*(-1.)] [
    "the sign of the left operand",[%scone fun w c s t -> let _ = s+t in let _ = c-w in let g = 1. in let _ = g*(-1.) in g]];
  judge "an input without influence" scalars [%verified fun w c s t -> let _ = s+t in grad (c*c) w]
    ~right:[%scone fun w c s t -> let _ = w+s+t in let _ = s+t in let _ = c*c in let _ = 1. in 0.] [
    "a negative zero",[%scone fun w c s t -> let _ = w in let _ = s+t in let _ = c*c in let _ = 1. in -0.]];
  (* A gradient that is there in the builder, and has no definition in Lean. *)
  let message = "a verified program has no such gradient: " in
  List.iter (fun source -> match V.compile_source ~checker F32 model source with
    | exception Invalid_argument text when String.starts_with ~prefix:message text -> ()
    | exception e -> failwith (Printexc.to_string e)
    | _ -> failwith "a gradient without a definition") [
    [%verified fun x y w -> let _ = y in grad (sum (max 0. (matmul x w))) w];
    [%verified fun x y w -> let _ = y in grad (sum (transpose (matmul x w))) w];
    [%verified fun x y w -> grad (sum (sum ~axis:0 (matmul x w - y))) w];
    [%verified fun x y w -> let e = matmul x w - y in grad (sum (e*e)) e];
    [%verified fun x y w -> let _ = y in grad (sum (x*w)) w];
    [%verified fun x y w -> let _ = y in let h = to_f16 w in grad (sum (to_f32 (matmul (to_f16 x) h) * to_f32 h)) w];
    [%verified fun x y w -> let _ = y in let h = to_f16 x in grad (sum (to_f32 (matmul h (matmul h (to_f16 w))))) x];
    [%verified fun x y w -> let _ = y in grad (sum (to_f32 (matmul (to_f16 x) (transpose (to_f16 (transpose w)))))) w];
    [%verified fun x y w -> let e = matmul x w - y in let dw, de = grad (sum (e*e)) (w, e) in sum dw + sum de];
    [%verified fun x y w -> let _ = y in let dw, dx = grad (sum (max 0. (matmul x w))) (w, x) in matmul dx dw];
    [%verified fun x y w -> let _ = y in grad (sum (sum ~axis:1 (matmul x w) * w)) w];
    [%verified fun x y w -> let _ = y in let g = grad (sum (x*x)) x in matmul (grad (sum (g*max g 0.)) x) w]];
  (* Every number of the evidence counts, also in the backward pass. These two programs have
     no node twice, since either of two such nodes would do. *)
  List.iter (fun (signature,source) ->
    let plan = V.compile_source ~checker F32 signature source in
    let args = Array.of_list (V.evidence plan) in
    let stages = (Array.length args - 5)/3 in
    (* Another free slot can be as good, as in `evidence`. *)
    replay_mutations plan ~exempt:(fun i changed -> i >= 5 && i < 5+stages &&
      match String.split_on_char ':' args.(i),String.split_on_char ':' changed with
      | _::_::_::before::_,_::_::_::after::_ -> before <> after
      | _ -> false);
    V.close plan)
    [model,[%verified fun x y w -> let e = matmul x w - y in w - 0.05*grad (sum (e*y)) w];scalars,shared;
     model,[%verified fun x y w -> let e = to_f32 (matmul (to_f16 x) (to_f16 w)) - y in w - 0.05*grad (sum (e*y)) w]]

(* Random programs that were written as OCaml text, see source_generator.ml. *)
let generated () =
  List.iteri (fun i (Generated_sources.Case { dtype;text;signature;inputs;expected;verified;definition }) ->
    try
      let inputs = Array.map2 (fun (name,shape) x -> name,tensor dtype ~shape x) signature inputs in
      let p = Kernel.compile dtype signature definition in
      Fun.protect ~finally:(fun () -> close_program p) (fun () ->
        let ordinary backend = require (Array.for_all2 (fun x (_,expected) -> agree dtype (bits x) expected)
          (execute_all ~backend p inputs) expected) "the ordinary program differs" in
        ordinary CPU;
        if metal && i mod 8 < 2 then ordinary Metal;
        let configs = if metal && i mod 8 < 2 then [List.nth configs (i/8 mod 4)] else V.[Host,Host] in
        check_all ~configs ~options:[List.nth options (i/2 mod 4)] ~source:verified dtype "the checked plan" p inputs expected)
    with exn -> failwith (Printf.sprintf "generated program %d of seed %d, %s: %s" i Generated_sources.seed text
      (Printexc.to_string exn))) Generated_sources.cases

(* Programs of f32 as they are written, and what they cannot have. *)
let f32_programs () =
  let rows = 3 and columns = 5 in
  let m = tensor_f32 ~shape:[|rows;columns|] (Array.init (rows*columns) (fun i -> Float.of_int (i*i) /. 7. -. 3.)) in
  let x = tensor_f32 ~shape:[|columns|] [|0.1;-0.;1e-38;3e38;Float.infinity|] in
  let inputs = [|"m",m;"x",x;"s",tensor_f32 ~shape:[||] [|1e-3|]|] in
  let signature = Array.map (fun (name,x) -> name,shape x) inputs in
  List.iter (fun (name,source,definition) ->
    let p = Kernel.compile F32 signature definition in
    let oracle = execute p inputs in
    check ~source F32 name p inputs (shape oracle) (bits oracle);
    close_program p) [
    "a line",[%verified fun m x s -> m*x + s*0.5],[%scone fun m x s -> m*x + s*0.5];
    "an order of sums",[%verified fun m x s -> m + x + s - (x + (s + m))],[%scone fun m x s -> m + x + s - (x + (s + m))];
    "views",[%verified fun m x s -> transpose (m*1e-3) - reshape ~shape:[|5;3|] (m*s) * reshape ~shape:[|5;1|] x],
      [%scone fun m x s -> transpose (m*1e-3) - reshape ~shape:[|5;3|] (m*s) * reshape ~shape:[|5;1|] x];
    "a function",[%verified fun m x s -> let f a b = a*(-2.) - b in f (f m x) (f s x)],
      [%scone fun m x s -> let f a b = a*(-2.) - b in f (f m x) (f s x)];
    "a clamp",[%verified fun m x s -> min (max (m*x) (-1.)) 2. - max 0. (min x s)],
      [%scone fun m x s -> min (max (m*x) (-1.)) 2. - max 0. (min x s)];
    "a layer",[%verified fun m x s -> matmul (transpose m) m + x*s],[%scone fun m x s -> matmul (transpose m) m + x*s];
    "a matrix times a vector",[%verified fun m x s -> matmul m (reshape ~shape:[|-1;1|] x) - s],
      [%scone fun m x s -> matmul m (reshape ~shape:[|-1;1|] x) - s];
    "products of computed matrices",[%verified fun m x s ->
        let a = m*s - 0.5 in matmul (matmul a (transpose (m + 1e-3))) (a*a) * x],
      [%scone fun m x s -> let a = m*s - 0.5 in matmul (matmul a (transpose (m + 1e-3))) (a*a) * x];
    "all elements",[%verified fun m x s -> sum (m*m) - sum x * s],[%scone fun m x s -> sum (m*m) - sum x * s];
    "sums of rows",[%verified fun m x s -> sum ~axis:1 (m*x) - s],[%scone fun m x s -> sum ~axis:1 (m*x) - s];
    "sums of columns",[%verified fun m x s -> sum ~axis:0 m * x + s*sum ~axis:0 (m - x)],
      [%scone fun m x s -> sum ~axis:0 m * x + s*sum ~axis:0 (m - x)];
    "rows without their mean",[%verified fun m x s -> let _ = x in (m - 0.2*sum ~axis:(-1) ~keep:true m)*s],
      [%scone fun m x s -> let _ = x in (m - 0.2*sum ~axis:(-1) ~keep:true m)*s];
    "the sum of a sum",[%verified fun m x s -> sum ~axis:0 (sum ~axis:1 (transpose m)) + sum x*s],
      [%scone fun m x s -> sum ~axis:0 (sum ~axis:1 (transpose m)) + sum x*s]];
  let replayed device = V.compile_source ~checker ~map:device F32 signature [%verified fun m x s -> (m*x + s)*2.5] in
  List.iter (fun device ->
    let plan = replayed device in
    replay_mutations plan ~exempt:(fun i changed -> i = 5 && List.nth (String.split_on_char ':' changed) 3 = "4");
    let layer = V.compile_source ~checker ~map:device ~reduce:device F32 signature
      [%verified fun m x s -> let _ = s in matmul (transpose m) m + x] in
    replay_mutations layer ~exempt:(fun i changed -> i = 6 && List.nth (String.split_on_char ':' changed) 3 = "5");
    V.close layer;
    (* The same evidence for the other type. *)
    let args = Array.of_list (V.evidence plan) in
    let other = Array.map (fun text -> String.mapi (fun i c ->
      if c = 'f' && i+3 <= String.length text && String.sub text i 3 = "f32" then 'i' else c) text) args in
    replay ~what:"i32 in the place of f32" other false;
    V.close plan) (if metal then V.[Host;GPU] else V.[Host]);
  (* The terms of the rows, then three passes for five terms each. *)
  List.iter (fun device ->
    let plan = V.compile_source ~checker ~map:device ~reduce:device F32 [|"m",[|rows;columns|]|]
      [%verified fun m -> sum ~axis:1 (m*m)] in
    require (List.length (V.evidence plan) = 5 + 3*4) "a sum of rows has four stages";
    replay_mutations plan ~exempt:(fun i changed -> i = 8 && List.nth (String.split_on_char ':' changed) 3 = "3");
    V.close plan) (if metal then V.[Host;GPU] else V.[Host]);
  let compile source = V.close (V.compile_source ~checker F32 signature source) in
  reject "an i32 literal in an f32 program" (fun () -> compile [%verified fun m x s -> m*2 + x*s]);
  reject "a product of stacks of matrices" (fun () ->
    compile [%verified fun m x s -> let _ = x*s in let a = reshape ~shape:[|1;3;5|] m in matmul a (transpose ~axes:[|0;2;1|] a)]);
  reject "an f16 program" (fun () -> V.close (V.compile_source ~checker F16 [|"x",[|2|]|] [%verified fun x -> x + x]));
  (* The graph has the other zero, or a neighbor of the literal. *)
  let changed text = V.close (V.compile_source ~checker F32 [|"x",[|2|]|]
    (V.source ("(program (x) (add (var x) (f32 " ^ text ^ ")))") [%scone fun x -> x + 0.])) in
  changed "00000000";
  List.iter (fun text -> reject text (fun () -> changed text)) ["80000000";"00000001";"0";"0x000000"]

(* Sums of f32 around the sizes of passes and of the chunks in ordinary programs. *)
let f32_sums () =
  let state = Random.State.make [|10|] in
  let number _ = Int32.bits_of_float (Random.State.float state 2000. -. 1000.) in
  let one name shape expected_shape definition expected =
    let x = Array.init (count shape) number in
    let p = Kernel.compile F32 [|"x",shape|] definition and inputs = [|"x",tensor F32 ~shape x|] in
    let expected = expected (shape,x) in
    require (bits (execute p inputs) = expected) (name ^ " differs in an ordinary program");
    if metal then require (bits (execute ~backend:Metal p inputs) = expected) (name ^ " differs on Metal");
    check ~options:[true,true] F32 name p inputs expected_shape expected;
    close_program p in
  List.iter (fun n -> one (Printf.sprintf "a sum of %d numbers" n) [|n|] [||] [%scone fun x -> sum x]
    (fun (_,x) -> [|floats.added x|])) [0;1;2;3;4;5;31;33;64;65;255;256;257;511;1025;65537];
  List.iter (fun (shape,axis) ->
    one (Printf.sprintf "sums along axis %d" axis) shape (without axis shape)
      (Kernel.make [|"x"|] (fun b -> sum ~axis (input b 0))) (fun x -> snd (along floats.added axis x)))
    [[|300;7|],0;[|7;300|],1;[|3;257;2|],1;[|2;1;3|],1;[|1;5;1|],1;[|0;3|],0;[|3;0|],1;[|0;3|],1;[|3;0|],0];
  (* A loop over these terms gives 0. *)
  let p = Kernel.compile F32 [|"x",[|4|]|] [%scone fun x -> sum x] in
  check F32 "the order of a sum" p [|"x",tensor_f32 ~shape:[|4|] [|0x1p24;1.;1.;-0x1p24|]|] [||] [|0x3f800000l|];
  check F32 "a sum of -0" p [|"x",tensor_f32 ~shape:[|4|] (Array.make 4 (-0.))|] [||] [|0l|];
  close_program p

(* A layer of a network, matmul x w + b, from its text to the bits of the result. These
   are compared with a loop in OCaml and with ordinary programs on both devices. *)
let layer () =
  let source = [%verified fun x w b -> matmul x w + b] and definition = [%scone fun x w b -> matmul x w + b] in
  let plus,times = floats.arithmetic.(0),floats.arithmetic.(2) in
  List.iter (fun (m,k,n,options) ->
    let state = Random.State.make [|m;k;n|] in
    let numbers count = Array.init count (fun _ -> Int32.bits_of_float (Random.State.float state 2. -. 1.)) in
    let x = numbers (m*k) and w = numbers (k*n) and b = numbers n in
    let expected = Array.init (m*n) (fun e ->
      let total = ref 0l in
      for term = 0 to k-1 do
        total := plus !total (times x.(e/n*k + term) w.(term*n + e mod n))
      done;
      plus (plus !total 0l) b.(e mod n)) in
    let inputs = [|"x",tensor F32 ~shape:[|m;k|] x;"w",tensor F32 ~shape:[|k;n|] w;"b",tensor F32 ~shape:[|n|] b|] in
    let signature = Array.map (fun (name,x) -> name,shape x) inputs in
    let p = Kernel.compile F32 signature definition in
    let name = Printf.sprintf "a layer from %d to %d" k n in
    require (bits (execute p inputs) = expected) (name ^ " differs in an ordinary program");
    if metal then require (bits (execute ~backend:Metal p inputs) = expected) (name ^ " differs on Metal");
    check ~options ~source F32 name p inputs [|m;n|] expected;
    close_program p)
    [1,1,1,options; 3,5,2,options; 2,0,3,options; 0,4,3,options; 33,17,9,options; 1,784,10,[true,true]; 64,784,10,[true,true]];
  (* The plan has two stages, and the record of a run names the producer of each source. *)
  let inputs = [|"x",tensor_f32 ~shape:[|2;3|] [|1.;2.;3.;4.;5.;6.|];
    "w",tensor_f32 ~shape:[|3;2|] [|0.5;0.;0.;0.5;1.;-1.|];"b",tensor_f32 ~shape:[|2|] [|0.25;-0.25|]|] in
  let signature = Array.map (fun (name,x) -> name,shape x) inputs in
  List.iter (fun (map,reduce) ->
    let plan = V.compile_source ~checker ~map ~reduce F32 signature source in
    require (List.length (V.evidence plan) = 5 + 3*2) "a layer has two stages";
    let result,record = V.execute_with_evidence plan inputs in
    V.close plan;
    require (values_f32 result = [|3.75;-2.25;8.25;-3.75|]) "a layer with known results differs";
    let record = Array.of_list record in
    replay record true;
    let events = record.(1) in
    List.iter (fun changed -> if changed <> events && not (longer events changed) then begin
      record.(1) <- changed;
      replay ~what:("trace " ^ changed) record false
    end) (mutations events)) configs

(* Two layers with max x 0 between them. *)
let network () =
  List.iter (fun (m,k,hidden,n,options) ->
    let state = Random.State.make [|m;k;hidden;n|] in
    let numbers shape = tensor_f32 ~shape (Array.init (count shape) (fun _ -> Random.State.float state 2. -. 1.)) in
    let inputs = [|"x",numbers [|m;k|];"v",numbers [|k;hidden|];"c",numbers [|hidden|];
      "w",numbers [|hidden;n|];"b",numbers [|n|]|] in
    let p = Kernel.compile F32 (Array.map (fun (name,x) -> name,shape x) inputs)
      [%scone fun x v c w b -> matmul (max (matmul x v + c) 0.) w + b] in
    let expected = bits (execute p inputs) in
    let name = Printf.sprintf "a network from %d over %d to %d" k hidden n in
    if metal then require (bits (execute ~backend:Metal p inputs) = expected) (name ^ " differs on Metal");
    check ~options ~source:[%verified fun x v c w b -> matmul (max (matmul x v + c) 0.) w + b]
      F32 name p inputs [|m;n|] expected;
    close_program p)
    [1,1,1,1,options; 3,5,4,2,options; 2,0,3,1,options; 33,17,9,10,options; 64,784,128,10,[true,true]]

(* Large products have their result in tiles on the GPU. Those at the edge have fewer
   rows or columns. The bits are those of ordinary programs. *)
let tiles () =
  let test name source definition inputs columns =
    let signature = Array.map (fun (name,x) -> name,shape x) inputs in
    let p = Kernel.compile F32 signature definition in
    let expected = bits (execute p inputs) in
    require (bits (execute ~backend:Metal p inputs) = expected) (name ^ " differs on Metal");
    close_program p;
    let plan = V.compile_source ~checker ~map:GPU ~reduce:GPU F32 signature source in
    let used = List.filter_map (fun text -> match String.split_on_char ':' text with
      | "2" :: _ :: "1" :: _ :: _ :: _ :: columns :: _ -> Some (int_of_string columns)
      | _ -> None) (V.evidence plan) in
    require (used = columns) (name ^ " has other tiles");
    let result,record = V.execute_with_evidence plan inputs in
    V.close plan;
    require (bits result = expected) (name ^ " differs");
    replay (Array.of_list record) true in
  let matrix m n = tensor_f32 ~shape:[|m;n|] (Array.init (m*n) (fun i -> float (i*i mod 1009 - 504) *. 0.0625e-2)) in
  List.iter (fun (m,k,n,columns) ->
    test (Printf.sprintf "a product of %dx%d and %dx%d" m k k n)
      [%verified fun x w -> matmul x w] [%scone fun x w -> matmul x w] [|"x",matrix m k;"w",matrix k n|] [columns])
    [333,307,337,337; 2049,1000,17,17; 16,1024,2048,2048; 512,128,512,512; 512,127,512,0; 4096,1024,15,0];
  (* The same for f16 numbers, whose sums are rounded in each of the eight stores. *)
  List.iter (fun (m,k,n,columns) ->
    test (Printf.sprintf "an f16 product of %dx%d and %dx%d" m k k n)
      [%verified fun x w -> to_f32 (matmul (to_f16 x) (to_f16 w))] [%scone fun x w -> to_f32 (matmul (to_f16 x) (to_f16 w))]
      [|"x",matrix m k;"w",matrix k n|] [columns])
    [333,307,337,337; 2049,1000,17,17; 512,127,512,0];
  (* The operands can be computed in the same stage, with other indices. *)
  test "a layer with a transposed operand" [%verified fun x w b -> matmul (transpose x) (w*2.) + b]
    [%scone fun x w b -> matmul (transpose x) (w*2.) + b]
    [|"x",matrix 307 333;"w",matrix 307 337;"b",tensor_f32 ~shape:[|337|] (Array.init 337 float)|] [337]

(* Any variable can have the name that stands before i32 literals in the text. Such a
   literal in an f32 program still gives a message about it. *)
let names () =
  let x = tensor_f32 ~shape:[|2|] [|2.;-3.|] in
  let compile source inputs = V.compile_source ~checker F32 (Array.map (fun (name,x) -> name,shape x) inputs) source in
  List.iter (fun (source,inputs,expected) ->
    let plan = compile source inputs in
    require (values_f32 (V.execute plan inputs) = expected) "a program with the name int differs";
    V.close plan) [
    [%verified fun int -> int + 1.],[|"int",x|],[|3.;-2.|];
    [%verified fun int w -> int * w],[|"int",x;"w",x|],[|4.;9.|];
    [%verified fun x -> let int = x * x in int - 1.],[|"x",x|],[|3.;8.|];
    [%verified fun x -> let int int ( - ) = int * ( - ) in int x x],[|"x",x|],[|4.;9.|];
    [%verified fun x -> let f int y = int - y in f x (-1.)],[|"x",x|],[|3.;-2.|]];
  List.iter (fun source -> match compile source [|"x",x|] with
    | exception Invalid_argument message when message = "a verified f32 program has f32 literals, such as 2.0" -> ()
    | exception e -> failwith (Printexc.to_string e)
    | _ -> failwith "an i32 literal in an f32 program")
    [[%verified fun x -> x + 1]; [%verified fun x -> let int = x in int * (-12)]]

(* Programs as they are written. The result is that of plain OCaml. *)
let sources () =
  let n = 5 in
  let xs = Array.init n (fun i -> Int32.of_int (3*i-4)) and ys = Array.init n (fun i -> Int32.of_int (i*i)) in
  let s = 9l in
  let inputs = [|"x",vector xs;"y",vector ys;"s",scalar s|] in
  let signature = Array.map (fun (name,x) -> name,shape x) inputs in
  let ( + ),( - ),( * ) = Int32.(add,sub,mul) in
  let each f = Array.map2 f xs ys and total = Array.fold_left Int32.add 0l in
  let accepted = [
    "a formula", [%verified fun x y s -> (x+1)*3 - x*y*s], each (fun x y -> (x+1l)*3l - x*y*s);
    "precedence", [%verified fun x y s -> x - y - s*x + y], each (fun x y -> x - y - s*x + y);
    "a shared name", [%verified fun x y s -> let d = x-y in d*d + d*s],
      each (fun x y -> let d = x-y in d*d + d*s);
    "an inner name", [%verified fun x y s -> let x = x+1 in let y = let x = y*2 in x+s in x-y],
      each (fun x y -> (x+1l) - (y*2l+s));
    "names bound together", [%verified fun x y s -> let x = y and y = x in x*s - y], each (fun x y -> y*s - x);
    "a local function", [%verified fun x y s -> let f a b = a*b - s in f x y + f y (f x 2)],
      each (fun x y -> let f a b = a*b - s in f x y + f y (f x 2l));
    "the scope of a function", [%verified fun x y s -> let k = s+1 in let f a = a*k in let k = y in f x - k],
      each (fun x y -> x*(s+1l) - y);
    "a function with the name of an operation", [%verified fun x y s -> let sum a = a+s in sum x * y],
      each (fun x y -> (x+s)*y);
    "sums", [%verified fun x y s -> x*sum y - sum (x*y) + s], each (fun x _ -> x*total ys - total (each ( * )) + s);
    "unused work", [%verified fun x y s -> let _ = sum (x*y) in x + (-7)*s], each (fun x _ -> x - 7l*s);
    "work written twice", [%verified fun x y s -> (x-y)*(x-y) + s], each (fun x y -> (x-y)*(x-y) + s);
    "extrema", [%verified fun x y s -> min (x*3) y - max s (max 2 x)],
      each (fun x y -> Int32.min (x*3l) y - Int32.max s (Int32.max 2l x));
    "a function with the name of an extremum", [%verified fun x y s -> let max a b = min a (b+1) in max x y - s],
      each (fun x y -> Int32.min x (y+1l) - s);
    "long literals", [%verified fun x y s -> x*1_000l + y*(-2147483648) - s],
      each (fun x y -> x*1000l + y*Int32.min_int - s)] in
  List.iter (fun (name,source,expected) ->
    let configs = if metal then V.[Host,Host;GPU,Host] else V.[Host,Host] in
    List.iter (fun (map,reduce) ->
      let plan = V.compile_source ~checker ~map ~reduce I32 signature source in
      Fun.protect ~finally:(fun () -> V.close plan) (fun () ->
        require (bits (V.execute plan inputs) = expected) (name ^ " differs"))) configs) accepted;
  (* Matrices. Their elements depend on the row and the column. *)
  let rows = 3 and columns = 5 in
  let matrix f = tensor_i32 ~shape:[|rows;columns|]
    (Array.init Stdlib.(rows*columns) (fun i -> Int32.of_int (f (i/columns) (i mod columns)))) in
  let m = matrix (fun i j -> Stdlib.(100*i + 7*j - 50)) in
  let inputs = [|"m",m;"x",vector xs;"s",scalar s|] in
  let signature = Array.map (fun (name,x) -> name,shape x) inputs in
  let m i j = (bits m).(Stdlib.(i*columns + j)) in
  let table a b f = Array.init Stdlib.(a*b) (fun i -> f (i/b) (i mod b)) in
  List.iter (fun (name,source,dims,expected) ->
    let configs = if metal then V.[Host,Host;GPU,Host;GPU,GPU] else V.[Host,Host] in
    List.iter (fun (map,reduce) ->
      let plan = V.compile_source ~checker ~map ~reduce I32 signature source in
      Fun.protect ~finally:(fun () -> V.close plan) (fun () ->
        let result = V.execute plan inputs in
        require (shape result = dims && bits result = expected) (name ^ " differs"))) configs) [
    "a vector for each row", [%verified fun m x s -> m*x + s], [|rows;columns|],
      table rows columns (fun i j -> m i j * xs.(j) + s);
    "a transpose", [%verified fun m x s -> let _ = x+s in transpose m], [|columns;rows|],
      table columns rows (fun j i -> m i j);
    "a vector for each column", [%verified fun m x s -> transpose m * reshape ~shape:[|-1;1|] x - s],
      [|columns;rows|], table columns rows (fun j i -> m i j * xs.(j) - s);
    "views of a computed matrix", [%verified fun m x s ->
        let a = m*x in transpose (a - s) + reshape ~shape:[|5;3|] a], [|columns;rows|],
      table columns rows (fun j i ->
        let k = Stdlib.(j*rows + i) in
        m i j * xs.(j) - s + m (k/columns) (k mod columns) * xs.(k mod columns));
    "all products of two vectors", [%verified fun m x s ->
        let _ = m in reshape ~shape:[|5;1|] x * (x + s)], [|columns;columns|],
      table columns columns (fun i j -> xs.(i) * (xs.(j) + s));
    "the sum of a view", [%verified fun m x s -> sum (transpose m * 3) - sum (broadcast ~shape:[|2;5|] x) + s], [||],
      [|total (table rows columns m) * 3l - 2l * total xs + s|];
    "the sums of rows", [%verified fun m x s -> let _ = x in sum ~axis:1 m - s], [|rows|],
      Array.init rows (fun i -> total (Array.init columns (m i)) - s);
    "the sums of columns", [%verified fun m x s -> x - sum ~axis:0 (m*s)], [|columns|],
      Array.init columns (fun j -> xs.(j) - total (Array.init rows (fun i -> m i j)) * s);
    "a matrix times a vector", [%verified fun m x s -> sum ~axis:(-1) (m*x) + s], [|rows|],
      Array.init rows (fun i -> total (Array.init columns (fun j -> m i j * xs.(j))) + s);
    "rows without their sum", [%verified fun m x s -> m*x - s*sum ~axis:1 ~keep:true m], [|rows;columns|],
      table rows columns (fun i j -> m i j * xs.(j) - s*total (Array.init columns (m i)));
    "a sum of sums", [%verified fun m x s ->
        let a = sum ~keep:true ~axis:0 (transpose m) in sum ~axis:(-1) (a*s) + sum ~axis:0 x], [|1|],
      [|total (table rows columns m) * s + total xs|];
    "all of a matrix", [%verified fun m x s -> let _ = x in sum ~keep:true m - s], [|1;1|],
      [|total (table rows columns m) - s|];
    "a function of views", [%verified fun m x s ->
        let t a = transpose ~axes:[|-1;0|] a in t (t (t m) + x) * s], [|columns;rows|],
      table columns rows (fun j i -> (m i j + xs.(j)) * s)];
  let device = if metal then V.GPU else V.Host in
  List.iter (fun source ->
    let plan = V.compile_source ~checker ~map:device ~reduce:device I32 signature source in
    replay_mutations plan ~exempt:(fun i changed -> i = 5 && List.nth (String.split_on_char ':' changed) 3 = "4");
    V.close plan)
    [[%verified fun m x s -> transpose (m*x) - s];
     [%verified fun m x s -> let _ = s in sum ~axis:1 (m*x)]];
  (* The text must be that of the graph, whichever of them is wrong. *)
  let signature = [|"x",[|n|];"y",[|n|];"s",[||]|] in
  let honest = [%scone fun x y s -> let d = x-y in d*d + s] in
  let compile text = V.close (V.compile_source ~checker I32 signature (V.source text honest)) in
  let text = "(program (x y s) (let ((d (sub (var x) (var y)))) (add (mul (var d) (var d)) (var s))))" in
  compile text;
  List.iter (fun text -> reject text (fun () -> compile text)) [
    "(program (x y s) (let ((d (sub (var y) (var x)))) (add (mul (var d) (var d)) (var s))))";
    "(program (y x s) (let ((d (sub (var x) (var y)))) (add (mul (var d) (var d)) (var s))))";
    "(program (x y s) (let ((d (sub (var x) (var y)))) (add (var s) (mul (var d) (var d)))))";
    "(program (x y s) (let ((d (sub (var x) (var y)))) (add (mul (var d) (var e)) (var s))))";
    "(program (x y s) (let ((d (sub (var x) (var y)))) (mul (var d) (var d))))";
    "(program (x y) (let ((d (sub (var x) (var y)))) (add (mul (var d) (var d)) (var s))))";
    "(program (x y s) (let ((d (sub (var x) (var y)))) (add (mul (var d) (var d)) (var s)))"];
  (* The same graph, where the first input is called y. *)
  reject "names in another order" (fun () ->
    V.close (V.compile_source ~checker I32 signature (V.source text (Kernel.make [|"y";"x";"s"|]
      (fun b -> let d = sub (input b 0) (input b 1) in add (mul d d) (input b 2))))));
  let plan = V.compile_source ~checker I32 signature [%verified fun x y s -> x*3 - (y+21)*s] in
  replay_mutations plan ~exempt:(fun i changed ->
    (* Another free slot for the only stage would do as well. *)
    i = 5 && List.nth (String.split_on_char ':' changed) 3 = "4");
  V.close plan

let evidence () =
  (* A shared difference, a product and a sum, over three inputs. *)
  let p = Kernel.compile I32 [|"x",[|3|];"y",[|3|];"s",[||]|]
    [%scone fun x y s -> let d = x-y in sum (d*d*3) - d*s] in
  let host = V.compile ~checker p in
  let device = if metal then V.compile ~checker ~map:GPU ~reduce:GPU p else V.compile ~checker p in
  close_program p;
  List.iter (fun plan ->
    (* A slot that nothing uses yet is as good as the chosen one, if it is the
       last use of the slot. All other changes matter. *)
    let args = Array.of_list (V.evidence plan) in
    let stages = (Array.length args - 5)/3 in
    replay_mutations plan ~exempt:(fun i changed ->
      i >= 5 && i < 5+stages && match String.split_on_char ':' args.(i),String.split_on_char ':' changed with
        | _::_::_::before::_,_::_::_::after::_ -> before <> after
        | _ -> false);
    let swap i change =
      let original = args.(i) in
      args.(i) <- change original;
      if args.(i) <> original then replay ~what:"a changed operation" args false;
      args.(i) <- original in
    for i = 5+stages to Array.length args - 1 do
      swap i (fun code -> String.map (function 'x' -> 'y' | c -> c) code);
      List.iter (fun (a,b) -> swap i (fun code -> String.concat b (String.split_on_char a code)))
        ['+',"-";'<',"<=";'\n'," ";'?',""]
    done) [host;device];
  let x = vector [|1l;2l;3l|] and y = vector [|4l;4l;4l|] in
  let inputs = [|"s",scalar 10l;"y",y;"x",x|] in
  (* d = -3, -2, -1 and sum (d*d*3) = 42. *)
  List.iter (fun plan ->
    let result,record = V.execute_with_evidence plan inputs in
    require (bits result = [|72l;62l;52l|]) "inputs were not matched by name";
    let events,rest = match record with
      | "queue" :: events :: rest -> events,rest
      | _ -> failwith "missing runtime evidence" in
    require (rest = V.evidence plan) "evidence of another plan";
    let run events = Array.of_list ("queue" :: events :: rest) in
    replay (run events) true;
    List.iter (fun changed -> replay ~what:("trace " ^ changed) (run changed) false)
      (("d:0," ^ events) :: List.filter (fun changed ->
        (* Another ticket is as good, if it is changed everywhere. *)
        changed <> events && not (longer events changed)) (mutations events));
    (* Each slot needs its own memory, long enough and not in use. *)
    let edit f = String.concat "," (List.concat_map (fun event ->
      match String.split_on_char ':' event with
      | ["m";slot;start;bytes;"0"] ->
        List.map (fun (slot,start,bytes,busy) -> Printf.sprintf "m:%s:%d:%d:%d" slot start bytes busy)
          (f slot (int_of_string start) (int_of_string bytes))
      | "m" :: _ -> failwith ("a run got memory in use: " ^ event)
      | _ -> [event]) (String.split_on_char ',' events)) in
    replay (run (edit (fun slot start bytes -> [slot,start,bytes,0]))) true;
    List.iter (fun (what,f) -> replay ~what (run (edit f)) false) [
      "slots without memory",(fun _ _ _ -> []);
      "one block for all slots",(fun slot _ bytes -> [slot,0,bytes,0]);
      "short blocks",(fun slot start _ -> [slot,start,8,0]);
      "unaligned blocks",(fun slot start bytes -> [slot,start+2,bytes-2,0]);
      "blocks in use",(fun slot start bytes -> [slot,start,bytes,1]);
      "blocks taken twice",(fun slot start bytes -> [slot,start,bytes,0;slot,start+bytes,bytes,0])];
    reject "a missing input" (fun () -> V.execute plan [|"x",x;"y",y|]);
    reject "an unknown input" (fun () -> V.execute plan [|"x",x;"y",y;"t",scalar 1l|]);
    reject "a repeated input" (fun () -> V.execute plan [|"x",x;"x",x;"s",scalar 1l|]);
    reject "a vector for a scalar" (fun () -> V.execute plan [|"x",x;"y",y;"s",vector [|1l|]|]);
    reject "a longer vector" (fun () ->
      V.execute plan [|"x",vector [|1l;2l;3l;4l|];"y",y;"s",scalar 1l|]);
    reject "one of three inputs" (fun () -> V.run plan x);
    V.close plan;
    reject "a closed plan" (fun () -> V.execute plan inputs)) [host;device]

(* The state of a plan stays on the device. Every step is compared with an ordinary program
   that gets the state of the step before it from the host. *)
let steps : type p. p dtype -> string -> (string * int array) array -> next:(string * int) array ->
    p V.source -> p Kernel.t -> unit = fun dtype name signature ~next source definition ->
  let p = Kernel.compile dtype signature definition in
  let data step i (name,shape) = name,tensor dtype ~shape (Array.init (count shape) (fun j ->
    let k = (j*j + 5*j*step + 11*i + step) mod 17 - 7 in
    if Dtype dtype = Dtype I32 then Int32.of_int (1000003*k) else Int32.bits_of_float (float k /. 3.))) in
  let is_state (name,_) = Array.exists (fun (n,_) -> n = name) next in
  let pick f items = Array.of_list (List.filter f (Array.to_list items)) in
  let first = Array.mapi (data 0) signature in
  let length = 4 in
  (* For each step: the inputs of the host, the other results, and the new state. *)
  let expected =
    let state = ref (pick is_state first) in
    List.init length (fun step ->
      let host = pick (fun x -> not (is_state x)) (Array.mapi (data step) signature) in
      let results = execute_all p (Array.append host !state) in
      state := Array.map (fun (name,_) -> name,results.(List.assoc name (Array.to_list next))) !state;
      host,pick (fun (i,_) -> not (Array.exists (fun (_,r) -> r = i) next)) (Array.mapi (fun i x -> i,x) results),!state) in
  let same_state found expected =
    Array.length found = Array.length expected && Array.for_all2 (fun (a,x) (b,y) ->
      a = b && shape x = shape y && agree dtype (bits x) (bits y)) found expected in
  let fixed (map,reduce) ~fuse ~reuse = V.compile_source ~checker ~map ~reduce ~fuse ~reuse dtype signature source
  and mixed ~fuse ~reuse = V.compile_placed ~checker ~place:scattered ~fuse ~reuse dtype signature source in
  List.iter (fun compile -> List.iter (fun (fuse,reuse) ->
    let plan = compile ~fuse ~reuse in
    let before = (Device.memory_statistics ()).live_bytes in
    let state = V.State.create plan ~next (pick is_state first) in
    require (same_state (V.State.read state) (pick is_state first)) (name ^ ": the first state differs");
    let evidence = List.mapi (fun step (host,results,after) ->
      let found,evidence = V.State.step_with_evidence state host in
      require (Array.length found = Array.length results && Array.for_all2 (fun x (_,y) ->
        shape x = shape y && agree dtype (bits x) (bits y)) found results) (Printf.sprintf "%s: results of step %d differ" name step);
      (* Reading the state does not change it. *)
      if step mod 2 = 1 then
        require (same_state (V.State.read state) after) (Printf.sprintf "%s: the state after step %d differs" name step);
      evidence) expected in
    replay ~what:(name ^ " as one list") (Array.of_list (V.State.join evidence)) true;
    V.State.close state;
    V.State.close state;
    require ((Device.memory_statistics ()).live_bytes = before) (name ^ ": memory is left after the last step");
    V.close plan) options) (List.map fixed configs @ if metal then [mixed] else []);
  close_program p

let replace_first text old changed =
  let n = String.length old in
  let rec find i =
    if i + n > String.length text then failwith (Printf.sprintf "%s is not in %s" old text)
    else if String.sub text i n = old then i else find (i+1) in
  let i = find 0 in
  String.sub text 0 i ^ changed ^ String.sub text (i+n) (String.length text-i-n)

let states () =
  List.iter (fun rows ->
    let signature = [|"x",[|rows;3|];"target",[|rows;2|];"w",[|3;2|];"b",[|2|];"vw",[|3;2|];"vb",[|2|]|] in
    steps F32 "a step with momentum" signature ~next:[|"w",1;"b",2;"vw",3;"vb",4|]
      [%verified fun x target w b vw vb ->
        let error = matmul x w + b - target in let loss = sum (error * error) in
        let dw, db = grad loss (w, b) in let vw = 0.9 * vw - 0.01 * dw and vb = 0.9 * vb - 0.01 * db in
        loss, w + vw, b + vb, vw, vb]
      [%scone fun x target w b vw vb ->
        let error = matmul x w + b - target in let loss = sum (error * error) in
        let dw, db = grad loss (w, b) in let vw = 0.9 * vw - 0.01 * dw and vb = 0.9 * vb - 0.01 * db in
        loss, w + vw, b + vb, vw, vb]) [1;5];
  let pair = [|"x",[|3;4|];"y",[|3;4|]|] in
  steps I32 "only a state" [|"n",[|35|]|] ~next:[|"n",0|] [%verified fun n -> n * n + 1] [%scone fun n -> n * n + 1];
  (* The names come in another order than the inputs and the results. *)
  steps I32 "two parts that change places" pair ~next:[|"y",0;"x",1|]
    [%verified fun x y -> x + y, x * 3, sum y] [%scone fun x y -> x + y, x * 3, sum y];
  steps I32 "swapped inputs" pair ~next:[|"x",0;"y",1|] [%verified fun x y -> y, x, x - y] [%scone fun x y -> y, x, x - y];
  steps I32 "a part that stays" pair ~next:[|"x",0;"y",1|] [%verified fun x y -> x, x + y] [%scone fun x y -> x, x + y];
  steps I32 "the last input" pair ~next:[|"y",1|] [%verified fun x y -> x - y, x] [%scone fun x y -> x - y, x];
  steps I32 "a literal" pair ~next:[|"y",1|] [%verified fun x y -> x - y, broadcast ~shape:[|3;4|] 7]
    [%scone fun x y -> x - y, broadcast ~shape:[|3;4|] 7];
  steps I32 "a result that is used again" pair ~next:[|"y",0|]
    [%verified fun x y -> let a = x + y in a, a * a, y] [%scone fun x y -> let a = x + y in a, a * a, y];
  steps I32 "no elements" [|"x",[|0;4|];"n",[||]|] ~next:[|"x",0;"n",1|]
    [%verified fun x n -> x + n, n + sum x + 1] [%scone fun x n -> x + n, n + sum x + 1]

(* What the checker and the binding say about steps that do not fit together. *)
let stale_states () =
  let signature = [|"x",[|3|];"n",[|3|];"m",[|3|]|] in
  let source = [%verified fun x n m -> sum x, n + x, m + n] in
  let next = [|"n",1;"m",2|] in
  let ints values = vector (Array.map Int32.of_int values) in
  let x = ints [|1;2;3|] and zeros = [|"n",ints [|0;0;0|];"m",ints [|0;0;0|]|] in
  let value state = Array.map (fun (_,x) -> Array.map Int32.to_int (bits x)) (V.State.read state) in
  List.iter (fun (map,reduce) ->
    let plan = V.compile_source ~checker ~map ~reduce I32 signature source in
    let state = V.State.create plan ~next zeros in
    let evidence = List.init 4 (fun _ -> snd (V.State.step_with_evidence state [|"x",x|])) in
    require (value state = [|[|4;8;12|];[|6;12;18|]|]) "four steps differ";
    let evidence = Array.of_list evidence in
    Array.iter (fun step -> replay (Array.of_list step) true) evidence;
    let joined steps = Array.of_list (V.State.join (List.map (Array.get evidence) steps)) in
    List.iter (fun steps -> replay (joined steps) true) [[0];[0;1];[0;1;2;3];[1;2];[3]];
    (* A step that is left out, done twice, or done for an older state. *)
    List.iter (fun steps -> replay ~what:"a stale state" (joined steps) false)
      [[0;2];[0;0];[1;1];[0;1;1;2];[1;0];[0;1;3];[2;1];[0;1;2;3;0]];
    let changed i f = let args = Array.of_list evidence.(2) in args.(i) <- f args.(i); args in
    let old = String.split_on_char ',' (Array.of_list evidence.(1)).(3)
    and now = String.split_on_char ',' (Array.of_list evidence.(2)).(3) in
    require (List.length old = 2 && List.length now = 2 && List.for_all2 (<>) old now) "a new state has old numbers";
    let bad what i f = replay ~what (changed i f) false in
    bad "the numbers of an older state" 3 (fun _ -> String.concat "," old);
    bad "one part of an older state" 3 (fun _ -> List.hd old ^ "," ^ List.nth now 1);
    bad "swapped numbers" 3 (fun _ -> String.concat "," (List.rev now));
    bad "no numbers" 3 (fun _ -> "");
    bad "one number" 3 (fun _ -> List.hd now);
    bad "other inputs" 1 (fun _ -> "0,2");
    bad "swapped results" 2 (fun _ -> "2,1");
    bad "a part of the state" 1 (fun _ -> "1");
    bad "no trace" 4 (fun _ -> "0");
    let take = "t:1:" ^ List.hd now in
    bad "an input that an older run left" 5 (fun events -> replace_first events take ("t:1:" ^ List.hd old));
    bad "a state from the host" 5 (fun events -> replace_first events take "w:1:12");
    bad "no state" 5 (fun events -> replace_first events (take ^ ",") "");
    bad "a state that a run changed" 5 (fun events -> replace_first events ("k:1:" ^ List.hd now) ("k:1:" ^ List.hd now ^ "0"));
    bad "a state that is lost" 5 (fun events -> replace_first events ("k:1:" ^ List.hd now) "d:1");
    bad "a state that is read" 5 (fun events -> replace_first events ",s," (",r:1:12:0,s,"));
    bad "a state that stays before the end" 5 (fun events -> replace_first events ",s,k:" ",k:");
    (* The same events are no run on its own. *)
    (match evidence.(0) with
     | _ :: _ :: _ :: _ :: _ :: events :: rest -> replay ~what:"a run that leaves a state" (Array.of_list ("queue" :: events :: rest)) false
     | _ -> failwith "short evidence");
    (* On the device nothing of the state goes to the host or comes from it. *)
    if (map,reduce) = V.(GPU,GPU) then begin
      let args = Array.of_list evidence.(2) in
      let results = String.split_on_char ',' args.(7+2) in
      let moved = List.filter (fun event -> match String.split_on_char ':' event with
        | ("w" | "r") :: slot :: _ -> slot <> "0" && slot <> List.hd results
        | _ -> false) (String.split_on_char ',' args.(5)) in
      require (moved = []) ("the host has parts of the state: " ^ String.concat "," moved)
    end;
    (* Wrong calls change nothing. *)
    let refused what f = match f () with
      | exception Invalid_argument _ -> ()
      | _ -> failwith (what ^ " was accepted") in
    let n = ints [|1;1;1|] in
    refused "a state from the caller" (fun () -> V.State.step state [|"x",x;"n",n|]);
    refused "no input" (fun () -> V.State.step state [||]);
    refused "another name" (fun () -> V.State.step state [|"n",n|]);
    refused "another shape" (fun () -> V.State.step state [|"x",ints [|1|]|]);
    List.iter (fun (what,next,tensors) -> refused what (fun () -> V.State.create plan ~next tensors)) [
      "a name that no input has",[|"k",1|],zeros; "a result that is not there",[|"n",3|],[|zeros.(0)|];
      "a negative result",[|"n",-1|],[|zeros.(0)|]; "another shape",[|"n",0|],[|zeros.(0)|];
      "two results for one input",[|"n",1;"n",2|],zeros; "one result for two inputs",[|"n",1;"m",1|],zeros;
      "an empty state",[||],[||]; "a missing tensor",next,[|zeros.(0)|]; "a wrong tensor",next,[|zeros.(0);"m",ints [|1|]|]];
    refused "no steps" (fun () -> V.State.join []);
    refused "a run without state" (fun () -> V.State.join [snd (V.execute_all_with_evidence plan (Array.append [|"x",x|] zeros))]);
    require (value state = [|[|4;8;12|];[|6;12;18|]|]) "a refused step changed the state";
    (* Two states of one plan, and runs without state between their steps. *)
    let other = V.State.create plan ~next [|"m",n;"n",n|] in
    List.iter (fun _ ->
      ignore (V.State.step other [|"x",n|]);
      ignore (V.execute_all plan (Array.append [|"x",x|] zeros));
      ignore (V.State.step state [|"x",x|])) [();()];
    require (value state = [|[|6;12;18|];[|15;30;45|]|] && value other = [|[|3;3;3|];[|4;4;4|]|]) "two states are mixed up";
    let stranger = snd (V.State.step_with_evidence other [|"x",n|]) in
    replay ~what:"the step of another state" (Array.of_list (V.State.join [evidence.(0);stranger])) false;
    V.State.close other;
    refused "a closed state" (fun () -> V.State.step other [|"x",x|]);
    V.close plan;
    refused "a closed plan" (fun () -> V.State.step state [|"x",x|]);
    require (value state = [|[|6;12;18|];[|15;30;45|]|]) "the state went with its plan";
    V.State.close state) configs

(* A step that the checker rejects, or that ends with an exception, leaves the state as it was,
   and the same step can be done again. *)
let failed_steps () =
  let folder = Filename.temp_dir "scone-state" "" in
  let file name = Filename.concat folder name in
  let script = file "checker" and flag = file "reject" and pid = file "pid" in
  Out_channel.with_open_text script (fun out -> Printf.fprintf out
    "#!/bin/sh\necho $$ > '%s'\nif [ -e '%s' ]; then read id sizes; echo \"$id inconsistent\"; exec cat > /dev/null; fi\nexec '%s' \"$@\"\n"
    pid flag (Unix.realpath checker));
  Unix.chmod script 0o700;
  (* Ends the waiting checker, so that the next request starts another one. *)
  let restart () =
    let pid = int_of_string (String.trim (In_channel.with_open_text pid In_channel.input_all)) in
    Unix.kill pid Sys.sigkill;
    ignore (Unix.waitpid [] pid) in
  Fun.protect ~finally:(fun () -> List.iter (fun f -> if Sys.file_exists f then Sys.remove f) [script;flag;pid]; Sys.rmdir folder) (fun () ->
    List.iter (fun (map,reduce) ->
      let n = 120 in
      let signature = [|"x",[|n;n|];"n",[|n;n|]|] in
      let plan = V.compile_source ~checker:script ~map ~reduce F32 signature
        [%verified fun x n -> sum n, matmul n x + matmul x n] in
      let matrix f = tensor_f32 ~shape:[|n;n|] (Array.init (n*n) (fun i -> float (f (i/n) (i mod n)))) in
      (* Twice the identity: each step multiplies the state by 4. *)
      let x = [|"x",matrix (fun i j -> if i = j then 2 else 0)|] in
      let state = V.State.create plan ~next:[|"n",1|] [|"n",matrix (fun i j -> i - j + 3)|] in
      let value () = (values_f32 (snd (V.State.read state).(0))).(0) in
      let used () = (Device.memory_statistics ()).live_bytes in
      let fail what =
        let before = value () and memory = used () in
        (match V.State.step state x with
         | exception (Invalid_argument _ | Exit) -> ()
         | _ -> failwith (what ^ " gave results"));
        require (value () = before) (what ^ " changed the state");
        require (used () = memory) (what ^ " left memory") in
      let rejected what =
        restart ();
        Out_channel.with_open_text flag ignore;
        fail what; restart (); fail what;
        Sys.remove flag;
        restart () in
      rejected "a rejected first step";
      let evidence = ref [] in
      let step expected =
        evidence := snd (V.State.step_with_evidence state x) :: !evidence;
        require (value () = expected) "a step after a failure differs" in
      step 12.;
      rejected "a rejected step";
      step 48.;
      let before = value () in
      step (4. *. before);
      (* The accepted steps fit together, whatever was between them. *)
      replay (Array.of_list (V.State.join (List.rev !evidence))) true;
      V.State.close state;
      V.close plan;
      restart ()) configs)

(* A signal handler that raises ends whatever runs at this moment. The next call finds no lock
   taken, and a state is the one before the step or after it, as a whole. *)
let interrupted () =
  let timer delay = ignore (Unix.setitimer Unix.ITIMER_REAL { it_value=delay;it_interval=0. }) in
  (* How many signals raise. A late one, for a call that has returned, does nothing. The second
     one comes while the call cleans up after the first. *)
  let waits = ref 0 in
  let old = Sys.signal Sys.sigalrm (Sys.Signal_handle (fun _ ->
    if !waits > 0 then begin
      decr waits;
      if !waits > 0 then timer 2e-6;
      raise Exit
    end)) in
  let start signals delay = waits := signals; timer delay in
  Fun.protect ~finally:(fun () -> waits := 0; timer 0.; Sys.set_signal Sys.sigalrm old) (fun () ->
    let p = Kernel.compile F32 [|"x",[|2|]|] [%scone fun x -> x + 1.] in
    for i = 0 to 999 do
      (try start 1 (float (1 + i mod 40) *. 1e-6); while true do verify p done with Exit -> ());
      verify p
    done;
    close_program p;
    let size = 64 in
    let tensor f = tensor_f32 ~shape:[|size|] (Array.init size f) in
    List.iter (fun (map,reduce) ->
      let plan = V.compile_source ~checker ~map ~reduce F32 [|"x",[|size|];"n",[|size|];"m",[|size|]|]
        [%verified fun x n m -> sum n, n + x, m - x] in
      let state = V.State.create plan ~next:[|"n",1;"m",2|] [|"n",tensor float;"m",tensor (fun i -> -.float i)|] in
      let x = [|"x",tensor (fun _ -> 1.)|] in
      (* The number of steps that the state has made, from both of its parts. *)
      let steps () =
        let parts = Array.map (fun (_,x) -> values_f32 x) (V.State.read state) in
        let count = parts.(0).(0) in
        Array.iteri (fun i n -> require (n = float i +. count && parts.(1).(i) = -.n) "a part of the state moved on") parts.(0);
        int_of_float count in
      let used () = Gc.full_major (); (Device.memory_statistics ()).live_bytes in
      let time = Unix.gettimeofday () in
      for _ = 1 to 20 do ignore (V.State.step state x) done;
      let usual = (Unix.gettimeofday () -. time) /. 20. and memory = used () in
      let stopped = ref 0 and made = ref (steps ()) in
      for i = 1 to 200 do
        let ended = try start (1 + i mod 2) (usual *. float i /. 170.); ignore (V.State.step state x); waits := 0; true with
          | Exit | Fun.Finally_raised Exit -> waits := 0; false in
        let now = steps () in
        require (now = !made + 1 || not ended && now = !made) "an interrupted step left another state";
        if not ended then incr stopped;
        made := now
      done;
      require (!stopped > 50) "too few steps were interrupted";
      require (used () = memory) "interrupted steps left memory";
      ignore (V.State.step state x);
      require (steps () = !made + 1) "a step after an interrupted one differs";
      V.State.close state;
      V.close plan) (if metal then V.[Host,Host;GPU,GPU] else V.[Host,Host]))

(* A fused 65-element map spans three threadgroups. The first reduction
   spans two. Reshaping the first grid preserves the total number of lanes. *)
let grids () =
  let p = Kernel.compile I32 [|"x",[|65|]|] [%scone fun x -> sum (x*3+1)] in
  let plan = V.compile ~checker ~map:GPU ~reduce:GPU p in
  close_program p;
  let result,record = V.run_with_evidence plan (vector (Array.make 65 1l)) in
  V.close plan;
  require (bits result = [|260l|]) "wrong sum on the device";
  match record with
  | "queue" :: events :: rest ->
    let groups = ref [] in
    let reshape event = match String.split_on_char ':' event with
      | "g" :: ticket :: dst :: gx :: "1" :: "1" :: "32" :: "1" :: "1" :: sources ->
        groups := int_of_string gx :: !groups;
        if gx = "3" then String.concat ":" (["g";ticket;dst;"6";"1";"1";"16";"1";"1"] @ sources)
        else event
      | "g" :: _ -> failwith "unexpected Metal geometry"
      | _ -> event in
    let altered = String.split_on_char ',' events |> List.map reshape |> String.concat "," in
    require (List.rev !groups = [3;2;1;1;1;1;1;1]) "missing or reordered grid";
    replay (Array.of_list ("queue" :: altered :: rest)) false
  | _ -> failwith "missing queue evidence"

let sizes () =
  List.iter (fun n ->
    let values = Array.init n (fun i -> if i=0 then Int32.max_int
        else if i=1 then Int32.min_int else Int32.of_int (i*i-73)) in
    let mapped = Array.map (fun i -> Int32.add (Int32.mul i 3l) 1l) values in
    List.iter (fun (shape,definition,expected) ->
      let p = Kernel.compile I32 [|"x",[|n|]|] definition in
      check ~options:(if n = 33 then options else [true,true]) I32 (Printf.sprintf "%d elements" n)
        p [|"x",vector values|] shape expected;
      close_program p)
      [[|n|], [%scone fun x -> x*3+1], mapped;
       [||], [%scone fun x -> sum (x*3+1)], [|Array.fold_left Int32.add 0l mapped|]])
    [0;1;2;31;32;33;65;257]

let rejections () =
  let inputs = [|"x",[|5|];"y",[|1|]|] in
  List.iter (fun (what,definition) ->
    let p = Kernel.compile I32 inputs definition in
    reject what (fun () -> V.compile ~checker p);
    close_program p)
    ["a comparison", [%scone fun x y -> let _ = y in if x < 3 then x else 0];
     "a minimum", [%scone fun x y -> let _ = y in min x];
     "a slice", [%scone fun x y -> let _ = y in slice ~axis:0 ~stop:2 x];
     "a maximum along one axis", [%scone fun x y -> let _ = y in max ~axis:0 (reshape ~shape:[|5;1|] x)]];
  let p = Kernel.compile I32 [|"x",[|5|]|] [%scone fun x -> x * (-7) + (-3)] in
  (* A compile-time verdict alone cannot authorize a returned tensor. *)
  let old = Filename.temp_file "scone-compile-only" ".sh" in
  Fun.protect ~finally:(fun () -> Sys.remove old) (fun () ->
    Out_channel.with_open_text old (fun out ->
      output_string out "#!/bin/sh\nread id sizes\necho \"$id scone16 accepted\"\n");
    Unix.chmod old 0o700;
    let c = V.compile ~checker:old p in
    Fun.protect ~finally:(fun () -> V.close c) (fun () ->
      reject "a run without a verdict" (fun () -> V.run c (vector (Array.make 5 0l)))));
  reject "a checker that says nothing" (fun () -> V.compile ~checker:"/usr/bin/true" p);
  close_program p;
  (* The types of these tensors are not known to OCaml. All have the right shape. *)
  let ints = any_tensor (tensor_i32 ~shape:[|2|] [|1l;2l|])
  and floats = any_tensor (tensor_f32 ~shape:[|2|] [|1.;2.|])
  and halves = any_tensor (tensor_f16 ~shape:[|2|] [|1.;2.|]) in
  let typed name p right expected wrong =
    List.iter (fun (map,reduce) ->
      let c = V.compile ~checker ~map ~reduce p in
      require (bits (V.run c right) = expected) (name ^ " differs");
      List.iter (fun (other,x) -> match V.run c x with
        | exception Invalid_argument message when message = Printf.sprintf "input x is %s, not %s" other name -> ()
        | exception e -> failwith (Printexc.to_string e)
        | _ -> failwith (Printf.sprintf "%s in a program of %s" other name)) wrong;
      V.close c) configs;
    close_program p in
  let signature = [|"x",[|2|]|] in
  typed "i32" (Kernel.compile_any I32 signature [%scone fun x -> x + 1]) ints [|2l;3l|]
    ["f32",floats;"f16",halves];
  typed "f32" (Kernel.compile_any F32 signature [%scone fun x -> x + 1.]) floats [|0x40000000l;0x40400000l|]
    ["i32",ints;"f16",halves];
  let p = Kernel.compile_any F32 [|"x",[|2|];"n",[|2|]|] [%scone fun x (n : i32) -> let _ = n in x + 1.] in
  reject "inputs of two types" (fun () -> V.compile ~checker p);
  close_program p

(* A plan works again with other data, and not with what is left of the old. *)
let repeated_runs () =
  let p = Kernel.compile I32 [|"x",[|33|]|] [%scone fun x -> sum (x*3+1)] in
  List.iter (fun (map,reduce) ->
    let c = V.compile ~checker ~map ~reduce p in
    List.iter (fun k ->
      require (bits (V.run c (vector (Array.make 33 k))) = [|Int32.mul 33l (Int32.add (Int32.mul 3l k) 1l)|])
        "stale value") [1000l;0l;-5l];
    V.close c) configs;
  close_program p

(* Plans of several threads, with a checker for each run at the same time. *)
let parallel_runs () =
  let work k =
    let source = if k mod 2 = 0 then [%verified fun x -> sum (x*x) - x] else [%verified fun x -> x*3 + sum ~axis:0 x] in
    let map,reduce = List.nth configs (k mod List.length configs) in
    let plan = V.compile_source ~checker ~map ~reduce I32 [|"x",[|50|]|] source in
    for run = 1 to 25 do
      let x = Array.init 50 (fun i -> Int32.of_int (i*k - run)) in
      let total f = Array.fold_left (fun n x -> Int32.add n (f x)) 0l x in
      let expected = if k mod 2 = 0 then let n = total (fun x -> Int32.mul x x) in Array.map (Int32.sub n) x
        else let n = total Fun.id in Array.map (fun x -> Int32.add (Int32.mul x 3l) n) x in
      require (bits (V.run plan (vector x)) = expected) (Printf.sprintf "run %d beside others" run)
    done;
    V.close plan in
  List.iter Domain.join (List.init 6 (fun k -> Domain.spawn (fun () -> work k)))

(* Conversions in ordinary programs give the bits of the definition in Lean: to f32 from
   every f16 number, and to f16 from each f32 number halfway between two of them and the
   numbers next to it. The last program has both conversions in one kernel. *)
let casts () =
  let hex digits words =
    String.concat "" (Array.to_list (Array.map (fun x -> Printf.sprintf "%0*lx" digits x) words)) in
  let convert element ~from ~into words =
    let rec parts start =
      let count = min 8192 (Array.length words - start) in
      if count = 0 then [] else begin
        let channel = Unix.open_process_args_in checker [|checker;"cast";element;hex from (Array.sub words start count)|] in
        let answer = In_channel.input_all channel in
        require (Unix.close_process_in channel = Unix.WEXITED 0 && String.length answer = 6 + into*count) "no conversion";
        Array.init count (fun i -> Int32.of_string ("0x" ^ String.sub answer (5 + into*i) into)) :: parts (start+count)
      end in
    Array.concat (parts 0) in
  let halves = Array.init 65536 Int32.of_int in
  let singles = convert "f32" ~from:4 ~into:8 halves in
  let number i = if i = 0x7c00 then 65536. else Int32.float_of_bits singles.(i) in
  let ties = Array.concat (List.init 0x7c00 (fun i ->
    let middle = Int32.bits_of_float ((number i +. number (i+1)) /. 2.) in
    [|Int32.pred middle;middle;Int32.succ middle|])) in
  let near = Array.concat [ties;Array.map (Int32.logor 0x80000000l) ties;singles;
    [|1l;0x007fffffl;0x00800000l;0x7f7fffffl;0x80000001l;0x807fffffl;0xff7fffffl|]] in
  let rounded = convert "f16" ~from:8 ~into:4 near in
  let same nan a b = Array.length a = Array.length b && Array.for_all2 (fun a b -> a = b || nan a && nan b) a b in
  let half_nan x = Int32.logand x 0x7fffl > 0x7c00l and nan x = Float.is_nan (Int32.float_of_bits x) in
  let shape = [|Array.length near|] in
  let up = Kernel.compile_any F32 [|"x",[|65536|]|] [%scone fun (x : f16) -> to_f32 x]
  and down = Kernel.compile_any F32 [|"x",shape|] [%scone fun (x : f32) -> to_f16 x, to_f32 (to_f16 x)] in
  Fun.protect ~finally:(fun () -> close_program up; close_program down) (fun () ->
    List.iter (fun backend ->
      let run program input = Array.map bits (execute_all ~backend program [|"x",input|]) in
      require (same nan (run up (any_tensor (tensor_bits F16 ~shape:[|65536|] halves))).(0) singles) "to_f32 differs";
      let results = run down (any_tensor (tensor_bits F32 ~shape near)) in
      require (same half_nan results.(0) rounded) "to_f16 differs";
      require (same nan results.(1) (convert "f32" ~from:4 ~into:8 rounded)) "both conversions differ")
      (if metal then [CPU;Metal;Resident;Optimized] else [CPU]))

(* Programs with f16 numbers between their conversions. Each stage, buffer and access has the
   type of its numbers, a buffer can have numbers of both types one after another, and the
   conversions stay where the program has them, also in a fused stage. *)
let conversions () =
  let plus,minus,times = floats.arithmetic.(0),floats.arithmetic.(1),floats.arithmetic.(2) in
  let half x = Int32.float_of_bits (f32_half (Int32.bits_of_float x)) in
  let word op a b = Int32.float_of_bits (op (Int32.bits_of_float a) (Int32.bits_of_float b)) in
  let ( +: ),( -: ),( *: ) = word plus,word minus,word times in
  let sum xs = Int32.float_of_bits (floats.added (Array.map Int32.bits_of_float xs)) in
  let edges = [|65519.99609375;65520.;65504.;-65536.;0x1p-24;0x1p-25;-0x1.000002p-25;0x1.ffcp-15;0x1.ffep-15;0x1p-149;
    1.00048828125;1.0009765625;1.00146484375;2049.;2051.;0.1;-0.1;0.;-0.;Float.infinity;Float.neg_infinity;Float.nan|] in
  let run ?options name source definition inputs dims expected =
    let signature = Array.map (fun (name,x) -> name,shape x) inputs in
    let p = Kernel.compile F32 signature definition in
    let expected = Array.map Int32.bits_of_float expected in
    require (agree F32 (bits (execute p inputs)) expected) (name ^ " differs in an ordinary program");
    check ?options ~source F32 name p inputs dims expected;
    close_program p in
  List.iter (fun n ->
    let state = Random.State.make [|n;16|] in
    let number i = if i < Array.length edges && n > 30 then edges.(i) else
      Int32.float_of_bits (Int32.bits_of_float (Float.ldexp (Random.State.float state 2. -. 1.) (Random.State.int state 24 - 8))) in
    let xs = Array.init n number and ys = Array.init n (fun i -> if i < 30 then 1. else number i) in
    let inputs = [|"x",tensor_f32 ~shape:[|n|] xs;"y",tensor_f32 ~shape:[|n|] ys|] in
    let options = if n = 33 then options else [true,true;false,true] in
    let each f = Array.map2 f xs ys in
    let run name source definition expected = run ~options (Printf.sprintf "%s of %d numbers" name n) source definition inputs [|n|] expected in
    run "both conversions" [%verified fun x y -> to_f32 (to_f16 x) - y] [%scone fun x y -> to_f32 (to_f16 x) - y]
      (each (fun x y -> half x -: y));
    (* The f16 numbers of h are in a buffer, since two others need them. *)
    run "a shared conversion" [%verified fun x y -> let h = to_f16 (x*y) in to_f32 h * to_f32 h - x]
      [%scone fun x y -> let h = to_f16 (x*y) in to_f32 h * to_f32 h - x]
      (each (fun x y -> let h = half (x *: y) in (h *: h) -: x));
    (* Values of both types take the buffers of each other. *)
    run "a chain of both types"
      [%verified fun x y -> let a = to_f32 (to_f16 (x+y)) in let b = a*a in let c = to_f32 (to_f16 (b-y)) in
        let d = to_f16 (c+a) in let e = to_f32 d * y in e - to_f32 (to_f16 e)]
      [%scone fun x y -> let a = to_f32 (to_f16 (x+y)) in let b = a*a in let c = to_f32 (to_f16 (b-y)) in
        let d = to_f16 (c+a) in let e = to_f32 d * y in e - to_f32 (to_f16 e)]
      (each (fun x y -> let a = half (x +: y) in let b = a *: a in let c = half (b -: y) in
        let e = half (c +: a) *: y in e -: half e));
    run "a converted literal" [%verified fun x y -> to_f32 (to_f16 0.1) * x + y] [%scone fun x y -> to_f32 (to_f16 0.1) * x + y]
      (each (fun x y -> (half (Int32.float_of_bits 0x3dcccccdl) *: x) +: y));
    (* A conversion to the type that the numbers have is no stage and no node. *)
    run "conversions to the same type" [%verified fun x y -> to_f32 x - to_f32 (to_f16 (to_f16 y))]
      [%scone fun x y -> to_f32 x - to_f32 (to_f16 (to_f16 y))] (each (fun x y -> x -: half y));
    let total = sum (each (fun x y -> half (x *: y))) in
    run "a sum of converted numbers" [%verified fun x y -> x + to_f32 (to_f16 (sum (to_f32 (to_f16 (x*y)))))]
      [%scone fun x y -> x + to_f32 (to_f16 (sum (to_f32 (to_f16 (x*y)))))]
      (each (fun x _ -> x +: half total))) [1;3;33;65;1023];
  (* f16 numbers in another order, repeated and along an axis. *)
  let m = Array.init 21 (fun i -> Float.ldexp (float_of_int (2049+14*i)) (i-12)) and v = [|1.;-3.;0.1|] in
  let at i j = half m.(i*3+j) in
  let inputs = [|"m",tensor_f32 ~shape:[|7;3|] m;"v",tensor_f32 ~shape:[|3|] v|] in
  let v = Array.map (fun x -> Int32.float_of_bits (Int32.bits_of_float x)) v in
  run "a converted transpose" [%verified fun m v -> to_f32 (transpose (to_f16 m)) * reshape ~shape:[|3;1|] v]
    [%scone fun m v -> to_f32 (transpose (to_f16 m)) * reshape ~shape:[|3;1|] v] inputs [|3;7|]
    (Array.init 21 (fun e -> at (e mod 7) (e/7) *: v.(e/7)));
  run "repeated f16 numbers" [%verified fun m v -> m - to_f32 (broadcast ~shape:[|7;3|] (to_f16 v))]
    [%scone fun m v -> m - to_f32 (broadcast ~shape:[|7;3|] (to_f16 v))] inputs [|7;3|]
    (Array.init 21 (fun e -> Int32.float_of_bits (Int32.bits_of_float m.(e)) -: half v.(e mod 3)));
  run "sums of rows of converted numbers" [%verified fun m v -> let _ = v in sum ~axis:1 (to_f32 (reshape ~shape:[|3;7|] (to_f16 m)))]
    [%scone fun m v -> let _ = v in sum ~axis:1 (to_f32 (reshape ~shape:[|3;7|] (to_f16 m)))] inputs [|3|]
    (Array.init 3 (fun i -> sum (Array.init 7 (fun j -> half m.(7*i+j)))));
  (* Products of f16 numbers. Their sums are f32 numbers until the end: the first row has the sums
     1, 1/3 and so on, and the partial sums of the second are too large for f16. *)
  let m = 5 and k = 3 and n = 7 in
  let tensors = [|
    "x",[|m;k|],(fun i -> [|2048.;1.;-2048.;65504.;65504.;-65504.;0x1p-24;0x1p-24;0x1p-24;1e-9;-0.;65520.|].(i mod 12));
    "w",[|k;n|],(fun i -> match i mod n with 0 -> 1. | 1 -> 1. /. 3. | 2 -> 0. | 3 -> 2. | 4 -> -1.0009765625 | _ -> Float.ldexp (float_of_int (2049+14*i)) (i-20));
    "u",[|n;m|],(fun i -> Float.ldexp (float_of_int (i*i mod 31 - 15)) (-i mod 5))|] in
  let inputs = Array.map (fun (name,shape,f) -> name,tensor_f32 ~shape (Array.init (count shape) f)) tensors in
  let [@warning "-8"] [|x;w;u|] = Array.map (fun (_,t) -> shape t,Array.map f32_half (bits t)) inputs in
  let ( @* ) = half_product floats.arithmetic and turn = transposed [|1;0|] in
  let first = x @* w in
  require (Int32.float_of_bits (snd first).(0) = 1. && Int32.float_of_bits (snd first).(n) = 65504. && (snd first).(n+3) = 0x7f800000l)
    "the reference rounds a partial sum";
  let run ?options name source definition (shape,expected) = run ?options name source definition inputs shape (Array.map Int32.float_of_bits expected) in
  run ~options "an f16 product" [%verified fun x w u -> let _ = u in to_f32 (matmul (to_f16 x) (to_f16 w))]
    [%scone fun x w u -> let _ = u in to_f32 (matmul (to_f16 x) (to_f16 w))] first;
  run "f16 products of transposed operands" [%verified fun x w u -> let _ = u in to_f32 (matmul (transpose (to_f16 w)) (to_f16 (transpose x)))]
    [%scone fun x w u -> let _ = u in to_f32 (matmul (transpose (to_f16 w)) (to_f16 (transpose x)))] (turn w @* turn x);
  (* An f16 product as an operand, and two products that read the same numbers, one of them turned. *)
  run "a product of f16 products" [%verified fun x w u -> let h = matmul (to_f16 x) (to_f16 w) in to_f32 (matmul (transpose h) (matmul h (to_f16 u)))]
    [%scone fun x w u -> let h = matmul (to_f16 x) (to_f16 w) in to_f32 (matmul (transpose h) (matmul h (to_f16 u)))] (turn first @* (first @* u));
  (* The same operands as f32 numbers in the same plan. *)
  run "products of both types" [%verified fun x w u -> let _ = u in let h = to_f32 (matmul (to_f16 x) (to_f16 w)) in h * h - matmul (to_f32 (to_f16 x)) w]
    [%scone fun x w u -> let _ = u in let h = to_f32 (matmul (to_f16 x) (to_f16 w)) in h * h - matmul (to_f32 (to_f16 x)) w]
    (let full = product_of floats.arithmetic x (shape (snd inputs.(1)),bits (snd inputs.(1))) in
     fst first,Array.map2 (fun h y -> minus (times h h) y) (snd first) (snd full));
  let empty = [|"x",tensor_f32 ~shape:[|2;0|] [||];"w",tensor_f32 ~shape:[|0;3|] [||]|] in
  let plan = V.compile_source ~checker F32 (Array.map (fun (name,x) -> name,shape x) empty)
    [%verified fun x w -> to_f32 (matmul (to_f16 x) (to_f16 w))] in
  require (bits (V.execute plan empty) = Array.make 6 0l) "an f16 product without terms differs";
  V.close plan;
  (* A conversion can be wrong in each part of the evidence. *)
  let signature = [|"x",[|3|];"y",[|3|]|] in
  let source = [%verified fun x y -> let h = to_f16 (x*y) in to_f32 h * to_f32 h - x] in
  let inputs = [|"x",tensor_f32 ~shape:[|3|] [|0.1;2049.;65520.|];"y",tensor_f32 ~shape:[|3|] [|1.;1.;1.|]|] in
  List.iter (fun (map,fuse) ->
    let plan = V.compile_source ~checker ~map ~reduce:map ~fuse ~reuse:false F32 signature source in
    replay_mutations plan ~exempt:(fun i changed ->
      let args = V.evidence plan in
      let stages = Stdlib.((List.length args - 5)/3) in
      (* Nodes 4 and 5 are the same conversion of h. *)
      i = 2 && String.ends_with ~suffix:",4:5:5,3:6:0" changed ||
      i >= 5 && Stdlib.(i < 5+stages) && match String.split_on_char ':' (List.nth args i),String.split_on_char ':' changed with
        | _::_::_::before::_,_::_::_::after::_ -> before <> after
        | _ -> false);
    let args = Array.of_list (V.evidence plan) in
    let found = ref 0 in
    Array.iteri (fun i original ->
      List.iter (fun (old,other) ->
        let changed = try replace_first original old other with Failure _ -> original in
        if changed <> original then begin
          incr found;
          args.(i) <- changed; replay ~what:(Printf.sprintf "%s for %s in argument %d" other old i) args false; args.(i) <- original
        end) ["f16","f32";"f16","i16";"(cast f16 (mul (var x) (var y)))","(mul (var x) (var y))";"(cast f32 (var h))","(var h)";
          ":2,",":1,";",27:",",14:";"convert f32","convert f16";"half*","float*";"half a","float a";"k_to_half(","half(";"float(","("])
      (Array.copy args);
    require (!found > 8) "no changes of the types";
    (* In a run, the buffer of h has 6 bytes of numbers, and all others 12. *)
    let _,record = V.execute_with_evidence plan inputs in
    V.close plan;
    let record = Array.of_list record in
    replay record true;
    let events = record.(1) in
    let trace what changed =
      require (changed <> events) ("no change: " ^ what);
      record.(1) <- changed; replay ~what:(what ^ ": " ^ changed) record false; record.(1) <- events in
    List.iter (fun changed -> if changed <> events && not (longer events changed) then trace "a number" changed) (mutations events);
    let blocks = List.filter_map (fun event -> match String.split_on_char ':' event with
      | ["m";slot;start;bytes;_] -> Some (slot,int_of_string start,int_of_string bytes)
      | _ -> None) (String.split_on_char ',' events) in
    let move slot start bytes = String.concat "," (List.map (fun event -> match String.split_on_char ':' event with
      | ["m";s;_;_;busy] when s = slot -> Printf.sprintf "m:%s:%d:%d:%s" s start bytes busy
      | _ -> event) (String.split_on_char ',' events)) in
    (* No buffer is used again in this plan, and each pair of them is live together at some time. *)
    let _,first,_ = List.hd blocks in
    List.iter (fun (slot,start,bytes) -> if start <> first then begin
      trace "the same memory" (move slot first bytes);
      trace "overlapping memory" (move slot Stdlib.(first+8) bytes);
      trace "a block of f16 numbers for f32" (move slot start 4)
    end) blocks) (if metal then V.[Host,true;GPU,true;GPU,false] else V.[Host,true;Host,false]);
  let signature_ = [|"x",[|2;3|];"w",[|3;2|]|] in
  let inputs_ = Array.map (fun (name,shape) -> name,tensor_f32 ~shape [|2048.;1.;-2048.;0.1;0.2;0.3|]) signature_ in
  let source = [%verified fun x w -> to_f32 (matmul (to_f16 x) (to_f16 w))] in
  List.iter (fun map ->
    let plan = V.compile_source ~checker ~map ~reduce:map F32 signature_ source in
    let _,record = V.execute_with_evidence plan inputs_ in
    replay (Array.of_list record) true;
    replay_mutations plan ~exempt:(fun i changed ->
      let args = V.evidence plan in
      let stages = Stdlib.((List.length args - 5)/3) in
      i >= 5 && Stdlib.(i < 5+stages) && match String.split_on_char ':' (List.nth args i),String.split_on_char ':' changed with
        | _::_::_::before::_,_::_::_::after::_ -> before <> after
        | _ -> false);
    let args = Array.of_list (V.evidence plan) in
    V.close plan;
    let found = ref 0 in
    Array.iteri (fun i original -> List.iter (fun (old,other) ->
      let changed = try replace_first original old other with Failure _ -> original in
      if changed <> original then begin
        incr found;
        args.(i) <- changed; replay ~what:(Printf.sprintf "%s for %s in argument %d" other old i) args false; args.(i) <- original
      end) [":2,27:4",",27:4";"(cast f16 (var x))","(var x)";"(cast f32 (matmul (cast f16 (var x)) (cast f16 (var w))))","(matmul (var x) (var w))";
        "(convert f16 (add total0","(add (convert f16 total0)";"k_to_half((v0 +","(k_to_half(v0) +";"float v0","half v0";"half v0","float v0";
        "host f16 4 sum","host f32 4 sum";"(mul (convert f32","(mul (convert f16";"float(a0","(a0"]) (Array.copy args);
    require (!found > (if map = V.GPU then 8 else 4)) "no changes of the product") (if metal then V.[Host;GPU] else V.[Host]);
  (* What the types do not allow, and texts that are not those of the graph. *)
  let compile text definition = V.close (V.compile_source ~checker F32 signature (V.source text definition)) in
  let honest = [%scone fun x y -> to_f32 (to_f16 x) + y] in
  compile "(program (x y) (add (cast f32 (cast f16 (var x))) (var y)))" honest;
  List.iter (fun text -> reject text (fun () -> compile text honest)) [
    "(program (x y) (add (var x) (var y)))";
    "(program (x y) (add (cast f16 (var x)) (var y)))";
    "(program (x y) (add (cast f32 (var x)) (var y)))";
    "(program (x y) (add (cast f32 (cast f16 (var y))) (var x)))";
    "(program (x y) (add (cast i32 (cast f16 (var x))) (var y)))";
    "(program (x y) (add (cast f32 (cast f16 (cast f32 (cast f16 (var x))))) (var y)))"];
  reject "a missing conversion" (fun () ->
    compile "(program (x y) (add (cast f32 (cast f16 (var x))) (var y)))" [%scone fun x y -> x + y]);
  reject "an f16 sum" (fun () ->
    V.close (V.compile_source ~checker F32 signature [%verified fun x y -> to_f32 (to_f16 x + to_f16 y)]));
  (* OCaml has no type for some of these. The definition in Lean has no graph for any of them. *)
  let graph ?(inputs="3,3") text = defined_graph ("(program (x y) " ^ text ^ ")") ("f32;" ^ inputs) in
  let product = graph ~inputs:"3x3,3x3" in
  require (product "(cast f32 (matmul (cast f16 (var x)) (cast f16 (var y))))" <> None) "no graph of an f16 product";
  List.iter (fun text -> require (product text = None) ("a graph of " ^ text)) [
    "(cast f32 (matmul (cast f16 (var x)) (var y)))";
    "(matmul (var x) (cast f16 (var y)))"; "(cast f32 (add (matmul (cast f16 (var x)) (cast f16 (var y))) (cast f16 (var y))))"];
  require (graph "(add (cast f32 (cast f16 (var x))) (var y))" <> None) "no graph of a program with conversions";
  List.iter (fun text -> require (graph text = None) ("a graph of " ^ text)) [
    "(add (var x) (cast f16 (var y)))"; "(cast f32 (add (cast f16 (var x)) (cast f16 (var y))))";
    "(sum (cast f16 (var x)))"]

(* Without names all parts run. They are independent, so that a script can run
   them at the same time. *)
let () =
  if Array.mem "--require-metal" Sys.argv then require metal "Metal unavailable";
  let parts = ["sizes",sizes; "programs-1",programs 0; "programs-2",programs 1;
    "random",(fun () -> random_programs words 160);
    "generated",generated; "gradients",(fun () -> gradient_programs (); rounding_points (); gradient_graphs ());
    "results",several_results; "states",(fun () -> states (); stale_states (); failed_steps (); interrupted ());
    "floats",(fun () -> f32_programs (); random_programs floats 120); "f32-sums",f32_sums;
    "sources",(fun () -> sources (); names ()); "layer",(fun () -> layer (); network ()); "tiles",(fun () -> if metal then tiles ());
    "casts",casts; "conversions",conversions;
    "placements",placements;
    "overlaps",overlaps; "automatic",automatic;
    "evidence",(fun () -> evidence (); if metal then grids (); repeated_runs (); parallel_runs (); rejections ())] in
  if Array.mem "--parts" Sys.argv then (List.iter (fun (name,_) -> print_endline name) parts; exit 0);
  let named = List.filter (fun (name,_) -> Array.mem name Sys.argv) parts in
  let chosen = if named = [] then parts else named in
  List.iter (fun (_,run) -> run ()) chosen;
  Printf.printf "Verified graphs (%s), %d device placements passed\n"
    (String.concat ", " (List.map fst chosen)) (List.length configs)
