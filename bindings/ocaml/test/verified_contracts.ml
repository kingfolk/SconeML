open Scone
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

(* Runs all placements and all ways to share stages and buffers. *)
let check ?(configs=configs) ?(options=options) ?source name program inputs expected_shape expected =
  List.iter (fun (map,reduce) ->
    List.iter (fun (fuse,reuse) ->
      let plan = match source with
        | None -> V.compile ~checker ~map ~reduce ~fuse ~reuse program
        | Some source ->
          V.compile_source ~checker ~map ~reduce ~fuse ~reuse (Array.map (fun (n,x) -> n,shape x) inputs) source in
      Fun.protect ~finally:(fun () -> V.close plan) (fun () ->
        let result = V.execute plan inputs in
        require (bits result = expected && shape result = expected_shape)
          (name ^ " differs: " ^ String.concat " " (V.evidence plan)))) options) configs

(* Twelve inputs do not fit into one stage. *)
let wide_program () =
  let names = Array.init 12 (Printf.sprintf "a%d") in
  let b = create I32 (Array.map (fun name -> name,[|33|]) names) in
  let total = List.fold_left (fun total i -> add total (input b i)) (input b 0) (List.init 11 succ) in
  let p = finish total in
  close_builder b;
  check "twelve inputs" p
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
    check name p inputs (shape oracle) (bits oracle);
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
     "unused work", [%scone fun x y s -> let _unused = sum (x*y) in x-s]];
  if half = 0 then wide_program ()

(* Random programs with sharing. Their values are computed beside the graph, not
   by a backend. Half of them come with a syntax tree, where each node has a name. *)
type made = Word of int32 | Total of int | Pair of (int * int * int)
let random_programs count =
  let state = Random.State.make [|64|] in
  let int = Random.State.int state in
  let word () = match int 4 with
    | 0 -> Int32.of_int (int 7 - 3)
    | 1 -> Int32.min_int
    | _ -> Random.State.bits32 state in
  let operations = [|"add",add,Int32.add;"sub",sub,Int32.sub;"mul",mul,Int32.mul|] in
  for index = 1 to count do
    let n = [|0;1;2;31;32;33;64;65|].(int 8) in
    let shapes = Array.init (1 + int 4) (fun i -> if i = 0 || int 3 > 0 then Some n else None) in
    let extent = Option.value ~default:1 and dims = function None -> [||] | Some n -> [|n|] in
    let name i = Printf.sprintf "v%d" i in
    let data = Array.map (fun shape -> Array.init (extent shape) (fun _ -> word ())) shapes in
    let pool = ref (Array.map2 (fun shape x -> shape,x) shapes data) and made = ref [] in
    let append node shape values =
      made := node :: !made; pool := Array.append !pool [|shape,values|] in
    for _ = 1 to 1 + int 14 do
      let a = int (Array.length !pool) in
      match int 8,!pool.(a) with
      | 0,_ -> let k = word () in append (Word k) None [|k|]
      | (1 | 2),(Some _,x) -> append (Total a) None [|Array.fold_left Int32.add 0l x|]
      | op,(sa,x) ->
        let b = int (Array.length !pool) in
        let sb,y = !pool.(b) and op = op mod 3 in
        let _,_,f = operations.(op) and shape = if sa = None then sb else sa in
        let at x s i = x.(if s = None then 0 else i) in
        append (Pair (op,a,b)) shape (Array.init (extent shape) (fun i -> f (at x sa i) (at y sb i)))
    done;
    let made = List.rev !made and shape,expected = !pool.(Array.length !pool - 1) in
    let define builder =
      let nodes = List.fold_left (fun nodes node -> Array.append nodes [|match node with
        | Word k -> i32 builder k
        | Total a -> sum nodes.(a)
        | Pair (op,a,b) -> let _,f,_ = operations.(op) in f nodes.(a) nodes.(b)|])
        (Array.mapi (fun i _ -> input builder i) shapes) made in
      nodes.(Array.length nodes - 1) in
    let names = Array.mapi (fun i _ -> name i) shapes in
    let _,text = List.fold_left (fun (i,text) node ->
      i+1,fun rest -> text (Printf.sprintf "(let ((%s %s)) %s)" (name i) (match node with
        | Word k -> Printf.sprintf "(int %ld)" k
        | Total a -> Printf.sprintf "(sum (var %s))" (name a)
        | Pair (op,a,b) -> let op,_,_ = operations.(op) in
          Printf.sprintf "(%s (var %s) (var %s))" op (name a) (name b)) rest))
      (Array.length shapes,Fun.id) made in
    let last = name (Array.length !pool - 1) in
    let text = Printf.sprintf "(program (%s) %s)" (String.concat " " (Array.to_list names))
      (text (Printf.sprintf "(var %s)" last)) in
    let definition = Kernel.make names define in
    let p = Kernel.compile I32 (Array.mapi (fun i shape -> name i,dims shape) shapes) definition in
    let source = if index mod 2 = 0 then Some (V.source text definition) else None in
    let configs = if metal && index mod 8 = 0 then [List.nth configs (index/8 mod 4)] else V.[Host,Host] in
    check ~configs ~options:[List.nth options (index mod 4)] ?source (Printf.sprintf "random program %d" index)
      p (Array.mapi (fun i shape -> name i,tensor_i32 ~shape:(dims shape) data.(i)) shapes)
      (dims shape) expected;
    close_program p
  done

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
    "long literals", [%verified fun x y s -> x*1_000l + y*(-2147483648) - s],
      each (fun x y -> x*1000l + y*Int32.min_int - s)] in
  List.iter (fun (name,source,expected) ->
    let configs = if metal then V.[Host,Host;GPU,Host] else V.[Host,Host] in
    List.iter (fun (map,reduce) ->
      let plan = V.compile_source ~checker ~map ~reduce signature source in
      Fun.protect ~finally:(fun () -> V.close plan) (fun () ->
        require (bits (V.execute plan inputs) = expected) (name ^ " differs"))) configs) accepted;
  (* The text must be that of the graph, whichever of them is wrong. *)
  let honest = [%scone fun x y s -> let d = x-y in d*d + s] in
  let compile text = V.close (V.compile_source ~checker signature (V.source text honest)) in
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
    V.close (V.compile_source ~checker signature (V.source text (Kernel.make [|"y";"x";"s"|]
      (fun b -> let d = sub (input b 0) (input b 1) in add (mul d d) (input b 2))))));
  let plan = V.compile_source ~checker signature [%verified fun x y s -> x*3 - (y+21)*s] in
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
      check ~options:(if n = 33 then options else [true,true]) (Printf.sprintf "%d elements" n)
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
     "a minimum", [%scone fun x y -> let _ = y in min x 3];
     "a vector of length one as a scalar", [%scone fun x y -> x*y];
     "a sum that keeps its axis", [%scone fun x y -> let _ = y in sum ~keep:true x];
     "a view", [%scone fun x y -> let _ = y in reshape ~shape:[|5;1|] x]];
  let p = Kernel.compile I32 [|"x",[|2;2|]|] [%scone fun x -> x+1] in
  reject "a matrix" (fun () -> V.compile ~checker p);
  close_program p;
  let p = Kernel.compile I32 [|"x",[|5|]|] [%scone fun x -> x * (-7) + (-3)] in
  (* A compile-time verdict alone cannot authorize a returned tensor. *)
  let old = Filename.temp_file "scone-compile-only" ".sh" in
  Fun.protect ~finally:(fun () -> Sys.remove old) (fun () ->
    Out_channel.with_open_text old (fun out ->
      output_string out "#!/bin/sh\necho 'scone5 accepted'\n");
    Unix.chmod old 0o700;
    let c = V.compile ~checker:old p in
    Fun.protect ~finally:(fun () -> V.close c) (fun () ->
      reject "a run without a verdict" (fun () -> V.run c (vector (Array.make 5 0l)))));
  reject "a checker that says nothing" (fun () -> V.compile ~checker:"/usr/bin/true" p);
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

(* Without names all parts run. They are independent, so that a script can run
   them at the same time. *)
let () =
  if Array.mem "--require-metal" Sys.argv then require metal "Metal unavailable";
  let parts = ["sizes",sizes; "programs-1",programs 0; "programs-2",programs 1; "random",(fun () -> random_programs 160);
    "sources",sources;
    "evidence",(fun () -> evidence (); if metal then grids (); repeated_runs (); rejections ())] in
  let named = List.filter (fun (name,_) -> Array.mem name Sys.argv) parts in
  let chosen = if named = [] then parts else named in
  List.iter (fun (_,run) -> run ()) chosen;
  Printf.printf "Verified i32 graphs (%s), %d device placements passed\n"
    (String.concat ", " (List.map fst chosen)) (List.length configs)
