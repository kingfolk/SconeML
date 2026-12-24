(* The Transformer example against plain OCaml loops in double precision that
   read the whole text for each token, on every backend. *)
open Scone
open Transformer
let require b message = if not b then failwith message
let strict = Array.exists ((=) "--require-metal") Sys.argv

type matrix = float array array
let matrix t : matrix =
  let values = values_f32 t and shape = shape t in
  Array.init shape.(0) (fun i -> Array.sub values (i * shape.(1)) shape.(1))
let ( *@ ) (a : matrix) (b : matrix) : matrix =
  Array.map (fun row -> Array.init (Array.length b.(0)) (fun j ->
    let total = ref 0. in
    Array.iteri (fun k x -> total := !total +. x *. b.(k).(j)) row; !total)) a
let ( +@ ) : matrix -> matrix -> matrix = Array.map2 (Array.map2 ( +. ))
let normalized gain = Array.map (fun row ->
  let n = float (Array.length row) in
  let mean = Array.fold_left ( +. ) 0. row /. n in
  let variance = Array.fold_left (fun t x -> t +. (x -. mean) ** 2.) 0. row /. n in
  Array.mapi (fun i x -> (x -. mean) /. sqrt (variance +. 1e-5) *. gain.(i)) row)
let gelu x = 0.5 *. x *. (1. +. tanh (0.7978845608 *. (x +. 0.044715 *. x *. x *. x)))
let attention heads w x =
  let q = x *@ matrix w.query and k = x *@ matrix w.key and v = x *@ matrix w.value in
  let width = Array.length x.(0) in
  let size = width / heads in
  Array.mapi (fun i _ ->
    let row = Array.make width 0. in
    for head = 0 to heads - 1 do
      let at = head * size in
      let weights = Array.init (i+1) (fun j ->
        let score = ref 0. in
        for d = at to at + size - 1 do score := !score +. q.(i).(d) *. k.(j).(d) done;
        exp (!score /. sqrt (float size))) in
      let total = Array.fold_left ( +. ) 0. weights in
      Array.iteri (fun j weight ->
        for d = at to at + size - 1 do row.(d) <- row.(d) +. weight /. total *. v.(j).(d) done) weights
    done;
    row) x *@ matrix w.output
let reference config (w : f32 tensor model) text =
  let tokens = matrix w.tokens and positions = matrix w.positions in
  let x = Array.mapi (fun i token -> Array.map2 ( +. ) tokens.(token) positions.(i)) text in
  let x = List.fold_left (fun x l ->
    let x = x +@ attention config.heads l (normalized (values_f32 l.attention_gain) x) in
    let hidden = normalized (values_f32 l.feed_forward_gain) x *@ matrix l.up in
    x +@ (Array.map (Array.map gelu) hidden *@ matrix l.down)) x w.layers in
  let last = (normalized (values_f32 w.gain) x).(Array.length x - 1) in
  Array.map (fun token -> Array.fold_left ( +. ) 0. (Array.map2 ( *. ) token last)) tokens
let greatest scores =
  let best = ref 0 in
  Array.iteri (fun i x -> if x > scores.(!best) then best := i) scores; !best

let () =
  let config = { vocabulary = 29; capacity = 24; width = 24; heads = 3; depth = 2 } in
  let weights = random config 3 in
  let prompt = [|5;17;2;28;0;11;7|] and count = 12 and cpu_count = 4 in
  let close message (scores : float array) text =
    Array.iteri (fun i expected ->
      if Float.abs (scores.(i) -. expected) > 2e-5 then
        failwith (Printf.sprintf "%s: score %d is %g, not %g" message i scores.(i) expected))
      (reference config weights text) in
  let rec extend text = function
    | 0 -> text
    | n -> extend (Array.append text [|greatest (reference config weights text)|]) (n-1) in
  let expected = extend prompt count in
  require (List.length (List.sort_uniq compare (Array.to_list expected)) > 8) "the text is not trivial";
  (* The states of the CPU, which compiles each program call. *)
  let weights_of = bind (list (signature config)) (list weights) in
  let first = prefill config ~count:(Array.length prompt) and next = step config in
  let prompt_tensor = tensor_f32 ~shape:[|Array.length prompt|] (Array.map float prompt) in
  let states = ref [execute_all first (Array.append [|"text",prompt_tensor|] weights_of)] in
  for _ = 2 to cpu_count do
    let state = bind (state_signature config) (Array.to_list (List.hd !states)) in
    states := execute_all next (Array.append state weights_of) :: !states
  done;
  let states = Array.of_list (List.rev !states) in
  Array.iteri (fun i state ->
    let length = Array.length prompt + i in
    require (values_f32 state.(0) = [|float length|]) "position";
    let text = Array.map int_of_float (values_f32 state.(1)) in
    require (Array.sub text 0 (length+1) = Array.sub expected 0 (length+1)) "CPU text";
    close "CPU" (values_f32 state.(2)) (Array.sub expected 0 length)) states;
  let available = metal_available () in
  require (not strict || available) "real Metal required";
  if available then begin
    let last = Array.map bits states.(cpu_count-1) in
    List.iter (fun (backend,kernel) ->
      let model = load ~backend ~kernel config weights in
      List.iter (fun count ->
        let state = generate model ~count prompt in
        let length = Array.length prompt + count in
        require (text state ~length = Array.sub expected 0 length) "Metal text";
        close "Metal" (values_f32 (Device.to_tensor state.(2))) (Array.sub expected 0 (length-1));
        if count = cpu_count && kernel <> Fast then
          require (Array.map (fun t -> bits (Device.to_tensor t)) state = last) "Metal and CPU states differ")
        [count;cpu_count;1]) [Resident,Auto;Optimized,Auto;Optimized,Tiled16;Optimized,Fast];
    let program = step config in
    List.iter (fun backend ->
      let state = bind (state_signature config) (Array.to_list states.(2)) in
      require (Array.map bits (execute_all ~backend program (Array.append state weights_of)) = Array.map bits states.(3))
        "one step differs") [Metal;Resident;Optimized];
    close_program program
  end;
  close_program first; close_program next;
  print_endline (if available then "Transformer: generation equals plain loops, same states on CPU and Metal"
    else "Transformer: generation equals plain loops on CPU; SKIP real Metal")
