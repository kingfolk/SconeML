(* GPT-2: learned positions, normalization before attention and feed-forward
   layers, one matrix for queries, keys and values, and token vectors that also
   give the scores. *)
open Scone
module Json = Safetensors.Json

type config = { vocabulary : int; positions : int; width : int; heads : int; depth : int }
type 'a linear = { weight : 'a; bias : 'a }
type 'a layer = {
  attention_norm : 'a linear; attention : 'a linear; output : 'a linear;
  feed_forward_norm : 'a linear; up : 'a linear; down : 'a linear }
type 'a weights = { tokens : 'a; places : 'a; layers : 'a layer list; norm : 'a linear }

let map f { tokens; places; layers; norm } =
  let linear { weight; bias } = let weight = f weight in { weight; bias = f bias } in
  let tokens = f tokens in
  let places = f places in
  let layers = List.map (fun l ->
    let attention_norm = linear l.attention_norm in
    let attention = linear l.attention in
    let output = linear l.output in
    let feed_forward_norm = linear l.feed_forward_norm in
    let up = linear l.up in
    { attention_norm; attention; output; feed_forward_norm; up; down = linear l.down }) layers in
  { tokens; places; layers; norm = linear norm }
let list weights =
  let all = ref [] in
  ignore (map (fun x -> all := x :: !all) weights);
  List.rev !all

let signature { vocabulary; positions; width; depth; _ } =
  let norm name = { weight = name ^ ".weight",[|width|]; bias = name ^ ".bias",[|width|] } in
  let linear name from into = { weight = name ^ ".weight",[|from;into|]; bias = name ^ ".bias",[|into|] } in
  let layer i =
    let name part = Printf.sprintf "h.%d.%s" i part in
    { attention_norm = norm (name "ln_1");
      attention = linear (name "attn.c_attn") width (3*width);
      output = linear (name "attn.c_proj") width width;
      feed_forward_norm = norm (name "ln_2");
      up = linear (name "mlp.c_fc") width (4*width);
      down = linear (name "mlp.c_proj") (4*width) width } in
  { tokens = "wte.weight",[|vocabulary;width|]; places = "wpe.weight",[|positions;width|];
    layers = List.init depth layer; norm = norm "ln_f" }

let config_of_json text =
  let json = try Json.parse text with Json.Malformed message -> failwith message in
  let natural name = match Json.member name json with
    | Some (Json.Int n) when n > 0 -> n
    | _ -> failwith (Printf.sprintf "config.json has no natural number %s" name) in
  let only name expected = match Json.member name json with
    | None -> ()
    | Some value -> if not (List.mem value expected) then failwith ("unsupported " ^ name ^ " in config.json") in
  only "model_type" [Json.String "gpt2"];
  only "activation_function" [Json.String "gelu_new"];
  only "layer_norm_epsilon" [Json.Float 1e-5];
  let width = natural "n_embd" and heads = natural "n_head" in
  if width mod heads <> 0 then failwith "n_embd is no multiple of n_head";
  { vocabulary = natural "vocab_size"; positions = natural "n_positions"; width; heads;
    depth = natural "n_layer" }

let read_weights config file =
  (* Some files name the network that holds these tensors. *)
  let prefix = if Safetensors.mem file "transformer.wte.weight" then "transformer." else "" in
  map (fun (name,shape) ->
    match Safetensors.any_tensor file (prefix ^ name) with
    | t when Scone.shape t = shape -> t
    | _ -> failwith (Printf.sprintf "tensor %s has another shape than the config says" name)
    | exception Not_found -> failwith ("the file has no tensor " ^ name)) (signature config)

(* {1 The network}
   Computed in f32; weights of another type are cast where they are read. *)

let%tensor normalize ~norm x =
  let%comptime width = dim x (-1) in
  let centered = x - sum ~axis:(-1) ~keep:true x / [%comptime width] in
  let variance = sum ~axis:(-1) ~keep:true (centered * centered) / [%comptime width] in
  centered / sqrt (variance + 1e-5) * to_f32 norm.weight + to_f32 norm.bias

let%tensor linear ~w x = matmul x (to_f32 w.weight) + to_f32 w.bias

(* Queries, keys or values out of all three, for each head. *)
let third ~heads ~index all =
  let width = dim all (-1) / 3 in
  Transformer.split ~heads (slice ~axis:(-1) ~start:(index*width) ~stop:((index+1)*width) all)

(* Row i of x, at places.(i), attends to the cached places up to its own. *)
let%tensor attention ~heads ~w ~remember places x =
  let all = linear ~w:w.attention x in
  let keys,values = remember (third ~heads ~index:1 all) (third ~heads ~index:2 all) in
  let query = third ~heads ~index:0 all in
  let scores = matmul query (Transformer.exchange ~axes:(-2,-1) keys) / sqrt [%comptime dim keys (-1)] in
  let visible = range (dim keys (-2)) <= reshape ~shape:[|-1;1|] places in
  let seen = matmul (Transformer.softmax (if visible then scores else -1e9)) values in
  linear ~w:w.output (Transformer.join seen),keys,values

let layer ~heads ~w ~remember places x =
  let seen,keys,values = attention ~heads ~w ~remember places (normalize ~norm:w.attention_norm x) in
  let x = add x seen in
  add x (linear ~w:w.down (Transformer.gelu (linear ~w:w.up (normalize ~norm:w.feed_forward_norm x)))),
  [keys;values]

let%tensor scores_of_last ~w x =
  let last = slice ~axis:0 ~start:(-1) x in
  reshape ~shape:[|-1|] (matmul (normalize ~norm:w.norm last) (transpose (to_f32 w.tokens)))

(* The scores after the last token, and the keys and values of every layer.
   [places] has type f32. *)
let network config w ~remember tokens places =
  let rows table indices = to_f32 (gather ~axis:0 table indices) in
  let x = ref (add (rows w.tokens tokens) (rows w.places places)) in
  let caches = List.mapi (fun i w ->
    let y,cache = layer ~heads:config.heads ~w ~remember:(remember i) places !x in
    x := y;
    cache) w.layers in
  scores_of_last ~w !x,List.concat caches

(* {1 Programs}
   The state holds the position of the newest token, all tokens, the scores that
   selected the newest one, and the keys and values of each layer. *)

let state_signature { vocabulary; width; heads; depth; _ } ~capacity =
  let cache i name = Printf.sprintf "%s%d" name i,Dtype F32,[|heads;capacity;width/heads|] in
  ["position",Dtype I32,[|1|];"text",Dtype I32,[|capacity|];"scores",Dtype F32,[|vocabulary|]]
  @ List.concat (List.init depth (fun i -> [cache i "keys";cache i "values"]))
let state_names config = List.map (fun (name,_,_) -> name) (state_signature config ~capacity:1)

(* Input names have no dots. *)
let input_name = String.map (function '.' -> '_' | c -> c)
let program config types inputs build =
  let weights = List.map2 (fun (name,shape) dtype -> input_name name,dtype,shape)
    (list (signature config)) (list types) in
  let builder = create_mixed F32 (Array.of_list (inputs @ weights)) in
  Fun.protect ~finally:(fun () -> close_builder builder) (fun () ->
    let next = ref (-1) in
    let input (Dtype dtype) = incr next; any (input_as dtype builder !next) in
    let inputs = List.map (fun (_,dtype,_) -> input dtype) inputs in
    let position,text,scores,caches = build builder (map input types) inputs in
    finish_any (Array.of_list (any position :: any text :: any scores :: List.map any caches)))

(* Reads the first tokens at once. *)
let first config types ~capacity ~count =
  program config types ["text",Dtype I32,[|count|]] (fun builder w inputs ->
    let text = typed I32 (List.hd inputs) in
    let pad = Transformer.pad ~axis:1 ~count:capacity in
    let scores,caches =
      network config w ~remember:(fun _ keys values -> pad keys,pad values) text (range builder count) in
    let position = reshape ~shape:[|1|] (f32 builder (float count)) in
    let text = to_f32 (Transformer.pad ~axis:0 ~count:capacity text) in
    to_i32 position,to_i32 (Transformer.store_token text position (Transformer.argmax scores)),scores,caches)

(* Reads the newest token and chooses one. *)
let following config types ~capacity =
  program config types (state_signature config ~capacity) (fun _ w inputs ->
    match inputs with
    | position :: text :: _ :: caches ->
      let caches = Array.of_list (List.map (typed F32) caches) in
      let position = typed I32 position and text = typed I32 text in
      let place = to_f32 position in
      let remember i keys values =
        Transformer.store caches.(2*i) place keys,Transformer.store caches.(2*i+1) place values in
      let scores,caches = network config w ~remember (gather ~axis:0 text position) place in
      let position = add position (i32 (Kernel.builder position) 1l) in
      let chosen = to_i32 (Transformer.argmax scores) in
      position,select (equal (range (Kernel.builder position) capacity) position) chosen text,scores,caches
    | _ -> assert false)
let types weights = map Scone.dtype weights
let first_program config weights ~capacity ~count = first config (types weights) ~capacity ~count
let next_program config weights ~capacity = following config (types weights) ~capacity

(* {1 Generation} *)

type t = { config : config; capacity : int; weights : (string * any Device.t) array;
  following : any Session.t; first : int -> any Session.t; close : unit -> unit }
type state = { count : int; tensors : any Device.t array; spare : any Device.t array option }

let load ?(backend=Optimized) ?(kernel=Auto) ?(half=false) ?capacity config weights =
  let capacity = Option.value capacity ~default:config.positions in
  if capacity < 2 || capacity > config.positions then invalid_arg "capacity is outside the positions";
  let compile program =
    Fun.protect ~finally:(fun () -> close_program program) (fun () -> Session.create ~backend ~kernel program) in
  let rounding = Hashtbl.create 8 in
  let move tensor =
    let tensor' = Device.of_tensor tensor in
    if not half || Scone.dtype tensor <> Dtype F32 then tensor'
    else begin
      let shape = shape tensor in
      let session = match Hashtbl.find_opt rounding shape with
        | Some session -> session
        | None ->
          let session = compile (Kernel.compile_any F32 [|"x",shape|] [%scone fun (x : f32) -> to_f16 x]) in
          Hashtbl.add rounding shape session; session in
      let result = Session.launch session [|"x",tensor'|] in
      (* Its memory serves the next tensor. *)
      Device.close tensor'; result
    end in
  let tensors = map move weights in
  Hashtbl.iter (fun _ session -> Session.close session) rounding;
  let types = if half then map (fun _ -> Dtype F16) weights else types weights in
  let sessions = Hashtbl.create 4 in
  let following = compile (following config types ~capacity) in
  { config; capacity; following;
    weights = Array.of_list (List.map2 (fun (name,_) t -> input_name name,t)
      (list (signature config)) (list tensors));
    first = (fun count -> match Hashtbl.find_opt sessions count with
      | Some session -> session
      | None ->
        let session = compile (first config types ~capacity ~count) in
        Hashtbl.add sessions count session; session);
    close = (fun () ->
      Session.close following;
      Hashtbl.iter (fun _ session -> Session.close session) sessions;
      ignore (map Device.close tensors)) }
let read path = In_channel.with_open_bin path In_channel.input_all
let load_directory ?backend ?kernel ?half ?capacity directory =
  let config = config_of_json (read (Filename.concat directory "config.json")) in
  let file = Safetensors.read (Filename.concat directory "model.safetensors") in
  load ?backend ?kernel ?half ?capacity config (read_weights config file)
let config (t : t) = t.config
let close (t : t) = t.close ()

let start (t : t) text =
  let count = Array.length text in
  if count = 0 || count >= t.capacity then invalid_arg "the text does not fit the capacity";
  if Array.exists (fun token -> token < 0 || token >= t.config.vocabulary) text then
    invalid_arg "unknown token";
  let input = Device.any (Device.of_tensor (tensor_i32 ~shape:[|count|] (Array.map Int32.of_int text))) in
  { count = count+1; spare = None;
    tensors = Session.launch_all (t.first count) (Array.append [|"text",input|] t.weights) }
let inputs (t : t) state =
  if state.count >= t.capacity then invalid_arg "the text reached the capacity";
  let state = Array.of_list (List.map2 (fun name tensor -> name,tensor)
    (state_names t.config) (Array.to_list state.tensors)) in
  Array.append state t.weights
let next t state =
  { count = state.count+1; spare = Some state.tensors;
    tensors = Session.launch_all ?into:state.spare t.following (inputs t state) }
let profile ?runs t state = Session.profile ?runs t.following (inputs t state)
let tokens state =
  Array.sub (Array.map Int32.to_int (bits (Device.to_tensor state.tensors.(1)))) 0 state.count
let scores state = values_f32 (Device.to_tensor (Device.typed F32 state.tensors.(2)))
let generate t ~count text =
  if count < 1 then invalid_arg "count must be positive";
  let rec run state = function 0 -> state | n -> run (next t state) (n-1) in
  tokens (run (start t text) (count-1))
