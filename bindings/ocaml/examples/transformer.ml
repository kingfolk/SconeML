(* A small decoder-only Transformer: learned positions, attention
   and feed-forward layers after normalization, and a cache of earlier keys and
   values. Greedy generation stays on the device until the text is complete. *)
open Scone

type config = { vocabulary : int; capacity : int; width : int; heads : int; depth : int }

(* The tensors of a model: their names and shapes, expressions or values. *)
type 'a layer = {
  attention_gain : 'a; query : 'a; key : 'a; value : 'a; output : 'a;
  feed_forward_gain : 'a; up : 'a; down : 'a }
type 'a model = { tokens : 'a; positions : 'a; layers : 'a layer list; gain : 'a }

let map f { tokens; positions; layers; gain } =
  let tokens = f tokens in
  let positions = f positions in
  let layers = List.map (fun l ->
    let attention_gain = f l.attention_gain in
    let query = f l.query in
    let key = f l.key in
    let value = f l.value in
    let output = f l.output in
    let feed_forward_gain = f l.feed_forward_gain in
    let up = f l.up in
    let down = f l.down in
    { attention_gain; query; key; value; output; feed_forward_gain; up; down }) layers in
  { tokens; positions; layers; gain = f gain }

let signature { vocabulary; capacity; width; depth; _ } =
  let layer i =
    let square name = Printf.sprintf "%s%d" name i,[|width;width|] in
    let gain name = Printf.sprintf "%s%d" name i,[|width|] in
    { attention_gain = gain "attention_gain"; query = square "query"; key = square "key";
      value = square "value"; output = square "output"; feed_forward_gain = gain "feed_forward_gain";
      up = Printf.sprintf "up%d" i,[|width;4*width|]; down = Printf.sprintf "down%d" i,[|4*width;width|] } in
  { tokens = "tokens",[|vocabulary;width|]; positions = "positions",[|capacity;width|];
    layers = List.init depth layer; gain = "gain",[|width|] }

let list model =
  let all = ref [] in
  ignore (map (fun x -> all := x :: !all) model);
  List.rev !all

(* {1 The network}
   Tokens, and so all rows computed from them, may have a leading batch axis. *)

let%tensor normalize gain x =
  let%comptime width = dim x (-1) in
  let centered = x - sum ~axis:(-1) ~keep:true x / [%comptime width] in
  let variance = sum ~axis:(-1) ~keep:true (centered * centered) / [%comptime width] in
  centered / sqrt (variance + 1e-5) * gain

let%tensor softmax x =
  let weights = exp (x - max ~axis:(-1) ~keep:true x) in
  weights / sum ~axis:(-1) ~keep:true weights

let%tensor gelu x =
  0.5 * x * (1 + tanh (0.7978845608 * (x + 0.044715 * x * x * x)))

(* Exchanges two axes, which count from the last one. *)
let%tensor exchange ~axes:(i,j) x =
  let%comptime order = Array.init (Array.length (dims x)) (fun k -> k - Array.length (dims x)) in
  transpose ~axes:(Array.map (fun k -> if k = i then j else if k = j then i else k) order) x

(* From [count; width] to [heads; count; width / heads], and back. *)
let%tensor split ~heads x =
  let%comptime rows = Array.sub (dims x) 0 (Array.length (dims x) - 1) in
  exchange ~axes:(-3,-2) (reshape ~shape:(Array.append rows [|heads;-1|]) x)
let%tensor join x =
  let x = exchange ~axes:(-3,-2) x in
  reshape ~shape:(Array.append (Array.sub (dims x) 0 (Array.length (dims x) - 2)) [|-1|]) x

(* Row i of x, at positions.(i), attends to the cached positions up to its own. *)
let%tensor attention ~w positions (keys,values) x =
  let query = split ~heads:(dim keys (-3)) (matmul x w.query) in
  let scores = matmul query (exchange ~axes:(-2,-1) keys) / sqrt [%comptime dim keys (-1)] in
  let visible = range (dim keys (-2)) <= reshape ~shape:[|-1;1|] positions in
  matmul (join (matmul (softmax (if visible then scores else -1e9)) values)) w.output

(* [remember] adds the keys and values of x to the cache of this layer. *)
let%tensor layer ~heads ~w ~remember positions x =
  let normal = normalize w.attention_gain x in
  let cache = remember (split ~heads (matmul normal w.key),split ~heads (matmul normal w.value)) in
  let x = x + attention ~w positions cache normal in
  let x = x + matmul (gelu (matmul (normalize w.feed_forward_gain x) w.up)) w.down in
  x,cache

let%tensor embed ~w tokens positions =
  gather ~axis:0 w.tokens tokens + gather ~axis:0 w.positions positions

(* Scores of the token after the last row. *)
let%tensor logits ~w x =
  let last = slice ~axis:0 ~start:(-1) x in
  reshape ~shape:[|-1|] (matmul w.tokens (transpose (normalize w.gain last)))

(* Index of the greatest element, or of the first of equal ones. *)
let%tensor argmax x =
  min (if x = max x then range (dim x 0) else [%comptime dim x 0])

(* The last rows, and the cache of each layer. *)
let layers config w ~remember tokens positions =
  let x = ref (embed ~w tokens positions) in
  let caches = List.mapi (fun i w ->
    let y,(keys,values) = layer ~heads:config.heads ~w ~remember:(remember i) positions !x in
    x := y;
    [keys;values]) w.layers in
  !x,List.concat caches
let network config w ~remember tokens positions =
  let x,caches = layers config w ~remember tokens positions in
  logits ~w x,caches

(* {1 Programs}
   The state holds the position of the newest token, all tokens, the scores that
   selected the newest one, and the cache of each layer. *)

let%tensor pad ~axis ~count x =
  let shape = dims x in
  concat ~axis [x;broadcast ~shape:(Array.mapi (fun i n -> if i = axis then count-n else n) shape) 0]

(* Element [position] along the axis -2 of a cache, or of a vector. *)
let%tensor store old position x =
  if reshape ~shape:[|-1;1|] (range (dim old (-2))) = position then x else old
let%tensor store_token old position x =
  if range (dim old 0) = position then x else old

let program config inputs build =
  let weights = signature config in
  let signature = Array.of_list (inputs @ list weights) in
  let builder = create F32 signature in
  Fun.protect ~finally:(fun () -> close_builder builder) (fun () ->
    let next = ref (-1) in
    let input _ = incr next; input builder !next in
    let inputs = List.map input inputs in
    let position,tokens,scores,caches = build builder (map input weights) inputs in
    finish_all (Array.of_list (position::tokens::scores::caches)))

(* Reads the first tokens at once. *)
let prefill config ~count =
  program config ["text",[|count|]] (fun builder w inputs ->
    let text = List.hd inputs in
    let remember _ (keys,values) =
      pad ~axis:1 ~count:config.capacity keys,pad ~axis:1 ~count:config.capacity values in
    let scores,caches = network config w ~remember text (range builder count) in
    let position = reshape ~shape:[|1|] (Kernel.host builder count) in
    position,store_token (pad ~axis:0 ~count:config.capacity text) position (argmax scores),scores,caches)

let state_signature { vocabulary; capacity; width; heads; depth } =
  let cache i name = Printf.sprintf "%s%d" name i,[|heads;capacity;width/heads|] in
  ["position",[|1|];"text",[|capacity|];"scores",[|vocabulary|]]
  @ List.concat (List.init depth (fun i -> [cache i "keys";cache i "values"]))

(* Reads the newest token and adds one. *)
let step config =
  program config (state_signature config) (fun _ w inputs ->
    match inputs with
    | position::text::_::caches ->
      let remember i (keys,values) =
        store (List.nth caches (2*i)) position keys,store (List.nth caches (2*i+1)) position values in
      let scores,caches = network config w ~remember (gather ~axis:0 text position) position in
      let position = add position (Kernel.host (Kernel.builder position) 1) in
      position,store_token text position (argmax scores),scores,caches
    | _ -> assert false)

let bind signature values = Array.of_list (List.map2 (fun (name,_) value -> name,value) signature values)

(* {1 Generation} *)

type t = { config : config; weights : (string * f32 Device.t) array;
  first : int -> f32 Session.t; next : f32 Session.t }
let load ?(backend=Optimized) ?(kernel=Auto) config weights =
  let compile program =
    Fun.protect ~finally:(fun () -> close_program program) (fun () -> Session.create ~backend ~kernel program) in
  let first = Hashtbl.create 4 in
  { config; next = compile (step config);
    weights = bind (list (signature config)) (List.map Device.of_tensor (list weights));
    first = fun count -> match Hashtbl.find_opt first count with
      | Some session -> session
      | None ->
        let session = compile (prefill config ~count) in
        Hashtbl.add first count session; session }

(* The state after [count] tokens more than the text. *)
let generate model ~count text =
  let length = Array.length text in
  if length = 0 || count < 1 || length + count > model.config.capacity then
    invalid_arg "the text does not fit the model";
  let text = Device.of_tensor (tensor_f32 ~shape:[|length|] (Array.map float text)) in
  let state = Session.launch_all (model.first length) (Array.append [|"text",text|] model.weights) in
  let signature = state_signature model.config in
  (* The memory of the last state but one takes the next state. *)
  let rec run count state spare =
    if count = 0 then state
    else
      let inputs = Array.append (bind signature (Array.to_list state)) model.weights in
      run (count-1) (Session.launch_all ?into:spare model.next inputs) (Some state) in
  run (count-1) state None
let text state ~length =
  Array.sub (Array.map int_of_float (values_f32 (Device.to_tensor state.(1)))) 0 length

(* Weights of a model that nobody trained. *)
let random config seed =
  let random = Random.State.make [|seed|] in
  map (fun (_,shape) ->
    let count = Array.fold_left ( * ) 1 shape in
    let bound = 1. /. sqrt (float shape.(0)) in
    tensor_f32 ~shape (Array.init count (fun _ ->
      if Array.length shape = 1 then 0.5 +. Random.State.float random 1.
      else Random.State.float random (2. *. bound) -. bound))) (signature config)
