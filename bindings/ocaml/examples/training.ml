(* Training of the Transformer example: the gradients of its loss and the update
   of its weights are one program, and the weights stay on the device. *)
open Scone
open Transformer

(* The mean of -log of the probability of each target. Targets of -1 do not
   count. *)
let%tensor cross_entropy targets scores =
  let chosen = range (dim scores (-1)) = reshape ~shape:(Array.append (dims targets) [|1|]) targets in
  let scores = scores - max ~axis:(-1) ~keep:true scores in
  let logs = scores - log (sum ~axis:(-1) ~keep:true (exp scores)) in
  - sum (chosen * logs) / sum chosen

(* Adam: a step of about [rate] for every number, in the direction of the mean
   gradient. *)
let%tensor adam ~rate step gradient (w,mean,square) =
  let mean = 0.9 * mean + 0.1 * gradient in
  let square = 0.999 * square + 0.001 * gradient * gradient in
  let unbiased x decay = x / (1 - exp (step * log decay)) in
  let change = unbiased mean 0.9 / (sqrt (unbiased square 0.999) + 1e-8) in
  w - [%comptime (rate : float)] * change,mean,square

let loss config w inputs targets =
  let builder = Kernel.builder inputs in
  let rows,_ = layers config w ~remember:(fun _ cache -> cache) inputs (range builder (dim inputs 1)) in
  cross_entropy targets (matmul (normalize w.gain rows) (transpose w.tokens))

(* The state: the loss before the last update, the number of updates, and the
   weights with the two means of Adam. *)
let state_signature config =
  let weights = list (signature config) in
  let named prefix = List.map (fun (name,shape) -> prefix ^ name,shape) weights in
  ["loss",[||];"step",[||]] @ weights @ named "mean_" @ named "square_"

let rec take count = function
  | x :: rest when count > 0 -> let first,rest = take (count-1) rest in x :: first,rest
  | rest -> [],rest

(* The model whose tensors are the elements of a list. *)
let of_list config values =
  let values = ref values in
  map (fun _ -> let x = List.hd !values in values := List.tl !values; x) (signature config)

let program config ~batch ~length ~rate =
  let signature = Array.of_list
    (("inputs",[|batch;length|]) :: ("targets",[|batch;length|]) :: state_signature config) in
  let count = List.length (list (Transformer.signature config)) in
  let builder = create F32 signature in
  Fun.protect ~finally:(fun () -> close_builder builder) (fun () ->
    match List.init (Array.length signature) (input builder) with
    | inputs :: targets :: _ :: step :: state ->
      let weights,state = take count state in
      let means,squares = take count state in
      let loss = loss config (of_list config weights) inputs targets in
      let step = add step (f32 builder 1.) in
      let rec update = function
        | gradient :: gradients,w :: weights,mean :: means,square :: squares ->
          let w,mean,square = adam ~rate step gradient (w,mean,square) in
          let weights,means,squares = update (gradients,weights,means,squares) in
          w :: weights,mean :: means,square :: squares
        | _ -> [],[],[] in
      let gradients = Array.to_list (gradients loss (Array.of_list weights)) in
      let weights,means,squares = update (gradients,weights,means,squares) in
      finish_all (Array.of_list (loss :: step :: weights @ means @ squares))
    | _ -> assert false)

type t = { config : config; session : f32 Session.t;
  mutable state : f32 Device.t array; mutable spare : f32 Device.t array option }

let initial config weights =
  let zeros = List.map (fun (_,shape) ->
    tensor_f32 ~shape (Array.make (Array.fold_left ( * ) 1 shape) 0.)) in
  let weights = list weights and shapes = list (signature config) in
  zeros ["loss",[||];"step",[||]] @ weights @ zeros shapes @ zeros shapes

let start_from state ?(backend=Optimized) ?(kernel=Auto) config ~batch ~length ~rate =
  let program = program config ~batch ~length ~rate in
  Fun.protect ~finally:(fun () -> close_program program) (fun () ->
    { config; session = Session.create ~backend ~kernel program;
      state = Array.of_list (List.map Device.of_tensor state); spare = None })
let start ?backend ?kernel config ~batch ~length ~rate weights =
  start_from (initial config weights) ?backend ?kernel config ~batch ~length ~rate

(* {1 Files}
   A file holds the whole state, so training goes on from it with the same bits. *)

let describe { vocabulary; capacity; width; heads; depth } =
  ["vocabulary",vocabulary;"capacity",capacity;"width",width;"heads",heads;"depth",depth]
  |> List.map (fun (name,value) -> name,string_of_int value)
let save t path =
  Safetensors.write ~metadata:(describe t.config) path
    (List.map2 (fun (name,_) state -> name,any_tensor (Device.to_tensor state))
      (state_signature t.config) (Array.to_list t.state))
let resume ?backend ?kernel config ~batch ~length ~rate path =
  let file = Safetensors.read path in
  if List.sort compare (Safetensors.metadata file) <> List.sort compare (describe config) then
    failwith (path ^ " holds the state of another model");
  let state = List.map (fun (name,expected) ->
    match Safetensors.tensor F32 file name with
    | tensor when shape tensor = expected -> tensor
    | _ | exception (Not_found | Invalid_argument _) ->
      failwith (Printf.sprintf "%s has no tensor %s of the expected shape" path name)) (state_signature config) in
  start_from state ?backend ?kernel config ~batch ~length ~rate

(* One update. It does not wait for the device. *)
let update t ~inputs ~targets =
  let state = bind (state_signature t.config) (Array.to_list t.state) in
  let next = Session.launch_all ?into:t.spare t.session
    (Array.append [|"inputs",Device.of_tensor inputs;"targets",Device.of_tensor targets|] state) in
  t.spare <- Some t.state;
  t.state <- next

let last_loss t = (values_f32 (Device.to_tensor t.state.(0))).(0)
let weights t =
  of_list t.config (List.map Device.to_tensor (List.tl (List.tl (Array.to_list t.state))))
