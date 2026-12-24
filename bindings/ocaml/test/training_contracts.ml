(* The training example: one update has the same bits on the CPU and Metal, and a
   small model learns to repeat a text. *)
open Scone
open Transformer
let require b message = if not b then failwith message
let strict = Array.exists ((=) "--require-metal") Sys.argv

let half = 8
let config = { vocabulary = 16; capacity = 2*half; width = 32; heads = 2; depth = 2 }
let batch = 16
let length = 2*half - 1

(* Random tokens twice. The first ones cannot be predicted, so only the second
   half counts. *)
let sample random =
  let texts = Array.init batch (fun _ ->
    let text = Array.init half (fun _ -> Random.State.int random config.vocabulary) in
    Array.append text text) in
  let rows f = tensor_f32 ~shape:[|batch;length|]
    (Array.concat (List.map (fun text -> Array.init length (f text)) (Array.to_list texts))) in
  rows (fun text i -> float text.(i)),
  rows (fun text i -> if i + 1 < half then -1. else float text.(i+1))

(* One update by plain calls, on each backend. One layer, because the CPU
   compiles for each call. *)
let same_bits available =
  let config = { config with depth = 1 } in
  let weights = random config 5 in
  let inputs,targets = sample (Random.State.make [|1|]) in
  let program = Training.program config ~batch ~length ~rate:0.01 in
  let state = bind (Training.state_signature config) (Training.initial config weights) in
  let all = Array.append [|"inputs",inputs;"targets",targets|] state in
  let expected = Array.map bits (execute_all program all) in
  let loss = Int32.float_of_bits expected.(0).(0) in
  require (Float.abs (loss -. log 16.) < 1.) "the first loss is near that of a guess";
  if available then
    List.iter (fun backend ->
      require (Array.map bits (execute_all ~backend program all) = expected) "an update differs from the CPU")
      [Metal;Resident;Optimized];
  close_program program

(* Training from a file has the bits of training without a break. *)
let resumes () =
  let path = Filename.temp_file "scone" ".safetensors" in
  let batches random count = List.init count (fun _ -> sample random) in
  let train training = List.iter (fun (inputs,targets) -> Training.update training ~inputs ~targets) in
  let state training = Array.map (fun t -> bits (Device.to_tensor t)) training.Training.state in
  let random_state = Random.State.make [|6|] in
  let before = batches random_state 3 in
  let after = batches random_state 4 in
  Fun.protect ~finally:(fun () -> Sys.remove path) (fun () ->
    let whole = Training.start config ~batch ~length ~rate:0.003 (random config 5) in
    train whole before;
    Training.save whole path;
    let saved = state whole in
    let resumed = Training.resume config ~batch ~length ~rate:0.003 path in
    require (state resumed = saved) "the file holds another state";
    train whole after;
    train resumed after;
    require (state whole <> saved && state resumed = state whole) "resumed training differs";
    match Training.resume { config with depth = 1 } ~batch ~length ~rate:0.003 path with
    | exception Failure _ -> ()
    | _ -> failwith "resumed another model")

let learns kernel =
  let random_state = Random.State.make [|2|] in
  let training = Training.start ~kernel config ~batch ~length ~rate:0.003 (random config 5) in
  let steps = 150 in
  for _ = 1 to steps do
    let inputs,targets = sample random_state in
    Training.update training ~inputs ~targets;
  done;
  let loss = Training.last_loss training in
  require (loss < 0.05) (Printf.sprintf "loss %g after training" loss);
  (* The trained weights continue texts that training has not seen. *)
  let model = load config (Training.weights training) in
  for seed = 1 to 5 do
    let text_state = Random.State.make [|100+seed|] in
    let prompt = Array.init half (fun _ -> Random.State.int text_state config.vocabulary) in
    require (text (generate model ~count:half prompt) ~length:(2*half) = Array.append prompt prompt)
      "the trained model does not repeat a text"
  done

let () =
  let available = metal_available () in
  require (not strict || available) "real Metal required";
  same_bits available;
  if available then (resumes (); List.iter learns [Auto;Fast]);
  print_endline (if available then "Training: same update on CPU and Metal, resuming from a file, and the model learns to repeat texts"
    else "Training: update on CPU passed; SKIP real Metal")
