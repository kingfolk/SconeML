(* GPT-2 in plain loops over double-precision numbers, written from the published
   description of the network and without the code under test. It reads a whole text
   at once: row i of the result has the scores of the token after the first i+1. *)
open Bigarray
type vector = (float, float32_elt, c_layout) Array1.t
type model = { width : int; heads : int; depth : int; vocabulary : int; tensor : string -> vector }

let normalize model name rows =
  let gain = model.tensor (name ^ ".weight") and shift = model.tensor (name ^ ".bias") in
  Array.map (fun (row : float array) ->
    let n = float model.width in
    let mean = Array.fold_left ( +. ) 0. row /. n in
    let variance = Array.fold_left (fun t x -> t +. (x -. mean) *. (x -. mean)) 0. row /. n in
    let scale = 1. /. sqrt (variance +. 1e-5) in
    Array.mapi (fun i x -> (x -. mean) *. scale *. Array1.get gain i +. Array1.get shift i) row) rows
let linear model name rows =
  let weight = model.tensor (name ^ ".weight") and bias = model.tensor (name ^ ".bias") in
  let outputs = Array1.dim bias in
  Array.map (fun (row : float array) ->
    let result = Array.init outputs (Array1.get bias) in
    for k = 0 to Array.length row - 1 do
      let x = row.(k) and start = k * outputs in
      for j = 0 to outputs - 1 do
        Array.unsafe_set result j (Array.unsafe_get result j +. x *. Array1.unsafe_get weight (start + j))
      done
    done;
    result) rows
let add = Array.map2 (Array.map2 ( +. ))
let pi = 4. *. atan 1.
let gelu x = 0.5 *. x *. (1. +. tanh (sqrt (2. /. pi) *. (x +. 0.044715 *. (x ** 3.))))
let attention model name rows =
  let all = linear model (name ^ ".c_attn") rows and width = model.width in
  let size = width / model.heads in
  let mixed = Array.mapi (fun i _ ->
    let result = Array.make width 0. in
    for head = 0 to model.heads - 1 do
      let at = head * size in
      let scores = Array.init (i+1) (fun j ->
        let total = ref 0. in
        for d = at to at + size - 1 do total := !total +. all.(i).(d) *. all.(j).(width + d) done;
        !total /. sqrt (float size)) in
      let greatest = Array.fold_left max neg_infinity scores in
      let weights = Array.map (fun s -> exp (s -. greatest)) scores in
      let total = Array.fold_left ( +. ) 0. weights in
      Array.iteri (fun j weight ->
        for d = at to at + size - 1 do
          result.(d) <- result.(d) +. weight /. total *. all.(j).(2*width + d)
        done) weights
    done;
    result) rows in
  linear model (name ^ ".c_proj") mixed
let scores model text =
  let tokens = model.tensor "wte.weight" and places = model.tensor "wpe.weight" and width = model.width in
  let x = ref (Array.mapi (fun i token -> Array.init width (fun d ->
    Array1.get tokens (token * width + d) +. Array1.get places (i * width + d))) text) in
  for layer = 0 to model.depth - 1 do
    let name part = Printf.sprintf "h.%d.%s" layer part in
    x := add !x (attention model (name "attn") (normalize model (name "ln_1") !x));
    let hidden = linear model (name "mlp.c_fc") (normalize model (name "ln_2") !x) in
    x := add !x (linear model (name "mlp.c_proj") (Array.map (Array.map gelu) hidden))
  done;
  Array.map (fun (row : float array) ->
    Array.init model.vocabulary (fun token ->
      let total = ref 0. in
      for d = 0 to width - 1 do
        total := !total +. row.(d) *. Array1.unsafe_get tokens (token * width + d)
      done;
      !total)) (normalize model "ln_f" !x)

let greatest (scores : float array) =
  let best = ref 0 in
  Array.iteri (fun i x -> if x > scores.(!best) then best := i) scores; !best

(* Reads the tensors of a file, rounded to f16 on request. *)
let of_file ?(half=false) file ~width ~heads ~depth ~vocabulary =
  let cache = Hashtbl.create 64 in
  let tensor name = match Hashtbl.find_opt cache name with
    | Some values -> values
    | None ->
      let open Scone in
      let t = Safetensors.tensor F32 file name in
      let count = Array.fold_left ( * ) 1 (shape t) in
      let bytes = tensor_bytes t in
      let values = Array1.create float32 c_layout count in
      for i = 0 to count - 1 do
        let byte k = Int32.shift_left (Int32.of_int (Char.code (Array1.get bytes (4*i+k)))) (8*k) in
        let x = Int32.float_of_bits (Int32.logor (Int32.logor (byte 0) (byte 1)) (Int32.logor (byte 2) (byte 3))) in
        Array1.set values i (if not half then x else
          (* To the nearest multiple of the spacing of f16 there, ties to even. *)
          let exponent = max (-14) (snd (Float.frexp x) - 1) in
          let unit = Float.ldexp 1. (exponent - 10) in
          let q = x /. unit in
          let below = Float.floor q in
          let rest = q -. below in
          let up = rest > 0.5 || (rest = 0.5 && Float.rem below 2. <> 0.) in
          unit *. (if up then below +. 1. else below))
      done;
      Hashtbl.add cache name values; values in
  { width; heads; depth; vocabulary; tensor }
