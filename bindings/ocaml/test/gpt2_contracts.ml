(* The GPT-2 example with a small random model in files of the published format,
   against plain loops, and its tokens against a direct reading of their rules. *)
open Scone
let require message ok = if not ok then failwith message
let strict = Array.exists ((=) "--require-metal") Sys.argv
let directory = Filename.temp_dir "scone" "gpt2"
let file name = Filename.concat directory name
let store name text = Out_channel.with_open_bin (file name) (fun out -> output_string out text)

(* {1 Tokens} *)

(* The character that stands for a byte in the files. *)
let written byte =
  let c = Char.code byte in
  let shown = (c >= 33 && c <= 126) || (c >= 161 && c <= 172) || (c >= 174 && c <= 255) in
  let code = if shown then c else if c <= 32 then 256 + c else if c <= 160 then 256 + c - 94 else 256 + 67 in
  let b = Buffer.create 2 in Buffer.add_utf_8_uchar b (Uchar.of_int code); Buffer.contents b
let written_word w = String.concat "" (List.map written (List.of_seq (String.to_seq w)))
let merges = [" ","t";"h","e";" t","he";"i","n";"e","r";"in","g";" ","a";"l","l";"\xc3","\xa9";"1","2";"o","ther";
  "'","s";"t","her";"th","er";"t","h";"!","!";"\n","\n";" the","r"]
(* Only merges whose parts are tokens. *)
let merges =
  let known = Hashtbl.create 64 in
  let is_known w = String.length w = 1 || Hashtbl.mem known w in
  List.filter (fun (a,b) -> is_known a && is_known b && (Hashtbl.replace known (a ^ b) (); true)) merges
let words = List.init 256 (fun i -> String.make 1 (Char.chr ((i * 7 + 3) land 255)))
  @ List.sort_uniq compare (List.map (fun (a,b) -> a ^ b) merges)
let vocabulary = "{" ^ String.concat ", " (List.mapi (fun i w ->
  Printf.sprintf "%s: %d" (Safetensors.Json.quote (written_word w)) i) words
  @ [Printf.sprintf {|"<|endoftext|>": %d|} (List.length words)]) ^ "}"
let merge_file = "#version: 0.2\n" ^ String.concat "" (List.map (fun (a,b) ->
  written_word a ^ " " ^ written_word b ^ "\n") merges)

(* Each merge in turn, everywhere in the piece, from left to right. *)
let direct piece =
  let parts = List.init (String.length piece) (fun i -> String.make 1 piece.[i]) in
  let apply parts (a,b) =
    let rec run = function
      | x :: y :: rest when x = a && y = b -> (a ^ b) :: run rest
      | x :: rest -> x :: run rest
      | [] -> [] in
    run parts in
  let number w = Option.get (List.find_index (( = ) w) words) in
  List.map number (List.fold_left apply parts merges)
let tokens () =
  let bpe = Bpe.load ~vocabulary:(file "vocab.json") ~merges:(file "merges.txt") in
  require "number of tokens" (Bpe.size bpe = List.length words + 1);
  List.iter (fun (text,pieces) ->
    if Bpe.pieces text <> pieces then
      failwith (Printf.sprintf "pieces of %S: %s" text (String.concat "|" (Bpe.pieces text)))) [
    "",[]; "Hello, world!",["Hello";",";" world";"!"];
    "I'll say it's  two   spaces",["I";"'ll";" say";" it";"'s";" ";" two";"  ";" spaces"];
    "don't 'tis we'VE",["don";"'t";" '";"tis";" we";"'";"VE"];
    "a1b2 34",["a";"1";"b";"2";" 34"]; " \n\n x\t y ",[" \n\n";" x";"\t";" y";" "];
    "end   ",["end";"   "]; "tab\tx",["tab";"\t";"x"]; "\t\t x",["\t\t";" x"];
    "caf\xc3\xa9 na\xc3\xafve \xe6\x97\xa5\xe6\x9c\xac\xe3\x80\x82",["caf\xc3\xa9";" na\xc3\xafve";" \xe6\x97\xa5\xe6\x9c\xac";"\xe3\x80\x82"];
    "x\xc2\xa0y\xe3\x80\x80",["x";"\xc2\xa0";"y";"\xe3\x80\x80"];
    "\xc2\xbd\xd9\xa3 \xf0\x9f\x98\x80!",["\xc2\xbd\xd9\xa3";" \xf0\x9f\x98\x80!"]; "$5.00 (ok)",["$";"5";".";"00";" (";"ok";")"]];
  let random = Random.State.make [|4|] in
  let letters = [|"t";"h";"e";" ";"i";"n";"g";"a";"l";"'s";"!";"\n";"1";"2";"o";"r";"\xc3\xa9";"\xff";"\000"|] in
  for _ = 1 to 500 do
    let text = String.concat "" (List.init (Random.State.int random 40) (fun _ ->
      letters.(Random.State.int random (Array.length letters)))) in
    let encoded = Bpe.encode bpe text in
    require "the same text" (Bpe.decode bpe encoded = text && String.concat "" (Bpe.pieces text) = text);
    require "tokens" (Array.to_list encoded = List.concat_map direct (Bpe.pieces text))
  done;
  let rejects vocabulary merges = match Bpe.create ~vocabulary ~merges with
    | exception Failure _ -> ()
    | _ -> failwith "accepted broken token files" in
  rejects "[]" merge_file; rejects "{\"a\":0}" ""; rejects vocabulary "a b c\n"; rejects vocabulary "x y\n";
  rejects "{\"a\":0,\"b\":0}" ""

(* {1 The network} *)

let config = { Gpt2.vocabulary = List.length words + 1; positions = 20; width = 24; heads = 3; depth = 2 }
let config_file = Printf.sprintf
  {|{"model_type":"gpt2","activation_function":"gelu_new","layer_norm_epsilon":1e-05,"vocab_size":%d,"n_positions":%d,"n_embd":%d,"n_head":%d,"n_layer":%d}|}
  config.vocabulary config.positions config.width config.heads config.depth
let make_weights () =
  let random = Random.State.make [|12|] in
  Gpt2.list (Gpt2.map (fun (name,shape) ->
    let count = Array.fold_left ( * ) 1 shape in
    (* Large positions, so that the text does not repeat itself. *)
    let bound = if Array.length shape = 1 then 0.5 else if name = "wpe.weight" then 1. else 1. /. sqrt 24. in
    let middle = if String.ends_with ~suffix:"ln_1.weight" name || String.ends_with ~suffix:"ln_2.weight" name
      || name = "ln_f.weight" then 1. else 0. in
    name,any_tensor (tensor_f32 ~shape (Array.init count (fun _ ->
      middle +. Random.State.float random (2. *. bound) -. bound)))) (Gpt2.signature config))

let network metal =
  let read = Safetensors.read (file "model.safetensors") in
  let prompt = [|5;200;17;17;60;250;3|] and count = 9 in
  let { Gpt2.vocabulary; width; heads; depth; _ } = config in
  let expected half =
    let model = Gpt2_reference.of_file ~half read ~width ~heads ~depth ~vocabulary in
    let rec extend text = function
      | 0 -> text
      | n ->
        let rows = Gpt2_reference.scores model text in
        extend (Array.append text [|Gpt2_reference.greatest rows.(Array.length rows - 1)|]) (n-1) in
    let text = extend prompt count in
    text,Gpt2_reference.scores model text in
  let close where (scores : float array) (reference : float array) =
    Array.iteri (fun i x -> if Float.abs (scores.(i) -. x) > 2e-5 then
      failwith (Printf.sprintf "%s: score %d is %g, not %g" where i scores.(i) x)) reference in
  let single = expected false and halves = expected true in
  require "the text is not trivial" (List.length (List.sort_uniq compare (Array.to_list (fst single))) > 8);
  if metal then
    List.iter (fun (backend,kernel,half) ->
      let text,rows = if half then halves else single in
      let model = Gpt2.load_directory ~backend ~kernel ~half ~capacity:16 directory in
      let state = ref (Gpt2.start model prompt) in
      for n = Array.length prompt to Array.length text - 1 do
        require "generated tokens" (Gpt2.tokens !state = Array.sub text 0 (n+1));
        close "Metal" (Gpt2.scores !state) rows.(n-1);
        if n < Array.length text - 1 then state := Gpt2.next model !state
      done;
      require "generation" (Gpt2.generate model ~count prompt = text);
      let refused f = match f () with exception Invalid_argument _ -> true | _ -> false in
      require "limits" (refused (fun () -> Gpt2.next model !state) && refused (fun () -> Gpt2.start model [||])
        && refused (fun () -> Gpt2.start model [|vocabulary|]) && refused (fun () -> Gpt2.start model (Array.make 16 0)));
      Gpt2.close model)
      [Resident,Auto,false;Optimized,Auto,false;Optimized,Fast,false;Optimized,Auto,true;Optimized,Fast,true];
  (* The CPU, one step of each kind, gives the bits of Metal. *)
  let weights = Gpt2.read_weights config read in
  let inputs = List.map2 (fun (name,_) t -> String.map (function '.' -> '_' | c -> c) name,t)
    (Gpt2.list (Gpt2.signature config)) (Gpt2.list weights) in
  let first = Gpt2.first_program config weights ~capacity:16 ~count:(Array.length prompt)
  and next = Gpt2.next_program config weights ~capacity:16 in
  let text = any_tensor (tensor_i32 ~shape:[|Array.length prompt|] (Array.map Int32.of_int prompt)) in
  let run backend =
    let state = execute_all ~backend first (Array.of_list (("text",text) :: inputs)) in
    let state' = List.map2 (fun name t -> name,t) (Gpt2.state_names config) (Array.to_list state) in
    state,execute_all ~backend next (Array.of_list (state' @ inputs)) in
  let a,b = run CPU in
  close "CPU" (values_f32 (typed_tensor F32 a.(2))) (snd single).(Array.length prompt - 1);
  close "CPU" (values_f32 (typed_tensor F32 b.(2))) (snd single).(Array.length prompt);
  if metal then begin
    let c,d = run Optimized in
    require "the same state on CPU and Metal" (Array.map bits a = Array.map bits c && Array.map bits b = Array.map bits d)
  end;
  close_program first; close_program next

let errors () =
  let fails message f = match f () with exception Failure _ -> () | _ -> failwith ("accepted " ^ message) in
  List.iter (fun text -> fails text (fun () -> Gpt2.config_of_json text))
    ["{}";"nonsense";{|{"vocab_size":5,"n_positions":4,"n_embd":10,"n_head":3,"n_layer":1}|};
     {|{"activation_function":"relu","vocab_size":5,"n_positions":4,"n_embd":9,"n_head":3,"n_layer":1}|}];
  let read = Safetensors.read (file "model.safetensors") in
  fails "a missing layer" (fun () -> Gpt2.read_weights { config with depth = 3 } read);
  fails "another width" (fun () -> Gpt2.read_weights { config with width = 48 } read)

let () =
  let metal = metal_available () in
  require "real Metal required" (metal || not strict);
  Fun.protect ~finally:(fun () ->
    Array.iter (fun name -> Sys.remove (file name)) (Sys.readdir directory); Sys.rmdir directory) (fun () ->
    store "vocab.json" vocabulary; store "merges.txt" merge_file; store "config.json" config_file;
    Safetensors.write (file "model.safetensors")
      (("h.0.attn.bias",any_tensor (tensor_f32 ~shape:[|1|] [|1.|])) :: make_weights ());
    tokens (); errors (); network metal);
  print_endline "GPT-2: tokens, files, f32 and f16 weights, generation and scores equal plain loops"
