(* The published weights of GPT-2 small against plain loops in double precision:

     dune exec test/gpt2_check.exe -- DIRECTORY

   The directory holds config.json, model.safetensors, vocab.json and merges.txt.
   Nothing is checked without it. *)
open Scone
let require message ok = if not ok then failwith message

(* Numbers from the documentation and the tests of the transformers library. *)
let known_tokens = [
  "Hello, my dog is cute",[|15496;11;616;3290;318;13779|];
  "The quick brown fox jumps over the lazy dog",[|464;2068;7586;21831;18045;625;262;16931;3290|]]
let known_text = "The dog",
  [|464;3290;373;1043;287;257;2214;1474;262;16246;286;2688;290;2688;27262;13;198;198;464;3290|]

let check directory =
  let file = Filename.concat directory in
  let bpe = Bpe.load ~vocabulary:(file "vocab.json") ~merges:(file "merges.txt") in
  require "vocabulary" (Bpe.size bpe = 50257);
  List.iter (fun (text,tokens) -> require text (Bpe.encode bpe text = tokens)) known_tokens;
  let odd = "na\xc3\xafve \xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e \xf0\x9f\x98\x80  it's\n\n\t1234 \xff" in
  require "any bytes" (Bpe.decode bpe (Bpe.encode bpe odd) = odd);
  let safetensors = Safetensors.read (file "model.safetensors") in
  let config = Gpt2.config_of_json (In_channel.with_open_bin (file "config.json") In_channel.input_all) in
  let { Gpt2.vocabulary; width; heads; depth; _ } = config in
  let count = 18 in
  let prompts = List.map (Bpe.encode bpe)
    [fst known_text;"In 1969, the first people to walk on the Moon"] in
  List.iter (fun half ->
    let reference = Gpt2_reference.of_file ~half safetensors ~width ~heads ~depth ~vocabulary in
    let model kernel = Gpt2.load_directory ~half ~kernel ~capacity:64 directory in
    let exact = model Auto and fast = model Fast in
    List.iter (fun prompt ->
      let text = Gpt2.generate exact ~count prompt in
      if prompt = Bpe.encode bpe (fst known_text) && not half && text <> snd known_text then
        failwith ("known text, not " ^ String.concat " " (Array.to_list (Array.map string_of_int text)));
      let start = Unix.gettimeofday () in
      let rows = Gpt2_reference.scores reference (Array.sub text 0 (Array.length text - 1)) in
      let seconds = Unix.gettimeofday () -. start in
      (* Each generated token is the best one of the reference. *)
      for i = Array.length prompt to Array.length text - 1 do
        require "generated token" (text.(i) = Gpt2_reference.greatest rows.(i-1))
      done;
      let error model =
        let largest = ref 0. and state = ref (Gpt2.start model prompt) in
        for i = Array.length prompt to Array.length text - 1 do
          require "tokens" (Gpt2.tokens !state = Array.sub text 0 (i+1));
          Array.iteri (fun k x -> largest := Float.max !largest (Float.abs (x -. rows.(i-1).(k)))) (Gpt2.scores !state);
          if i < Array.length text - 1 then state := Gpt2.next model !state
        done;
        !largest in
      let exact = error exact and fast = error fast in
      Printf.printf "%s %S\n  scores differ by at most %.1e, and %.1e with Fast (reference: %.0f s)\n%!"
        (if half then "f16" else "f32") (Bpe.decode bpe text) exact fast seconds;
      require "scores" (exact < 2e-3 && fast < 2e-3)) prompts;
    Gpt2.close exact; Gpt2.close fast) [false;true];
  print_endline "GPT-2 small: tokens, generated text and all scores agree with plain loops"

let () =
  match Sys.argv with
  | [|_;directory|] ->
    require "GPT-2 needs a Metal device" (metal_available ());
    check directory
  | _ -> print_endline "SKIP GPT-2 with published weights: no directory given"
