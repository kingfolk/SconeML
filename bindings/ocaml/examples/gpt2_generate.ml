(* Continues a text with the published weights of GPT-2:

     dune exec examples/gpt2_generate.exe -- DIRECTORY "The dog" --count 40 --half --fast

   With --profile it also prints where the device spends the time of a token.

   The directory holds config.json, model.safetensors, vocab.json and merges.txt. *)
let () =
  let count = ref 40 and half = ref false and fast = ref false and profile = ref false
    and words = ref [] in
  let usage = "gpt2_generate DIRECTORY TEXT [--count N] [--half] [--fast] [--profile]" in
  Arg.parse ["--count",Arg.Set_int count," tokens to add (40)";
    "--half",Arg.Set half," round the weights to f16";
    "--fast",Arg.Set fast," use the matrix instructions of the GPU";
    "--profile",Arg.Set profile," measure the steps of a token"]
    (fun word -> words := word :: !words) usage;
  match List.rev !words with
  | [directory;text] ->
    let now = Unix.gettimeofday in
    let file = Filename.concat directory in
    let begin_ = now () in
    let bpe = Bpe.load ~vocabulary:(file "vocab.json") ~merges:(file "merges.txt") in
    let prompt = Bpe.encode bpe text in
    let model = Gpt2.load_directory ~half:!half ~kernel:(if !fast then Fast else Auto)
      ~capacity:(Array.length prompt + !count + Bool.to_int !profile) directory in
    Scone.Device.synchronize ();
    let loaded = now () in
    let state = ref (Gpt2.start model prompt) in
    let first = Gpt2.tokens !state in
    let started = now () in
    print_string (Bpe.decode bpe first);
    for _ = 2 to !count do
      state := Gpt2.next model !state;
      let tokens = Gpt2.tokens !state in
      print_string (Bpe.decode bpe [|tokens.(Array.length tokens - 1)|]);
      flush stdout
    done;
    let stopped = now () in
    Printf.printf "\n\nloading %.2f s, first token %.0f ms, then %.1f ms per token\n" (loaded -. begin_)
      ((started -. loaded) *. 1000.) ((stopped -. started) *. 1000. /. float (max 1 (!count - 1)));
    if !profile then
      Format.printf "%a@." Scone.Session.pp_profile (Gpt2.profile model !state);
    Gpt2.close model
  | _ -> prerr_endline ("usage: " ^ usage); exit 2
