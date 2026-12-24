(* Time per generated token of GPT-2 with published weights, f32 and rounded to f16.
   The variants take turns in random order, one token each, so that other programs
   on the machine disturb all of them alike.

     dune exec bench/gpt2_bench.exe -- DIRECTORY [TOKENS] *)
let now () = Unix.gettimeofday () *. 1000.
let median values = let v = Array.copy values in Array.sort compare v; v.(Array.length v / 2)
let () =
  Random.init 3;
  let directory = Sys.argv.(1) in
  let samples = if Array.length Sys.argv > 2 then int_of_string Sys.argv.(2) else 60 in
  let file = Filename.concat directory in
  let bpe = Bpe.load ~vocabulary:(file "vocab.json") ~merges:(file "merges.txt") in
  let prompt = Bpe.encode bpe "The history of computing is longer than the history of computing hardware" in
  let capacity = Array.length prompt + samples + 8 in
  print_endline "weights,kernel,load_ms,compile_and_first_ms,first_again_ms,samples,ms_per_token,ratio_to_f32_auto,device_mib";
  let variants = Array.map (fun (name,half,kernel_name,kernel) ->
    Scone.Device.trim_memory ();
    let live () = (Scone.Device.memory_statistics ()).live_bytes in
    let before = live () and start = now () in
    let model = Gpt2.load_directory ~half ~kernel ~capacity directory in
    Scone.Device.synchronize ();
    let loaded = now () in
    let memory = live () - before in
    ignore (Gpt2.tokens (Gpt2.start model prompt));
    let first = now () in
    let state = ref (Gpt2.start model prompt) in
    ignore (Gpt2.tokens !state);
    let again = now () in
    for _ = 1 to 3 do state := Gpt2.next model !state done;
    ignore (Gpt2.tokens !state);
    name,kernel_name,model,state,(loaded -. start,first -. loaded,again -. first,memory),Array.make samples 0.)
    [|"f32",false,"auto",Scone.Auto;"f16",true,"auto",Scone.Auto;
      "f32",false,"fast",Scone.Fast;"f16",true,"fast",Scone.Fast|] in
  for sample = 0 to samples - 1 do
    let order = Array.init (Array.length variants) (fun i -> Random.bits (), i) in
    Array.sort compare order;
    Array.iter (fun (_,i) ->
      let _,_,model,state,_,times = variants.(i) in
      let start = now () in
      state := Gpt2.next model !state;
      ignore (Gpt2.tokens !state);
      times.(sample) <- now () -. start) order
  done;
  let _,_,_,_,_,base = variants.(0) in
  Array.iter (fun (name,kernel,model,_,(load,first,again,memory),times) ->
    Printf.printf "%s,%s,%.0f,%.0f,%.1f,%d,%.2f,%.3f,%d\n" name kernel load first again samples (median times)
      (median (Array.map2 ( /. ) times base)) (memory / 1048576);
    Gpt2.close model) variants
