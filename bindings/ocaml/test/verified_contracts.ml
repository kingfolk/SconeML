open Scone
module V = Verified

let require ok msg = if not ok then failwith msg
let reject f = match f () with
  | exception (Invalid_argument _ | Error _) -> ()
  | _ -> failwith "invalid plan accepted"
let checker = Sys.argv.(1)
let metal = metal_available ()
let configs = if metal then V.[Host,Host;GPU,GPU;GPU,Host;Host,GPU] else V.[Host,Host]

(* Replay the exact arguments captured by the implementation, then change
   just an operand, host instruction or Metal kernel byte. *)
let replay_args args good =
    let argv = Array.append [|checker|] args in
    let null = Unix.openfile "/dev/null" [Unix.O_WRONLY] 0 in
    let pid = Fun.protect ~finally:(fun () -> Unix.close null) (fun () ->
      Unix.create_process checker argv Unix.stdin null null) in
    let _,status = Unix.waitpid [] pid in
    require (status = Unix.WEXITED (if good then 0 else 3)) "replay verdict"

let replay plan =
  let args = Array.of_list (V.evidence plan) in
  let run = replay_args args in
  let mutate i change =
    let original = args.(i) in
    args.(i) <- change original;
    run false;
    args.(i) <- original in
  require (args.(0)="scone2") "missing graph or code";
  run true;
  mutate 1 (fun graph ->
    let fields = String.split_on_char ',' graph in
    String.concat "," (List.map (function "1:3" -> "1:4" | x -> x) fields));
  let first = 6 + (Array.length args - 6)/2 in
  for i = first to Array.length args - 1 do
    mutate i (fun code -> String.map (function 'x' -> 'y' | c -> c) code)
  done

(* A fused 65-element map spans three threadgroups. The first reduction
   spans two. Reshaping the first grid preserves the total number of lanes. *)
let replay_grids = function
  | "queue" :: events :: plan ->
    let groups = ref [] in
    let reshape event = match String.split_on_char ':' event with
      | ["g";ticket;src;dst;writer;gx;"1";"1";"32";"1";"1"] ->
        groups := int_of_string gx :: !groups;
        if gx = "3" then
          String.concat ":" ["g";ticket;src;dst;writer;"6";"1";"1";"16";"1";"1"]
        else event
      | "g" :: _ -> failwith "unexpected Metal geometry"
      | _ -> event in
    let altered = String.split_on_char ',' events |> List.map reshape |> String.concat "," in
    require (List.rev !groups = [3;2;1;1;1;1;1;1]) "missing or reordered grid";
    replay_args (Array.of_list ("queue" :: altered :: plan)) false
  | _ -> failwith "missing queue evidence"

let sample n =
  let values = Array.init n (fun i -> if i=0 then Int32.max_int
      else if i=1 then Int32.min_int else Int32.of_int (i*i-73)) in
  let x = tensor_i32 ~shape:[|n|] values in
  let expected = Array.map (fun i -> Int32.add (Int32.mul i 3l) 1l) values in
  List.iter (fun (scalar,definition) ->
    let p = Kernel.compile I32 [|"x",[|n|]|] definition in
    let answer = if scalar then [|Array.fold_left Int32.add 0l expected|] else expected in
    require (bits (execute p [|"x",x|]) = answer) "ordinary CPU disagreement";
    List.iter (fun (map,reduce) ->
      List.iter (fun (fuse,reuse) ->
        let c = V.compile ~checker ~map ~reduce ~fuse ~reuse p in
        Fun.protect ~finally:(fun () -> V.close c) (fun () ->
          if scalar && n=3 then replay c;
          let y,record = V.run_with_evidence c x in
          if scalar && n=65 && map=V.GPU && reduce=V.GPU then replay_grids record;
          if scalar && n=3 then begin
            match record with
            | "queue" :: events :: args when args = V.evidence c ->
              replay_args (Array.of_list record) true;
              let early = "queue" :: ("d:0," ^ events) :: args in
              replay_args (Array.of_list early) false
            | _ -> failwith "missing runtime evidence"
          end;
          require (bits y = answer && shape y = if scalar then [||] else [|n|])
            (String.concat " " (V.evidence c));
          let zeros = tensor_i32 ~shape:[|n|] (Array.make n 0l) in
          require (bits (V.run c zeros) =
            if scalar then [|Int32.of_int n|] else Array.make n 1l) "stale value";
          reject (fun () -> V.run c (tensor_i32 ~shape:[||] [|0l|])));
        reject (fun () -> V.run c x))
        (if n=33 then [true,true;false,false;true,false;false,true] else [true,true]))
      configs;
    close_program p)
    [false, [%scone fun x -> x*3+1]; true, [%scone fun x -> sum (x*3+1)]]

let () =
  if Array.mem "--require-metal" Sys.argv then require metal "Metal unavailable";
  List.iter sample [0;1;2;31;32;33;65;257];
  let compile = Kernel.compile I32 [|"x",[|5|]|] in
  List.iter (fun k ->
    let p = compile k in
    reject (fun () -> V.compile ~checker p);
    close_program p)
    [[%scone fun x -> (x+1)*3]; [%scone fun x -> x*3+x];
     [%scone fun x -> let _unused=x+x in x*3+1]];
  let p = compile [%scone fun x -> x * (-7) + (-3)] in
  (* A compile-time verdict alone cannot authorize a returned tensor. *)
  let old = Filename.temp_file "scone-compile-only" ".sh" in
  Fun.protect ~finally:(fun () -> Sys.remove old) (fun () ->
    Out_channel.with_open_text old (fun out ->
      output_string out "#!/bin/sh\necho 'scone2 accepted'\n");
    Unix.chmod old 0o700;
    let c = V.compile ~checker:old p in
    Fun.protect ~finally:(fun () -> V.close c) (fun () ->
      reject (fun () -> V.run c (tensor_i32 ~shape:[|5|] (Array.make 5 0l)))));
  reject (fun () -> V.compile ~checker:"/usr/bin/true" p);
  let signed = List.map (fun map -> V.compile ~checker ~map p)
      (if metal then V.[Host;GPU] else V.[Host]) in
  close_program p;
  List.iter (fun c ->
    require (bits (V.run c (tensor_i32 ~shape:[|5|] [|1l;2l;3l;4l;5l|])) =
             [|-10l;-17l;-24l;-31l;-38l|]) "signed constants";
    V.close c) signed;
  Printf.printf "Verified i32 map and sum, %d device placements passed\n" (List.length configs)
