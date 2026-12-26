open Scone
module V = Verified

let require ok msg = if not ok then failwith msg
let reject f = match f () with
  | exception (Invalid_argument _ | Error _) -> ()
  | _ -> failwith "invalid plan accepted"
let checker = Sys.argv.(1)
let metal = metal_available ()
let configs = if metal then V.[Host,Host;GPU,GPU;GPU,Host;Host,GPU] else V.[Host,Host]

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
          let y = V.run c x in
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
  List.iter sample [0;1;2;31;32;33;257];
  let compile = Kernel.compile I32 [|"x",[|5|]|] in
  List.iter (fun k ->
    let p = compile k in
    reject (fun () -> V.compile ~checker p);
    close_program p)
    [[%scone fun x -> (x+1)*3]; [%scone fun x -> x*3+x];
     [%scone fun x -> let _unused=x+x in x*3+1]];
  let p = compile [%scone fun x -> x * (-7) + (-3)] in
  reject (fun () -> V.compile ~checker:"/usr/bin/true" p);
  let c = V.compile ~checker p in
  close_program p;
  require (bits (V.run c (tensor_i32 ~shape:[|5|] [|1l;2l;3l;4l;5l|])) =
           [|-10l;-17l;-24l;-31l;-38l|]) "signed constants";
  V.close c;
  Printf.printf "Verified i32 map and sum, %d device placements passed\n" (List.length configs)
