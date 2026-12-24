module Json = Safetensors.Json
type t = { numbers : (string, int) Hashtbl.t; tokens : string array; (* of bytes *)
  ranks : (string * string, int) Hashtbl.t; cache : (string, int list) Hashtbl.t }

(* The files write each byte as a character that can be seen: printable ones as
   themselves, and the others from U+0100 on, in order. *)
let characters =
  let visible b = (b >= 0x21 && b <= 0x7e) || (b >= 0xa1 && b <= 0xac) || b >= 0xae in
  let next = ref 0x100 in
  Array.init 256 (fun b -> if visible b then b else (incr next; !next - 1))
let bytes_of = Hashtbl.of_seq (Array.to_seqi characters |> Seq.map (fun (b,c) -> c,Char.chr b))
let unwritten token =
  let out = Buffer.create 8 in
  let rec run at =
    if at < String.length token then begin
      let d = String.get_utf_8_uchar token at in
      (match Hashtbl.find_opt bytes_of (Uchar.to_int (Uchar.utf_decode_uchar d)) with
       | Some byte when Uchar.utf_decode_is_valid d -> Buffer.add_char out byte
       | _ -> failwith (Printf.sprintf "token %S has a character that stands for no byte" token));
      run (at + Uchar.utf_decode_length d)
    end in
  run 0;
  Buffer.contents out

let special = "<|endoftext|>"
let create ~vocabulary ~merges =
  let items = match Json.parse vocabulary with
    | Json.Object items -> items
    | _ | exception Json.Malformed _ -> failwith "the vocabulary is not a JSON object" in
  let count = List.length items in
  let tokens = Array.make count None and numbers = Hashtbl.create count in
  List.iter (function
    | name,Json.Int n when n >= 0 && n < count && tokens.(n) = None ->
      let token = if name = special then name else unwritten name in
      tokens.(n) <- Some token;
      if name <> special then Hashtbl.replace numbers token n
    | name,_ -> failwith (Printf.sprintf "token %S has no number of its own" name)) items;
  let ranks = Hashtbl.create 65536 in
  String.split_on_char '\n' merges |> List.iteri (fun line text ->
    let text = if String.ends_with ~suffix:"\r" text then String.sub text 0 (String.length text - 1) else text in
    if text <> "" && not (line = 0 && String.starts_with ~prefix:"#version" text) then
      match String.split_on_char ' ' text with
      | [a;b] ->
        let a = unwritten a and b = unwritten b in
        if not (Hashtbl.mem numbers (a ^ b)) then
          failwith (Printf.sprintf "merge %d gives %S, which is no token" line (a ^ b));
        if not (Hashtbl.mem ranks (a,b)) then Hashtbl.add ranks (a,b) line
      | _ -> failwith (Printf.sprintf "merge %d is not a pair" line));
  for b = 0 to 255 do
    if not (Hashtbl.mem numbers (String.make 1 (Char.chr b))) then
      failwith (Printf.sprintf "byte %d is no token" b)
  done;
  { numbers; tokens = Array.map Option.get tokens; ranks; cache = Hashtbl.create 1024 }
let read path = In_channel.with_open_bin path In_channel.input_all
let load ~vocabulary ~merges = create ~vocabulary:(read vocabulary) ~merges:(read merges)
let size t = Array.length t.tokens

type kind = Letter | Number | Space | Other
let within ranges c =
  let rec search low high =
    low < high &&
    let middle = (low + high) / 2 in
    let first,last = ranges.(middle) in
    if c < first then search low middle else if c > last then search (middle+1) high else true in
  search 0 (Array.length ranges)
let kind c =
  if (c >= 9 && c <= 13) || c = 0x20 || c = 0x85 || c = 0xa0 || c = 0x1680 || (c >= 0x2000 && c <= 0x200a)
     || c = 0x2028 || c = 0x2029 || c = 0x202f || c = 0x205f || c = 0x3000 then Space
  else if within Unicode_classes.letters c then Letter
  else if within Unicode_classes.numbers c then Number
  else Other

(* The pattern of GPT-2:
   's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+ *)
let pieces text =
  let length = String.length text in
  let character at = (* its kind and the position after it *)
    let d = String.get_utf_8_uchar text at in
    kind (Uchar.to_int (Uchar.utf_decode_uchar d)),at + Uchar.utf_decode_length d in
  let rec run_of wanted at =
    if at >= length then at
    else match character at with
      | found,next when found = wanted -> run_of wanted next
      | _ -> at in
  let contraction at =
    List.find_opt (fun suffix ->
      at + String.length suffix <= length && String.sub text at (String.length suffix) = suffix)
      ["'s";"'t";"'re";"'ve";"'m";"'ll";"'d"] in
  let rec split at all =
    if at >= length then List.rev all
    else
      let take stop = split stop (String.sub text at (stop - at) :: all) in
      match contraction at with
      | Some suffix -> take (at + String.length suffix)
      | None ->
        let first,next = character at in
        let after_space = if text.[at] = ' ' && next < length then fst (character next) else Space in
        if first <> Space then take (run_of first at)
        else if after_space <> Space then take (run_of after_space next)
        else
          (* The last space before a word stays with it. *)
          let stop = run_of Space at in
          let rec last at = let next = snd (character at) in if next = stop then at else last next in
          let final = last at in
          take (if stop < length && final > at then final else stop) in
  split 0 []

(* Joins the most important pair, everywhere, until no pair is in the list. *)
let rec join ranks parts =
  let rec best found = function
    | a :: (b :: _ as rest) ->
      let found = match Hashtbl.find_opt ranks (a,b),found with
        | Some rank,Some (least,_) when rank >= least -> found
        | Some rank,_ -> Some (rank,(a,b))
        | None,_ -> found in
      best found rest
    | _ -> found in
  match best None parts with
  | None -> parts
  | Some (_,(a,b)) ->
    let rec merge = function
      | x :: y :: rest when x = a && y = b -> (a ^ b) :: merge rest
      | x :: rest -> x :: merge rest
      | [] -> [] in
    join ranks (merge parts)
let encode t text =
  List.concat_map (fun piece ->
    match Hashtbl.find_opt t.cache piece with
    | Some numbers -> numbers
    | None ->
      let bytes = List.init (String.length piece) (fun i -> String.make 1 piece.[i]) in
      let numbers = List.map (Hashtbl.find t.numbers) (join t.ranks bytes) in
      if Hashtbl.length t.cache < 65536 then Hashtbl.add t.cache piece numbers;
      numbers) (pieces text)
  |> Array.of_list
let decode t numbers =
  String.concat "" (Array.to_list (Array.map (fun n ->
    if n < 0 || n >= size t then invalid_arg "unknown token";
    t.tokens.(n)) numbers))
