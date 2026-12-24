(* Safetensors files and JSON: bytes written here by hand, exact round trips, and
   damaged files, which must be rejected before a tensor is read. *)
open Scone
module Json = Safetensors.Json
let require message ok = if not ok then failwith message
let path = Filename.temp_file "scone" ".safetensors"
let store bytes = Out_channel.with_open_bin path (fun out -> output_string out bytes)
let little n = String.init 8 (fun i -> Char.chr ((n lsr (8*i)) land 255))
let file header data = little (String.length header) ^ header ^ data

(* The format as its specification shows it. *)
let format () =
  store (file {|{"b":{"dtype":"F16","shape":[2,2],"data_offsets":[8,16]},"__metadata__":{"made by":"h\u00e4nd"},"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"n":{"dtype":"I32","shape":[],"data_offsets":[16,20]},"wide":{"dtype":"F64","shape":[1],"data_offsets":[20,28]},"none":{"dtype":"F32","shape":[3,0],"data_offsets":[20,20]}}  |}
    ("\x00\x00\x80\x3f\x01\x00\xc0\x7f" ^ "\x00\x3c\x00\xc0\x01\x00\x00\x7c" ^ "\xfe\xff\xff\xff" ^ "\x00\x00\x00\x00\x00\x00\xf0\x3f"));
  let f = Safetensors.read path in
  require "order" (Safetensors.names f = ["a";"b";"n";"none";"wide"]);
  require "metadata" (Safetensors.metadata f = ["made by","h\xc3\xa4nd"]);
  require "f32 bits" (bits (Safetensors.tensor F32 f "a") = [|0x3f800000l;0x7fc00001l|]);
  let b = Safetensors.tensor F16 f "b" in
  require "f16" (shape b = [|2;2|] && values_f16 b = [|1.;-2.;0x1p-24;infinity|]);
  require "scalar" (bits (Safetensors.any_tensor f "n") = [|-2l|]);
  require "empty" (shape (Safetensors.any_tensor f "none") = [|3;0|]);
  require "information" (Safetensors.info f "wide" = { dtype = "F64"; shape = [|1|]; bytes = 8 });
  let invalid g = match g () with exception (Invalid_argument _ | Not_found) -> true | _ -> false in
  require "types" (invalid (fun () -> Safetensors.any_tensor f "wide")
    && invalid (fun () -> Safetensors.any_tensor f "missing"));
  require "typed" (match Safetensors.tensor I32 f "a" with exception Invalid_argument _ -> true | _ -> false)

let damaged () =
  let tensor ?(name="a") dtype shape start stop =
    Printf.sprintf {|"%s":{"dtype":"%s","shape":%s,"data_offsets":[%s,%s]}|} name dtype shape start stop in
  let one = tensor "F32" "[2]" "0" "8" and data = String.make 8 'x' in
  let valid = file ("{" ^ one ^ "}") data in
  store valid; ignore (Safetensors.read path);
  let rejected name bytes =
    store bytes;
    match Safetensors.read path with
    | exception Safetensors.Malformed _ -> ()
    | _ -> failwith ("accepted: " ^ name) in
  (* Every shorter file, and one byte more. *)
  for n = 0 to String.length valid - 1 do rejected "truncated" (String.sub valid 0 n) done;
  rejected "longer" (valid ^ "x");
  List.iter (fun (name,header) -> rejected name (file header data)) [
    "no object","[]"; "empty","{}"; "leading space"," {" ^ one ^ "}"; "text after","{" ^ one ^ "}}";
    "duplicate","{" ^ one ^ "," ^ one ^ "}";
    "overlap","{" ^ one ^ "," ^ tensor ~name:"b" "F32" "[1]" "4" "8" ^ "}";
    "same place","{" ^ one ^ "," ^ tensor ~name:"b" "F32" "[2]" "0" "8" ^ "}";
    "gap","{" ^ tensor "F32" "[1]" "4" "8" ^ "}";
    "hole at the end","{" ^ tensor "F32" "[1]" "0" "4" ^ "}";
    "outside","{" ^ tensor "F32" "[4]" "0" "16" ^ "}";
    "far outside","{" ^ tensor "F32" "[2]" "4611686018427387896" "4611686018427387903" ^ "}";
    "too large for an int","{" ^ tensor "F32" "[2]" "0" "9223372036854775808" ^ "}";
    "negative","{" ^ tensor "F32" "[2]" "-8" "0" ^ "}"; "reversed","{" ^ tensor "F32" "[2]" "8" "0" ^ "}";
    "fraction","{" ^ tensor "F32" "[2]" "0" "8.0" ^ "}";
    "size","{" ^ tensor "F32" "[3]" "0" "8" ^ "}"; "size of the type","{" ^ tensor "F16" "[2]" "0" "8" ^ "}";
    "negative extents","{" ^ tensor "F32" "[-1,-2]" "0" "8" ^ "}";
    (* 2^62 * 4 and 2^32 * 2^32 wrap to small numbers. *)
    "wrapping extent","{" ^ tensor "F32" "[4611686018427387904]" "0" "8" ^ "}";
    "wrapping product","{" ^ tensor "F32" "[4294967296,4294967296,2]" "0" "8" ^ "}";
    "wrapping to zero","{" ^ tensor "F32" "[4611686018427387904]" "0" "0" ^ "," ^ tensor ~name:"b" "F32" "[2]" "0" "8" ^ "}";
    "unknown type","{" ^ tensor "F33" "[2]" "0" "8" ^ "}";
    "one offset",{|{"a":{"dtype":"F32","shape":[2],"data_offsets":[0]}}|};
    "no shape",{|{"a":{"dtype":"F32","data_offsets":[0,8]}}|};
    "shape",{|{"a":{"dtype":"F32","shape":2,"data_offsets":[0,8]}}|};
    "dtype",{|{"a":{"dtype":1,"shape":[2],"data_offsets":[0,8]}}|};
    "tensor",{|{"a":[]}|}; "metadata",{|{"__metadata__":{"a":1},|} ^ one ^ "}";
    "deep","{" ^ one ^ {|,"b":|} ^ String.make 100000 '[' ^ "}"];
  rejected "huge header" ("\xff\xff\xff\xff\xff\xff\xff\x7f" ^ "{}");
  rejected "negative header" ("\xff\xff\xff\xff\xff\xff\xff\xff" ^ "{}");
  (* Damage anywhere is rejected or leaves tensors inside the file. *)
  let random = Random.State.make [|5|] in
  let accepted = ref 0 in
  for _ = 1 to 20000 do
    let bytes = Bytes.of_string valid in
    for _ = 0 to Random.State.int random 3 do
      Bytes.set bytes (Random.State.int random (Bytes.length bytes)) (Char.chr (Random.State.int random 256))
    done;
    store (Bytes.to_string bytes);
    match Safetensors.read path with
    | f ->
      incr accepted;
      List.iter (fun name ->
        match Safetensors.any_tensor f name with
        | t -> require "elements" (Array.length (bits t) * 4 = 8 || Array.length (bits t) * 2 = 8)
        | exception Invalid_argument _ -> ()) (Safetensors.names f)
    | exception Safetensors.Malformed _ -> ()
  done;
  require "some damage only changes elements" (!accepted > 100)

let round_trip () =
  let random = Random.State.make [|8|] in
  let word () = Random.State.bits32 random in
  let tensors = List.init 40 (fun i ->
    let shape = Array.init (Random.State.int random 5) (fun _ -> Random.State.int random 5) in
    let values = Array.init (Array.fold_left ( * ) 1 shape) (fun _ -> word ()) in
    Printf.sprintf "t%d \"%s\"" i (if i = 3 then "\xe2\x82\xac\n" else "x"),
    match i mod 3 with
    | 0 -> any_tensor (tensor_bits F32 ~shape values)
    | 1 -> any_tensor (tensor_bits I32 ~shape values)
    | _ -> any_tensor (tensor_bits F16 ~shape (Array.map (Int32.logand 0xffffl) values))) in
  let metadata = ["step","12";"\"quoted\"","\\ \t"] in
  Safetensors.write ~metadata path tensors;
  let f = Safetensors.read path in
  require "written metadata" (Safetensors.metadata f = metadata);
  require "written names" (List.sort compare (Safetensors.names f) = List.sort compare (List.map fst tensors));
  List.iter (fun (name,t) ->
    let read = Safetensors.any_tensor f name in
    require "written tensor" (dtype read = dtype t && shape read = shape t && bits read = bits t)) tensors;
  (* A new file replaces the old one, whose mapping stays valid. *)
  Safetensors.write path [];
  require "empty file" (Safetensors.names (Safetensors.read path) = []);
  List.iter (fun (name,t) -> require "mapped" (bits (Safetensors.any_tensor f name) = bits t)) tensors;
  let t = snd (List.hd tensors) in
  List.iter (fun items -> match Safetensors.write path items with
    | exception Invalid_argument _ -> ()
    | () -> failwith "accepted names") [["a",t;"a",t];["__metadata__",t];["\xff",t]];
  require "a failed write changes nothing" (Safetensors.names (Safetensors.read path) = []);
  match Safetensors.write "/nonexistent/x" [] with
  | exception Unix.Unix_error _ -> ()
  | () -> failwith "accepted a missing directory"

let json () =
  require "values" (Json.parse {| {"a":[1,-0,2.5e1,true,false,null,"\u00e9\ud83d\ude00\"\\\/\n"],"":{}} |}
    = Json.(Object ["a",List [Int 1;Int 0;Float 25.;Bool true;Bool false;Null;String "\xc3\xa9\xf0\x9f\x98\x80\"\\/\n"];"",Object []]));
  require "large" (Json.parse "123456789012345678901234567890" = Json.Float 123456789012345678901234567890.);
  let text = "a\"\\\n\001\xe2\x82\xac" in
  require "quoted" (Json.parse (Json.quote text) = Json.String text);
  List.iter (fun text -> match Json.parse text with
    | exception Json.Malformed _ -> ()
    | _ -> failwith ("accepted JSON " ^ text))
    ["";"{";"[1,]";"{\"a\"}";"01";"1.";"-";"+1";".5";"1e";"nul";"'a'";"\"\\x\"";"\"\\ud800\"";"\"\\udc00\"";
     "\"\\ud800\\u0041\"";"\"\n\"";"\"\xff\"";"\"";"1 2";"{\"a\":1,\"a\":2}";"NaN";"\"\\u12g4\"";"[1";"\000"]

let () =
  Fun.protect ~finally:(fun () -> Sys.remove path) (fun () ->
    json (); format (); damaged (); round_trip ());
  print_endline "Safetensors: format, round trips, damaged files and JSON passed"
