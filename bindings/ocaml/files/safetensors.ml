open Bigarray
module Json = Json
exception Malformed of string
type info = { dtype : string; shape : int array; bytes : int }
type entry = { info : info; start : int }
type t = { data : Scone.bytes; entries : (string, entry) Hashtbl.t; order : string list;
  metadata : (string * string) list }

let fail format = Printf.ksprintf (fun message -> raise (Malformed message)) format
(* The limit of the reference implementation. *)
let max_header = 100_000_000
let sizes = [
  "BOOL",1;"U8",1;"I8",1;"F8_E4M3",1;"F8_E5M2",1;"U16",2;"I16",2;"F16",2;"BF16",2;
  "U32",4;"I32",4;"F32",4;"U64",8;"I64",8;"F64",8;"C64",8]

let entry ~space name json =
  let field key = match Json.member key json with
    | Some value -> value
    | None -> fail "tensor %s has no %s" name key in
  let naturals key = match field key with
    | Json.List items -> List.map (function
      | Json.Int n when n >= 0 -> n
      | _ -> fail "%s of tensor %s must be natural numbers" key name) items
    | _ -> fail "%s of tensor %s must be a list" key name in
  let dtype = match field "dtype" with
    | Json.String s -> s
    | _ -> fail "dtype of tensor %s must be a string" name in
  let size = match List.assoc_opt dtype sizes with
    | Some size -> size
    | None -> fail "tensor %s has the unknown dtype %s" name dtype in
  let shape = naturals "shape" in
  let bytes =
    if List.mem 0 shape then 0
    else List.fold_left (fun total extent ->
      (* No product above the size of the file matters. *)
      if extent > space / total then fail "tensor %s is larger than the file" name;
      total * extent) size (if size > space then fail "tensor %s is larger than the file" name else shape) in
  match naturals "data_offsets" with
  | [start;stop] when start <= stop && stop <= space ->
    if stop - start <> bytes then fail "tensor %s has %d bytes, not %d" name (stop - start) bytes;
    { info = { dtype; shape = Array.of_list shape; bytes }; start }
  | [_;_] -> fail "tensor %s lies outside the file" name
  | _ -> fail "tensor %s needs two data_offsets" name

let map_file path =
  let fd = Unix.openfile path [Unix.O_RDONLY;Unix.O_CLOEXEC] 0 in
  Fun.protect ~finally:(fun () -> Unix.close fd) (fun () ->
    let size = (Unix.LargeFile.fstat fd).st_size in
    if size < 8L then fail "%s is shorter than eight bytes" path;
    array1_of_genarray (Unix.map_file fd Char c_layout false [|Int64.to_int size|]))

external get64 : Scone.bytes -> int -> int64 = "%caml_bigstring_get64"
let read path =
  let file = map_file path in
  let size = Array1.dim file in
  let header = get64 file 0 in
  let header =
    if header < 0L || header > Int64.of_int (min max_header (size - 8)) then
      fail "%s: header of %Lu bytes in a file of %d" path header size
    else Int64.to_int header in
  let text = String.init header (fun i -> Array1.get file (8 + i)) in
  if header = 0 || text.[0] <> '{' then fail "%s: the header does not start with {" path;
  let fields = match Json.parse text with
    | Json.Object fields -> fields
    | _ -> fail "%s: the header is not an object" path
    | exception Json.Malformed message -> fail "%s: %s" path message in
  let space = size - 8 - header in
  let entries = Hashtbl.create (List.length fields) and metadata = ref [] in
  List.iter (function
    | "__metadata__",Json.Object items ->
      metadata := List.map (function
        | name,Json.String value -> name,value
        | name,_ -> fail "metadata %s must be a string" name) items
    | "__metadata__",_ -> fail "metadata must be an object"
    | name,json -> Hashtbl.replace entries name (entry ~space name json)) fields;
  (* The elements cover the rest of the file without gap or overlap. *)
  let ordered = List.sort (fun (a,x) (b,y) ->
    compare (x.start,x.info.bytes,a) (y.start,y.info.bytes,b)) (List.of_seq (Hashtbl.to_seq entries)) in
  let stop = List.fold_left (fun next (name,{ start; info }) ->
    if start <> next then fail "tensor %s starts at %d, not %d" name start next;
    start + info.bytes) 0 ordered in
  if stop <> space then fail "%s: %d bytes belong to no tensor" path (space - stop);
  { data = Array1.sub file (8 + header) space; entries; order = List.map fst ordered;
    metadata = !metadata }

let names t = t.order
let mem t name = Hashtbl.mem t.entries name
let find t name = Hashtbl.find t.entries name
let info t name = let { info; _ } = find t name in { info with shape = Array.copy info.shape }
let metadata t = t.metadata
let dtype_name : type a. a Scone.dtype -> string = function
  | Scone.I32 -> "I32" | Scone.F32 -> "F32" | Scone.F16 -> "F16"
let tensor dtype t name =
  let { info; start } = find t name in
  if info.dtype <> dtype_name dtype then
    invalid_arg (Printf.sprintf "tensor %s is %s, not %s" name info.dtype (dtype_name dtype));
  Scone.tensor_of_bytes dtype ~shape:info.shape (Array1.sub t.data start info.bytes)
let any_tensor t name =
  match (find t name).info.dtype with
  | "I32" -> Scone.any_tensor (tensor Scone.I32 t name)
  | "F32" -> Scone.any_tensor (tensor Scone.F32 t name)
  | "F16" -> Scone.any_tensor (tensor Scone.F16 t name)
  | other -> invalid_arg (Printf.sprintf "tensor %s has the type %s, which Scone lacks" name other)

let header metadata tensors =
  let out = Buffer.create 4096 in
  let separator = ref '{' in
  let field name value =
    Buffer.add_char out !separator;
    separator := ',';
    Buffer.add_string out (Json.quote name ^ ":" ^ value) in
  let object_ items = "{" ^ String.concat "," (List.map (fun (k,v) -> Json.quote k ^ ":" ^ v) items) ^ "}" in
  if metadata <> [] then
    field "__metadata__" (object_ (List.map (fun (k,v) -> k,Json.quote v) metadata));
  let stop = List.fold_left (fun start (name,t) ->
    let stop = start + Array1.dim (Scone.tensor_bytes t) in
    let Scone.Dtype dtype = Scone.dtype t in
    let list items = "[" ^ String.concat "," (List.map string_of_int items) ^ "]" in
    field name (object_ ["dtype",Json.quote (dtype_name dtype);
      "shape",list (Array.to_list (Scone.shape t));"data_offsets",list [start;stop]]);
    stop) 0 tensors in
  ignore stop;
  if Buffer.length out = 0 then Buffer.add_char out '{';
  Buffer.add_char out '}';
  (* Elements start at a multiple of eight bytes. *)
  while Buffer.length out land 7 <> 0 do Buffer.add_char out ' ' done;
  Buffer.contents out

let rec write_all fd write length at =
  if at < length then write_all fd write length (at + write fd at (length - at))
let write ?(metadata=[]) path tensors =
  let names = "__metadata__" :: List.map fst tensors in
  if List.length (List.sort_uniq compare names) <> List.length names then
    invalid_arg "tensors need distinct names other than __metadata__";
  let keys = List.map fst metadata in
  if List.length (List.sort_uniq compare keys) <> List.length keys then invalid_arg "duplicate metadata";
  if not (List.for_all String.is_valid_utf_8 (names @ keys @ List.map snd metadata)) then
    invalid_arg "names and metadata must be UTF-8";
  let header = header metadata tensors in
  if String.length header > max_header then invalid_arg "too many tensors for one file";
  let start = Bytes.create (8 + String.length header) in
  Bytes.set_int64_le start 0 (Int64.of_int (String.length header));
  Bytes.blit_string header 0 start 8 (String.length header);
  let temporary = Printf.sprintf "%s.%d.tmp" path (Unix.getpid ()) in
  let fd = Unix.openfile temporary [Unix.O_WRONLY;Unix.O_CREAT;Unix.O_TRUNC;Unix.O_CLOEXEC] 0o644 in
  match
    Fun.protect ~finally:(fun () -> Unix.close fd) (fun () ->
      write_all fd (fun fd at n -> Unix.write fd start at n) (Bytes.length start) 0;
      List.iter (fun (_,t) ->
        let data = Scone.tensor_bytes t in
        write_all fd (fun fd at n -> Unix.write_bigarray fd data at n) (Array1.dim data) 0) tensors;
      Unix.fsync fd);
    Unix.rename temporary path
  with
  | () -> ()
  | exception e -> (try Unix.unlink temporary with Unix.Unix_error _ -> ()); raise e
