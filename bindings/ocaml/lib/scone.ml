open Bigarray
type i32
type !'precision floating
type single
type half
type f32 = single floating
type f16 = half floating
type any
type _ dtype = I32 : i32 dtype | F32 : f32 dtype | F16 : f16 dtype
type any_dtype = Dtype : 'a dtype -> any_dtype [@@unboxed]
(* Elements in memory, at a byte offset. *)
type bytes = (char, int8_unsigned_elt, c_layout) Array1.t
external set16 : bytes -> int -> int -> unit = "%caml_bigstring_set16"
external set32 : bytes -> int -> int32 -> unit = "%caml_bigstring_set32"
external get16 : bytes -> int -> int = "%caml_bigstring_get16"
external get32 : bytes -> int -> int32 = "%caml_bigstring_get32"
(* The nearest f16 value, or the even one of two. *)
let half_bits x =
  let sign = if Float.sign_bit x then 0x8000 else 0 and a = Float.abs x in
  if Float.is_nan a then sign lor 0x7e00
  else if a >= 65520. then sign lor 0x7c00
  else begin
    let exponent = if a < 0x1p-14 then -14 else snd (Float.frexp a) - 1 in
    let units = Float.ldexp a (10 - exponent) in
    let below = Float.to_int units in
    let rest = units -. Float.of_int below in
    let n = if rest > 0.5 || (rest = 0.5 && below land 1 = 1) then below + 1 else below in
    sign lor (((exponent + 14) lsl 10) + n)
  end
let of_half_bits bits =
  let exponent = (bits lsr 10) land 31 and fraction = Float.of_int (bits land 0x3ff) in
  let magnitude =
    if exponent = 31 then (if fraction = 0. then infinity else nan)
    else if exponent = 0 then Float.ldexp fraction (-24)
    else Float.ldexp (fraction +. 1024.) (exponent - 25) in
  if bits land 0x8000 <> 0 then -.magnitude else magnitude
type backend = CPU | Metal | Resident | Optimized
type kernel = Baseline | Tiled16 | Blocked | Auto | Measured | Fast
let kernel_code = function Baseline -> 0 | Tiled16 -> 1 | Blocked -> 2 | Auto -> 3 | Measured -> 4 | Fast -> 5
exception Error of int * string
let () = Callback.register_exception "sconeml.error" (Error (0, ""))
(* If proofs are required, only checked programs run. Each native function that
   starts work is hidden behind one of the same name that takes a permit. *)
let proofs_required = Atomic.make false
type permit = Unchecked | Checked
let permitted permit =
  if permit = Unchecked && Atomic.get proofs_required then
    invalid_arg "this process runs only programs with a proof"
type builder_owner
type program_owner
type result_owner
external abi_version : unit -> int = "scone_abi_version"
external metal_available : unit -> bool = "scone_metal_available"
external create_raw : int -> (string * int array * int) array -> builder_owner = "scone_create"
external close_builder_raw : builder_owner -> unit = "scone_close_builder"
external label_raw : builder_owner -> string -> unit = "scone_label"
external input_raw : builder_owner -> int -> int = "scone_input"
external constant_raw : builder_owner -> int -> int32 -> int = "scone_constant"
external cast_raw : builder_owner -> int -> int -> int = "scone_cast"
external binary_raw : builder_owner -> int -> int -> int -> int = "scone_binary"
external unary_raw : builder_owner -> int -> int -> int = "scone_unary"
external select_raw : builder_owner -> int -> int -> int -> int = "scone_select"
external reduce_raw : builder_owner -> int -> int -> int option -> int = "scone_reduce"
external transpose_raw : builder_owner -> int -> int array option -> int = "scone_transpose"
external reshape_raw : builder_owner -> int -> int array -> int = "scone_reshape"
external broadcast_raw : builder_owner -> int -> int array -> int = "scone_broadcast"
external slice_raw : builder_owner -> int -> int -> int -> int -> int = "scone_slice"
external concat_raw : builder_owner -> int array -> int -> int = "scone_concat"
external gather_raw : builder_owner -> int -> int -> int -> int = "scone_gather"
external scatter_add_raw : builder_owner -> int -> int -> int -> int -> int = "scone_scatter_add"
external range_raw : builder_owner -> int -> int -> int = "scone_range"
external gradients_raw : builder_owner -> int -> int array -> int array = "scone_gradients"
external shape_raw : builder_owner -> int -> int array = "scone_shape"
external finish_raw : builder_owner -> int array -> program_owner = "scone_finish"
external verify_raw : program_owner -> unit = "scone_verify"
external close_program_raw : program_owner -> unit = "scone_close_program"
external execute_raw : program_owner -> (string * int array * bytes * int) array ->
  int -> int -> result_owner array = "scone_execute"
let execute_raw permit program = permitted permit; execute_raw program
external read_result : result_owner -> int * int array * bytes = "scone_read_result"
external close_result : result_owner -> unit = "scone_close_result"
let () = if abi_version () <> 1 then failwith "SconeML C ABI 1 required"
let dtype_code : type a. a dtype -> int = function I32 -> 0 | F32 -> 1 | F16 -> 2
let element_bytes code = if code = 2 then 2 else 4
let dtype_name code = if code < 0 then "no tensor type" else [|"i32";"f32";"f16"|].(code)
(* Type parameters describe `code`, except `any`: then only the code tells. *)
type 'a builder = { raw : builder_owner; code : int; mutex : Mutex.t; inputs : (string * int) array;
  label : string ref (* of new nodes *) }
type 'a expr = { owner : 'a builder; id : int }
type 'a program = { program : program_owner; mutex : Mutex.t; signature : (string * int) array;
  result : int (* the code of the first result *) }
type 'a tensor = { dimensions : int array; type_ : int; data : bytes }
(* No signal handler runs between taking the lock and the code that gives it back. *)
let with_lock = Mutex.protect
let create_mixed dtype signature =
  let signature = Array.map (fun (name, Dtype t, shape) -> name, Array.copy shape, dtype_code t) signature in
  { raw = create_raw (dtype_code dtype) signature; code = dtype_code dtype; mutex = Mutex.create (); label = ref "";
    inputs = Array.map (fun (name,_,code) -> name,code) signature }
let create dtype signature =
  create_mixed dtype (Array.map (fun (name,shape) -> name, Dtype dtype, shape) signature)
let close_builder (b : 'a builder) = with_lock b.mutex (fun () -> close_builder_raw b.raw)
(* The same graph, whose constants, ranges and inputs have another type. *)
let retype code (b : 'a builder) : 'b builder =
  { b with code }
let using dtype b = retype (dtype_code dtype) b
(* The innermost source position, which `Kernel.at` answers. *)
type _ Effect.t += Position : string Effect.t
let extend (owner : 'a builder) make =
  let position = try Effect.perform Position with Effect.Unhandled Position -> "" in
  with_lock owner.mutex (fun () ->
    if position <> !(owner.label) then begin
      label_raw owner.raw position;
      owner.label := position
    end;
    make owner.raw)
let node (owner : 'a builder) make : 'a expr = { owner; id = extend owner make }
let input (owner : 'a builder) index =
  let a = node owner (fun raw -> input_raw raw index) in
  if snd owner.inputs.(index) <> owner.code then
    invalid_arg (Printf.sprintf "input %s is %s, not %s" (fst owner.inputs.(index))
      (dtype_name (snd owner.inputs.(index))) (dtype_name owner.code));
  a
let input_as dtype b index = input (using dtype b) index
let constant_bits (owner : 'a builder) bits = node owner (fun raw -> constant_raw raw owner.code bits)
let i32 b x = constant_bits (using I32 b) x
let f32 b x =
  let bits = Int32.bits_of_float x in
  let exp = Int32.logand bits 0x7f800000l in
  let frac = Int32.logand bits 0x007fffffl in
  let bits = if exp = 0l && frac <> 0l then Int32.logand bits 0x80000000l else bits in
  constant_bits (using F32 b) bits
let f16 b x = constant_bits (using F16 b) (Int32.of_int (half_bits x))
let any (a : 'a expr) : any expr = { owner = retype a.owner.code a.owner; id = a.id }
let typed dtype (a : any expr) =
  if a.owner.code <> dtype_code dtype then
    invalid_arg (Printf.sprintf "the value is %s, not %s" (dtype_name a.owner.code) (dtype_name (dtype_code dtype)));
  { owner = using dtype a.owner; id = a.id }
let cast dtype (a : 'a expr) =
  node (using dtype a.owner) (fun raw -> cast_raw raw a.id (dtype_code dtype))
let to_i32 a = cast I32 a
let to_f32 a = cast F32 a
let to_f16 a = cast F16 a
let same a b =
  if a.owner.raw != b.owner.raw then invalid_arg "SconeML operands belong to different builders"
let binary op a b = same a b; node a.owner (fun raw -> binary_raw raw op a.id b.id)
let add a b = binary 2 a b
let sub a b = binary 3 a b
let mul a b = binary 4 a b
let matmul (a : 'p floating expr) (b : 'p floating expr) = binary 5 a b
let div (a : 'p floating expr) (b : 'p floating expr) = binary 7 a b
let minimum a b = binary 8 a b
let maximum a b = binary 9 a b
let less a b = binary 10 a b
let equal a b = binary 11 a b
let unary op a = node a.owner (fun raw -> unary_raw raw op a.id)
let square_root (a : 'p floating expr) = unary 15 a
let exponential (a : 'p floating expr) = unary 16 a
let logarithm (a : 'p floating expr) = unary 17 a
let hyperbolic_tangent (a : 'p floating expr) = unary 18 a
let select condition a b =
  same condition a; same a b;
  node a.owner (fun raw -> select_raw raw condition.id a.id b.id)
(* An integer in the type of the builder. *)
let integer (owner : 'a builder) value =
  constant_bits owner (match owner.code with
    | 0 -> value
    | 1 -> Int32.bits_of_float (Int32.to_float value)
    | _ -> Int32.of_int (half_bits (Int32.to_float value)))
let constant_like (a : 'a expr) value = integer a.owner value
let neg a = let minus_one = constant_like a (-1l) in mul a minus_one
let less_equal a b = let l = less a b in let e = equal a b in maximum l e
let not_equal a b = let e = equal a b in let one = constant_like a 1l in sub one e
let dims a = with_lock a.owner.mutex (fun () -> shape_raw a.owner.raw a.id)
(* Axes from -rank to -1 count from the end. The library checks the others. *)
let position a axis = if axis < 0 then axis + Array.length (dims a) else axis
let dim a axis =
  let dims = dims a in
  let axis = if axis < 0 then axis + Array.length dims else axis in
  if axis < 0 || axis >= Array.length dims then invalid_arg "axis is outside the rank";
  dims.(axis)
let reshape ~shape a = node a.owner (fun raw -> reshape_raw raw a.id shape)
let reduce op ?axis ?(keep=false) a =
  let axis = Option.map (position a) axis in
  let result = node a.owner (fun raw -> reduce_raw raw op a.id axis) in
  if not keep then result
  else reshape result ~shape:(Array.mapi (fun i extent ->
    if axis = None || axis = Some i then 1 else extent) (dims a))
let sum ?axis ?keep a = reduce 6 ?axis ?keep a
let reduce_min ?axis ?keep a = reduce 19 ?axis ?keep a
let reduce_max ?axis ?keep a = reduce 20 ?axis ?keep a
let transpose ?axes a =
  let axes = Option.map (Array.map (position a)) axes in
  node a.owner (fun raw -> transpose_raw raw a.id axes)
let broadcast ~shape a = node a.owner (fun raw -> broadcast_raw raw a.id shape)
let slice ~axis ?(start=0) ?stop a =
  let extent = dim a axis in
  let index i = if i < 0 then i + extent else i in
  let stop = match stop with None -> extent | Some stop -> index stop in
  let axis = position a axis in
  node a.owner (fun raw -> slice_raw raw a.id axis (index start) stop)
let rec concat ~axis = function
  | [] -> invalid_arg "concat needs an operand"
  | first :: _ as operands ->
    List.iter (same first) operands;
    let axis = position first axis in
    let join operands =
      let ids = Array.of_list (List.map (fun a -> a.id) operands) in
      node first.owner (fun raw -> concat_raw raw ids axis) in
    (* One node takes 8 operands. *)
    let rec groups = function
      | [] -> []
      | rest -> List.filteri (fun i _ -> i < 8) rest
                :: groups (List.filteri (fun i _ -> i >= 8) rest) in
    match groups operands with
    | [operands] -> join operands
    | groups -> concat ~axis (List.map join groups)
let gather ~axis a indices =
  same a indices;
  let axis = position a axis in
  node a.owner (fun raw -> gather_raw raw a.id indices.id axis)
let scatter_add ~axis ~size a indices =
  same a indices;
  let rank = Array.length (dims a) - Array.length (dims indices) + 1 in
  let axis = if axis < 0 then axis + rank else axis in
  node a.owner (fun raw -> scatter_add_raw raw a.id indices.id axis size)
let range (owner : 'a builder) count = node owner (fun raw -> range_raw raw owner.code count)
let gradients (loss : 'p floating expr) (values : 'q floating expr array) =
  Array.iter (same loss) values;
  extend loss.owner (fun raw -> gradients_raw raw loss.id (Array.map (fun a -> a.id) values))
  |> Array.map2 (fun a id -> { owner = a.owner; id }) values
let finish_owned results : 'a program =
  if results = [||] then invalid_arg "a program needs a result";
  let owner = results.(0).owner in
  Array.iter (same results.(0)) results;
  with_lock owner.mutex (fun () ->
    { program = finish_raw owner.raw (Array.map (fun a -> a.id) results);
      mutex = Mutex.create (); signature = owner.inputs; result = owner.code })
let finish_any (results : any expr array) : any program = finish_owned results
let finish_all (results : 'a expr array) : 'a program =
  let check code =
    if code <> results.(0).owner.code then
      invalid_arg "inputs and results have different types; use the function for any" in
  if results <> [||] then begin
    Array.iter (fun a -> check a.owner.code) results;
    Array.iter (fun (_,code) -> check code) results.(0).owner.inputs
  end;
  finish_owned results
let finish a = finish_all [|a|]
let verify p = with_lock p.mutex (fun () -> verify_raw p.program)
let close_program p = with_lock p.mutex (fun () -> close_program_raw p.program)
let elements shape =
  if Array.length shape > 8 then invalid_arg "tensor rank must be at most 8";
  Array.iter (fun d -> if d < 0 || Int64.of_int d > 0xffffffffL then invalid_arg "invalid tensor extent") shape;
  Array.fold_right (fun d count ->
    if d <> 0 && count > Int64.div 0xffffffffL (Int64.of_int d) then invalid_arg "tensor count exceeds u32";
    Int64.mul (Int64.of_int d) count) shape 1L |> Int64.to_int
let store code data i bits =
  if code = 2 then set16 data (2 * i) (Int32.to_int bits) else set32 data (4 * i) bits
let load code data i =
  if code = 2 then Int32.of_int (get16 data (2 * i)) else get32 data (4 * i)
let make_tensor dtype ~shape values bits : 'a tensor =
  let type_ = dtype_code dtype and count = elements shape in
  if Array.length values <> count then invalid_arg "tensor storage count does not match shape";
  let data = Array1.create char c_layout (element_bytes type_ * count) in
  Array.iteri (fun i x -> store type_ data i (bits x)) values;
  { dimensions = Array.copy shape; type_; data }
let tensor_bits dtype ~shape values = make_tensor dtype ~shape values Fun.id
let tensor_i32 ~shape values = tensor_bits I32 ~shape values
let tensor_f32 ~shape values = make_tensor F32 ~shape values Int32.bits_of_float
let tensor_f16 ~shape values = make_tensor F16 ~shape values (fun x -> Int32.of_int (half_bits x))
let shape t = Array.copy t.dimensions
let any_dtype code = match code with 0 -> Dtype I32 | 1 -> Dtype F32 | _ -> Dtype F16
let dtype (t : 'a tensor) = any_dtype t.type_
let bits t = Array.init (elements t.dimensions) (load t.type_ t.data)
let values_f32 (t : f32 tensor) = Array.init (elements t.dimensions) (fun i -> Int32.float_of_bits (get32 t.data (4 * i)))
let values_f16 (t : f16 tensor) = Array.init (elements t.dimensions) (fun i -> of_half_bits (get16 t.data (2 * i)))
let tensor_bytes (t : 'a tensor) = t.data
let tensor_of_bytes dtype ~shape data : 'a tensor =
  let type_ = dtype_code dtype in
  if Array1.dim data <> element_bytes type_ * elements shape then
    invalid_arg "tensor storage size does not match shape";
  { dimensions = Array.copy shape; type_; data }
let any_tensor (t : 'a tensor) : any tensor = { dimensions = t.dimensions; type_ = t.type_; data = t.data }
let mismatch code dtype =
  if code <> dtype_code dtype then
    invalid_arg (Printf.sprintf "the tensor is %s, not %s" (dtype_name code) (dtype_name (dtype_code dtype)))
let typed_tensor (dtype : 'a dtype) (t : any tensor) : 'a tensor =
  mismatch t.type_ dtype;
  { dimensions = t.dimensions; type_ = t.type_; data = t.data }
(* The library knows only sizes, so tensors of any type are checked here. *)
let check_inputs signature codes =
  Array.iter (fun (name,code) ->
    Array.iter (fun (expected,wanted) ->
      if name = expected && code <> wanted then
        invalid_arg (Printf.sprintf "input %s is %s, not %s" name (dtype_name code) (dtype_name wanted))) signature) codes
let arguments signature inputs =
  check_inputs signature (Array.map (fun (name,(t : 'a tensor)) -> name,t.type_) inputs);
  Array.map (fun (name,(t : 'a tensor)) -> name,t.dimensions,t.data,element_bytes t.type_) inputs
(* Reads and releases the results of one execution. *)
let take results : 'a tensor array =
  Fun.protect ~finally:(fun () -> Array.iter close_result results) (fun () ->
    Array.map (fun result ->
      let type_,dimensions,data = read_result result in
      { dimensions; type_; data }) results)
let single = function
  | [|result|] -> result
  | _ -> invalid_arg "the program has several results"
let execute_all ?(backend=CPU) ?(kernel=Auto) p inputs =
  let args = arguments p.signature inputs in
  let backend = match backend with CPU -> 0 | Metal -> 1 | Resident -> 2 | Optimized -> 3 in
  let kernel = kernel_code kernel in
  take (with_lock p.mutex (fun () -> execute_raw Unchecked p.program args backend kernel))
let execute ?backend ?kernel p inputs = single (execute_all ?backend ?kernel p inputs)

module Kernel = struct
  type 'a t =
    | Definition of string list * ('a builder -> 'a expr)
    | Results of string list * ('a builder -> 'a expr array)
    | Mixed of (string * any_dtype option) list * ('a builder -> any expr array)
  let make names construct = Definition (Array.to_list names, construct)
  let make_all names construct = Results (Array.to_list names, construct)
  let at file line column f =
    let position = Printf.sprintf "%s:%d:%d" file line column in
    let prefix message = position ^ ": " ^ message in
    try Effect.Deep.match_with f () {
      retc = Fun.id; exnc = raise;
      effc = fun (type b) (e : b Effect.t) -> match e with
        | Position -> Some (fun (k : (b, _) Effect.Deep.continuation) -> Effect.Deep.continue k position)
        | _ -> None }
    with
    | Error (code,message) -> raise (Error (code,prefix message))
    | Invalid_argument message -> raise (Invalid_argument (prefix message))
  let integer = integer
  let host builder value =
    if Int32.to_int (Int32.of_int value) <> value then invalid_arg "integer outside the i32 range";
    integer builder (Int32.of_int value)
  let builder a = a.owner
  let build dtype signature definition finish =
    let unmarked = List.map (fun name -> name, None) in
    let inputs, construct = match definition with
      | Definition (names, construct) -> unmarked names, fun builder -> [|any (construct builder)|]
      | Results (names, construct) -> unmarked names, fun builder -> Array.map any (construct builder)
      | Mixed (inputs, construct) -> inputs, construct in
    if List.length inputs > 1024 then invalid_arg "kernel input limit exceeded";
    let seen = Hashtbl.create (List.length inputs) in
    List.iter (fun (name,_) ->
      if Hashtbl.mem seen name then invalid_arg "duplicate kernel input name";
      Hashtbl.add seen name ()) inputs;
    if Array.length signature <> List.length inputs then
      invalid_arg "kernel signature must contain exactly the declared inputs";
    let signature = Array.map (fun (name,marked) ->
      match Array.to_list signature |> List.filter (fun (n,_) -> n = name) with
      | [_,shape] -> name, Option.value marked ~default:(Dtype dtype), shape
      | _ -> invalid_arg ("kernel requires exactly one input named " ^ name)) (Array.of_list inputs) in
    let builder = create_mixed dtype signature in
    Fun.protect ~finally:(fun () -> close_builder builder) (fun () ->
      let results = construct builder in
      if Array.exists (fun result -> result.owner.raw != builder.raw) results then
        invalid_arg "kernel returned an expression from another builder";
      finish results)
  let compile dtype signature definition =
    build dtype signature definition (fun results -> finish_all (Array.map (typed dtype) results))
  let compile_any dtype signature definition = build dtype signature definition finish_any
end

module Compute = struct
  type u32
  type nonrec f16 = f16
  type two
  type four
  type (!'a, !'width) vector
  type 'a x2 = ('a, two) vector
  type 'a x4 = ('a, four) vector
  type ('a, 'host) element =
    | I32 : (i32, int32) element
    | U32 : (u32, int) element
    | F32 : (f32, float) element
    | F16 : (f16, float) element
    | X2 : ('a, 'host) element -> ('a x2, 'host array) element
    | X4 : ('a, 'host) element -> ('a x4, 'host array) element
  type _ kind = Bool : bool kind | Number : ('a, 'host) element -> 'a kind
  (* Expressions and statements are text of docs/kernels.md. *)
  type 'a exp = { text : string; kind : 'a kind }
  type ('a, 'access) array = { name : string; element : 'a kind }
  type 'a input = ('a, [ `read ]) array
  type 'a output = ('a, [ `read | `write | `atomic ]) array
  type 'a shared = 'a output
  type 'a local = ('a, [ `read | `write ]) array
  type 'a var = { variable : string; content : 'a kind }

  let rec element_name : type a h. (a, h) element -> string = function
    | I32 -> "i32" | U32 -> "u32" | F32 -> "f32" | F16 -> "f16"
    | X2 (X2 _ | X4 _) | X4 (X2 _ | X4 _) -> invalid_arg "the components of a vector are numbers"
    | X2 e -> element_name e ^ "x2"
    | X4 e -> element_name e ^ "x4"
  let rec element_size : type a h. (a, h) element -> int = function
    | F16 -> 2 | I32 | U32 | F32 -> 4
    | X2 e -> 2 * element_size e
    | X4 e -> 4 * element_size e
  let kind_name : type a. a kind -> string = function
    | Bool -> "bool" | Number e -> element_name e
  let u32_kind = Number U32
  (* The 32 bits of a parameter. *)
  let bits_of : type a h. (a, h) element -> h -> int = fun element x ->
    match element with
    | X2 _ | X4 _ -> invalid_arg "a parameter is a single number"
    | F16 -> half_bits x
    | I32 -> Int32.to_int x land 0xffffffff
    | F32 -> Int32.to_int (Int32.bits_of_float x) land 0xffffffff
    | U32 ->
      if x < 0 || x > 0xffffffff then invalid_arg "value is outside the u32 range";
      x
  (* Values in memory, at a byte offset. *)
  let rec encode : type a h. (a, h) element -> bytes -> int -> h -> unit = fun element data at x ->
    let components : type b k. (b, k) element -> int -> k Stdlib.Array.t -> unit = fun e width x ->
      if Array.length x <> width then invalid_arg "a vector value has another number of components";
      Array.iteri (fun i x -> encode e data (at + i * element_size e) x) x in
    match element with
    | I32 -> set32 data at x
    | F32 -> set32 data at (Int32.bits_of_float x)
    | U32 -> set32 data at (Int32.of_int (bits_of U32 x))
    | F16 -> set16 data at (half_bits x)
    | X2 e -> components e 2 x
    | X4 e -> components e 4 x
  let rec decode : type a h. (a, h) element -> bytes -> int -> h = fun element data at ->
    match element with
    | I32 -> get32 data at
    | F32 -> Int32.float_of_bits (get32 data at)
    | U32 -> Int32.to_int (get32 data at) land 0xffffffff
    | F16 -> of_half_bits (get16 data at)
    | X2 e -> Array.init 2 (fun i -> decode e data (at + i * element_size e))
    | X4 e -> Array.init 4 (fun i -> decode e data (at + i * element_size e))

  module Buffer = struct
    type owner
    external create_raw : int -> owner = "scone_buffer_create"
    external close_raw : owner -> unit = "scone_buffer_close"
    (* Offsets in bytes. *)
    external write_raw : owner -> int -> ('x, 'y, c_layout) Array1.t -> unit = "scone_buffer_write"
    external read_raw : owner -> int -> ('x, 'y, c_layout) Array1.t -> unit = "scone_buffer_read"
    type memory = { handle : owner; id : int; size : int; guard : Mutex.t }
    (* The code of the elements' dtype, or -1 for other elements. *)
    type !'a t = { memory : memory; count : int; code : int }
    let ids = Atomic.make 0
    let code : type a h. (a, h) element -> int = function I32 -> 0 | F32 -> 1 | F16 -> 2 | _ -> -1
    let make ~code ~size count =
      if count < 0 || count > 0xffffffff then invalid_arg "invalid buffer size";
      let size = size * count in
      { memory = { handle = create_raw size; id = Atomic.fetch_and_add ids 1; size; guard = Mutex.create () }; count; code }
    let create (element : ('a, 'host) element) count : 'a t =
      ignore (element_name element);
      make ~code:(code element) ~size:(element_size element) count
    let view (element : ('b, 'host) element) (b : 'a t) : 'b t =
      ignore (element_name element);
      let size = element_size element in
      if b.memory.size mod size <> 0 then invalid_arg "buffer does not hold whole elements of the new type";
      { memory = b.memory; count = b.memory.size / size; code = code element }
    let using b f = with_lock b.memory.guard (fun () -> f b.memory.handle)
    (* In one global order, so concurrent launches cannot block each other. *)
    let with_all memories f =
      List.sort_uniq (fun a b -> compare a.id b.id) memories
      |> List.fold_left (fun f m () -> with_lock m.guard f) f |> fun f -> f ()
    let close b = using b close_raw
    let length b = b.count
    let copy_in b offset data = using b (fun handle -> write_raw handle offset data)
    let copy_out b offset data = using b (fun handle -> read_raw handle offset data); data
    let write element ?(offset=0) (b : 'a t) values =
      let size = element_size element in
      let data = Array1.create char c_layout (size * Array.length values) in
      Array.iteri (fun i x -> encode element data (size * i) x) values;
      copy_in b (size * offset) data
    let read element ?(offset=0) ?count (b : 'a t) =
      let count = match count with Some n -> n | None -> b.count - offset in
      if count < 0 then invalid_arg "negative buffer range";
      let size = element_size element in
      let data = copy_out b (size * offset) (Array1.create char c_layout (size * count)) in
      Array.init count (fun i -> decode element data (size * i))
    let of_array element values =
      let b = create element (Array.length values) in
      write element b values;
      b
    let to_array element b = read element b
  end

  (* The kernel under construction, found through an effect: statements reach
     exactly the definition whose body runs them. *)
  type context = {
    header : Stdlib.Buffer.t;
    mutable code : Stdlib.Buffer.t;
    mutable next : int;
    mutable place : string;
  }
  type _ Effect.t += Context : context Effect.t
  let context () =
    try Effect.perform Context with Effect.Unhandled Context ->
      invalid_arg "kernel statement outside a kernel definition"
  let within (c : context) f =
    Effect.Deep.match_with f () {
      retc = Fun.id; exnc = raise;
      effc = fun (type b) (e : b Effect.t) -> match e with
        | Context -> Some (fun (k : (b, _) Effect.Deep.continuation) -> Effect.Deep.continue k c)
        | _ -> None }

  let apply name args = "(" ^ String.concat " " (name :: args) ^ ")"
  let emit c text =
    Stdlib.Buffer.add_string c.code text;
    Stdlib.Buffer.add_char c.code '\n'
  let at file line column =
    let c = context () in
    let place = Printf.sprintf "%s:%d:%d" (String.map (fun ch -> if ch < ' ' then '_' else ch) file) line column in
    if place <> c.place then (c.place <- place; emit c (";@ " ^ place))
  (* No name of an OCaml program contains a dot. *)
  let fresh c name =
    c.next <- c.next + 1;
    Printf.sprintf "%s.%d" name c.next
  (* The statements of f as separate text. Later statements repeat their label
     if f changed it. *)
  let capture c f =
    let outer = c.code and place = c.place in
    c.code <- Stdlib.Buffer.create 256;
    Fun.protect ~finally:(fun () ->
      c.code <- outer;
      if c.place <> place then c.place <- "")
      (fun () -> let result = f () in result, Stdlib.Buffer.contents c.code)
  let nested name text = "(" ^ name ^ "\n" ^ text ^ ")"

  let rec literal : type a h. (a, h) element -> h -> string = fun element x ->
    let components : type b k. (b, k) element -> k Stdlib.Array.t -> string = fun e x ->
      apply "vector" (element_name element :: List.map (literal e) (Stdlib.Array.to_list x)) in
    match element with
    | F32 -> Printf.sprintf "(f32 0x%08x)" (bits_of element x)
    | F16 -> Printf.sprintf "(f16 0x%04x)" (bits_of element x)
    | I32 -> Printf.sprintf "(i32 %ld)" x
    | U32 -> Printf.sprintf "(u32 %d)" (bits_of element x)
    | X2 e -> components e x
    | X4 e -> components e x
  let number element x = { text = literal element x; kind = Number element }
  let u32 x = number U32 x
  let i32 x = number I32 x
  let f32 x = number F32 x
  let f16 x = number F16 x
  let bool x = { text = Printf.sprintf "(bool %b)" x; kind = Bool }

  let same name a b = { a with text = apply name [a.text; b.text] }
  (* The kernel form compares vectors by component, but a bool is one value. *)
  let condition : type a. string -> a exp -> a exp -> bool exp = fun name a b ->
    match a.kind with
    | Number (X2 _ | X4 _) ->
      invalid_arg (Printf.sprintf "kernel %s: comparisons are not for vectors" (context ()).place)
    | _ -> { text = apply name [a.text; b.text]; kind = Bool }
  let map name a = { a with text = apply name [a.text] }
  let add a b = same "add" a b
  let sub a b = same "sub" a b
  let mul a b = same "mul" a b
  let div a b = same "div" a b
  let rem a b = same "rem" a b
  let neg a = map "neg" a
  let abs a = map "abs" a
  let min a b = same "min" a b
  let max a b = same "max" a b
  let minimum a b = same "minimum" a b
  let maximum a b = same "maximum" a b
  let logand a b = same "and" a b
  let logor a b = same "or" a b
  let logxor a b = same "xor" a b
  let lognot a = map "not" a
  let less a b = condition "lt" a b
  let less_equal a b = condition "le" a b
  let greater a b = less b a
  let greater_equal a b = less_equal b a
  let equal a b = condition "eq" a b
  let not_equal a b = condition "ne" a b
  let both (a : bool exp) (b : bool exp) = same "and" a b
  let either (a : bool exp) (b : bool exp) = same "or" a b
  let not_ (a : bool exp) = map "not" a
  let fma a b c = { a with text = apply "fma" [a.text; b.text; c.text] }
  let floor a = map "floor" a
  let square_root a = map "sqrt" a
  let exponential a = map "exp" a
  let logarithm a = map "log" a
  let hyperbolic_tangent a = map "tanh" a
  let convert element a = { text = apply "convert" [element_name element; a.text]; kind = Number element }
  let reinterpret element a = { text = apply "bits" [element_name element; a.text]; kind = Number element }
  let to_i32 a = convert I32 a
  let to_u32 a = convert U32 a
  let to_f32 a = convert F32 a
  let to_f16 a = convert F16 a
  let shift_left a (n : u32 exp) = { a with text = apply "shl" [a.text; n.text] }
  let shift_as : type a b h. (b, h) element -> a exp -> u32 exp -> a exp = fun element a n ->
    let bits = element_name element ^ match a.kind with
      | Number (X2 _) -> "x2" | Number (X4 _) -> "x4" | _ -> "" in
    { a with text = apply "bits" [kind_name a.kind; apply "shr" [apply "bits" [bits; a.text]; n.text]] }
  let shift_right_logical a n = shift_as U32 a n
  let shift_right a n = shift_as I32 a n
  let select (c : bool exp) a b = { a with text = apply "select" [c.text; a.text; b.text] }

  let vector (type a b) (widen : a kind -> b kind) (components : a exp list) =
    let kind = widen (List.hd components).kind in
    { text = apply "vector" (kind_name kind :: List.map (fun c -> c.text) components); kind }
  let widen2 : type a. a kind -> a x2 kind = function
    | Number e -> Number (X2 e) | Bool -> invalid_arg "the components of a vector are numbers"
  let widen4 : type a. a kind -> a x4 kind = function
    | Number e -> Number (X4 e) | Bool -> invalid_arg "the components of a vector are numbers"
  let vec2 a b = vector widen2 [a; b]
  let vec4 a b c d = vector widen4 [a; b; c; d]
  let splat2 a = vector widen2 [a]
  let splat4 a = vector widen4 [a]
  let component : type a w. (a, w) vector exp -> int -> a exp = fun v i ->
    let text = apply "component" [v.text; string_of_int i] in
    (* OCaml 5.4 knows that no other case exists, and 5.5 wants it covered. *)
    (match v.kind with
     | Number (X2 e) -> { text; kind = Number e }
     | Number (X4 e) -> { text; kind = Number e }
     | _ -> assert false) [@warning "-unreachable-case"]

  type axis = X | Y | Z
  let index name = { text = apply name []; kind = u32_kind }
  let on_axis name axis =
    { text = apply name [match axis with X -> "0" | Y -> "1" | Z -> "2"]; kind = u32_kind }
  let global_id axis = on_axis "global_id" axis
  let local_id axis = on_axis "local_id" axis
  let group_id axis = on_axis "group_id" axis
  let group_count axis = on_axis "group_count" axis
  let global_count axis = on_axis "global_count" axis
  let local_index = index "local_index"
  let lane = index "lane"
  let lane_count = index "lane_count"
  let subgroup_id = index "subgroup_id"

  let declare word name e =
    let c = context () in
    let name = fresh c name in
    emit c (apply word [name; e.text]);
    name
  let bind ?(name="v") e = { e with text = declare "let" name e }
  let var ?(name="v") e = { variable = declare "var" name e; content = e.kind }
  let get v = { text = v.variable; kind = v.content }
  let assign v (e : 'a exp) = emit (context ()) (apply "set" [(v : 'a var).variable; e.text])
  let declare_array word name element count =
    let c = context () in
    let name = fresh c name in
    c, apply word [name; element_name element; string_of_int count], { name; element = Number element }
  let shared ?(name="shared") element count =
    let c, text, result = declare_array "shared" name element count in
    Stdlib.Buffer.add_string c.header (text ^ "\n");
    result
  let local ?(name="local") element count =
    let c, text, result = declare_array "array" name element count in
    emit c text;
    result
  let load a (i : u32 exp) = { text = apply "load" [a.name; i.text]; kind = a.element }
  let store a (i : u32 exp) (e : 'a exp) = emit (context ()) (apply "store" [(a : ('a, _) array).name; i.text; e.text])
  let length a = { text = apply "length" [a.name]; kind = u32_kind }

  let when_ (condition : bool exp) f =
    let c = context () in
    let (), text = capture c f in
    emit c (apply "if" [condition.text; nested "then" text])
  let if_ (condition : bool exp) f g =
    let c = context () in
    let (), yes = capture c f in
    let (), no = capture c g in
    emit c (apply "if" [condition.text; nested "then" yes; nested "else" no])
  let rec zero_text : type a. a kind -> string = function
    | Bool -> "(bool false)"
    | Number F32 -> "(f32 0x0)"
    | Number F16 -> "(f16 0x0)"
    | Number I32 -> "(i32 0)"
    | Number U32 -> "(u32 0)"
    | Number (X2 e as vector) -> apply "vector" [element_name vector; zero_text (Number e)]
    | Number (X4 e as vector) -> apply "vector" [element_name vector; zero_text (Number e)]
  let choose (condition : bool exp) f g =
    let c = context () in
    let a, yes = capture c f in
    let b, no = capture c g in
    if yes = "" && no = "" then select condition a b
    else begin
      let result = fresh c "v" in
      let branch word text (e : 'a exp) = nested word (text ^ apply "set" [result; e.text] ^ "\n") in
      emit c (apply "var" [result; zero_text a.kind]);
      emit c (apply "if" [condition.text; branch "then" yes a; branch "else" no b]);
      { a with text = result }
    end
  let for_ ?(name="i") (first : u32 exp) (last : u32 exp) f =
    let c = context () in
    let name = fresh c name in
    let (), body = capture c (fun () -> f { text = name; kind = u32_kind }) in
    emit c (apply "for" [name; first.text; last.text; "\n" ^ body])
  let for_down ?(name="i") first last f =
    for_ last first (fun i -> f (bind ~name (sub (add first last) i)))
  let while_ condition f =
    let c = context () in
    let (test : bool exp), before = capture c condition in
    let (), body = capture c f in
    emit c (apply "while" [nested "test" (before ^ test.text); "\n" ^ body])
  let barrier () = emit (context ()) "(barrier)"
  let storage_barrier () = emit (context ()) "(storage_barrier)"
  let invariant (condition : bool exp) =
    emit (context ()) (apply "invariant" [condition.text])
  let partial element out coords (count : u32 exp) =
    let coords = Stdlib.Array.map (fun (i : u32 exp) -> i.text) coords in
    let indices = "(" ^ String.concat " " (Stdlib.Array.to_list coords) ^ ")" in
    { text = apply "partial" [element_name element; out.name; indices; count.text];
      kind = Number element }
  let partial_i32 out = partial I32 out
  let partial_f32 out = partial F32 out
  let requires (condition : bool exp) =
    let c = context () in
    (* Only names that the body binds contain a dot. *)
    if String.contains condition.text '.' then
      invalid_arg (Printf.sprintf "kernel %s: a requirement cannot use values that the body binds" c.place);
    if c.place <> "" then Stdlib.Buffer.add_string c.header (";@ " ^ c.place ^ "\n");
    Stdlib.Buffer.add_string c.header (apply "requires" [condition.text] ^ "\n")

  let result_of kind name args =
    let c = context () in
    let result = fresh c "v" in
    emit c (apply "let" [result; apply name args]);
    { text = result; kind }
  let atomic name a (i : u32 exp) (e : 'a exp) = result_of e.kind name [(a : ('a, _) array).name; i.text; e.text]
  let atomic_add a i e = atomic "atomic_add" a i e
  let atomic_min a i e = atomic "atomic_min" a i e
  let atomic_max a i e = atomic "atomic_max" a i e
  let across name e = result_of e.kind name [e.text]
  let subgroup_sum e = across "subgroup_sum" e
  let subgroup_min e = across "subgroup_min" e
  let subgroup_max e = across "subgroup_max" e
  let subgroup_prefix_sum e = across "subgroup_prefix_sum" e
  let subgroup_any (e : bool exp) = across "subgroup_any" e
  let subgroup_all (e : bool exp) = across "subgroup_all" e
  let subgroup_broadcast e lane = result_of e.kind "subgroup_broadcast" [e.text; (u32 lane).text]
  let subgroup_shuffle e (lane : u32 exp) = result_of e.kind "subgroup_shuffle" [e.text; lane.text]

  (* Definitions: 'body is the function over kernel values and 'launch the one
     over host values that the same parameters give. *)
  type ('body, 'launch) signature =
    | Returning : (unit, unit) signature
    | Input : string * ('a, 'host) element * ('body, 'launch) signature ->
      ('a input -> 'body, 'a Buffer.t -> 'launch) signature
    | Output : string * ('a, 'host) element * ('body, 'launch) signature ->
      ('a output -> 'body, 'a Buffer.t -> 'launch) signature
    | Parameter : string * ('a, 'host) element * ('body, 'launch) signature ->
      ('a exp -> 'body, 'host -> 'launch) signature
  type 'launch definition = Definition : {
      name : string; signature : ('body, 'launch) signature; body : 'body } -> 'launch definition
  let define name signature body = Definition { name; signature; body }
  let text ?(group=(1,1,1)) ?subgroup (Definition d) =
    let c = { header = Stdlib.Buffer.create 256; code = Stdlib.Buffer.create 1024; next = 0; place = "" } in
    let declare word name element =
      Stdlib.Buffer.add_string c.header (apply word [name; element_name element] ^ "\n") in
    let rec run : type b l. (b, l) signature -> b -> unit = fun signature body ->
      match signature with
      | Returning -> body
      | Input (name, element, rest) ->
        declare "input" name element;
        run rest (body { name; element = Number element })
      | Output (name, element, rest) ->
        declare "output" name element;
        run rest (body { name; element = Number element })
      | Parameter (name, element, rest) ->
        declare "parameter" name element;
        run rest (body { text = name; kind = Number element }) in
    within c (fun () -> run d.signature d.body);
    let x, y, z = group in
    Printf.sprintf "(kernel %s (group %d %d %d)%s\n%s%s)" d.name x y z
      (match subgroup with None -> "" | Some n -> Printf.sprintf " (subgroup %d)" n)
      (Stdlib.Buffer.contents c.header) (Stdlib.Buffer.contents c.code)

  type owner
  external create_raw : string -> int -> bool -> owner = "scone_kernel_create"
  external close_raw : owner -> unit = "scone_kernel_close"
  external source_raw : owner -> string = "scone_kernel_source"
  external launch_raw : owner -> Buffer.owner Stdlib.Array.t -> int Stdlib.Array.t -> int -> int -> int -> unit
    = "scone_kernel_launch_bytecode" "scone_kernel_launch"
  let launch_raw permit kernel = permitted permit; launch_raw kernel
  type 'launch t = { handle : owner; group : int * int * int; guard : Mutex.t;
    start : (Buffer.memory list -> int list -> unit) -> 'launch }
  external verified_raw : string -> int -> string option -> int -> owner = "scone_kernel_verified"
  let milliseconds timeout =
    if not (timeout > 0. && timeout <= 1e6) then invalid_arg "verification needs a positive time limit";
    Stdlib.max 1 (int_of_float (timeout *. 1000.))
  let build_text create backend group source (Definition d) =
    let code = match backend with CPU -> 0 | Metal -> 1
      | Resident | Optimized -> invalid_arg "kernels run on the CPU or Metal backend" in
    let handle = create source code in
    let rec arguments : type b l. (b, l) signature -> Buffer.memory list -> int list ->
      (Buffer.memory list -> int list -> unit) -> l = fun signature buffers parameters finish ->
      match signature with
      | Returning -> finish (List.rev buffers) (List.rev parameters)
      | Input (_, _, rest) -> fun b -> arguments rest (b.Buffer.memory :: buffers) parameters finish
      | Output (_, _, rest) -> fun b -> arguments rest (b.Buffer.memory :: buffers) parameters finish
      | Parameter (_, element, rest) -> fun x ->
        arguments rest buffers (bits_of element x :: parameters) finish in
    { handle; group; guard = Mutex.create (); start = (fun finish -> arguments d.signature [] [] finish) }
  let build create backend group subgroup definition =
    build_text create backend group (text ~group ?subgroup definition) definition
  let compile ?(backend=Metal) ?(checked=true) ?(group=(1,1,1)) ?subgroup definition =
    build (fun text code -> create_raw text code checked) backend group subgroup definition
  type safety
  type results
  type ('launch, 'proof) verified = Verified of 'launch t
  let strict spec backend group subgroup timeout definition =
    let limit = milliseconds timeout in
    Verified (build (fun text code -> verified_raw text code spec limit)
      backend group subgroup definition)
  let compile_verified ?(backend=Metal) ?(group=(1,1,1)) ?subgroup ?(timeout=5.) definition =
    strict None backend group subgroup timeout definition
  let compile_specified ?(backend=Metal) ?(group=(1,1,1)) ?subgroup ?(timeout=5.) ~spec definition =
    strict (Some spec) backend group subgroup timeout definition
  let launch kernel ~groups:(x, y, z) =
    kernel.start (fun buffers parameters -> with_lock kernel.guard (fun () ->
      Buffer.with_all buffers (fun () ->
        let handles = Stdlib.Array.of_list (List.map (fun m -> m.Buffer.handle) buffers) in
        launch_raw Unchecked kernel.handle handles (Stdlib.Array.of_list parameters) x y z)))
  let groups_for kernel ~threads:(x, y, z) =
    let gx, gy, gz = kernel.group in
    let cover threads size = (threads + size - 1) / size in
    cover x gx, cover y gy, cover z gz
  let source kernel = with_lock kernel.guard (fun () -> source_raw kernel.handle)
  type verdict = Proven | Refuted of string | Unproven of string
  type verification = { races : verdict; bounds : verdict; reads : verdict; loops : verdict; lanes : verdict }
  external verify_raw : owner -> int -> (int * string) Stdlib.Array.t = "scone_kernel_verify"
  let verify ?(timeout=5.) kernel =
    let limit = milliseconds timeout in
    let answers = with_lock kernel.guard (fun () -> verify_raw kernel.handle limit) in
    let verdict i = match answers.(i) with
      | 1, _ -> Proven | 2, detail -> Refuted detail | _, detail -> Unproven detail in
    { races = verdict 0; bounds = verdict 1; reads = verdict 2; loops = verdict 3; lanes = verdict 4 }
  let proven v = v = { races = Proven; bounds = Proven; reads = Proven; loops = Proven; lanes = Proven }
  let close kernel = with_lock kernel.guard (fun () -> close_raw kernel.handle)
  let launch_verified (Verified kernel) = launch kernel
  let close_verified (Verified kernel) = close kernel
end

module Device = struct
  external synchronize_raw : unit -> unit = "scone_synchronize"
  external statistics_raw : unit -> int * int * int = "scone_memory_statistics"
  external trim_memory : unit -> unit = "scone_memory_trim"
  type memory_statistics = { allocations : int; live_bytes : int; pooled_bytes : int }
  let synchronize () = synchronize_raw ()
  let memory_statistics () =
    let allocations, live_bytes, pooled_bytes = statistics_raw () in
    { allocations; live_bytes; pooled_bytes }
  type !'a t = { shape : int array; buffer : 'a Compute.Buffer.t }
  let make code shape : 'a t =
    { shape; buffer = Compute.Buffer.make ~code ~size:(element_bytes code) (elements shape) }
  let create dtype ~shape : 'a t = make (dtype_code dtype) (Array.copy shape)
  let of_tensor (t : 'a tensor) : 'a t =
    let device = make t.type_ t.dimensions in
    Compute.Buffer.copy_in device.buffer 0 t.data;
    device
  let to_tensor (t : 'a t) : 'a tensor =
    if t.buffer.code < 0 then invalid_arg "the buffer has no tensor elements";
    let data = Array1.create char c_layout (element_bytes t.buffer.code * t.buffer.count) in
    { dimensions = t.shape; type_ = t.buffer.code; data = Compute.Buffer.copy_out t.buffer 0 data }
  let any (t : 'a t) : any t =
    { shape = t.shape; buffer = { memory = t.buffer.memory; count = t.buffer.count; code = t.buffer.code } }
  let typed dtype (t : any t) : 'a t =
    mismatch t.buffer.code dtype;
    { shape = t.shape; buffer = { memory = t.buffer.memory; count = t.buffer.count; code = t.buffer.code } }
  let of_buffer ~shape buffer =
    if elements shape <> Compute.Buffer.length buffer then
      invalid_arg "buffer length does not match shape";
    { shape = Array.copy shape; buffer }
  let buffer t = t.buffer
  let shape t = Array.copy t.shape
  let close t = Compute.Buffer.close t.buffer
end

module Tune = struct
  type owner
  external create_raw : string -> string array -> owner = "scone_tuner_create"
  external next_raw : owner -> int * bool = "scone_tuner_next"
  external load_raw : string -> bool = "scone_tuning_load"
  external save_raw : string -> unit = "scone_tuning_save"
  let fastest ~key candidates ~launch =
    let candidates = Array.of_list candidates in
    let tuner = create_raw key (Array.map fst candidates) in
    let rec run () = match next_raw tuner with
      | index, true -> snd candidates.(index)
      | index, false -> launch (snd candidates.(index)); run () in
    run ()
  let load path = load_raw path
  let save path = save_raw path
end

module Session = struct
  type session_owner
  type compilation_statistics = {
    library_compilations : int64;
    pipeline_creations : int64;
    command_queue_creations : int64;
    prepare_ms : float;
  }
  type run_statistics = {
    library_compilations : int64;
    pipeline_creations : int64;
    command_queue_creations : int64;
    buffer_allocations : int64;
    allocated_bytes : int64;
    retained_buffer_bytes : int64;
    uploaded_bytes : int64;
    readback_bytes : int64;
    command_buffers : int64;
    dispatches : int64;
  }
  external create_raw : program_owner -> int -> int -> bool -> bool -> session_owner = "scone_session_create"
  (* [Measured] times kernels here. *)
  let create_raw permit program = permitted permit; create_raw program
  external close_raw : session_owner -> unit = "scone_session_close"
  external compilation_statistics_raw : session_owner -> compilation_statistics = "scone_session_compilation_statistics"
  external execute_raw : session_owner -> (string * int array * bytes * int) array -> (int * int array * bytes) * run_statistics = "scone_session_execute"
  let execute_raw permit session = permitted permit; execute_raw session
  type 'a t = { handle : session_owner; signature : (string * int) array; lock : Mutex.t }
  let create ?(backend=Resident) ?(kernel=Auto) ?(fuse_maps=true) ?(reuse_temporaries=true) (p : 'a program) =
    let backend=match backend with CPU->0 | Metal->1 | Resident->2 | Optimized->3 in
    let kernel=kernel_code kernel in
    let handle=with_lock p.mutex (fun () -> create_raw Unchecked p.program backend kernel fuse_maps reuse_temporaries) in
    { handle; signature=p.signature; lock=Mutex.create () }
  let close session = with_lock session.lock (fun () -> close_raw session.handle)
  let compilation_statistics session = with_lock session.lock (fun () -> compilation_statistics_raw session.handle)
  let run_with_statistics session inputs =
    let args=arguments session.signature inputs in
    let (type_,dimensions,data),stats=with_lock session.lock (fun () -> execute_raw Unchecked session.handle args) in
    { dimensions; type_; data },stats
  let run session inputs = fst (run_with_statistics session inputs)
  external execute_many_raw : session_owner -> (string * int array * bytes * int) array ->
    result_owner array * run_statistics = "scone_session_execute_many"
  let execute_many_raw permit session = permitted permit; execute_many_raw session
  let run_all_with_statistics session inputs =
    let args=arguments session.signature inputs in
    let results,stats=with_lock session.lock (fun () -> execute_many_raw Unchecked session.handle args) in
    take results,stats
  let run_all session inputs = fst (run_all_with_statistics session inputs)
  external results_raw : session_owner -> (int * int array) array = "scone_session_results"
  external launch_raw : session_owner -> (string * int array * Compute.Buffer.owner) array ->
    Compute.Buffer.owner array -> unit = "scone_session_launch"
  let launch_raw permit session = permitted permit; launch_raw session
  let results session = with_lock session.lock (fun () -> results_raw session.handle)
  let result_shapes session = Array.map snd (results session)
  let result_shape session = single (result_shapes session)
  let launch_all ?into session inputs =
    let expected = results session in
    check_inputs session.signature
      (Array.map (fun (name,(t : 'a Device.t)) -> name,t.buffer.code) inputs);
    let results = match into with
      | None -> Array.map (fun (code,shape) -> Device.make code shape) expected
      | Some results ->
        if Array.map (fun (t : 'a Device.t) -> t.buffer.code,t.shape) results <> expected then
          invalid_arg "the results have other shapes or types";
        results in
    let memory (t : 'a Device.t) = t.buffer.memory in
    with_lock session.lock (fun () ->
      Compute.Buffer.with_all (List.map memory (Array.to_list results @ List.map snd (Array.to_list inputs))) (fun () ->
        launch_raw Unchecked session.handle (Array.map (fun (name,(t : 'a Device.t)) -> name,t.shape,(memory t).handle) inputs)
          (Array.map (fun t -> (memory t).handle) results)));
    results
  let launch ?into session inputs =
    single (launch_all ?into:(Option.map (fun t -> [|t|]) into) session inputs)
  type step = { operation : string; dtype : any_dtype; shape : int array; sources : string list; gpu_ms : float }
  type profile = { run_ms : float; steps : step array }
  external profile_raw : session_owner -> (string * int array * Compute.Buffer.owner) array -> int ->
    float * (string * int * int array * string list * float) array = "scone_session_profile"
  let profile_raw permit session = permitted permit; profile_raw session
  let profile ?(runs=5) session inputs =
    if runs < 1 || runs > 1_000_000 then invalid_arg "a profile requires at least one run";
    check_inputs session.signature
      (Array.map (fun (name,(t : 'a Device.t)) -> name,t.buffer.code) inputs);
    let memory (t : 'a Device.t) = t.buffer.memory in
    let run_ms,steps = with_lock session.lock (fun () ->
      Compute.Buffer.with_all (List.map (fun (_,t) -> memory t) (Array.to_list inputs)) (fun () ->
        profile_raw Unchecked session.handle
          (Array.map (fun (name,(t : 'a Device.t)) -> name,t.shape,(memory t).handle) inputs) runs)) in
    { run_ms; steps = Array.map (fun (operation,code,shape,sources,gpu_ms) ->
        { operation; dtype = any_dtype code; shape; sources; gpu_ms }) steps }
  (* Positions of one file as "name.ml:3,7,9", other labels unchanged. *)
  let places sources =
    let split source = match String.split_on_char ':' source with
      | file :: line :: rest when int_of_string_opt line <> None ->
        let gradient = " (gradient)" in
        let suffix = if List.exists (String.ends_with ~suffix:gradient) rest then gradient else "" in
        (Filename.basename file,suffix),int_of_string line
      | _ -> (source,""),0 in
    let positions = List.map split sources in
    let files = List.fold_left (fun files (file,_) ->
      if List.mem file files then files else file :: files) [] positions in
    List.rev_map (fun ((name,suffix) as file) ->
      let lines = List.filter_map (fun (f,line) -> if f = file && line > 0 then Some line else None) positions in
      match List.map string_of_int (List.sort_uniq compare lines) with
      | [] -> name ^ suffix
      | lines -> name ^ ":" ^ String.concat "," lines ^ suffix) files
    |> String.concat "  "
  let pp_profile out profile =
    let total = Array.fold_left (fun sum step -> sum +. step.gpu_ms) 0. profile.steps in
    let groups = Hashtbl.create 16 in
    Array.iter (fun step ->
      let Dtype t = step.dtype in
      let shape = dtype_name (dtype_code t) ^
        "[" ^ String.concat "," (List.map string_of_int (Array.to_list step.shape)) ^ "]" in
      let key = step.operation,shape,places step.sources in
      let count,ms = Option.value (Hashtbl.find_opt groups key) ~default:(0,0.) in
      Hashtbl.replace groups key (count+1,ms+.step.gpu_ms)) profile.steps;
    let rows = List.sort (fun (a,(_,x)) (b,(_,y)) -> compare (y,a) (x,b))
      (List.of_seq (Hashtbl.to_seq groups)) in
    Format.fprintf out "@[<v>%d steps, %.3f ms one by one, %.3f ms in one run"
      (Array.length profile.steps) total profile.run_ms;
    let columns = List.fold_left (fun width ((_,shape,_),_) -> Stdlib.max width (String.length shape)) 5 rows in
    if rows <> [] then
      Format.fprintf out "@,%9s %6s %6s  %-12s %-*s  %s" "ms" "%" "steps" "operation" columns "shape" "source";
    List.iter (fun ((operation,shape,places),(count,ms)) ->
      Format.fprintf out "@,%9.3f %6.1f %6d  %-12s " ms (if total > 0. then 100. *. ms /. total else 0.) count operation;
      if places = "" then Format.pp_print_string out shape
      else Format.fprintf out "%-*s  %s" columns shape places) rows;
    Format.fprintf out "@]"
end

module Verified = struct
  module C = Compute
  module B = C.Buffer
  module H = Host_stage (* written and proven by Lean *)
  type device = Host | GPU
  type view = Transpose of int array | Reshape | Broadcast
  (* Passes add all elements or, for a result with axes, those along the first
     axis. The other sums name their axis: a fold adds its terms one by one, and
     a tall sum first moves them into the order of a pass. *)
  type node = Input of int | Constant of int32 | Binary of H.operation * int * int | Sum of int
    | Fold of int * int | Tall of int * int | Matmul of int * int | View of view * int | Cast of int
  (* A node with [half] has f16 numbers: a conversion to f16, and what only moves its elements. *)
  type graph = { inputs : int array array; roots : int array; nodes : node array; shapes : int array array; half : bool array }
  (* An elementwise stage, a pass of a sum, a loop over the [count] terms of each
     element, or the terms of sums in the order of a pass. *)
  type work = Map | Pass | Loop | Arrange
  type stage = { work : work; elements : int; terms : int; results : int list; device : device }
  type step = {
    kind : work; node : int; device : device; dst : int; count : int; guard : int;
    columns : int; (* of a result in tiles, or 0 if thread i has element i *)
    groups : int;
    sources : (int * int) list; (* slot and version *)
    limits : int list; types : bool list; (* of the sources: how many elements, and if they are f16 *)
    formula : H.formula; half : bool (* the output is f16 *)
  }
  type executable = Host_loop | Metal_grid of C.owner | Empty_grid
  (* How the buffers store the numbers, and if they are f32 numbers. *)
  type format = Format : ('p,'host) C.element * bool -> format
  type 'p plan = {
    name : string; (* for the checkers *)
    signature : (string * int) array; format : format; graph : graph; slots : int array; checker : string; arguments : string list;
    stages : stage array; code : (step * executable) list; lock : Mutex.t; mutable closed : bool
  }
  type 'p t = 'p plan
  type trace
  external trace_new : unit -> trace = "scone_trace_new"
  external trace_start : trace -> B.owner array -> unit = "scone_trace_start"
  external trace_finish : trace -> unit = "scone_trace_finish"
  external trace_overlap : trace -> bool -> unit = "scone_trace_overlap"
  external trace_keep : trace -> B.owner array -> unit = "scone_trace_keep"
  external trace_events : trace -> string = "scone_trace_events"
  external snapshot : program_owner -> bool -> string = "scone_graph"

  (* The f32 operations of the host need the usual rounding, which C code can change for a thread.
     In every other mode one of these numbers is not 1. *)
  let require_nearest () =
    let one = Sys.opaque_identity 1. and tiny = Sys.opaque_identity 0x1p-60 in
    if one +. tiny <> one || one -. tiny <> one then
      invalid_arg "f32 stages on the host need the rounding mode to nearest"

  let format = function
    | 0 -> Format (C.I32,false)
    | 1 -> Format (C.F32,true)
    | code -> invalid_arg ("verified programs are i32 or f32, not " ^ dtype_name code)

  let elements = Array.fold_left ( * ) 1
  let shape_text = function
    | [||] -> "s"
    | shape -> String.concat "x" (Array.to_list (Array.map string_of_int shape))

  (* Nothing below is trusted. The checker derives all of it again from the
     text of the graph, so a mistake here can only lead to a rejection. *)
  let broadcast a b =
    let rank = max (Array.length a) (Array.length b) in
    Array.init rank (fun i ->
      let extent s =
        let missing = rank - Array.length s in
        if i < missing then 1 else s.(i-missing) in
      match extent a,extent b with
      | m,n when m = n || n = 1 -> m
      | 1,n -> n
      | _ -> invalid_arg "verified operands must broadcast")

  let without axis items =
    Array.init (Array.length items-1) (fun i -> items.(if i < axis then i else i+1))

  let parse ~float text =
    let fields c text = if text = "" then [||] else Array.of_list (String.split_on_char c text) in
    match String.split_on_char ';' text with
    | [_;inputs;roots;nodes] ->
      let shape = function "s" -> [||] | text -> Array.map int_of_string (fields 'x' text) in
      let inputs = Array.map shape (fields ',' inputs) in
      let nodes = Array.map (fun node ->
        Array.to_list (Array.map int_of_string (fields ':' node))) (fields ',' nodes) in
      let shapes = Array.make (Array.length nodes) [||] and half = Array.make (Array.length nodes) false in
      let nodes = Array.mapi (fun i node ->
        let node,shape = match node with
          | [0;k] -> Input k,inputs.(k)
          | [1;bits] -> Constant (Int32.of_int bits),[||]
          | [2;a;b] -> Binary (H.Plus,a,b),broadcast shapes.(a) shapes.(b)
          | [3;a;b] -> Binary (H.Minus,a,b),broadcast shapes.(a) shapes.(b)
          | [4;a;b] -> Binary (H.Times,a,b),broadcast shapes.(a) shapes.(b)
          | [5;a;b] | [5;a;b;2] -> (match shapes.(a),shapes.(b) with
            | [|m;_|],[|_;n|] -> Matmul (a,b),[|m;n|]
            | _ -> invalid_arg "a verified matmul has two operands of rank 2")
          | [8;a;b] -> Binary (H.Minimum,a,b),broadcast shapes.(a) shapes.(b)
          | [9;a;b] -> Binary (H.Maximum,a,b),broadcast shapes.(a) shapes.(b)
          | [6;a] -> Sum a,[||]
          (* The terms of f32 have the order of passes. Those of i32 can have any. *)
          | [6;a;axis] ->
            (if not float then Fold (axis,a) else if axis = 0 then Sum a else Tall (axis,a)),
            without axis shapes.(a)
          | 13 :: a :: axes ->
            let axes = Array.of_list axes in
            View (Transpose axes,a),Array.map (fun axis -> shapes.(a).(axis)) axes
          | 14 :: a :: shape -> View (Reshape,a),Array.of_list shape
          | 25 :: a :: shape -> View (Broadcast,a),Array.of_list shape
          | [27;a;(1 | 2)] -> Cast a,shapes.(a)
          | _ -> invalid_arg "unsupported node in a verified graph" in
        shapes.(i) <- shape;
        half.(i) <- (match node with View (_,a) | Matmul (a,_) -> half.(a) | Cast a -> not half.(a) | _ -> false);
        node) nodes in
      { inputs; roots = Array.map int_of_string (fields ',' roots); nodes; shapes; half }
    | _ -> invalid_arg "malformed graph snapshot"

  let strides shape =
    let result = Array.make (Array.length shape) 1 in
    for i = Array.length shape-2 downto 0 do result.(i) <- result.(i+1)*shape.(i+1) done;
    result

  (* The place of element [e] of a tensor of this shape, if a step along axis i
     moves by [steps.(i)]. The axis adds [e / divide mod extent * step], so axes
     that lie next to each other in both tensors are one axis. As Index.lean. *)
  let strided shape steps e =
    let count = elements shape and divides = strides shape in
    let join i extent rest =
      let divide = divides.(i) and step = steps.(i) in
      if extent = 1 || step = 0 then rest else match rest with
        | (d,n,s) :: rest when divide = n*d && step = n*s -> (d,extent*n,s) :: rest
        | _ -> (divide,extent,step) :: rest in
    let term (divide,extent,step) =
      let e = if divide = 1 then e else H.Quotient (e,divide) in
      let e = if count <= divide*extent then e else H.Remainder (e,extent) in
      if step = 1 then e else H.Product (e,step) in
    let rec add = function
      | [] -> H.Number 0
      | [e] -> e
      | e :: rest -> H.Sum (e,add rest) in
    if count = 0 then H.Number 0
    else add (List.map term
      (Array.fold_right (fun (i,extent) -> join i extent) (Array.mapi (fun i n -> i,n) shape) []))

  let repeated operand shape =
    let missing = Array.length shape - Array.length operand and steps = strides operand in
    strided shape (Array.mapi (fun i _ ->
      if i < missing || operand.(i-missing) = 1 then 0 else steps.(i-missing)) shape)

  (* What term [k] of element [e] of a sum along an axis reads. *)
  let along operand axis e k =
    let steps = strides operand in
    let rest = if steps.(axis) = 1 then k else H.Product (k,steps.(axis)) in
    match strided (without axis operand) (without axis steps) e with
    | H.Number 0 -> rest
    | first -> H.Sum (first,rest)
  (* Term 0 of all sums along the axis, then term 1 of all, and so on. *)
  let arranged operand axis =
    let width = elements (without axis operand) in
    if width <= 1 then along operand axis (H.Number 0) H.Thread
    else along operand axis (H.Remainder (H.Thread,width)) (H.Quotient (H.Thread,width))
  (* The same for a matrix product, whose term k multiplies element k of a row
     of [a] by element k of a column of [b]. *)
  let factors g a b e =
    let left = g.shapes.(a) and right = g.shapes.(b) in
    let shape = [|left.(0);right.(1)|] in
    along left 1 (strided shape [|1;0|] e) H.Term,along right 0 (strided shape [|0;1|] e) H.Term

  (* The element of operand [a] that element [e] of node [i] needs. *)
  let locate g i a e = match g.nodes.(i) with
    | View (Reshape,_) -> e
    | View (Transpose axes,_) ->
      let steps = strides g.shapes.(a) in
      strided g.shapes.(i) (Array.map (fun axis -> steps.(axis)) axes) e
    | Fold (axis,_) -> along g.shapes.(a) axis e H.Term
    | Tall (axis,_) -> arranged g.shapes.(a) axis
    | Cast _ -> e
    | _ -> repeated g.shapes.(a) g.shapes.(i) e

  (* Which nodes get a slot, and the slots that the stage of each node reads.
     All others are computed again by the stages that need them. A view is only
     another index, so it has no slot unless a sum or a result needs one. *)
  let max_sources = 8 and max_operations = 32
  let partition g fuse =
    let count = Array.length g.nodes in
    let live = Array.make count false and uses = Array.make count 0 in
    let whole = Array.make count (not fuse) in
    Array.iter (fun root -> live.(root) <- true; whole.(root) <- true) g.roots;
    for i = count-1 downto 0 do
      let use times a = live.(a) <- true; uses.(a) <- uses.(a) + times in
      if live.(i) then match g.nodes.(i) with
        | Binary (_,a,b) | Matmul (a,b) -> use 1 a; use 1 b
        | Sum a -> use 1 a; whole.(a) <- true
        | Fold (_,a) | Tall (_,a) | Cast a -> use 1 a
        | View (_,a) -> use (if whole.(i) then 1 else uses.(i)) a
        | Input _ | Constant _ -> ()
    done;
    let stored = Array.mapi (fun i node -> match node with
      | Input _ | Sum _ | Fold _ | Tall _ | Matmul _ -> true
      | Constant _ -> Array.mem i g.roots
      | View _ -> whole.(i)
      | Binary _ | Cast _ -> whole.(i) || uses.(i) > 1) g.nodes in
    let reads = Array.make count [] and size = Array.make count 0 in
    (* Views on the way to a source. Each can multiply the terms of an index. *)
    let views = Array.make count 0 in
    let leaves a = if stored.(a) then [a] else reads.(a) in
    let cost costs a = if stored.(a) then 0 else costs.(a) in
    let moves i a = match g.nodes.(i) with
      | Matmul _ -> 1
      | _ -> match locate g i a H.Thread with H.Thread | H.Number _ -> 0 | _ -> 1 in
    let repeats i a =
      cost size a > 0 && g.shapes.(a) <> [||] && elements g.shapes.(a) < elements g.shapes.(i) in
    let keep a = match g.nodes.(a) with
      | Binary _ | View _ | Cast _ -> stored.(a) <- true
      | _ -> () in
    Array.iteri (fun i node -> if live.(i) then
      let compute ?(nested=1) operations operands =
        let collect () =
          reads.(i) <- List.fold_left (fun known a ->
            known @ List.filter (fun x -> not (List.mem x known)) (leaves a)) [] operands;
          size.(i) <- List.fold_left (fun n a -> n + cost size a) operations operands;
          views.(i) <- List.fold_left (fun n a -> max n (cost views a + moves i a)) 0 operands in
        List.iter (fun a -> if nested = 1 && repeats i a then keep a) operands;
        collect ();
        if List.length reads.(i) > max_sources || size.(i) > max_operations || views.(i) > nested
        then (List.iter keep operands; collect ()) in
      match node with
      | Input _ | Constant _ -> ()
      | Sum a -> reads.(i) <- [a]
      | Fold (_,a) | Tall (_,a) -> compute ~nested:2 0 [a] (* one view, and its own index *)
      | Matmul (a,b) ->
        (* The product reads an element many times, so it computes none again. *)
        List.iter (fun a -> if cost size a > 0 then keep a) [a;b];
        compute ~nested:2 1 [a;b]
      | Binary (_,a,b) -> compute 1 [a;b]
      | Cast a -> compute 1 [a]
      | View (_,a) -> compute 0 [a]) g.nodes;
    Array.map2 (&&) live stored,reads

  let lower g sources r =
    let rec position k r = function
      | [] -> None
      | x :: rest -> if x = r then Some k else position (k+1) r rest in
    let rec build r e = match position 0 r sources with
      | Some k -> H.Load (k,e)
      | None ->
        let operand a = build a (locate g r a e) in
        match g.nodes.(r) with
        | Constant bits -> H.Word bits
        | Binary (op,a,b) -> let x = operand a in H.Apply (op,x,operand b)
        | View (_,a) -> operand a
        | Cast a -> let x = operand a in if g.half.(r) then H.Half x else H.Full x
        | Input _ | Sum _ | Fold _ | Tall _ | Matmul _ -> assert false in
    match g.nodes.(r) with
    | Fold (_,a) | Tall (_,a) -> build a (locate g r a H.Thread)
    | Matmul (a,b) ->
      let left,right = factors g a b H.Thread in
      (* The products of f16 numbers are those of f32, and so is their sum. *)
      let factor a e = let x = build a e in if g.half.(a) then H.Full x else x in
      let x = factor a left in H.Apply (H.Times,x,factor b right)
    | _ -> build r H.Thread

  (* A product in tiles, as Tiles.lean. A thread has the elements in [r] of 4 rows
     and [c] of 2 columns, and a group of 32 threads has a tile of 16 x 16. *)
  let tiles n = (n+15)/16
  let tile_row n r = H.Sum (H.Sum (H.Product (H.Quotient (H.Thread,32*tiles n),16),
    H.Product (H.Quotient (H.Remainder (H.Thread,32),8),4)),H.Number r)
  let tile_column n c = H.Sum (H.Sum (H.Product (H.Remainder (H.Quotient (H.Thread,32),tiles n),16),
    H.Product (H.Remainder (H.Thread,8),2)),H.Number c)
  (* A small result has too few tiles for the device, and the checker reads the
     longer text of a kernel with tiles in each run. The place of an element past
     the edge is also a 32-bit word. *)
  let in_tiles m k n =
    min m n >= 16 && m*n >= 1 lsl 15 && m*k*n >= 1 lsl 25 && m*n < 1 lsl 30
  let rec place_index row column n e =
    let place = place_index row column n in
    match e with
    | H.Quotient (H.Thread,k) when k = n -> row
    | H.Remainder (H.Thread,k) when k = n -> column
    | H.Thread -> H.Sum (H.Product (row,n),column)
    | H.Term | H.Number _ -> e
    | H.Sum (a,b) -> let a = place a in H.Sum (a,place b)
    | H.Product (a,k) -> H.Product (place a,k)
    | H.Quotient (a,k) -> H.Quotient (place a,k)
    | H.Remainder (a,k) -> H.Remainder (place a,k)
  let rec place_formula row column n = function
    | H.Load (k,e) -> H.Load (k,place_index row column n e)
    | H.Word bits -> H.Word bits
    | H.Apply (op,x,y) ->
      let x = place_formula row column n x in H.Apply (op,x,place_formula row column n y)
    | H.Padded (e,k) -> H.Padded (place_index row column n e,k)
    | H.Half x -> H.Half (place_formula row column n x)
    | H.Full x -> H.Full (place_formula row column n x)

  let max_slots = 65 and max_steps = 128
  (* What the stages compute, which is the same for all devices. Each one makes the version with
     its number, from 1, and the inputs have versions below 1. [product] has the three sizes of a
     matrix product. No later stage reads the versions in [ends]. *)
  type outline = {
    what : work; for_node : int; numbers : int; writes : int; product : (int * int * int) option;
    reads : int list; lengths : int list; halves : bool list; value : H.formula; to_half : bool;
    mutable ends : int list
  }
  let outline g ~fuse =
    let stored,reads = partition g fuse in
    let count = Array.length g.nodes in
    let last = Array.make count (-1) in
    Array.iteri (fun i sources ->
      if stored.(i) then List.iter (fun a -> last.(a) <- i) sources) reads;
    Array.iter (fun root -> last.(root) <- max_int) g.roots;
    let place = Array.make count 0 and stages = ref [] and version = ref 0 in
    let release source = if source > 0 then match !stages with
      | stage :: _ -> stage.ends <- source :: stage.ends
      | [] -> () in
    let stage ?product what ~node ~count ~guard ~sources ~limits ~types ~half formula =
      incr version;
      if !version > max_steps then invalid_arg "a verified plan has at most 128 stages";
      stages := { what;for_node=node;numbers=count;writes=guard;product;reads=sources;lengths=limits;halves=types;
        value=formula;to_half=half;ends=[] } :: !stages;
      !version in
    (* A pass adds neighbours among the terms of [width] sums. The last one also
       adds zero, which changes only -0. *)
    let rec passes node width source count =
      let last = count <= 2 and length = count*width in
      let left = if width <= 1 then H.Product (H.Thread,2)
        else H.Sum (H.Thread,H.Product (H.Quotient (H.Thread,width),width)) in
      let pair = H.Apply (H.Plus,H.Padded (left,length),H.Padded (H.Sum (left,H.Number width),length)) in
      let half = max 1 ((count+1)/2) in
      let result = stage Pass ~node ~count ~guard:(half*width)
        ~sources:[source] ~limits:[length] ~types:[false] ~half:false (if last then H.Apply (H.Plus,pair,H.Word 0l) else pair) in
      if not (Array.mem source place) then release source;
      if last then result else passes node width result half in
    Array.iteri (fun i node -> if stored.(i) then begin
      let read () = List.map (fun a -> place.(a)) reads.(i)
      and limits () = List.map (fun a -> elements g.shapes.(a)) reads.(i)
      and types () = List.map (fun a -> g.half.(a)) reads.(i) in
      (match node with
       | Input k -> place.(i) <- -k
       | Constant _ | Binary _ | View _ | Cast _ | Fold _ | Matmul _ ->
         let guard = elements g.shapes.(i) in
         let kind,count = match node with
           | Fold (axis,a) -> Loop,g.shapes.(a).(axis)
           | Matmul (_,b) -> Loop,g.shapes.(b).(0)
           | _ -> Map,guard in
         let product = match node,g.shapes.(i) with
           | Matmul _,[|m;n|] -> Some (m,count,n)
           | _ -> None in
         place.(i) <- stage ?product kind ~node:i ~count ~guard
           ~sources:(read ()) ~limits:(limits ()) ~types:(types ()) ~half:g.half.(i) (lower g reads.(i) i)
       | Sum a ->
         let shape = g.shapes.(a) in
         place.(i) <- passes i (elements g.shapes.(i)) place.(a)
           (if g.shapes.(i) = [||] then elements shape else shape.(0))
       | Tall (axis,a) ->
         let count = g.shapes.(a).(axis) in
         let terms = stage Arrange ~node:i ~count ~guard:(elements g.shapes.(a))
           ~sources:(read ()) ~limits:(limits ()) ~types:(types ()) ~half:false (lower g reads.(i) i) in
         place.(i) <- passes i (elements g.shapes.(i)) terms count);
      List.iter (fun a -> if last.(a) = i then release place.(a)) reads.(i)
    end) g.nodes;
    Array.of_list (List.rev !stages),Array.map (fun root -> place.(root)) g.roots

  (* The steps for a device of each stage. [choose] gets a step without its slot, the free slots
     from the lowest one on and the next slot that no stage had, and returns one of them. Slots of inputs are
     never written again. *)
  let lowest _ free fresh = match free with [] -> fresh | slot :: _ -> slot
  let assign ~inputs (stages,roots) ~device ~choose ~reuse =
    let slots = Array.make (Array.length stages+1) 0 and fresh = ref inputs and free = ref [] in
    let source version = if version > 0 then slots.(version),version else -version,0 in
    let steps = List.mapi (fun i o ->
      let device = device i o.what in
      let width = if device = GPU then 32 else 1 in
      let columns = match o.product with
        | Some (m,k,n) when device = GPU && in_tiles m k n -> n
        | _ -> 0 in
      let groups = if columns = 0 then (o.writes+width-1)/width else tiles (o.writes/columns)*tiles columns in
      let step = { kind=o.what;node=o.for_node;device;dst= -1;count=o.numbers;guard=o.writes;columns;groups;
        sources=List.map source o.reads;limits=o.lengths;types=o.halves;formula=o.value;half=o.to_half } in
      let dst = choose step !free !fresh in
      if dst >= max_slots then invalid_arg "a verified plan has at most 65 buffers";
      if dst = !fresh then incr fresh else free := List.filter ((<>) dst) !free;
      slots.(i+1) <- dst;
      if reuse then free := List.sort_uniq compare (List.map (fun version -> slots.(version)) o.ends @ !free);
      { step with dst }) (Array.to_list stages) in
    steps,Array.map source roots
  let plan ~place ~fuse ~reuse g =
    assign ~inputs:(Array.length g.inputs) (outline g ~fuse) ~device:place ~choose:lowest ~reuse

  (* The stages of the host that wait, each with the last stage of the GPU that it waits for. The
     runtime waits before the host reads a slot that the GPU writes, and before it writes to one that the GPU
     uses. Stages of the GPU complete in order, so a wait also ends all earlier ones. *)
  let conflicts steps =
    let written = Array.make max_slots (-1) and used = Array.make max_slots (-1) and seen = ref (-1) in
    List.concat (List.mapi (fun i s -> match s.device with
      | GPU ->
        if s.groups > 0 then begin
          List.iter (fun (slot,_) -> used.(slot) <- i) s.sources;
          used.(s.dst) <- i; written.(s.dst) <- i
        end;
        []
      | Host ->
        let last = List.fold_left (fun last (slot,_) -> max last written.(slot)) used.(s.dst) s.sources in
        if last <= !seen then [] else (seen := last; [i,last])) steps)

  (* Estimated times, in microseconds and, for single numbers, in nanoseconds. See scone.mli. *)
  module Costs = struct
    type t = {
      stage : float; launch : float; command : float; start : float; dispatch : float; wait : float; buffer : float;
      host_number : float; host_copy : float; gpu_copy : float; gpu_term : float; tiled_term : float;
    }
    let m1 = { stage=2.;launch=6.;command=35.;start=180.;dispatch=11.;wait=30.;buffer=5.;
      host_number=2.;host_copy=0.3;gpu_copy=0.07;gpu_term=0.03;tiled_term=0.006 }
    let check c =
      if not (List.for_all (fun x -> x >= 0. && x < infinity)
        [c.stage;c.launch;c.command;c.start;c.dispatch;c.wait;c.buffer;c.host_number;c.host_copy;c.gpu_copy;c.gpu_term;c.tiled_term])
      then invalid_arg "the costs of a placement are finite numbers from 0 on"
  end
  (* A run as the costs describe it: when each device has done all stages so far. Stages of the GPU that follow
     each other share a command, and the host sees them complete together. So a slot has the number of the
     last command that writes to it or uses it, and [ends] the time of each command. *)
  type clock = { mutable buffers : float; mutable host : float; mutable gpu : float;
    mutable command : int; mutable open_ : bool; ends : float array; written : int array; used : int array }
  let clock () = { buffers=0.;host=0.;gpu=0.;command=0;open_=false;
    ends=Array.make (max_steps+1) 0.;written=Array.make max_slots 0;used=Array.make max_slots 0 }
  (* Nanoseconds for the numbers of a stage. The host goes through the formula for each of them, and a
     conversion is as much work as several other numbers. The memory limits the GPU, except in a product. *)
  let work (costs : Costs.t) s =
    let rec numbers = function
      | H.Load _ | H.Word _ | H.Padded _ -> 1
      | H.Apply (_,a,b) -> 1 + numbers a + numbers b
      | H.Half a -> 7 + numbers a
      | H.Full a -> 2 + numbers a in
    let copied = float_of_int (List.fold_left (+) s.guard s.limits) and elements = float_of_int s.guard in
    match s.device,s.kind with
    | Host,Loop -> costs.host_copy*.copied +. costs.host_number*.elements*.float_of_int s.count*.float_of_int (numbers s.formula+3)
    | Host,_ -> costs.host_copy*.copied +. costs.host_number*.elements*.float_of_int (numbers s.formula+1)
    | GPU,Loop -> costs.gpu_copy*.copied +. (if s.columns > 0 then costs.tiled_term else costs.gpu_term)*.elements*.float_of_int s.count
    | GPU,_ -> costs.gpu_copy*.copied
  (* When the host can go on after this command. *)
  let after (costs : Costs.t) clock command =
    if clock.ends.(command) > clock.host then clock.ends.(command) +. costs.wait else clock.host
  (* A stage up to the point where the host needs the slot for its result, and the rest of it. *)
  let begin_stage (costs : Costs.t) clock s = match s.device with
    | Host ->
      clock.open_ <- false;
      List.iter (fun (slot,_) -> clock.host <- after costs clock clock.written.(slot)) s.sources;
      clock.host <- clock.host +. costs.stage +. 1e-3*.work costs s
    | GPU ->
      clock.host <- clock.host +. costs.launch;
      if not clock.open_ then begin
        clock.open_ <- true;
        clock.command <- clock.command+1;
        clock.host <- clock.host +. costs.command;
        clock.gpu <- max clock.host clock.gpu +. costs.start
      end;
      clock.gpu <- clock.gpu +. costs.dispatch +. 1e-3*.work costs s;
      clock.ends.(clock.command) <- clock.gpu
  let end_stage costs clock s dst = match s.device with
    | Host -> clock.host <- after costs clock clock.used.(dst)
    | GPU ->
      List.iter (fun (slot,_) -> clock.used.(slot) <- clock.command) s.sources;
      clock.used.(dst) <- clock.command;
      clock.written.(dst) <- clock.command
  let finish costs clock = clock.buffers +. after costs clock clock.command
  let new_buffer (costs : Costs.t) s = costs.buffer +. 1e-3*.costs.gpu_copy*.float_of_int s.guard
  let estimated costs steps =
    let clock = clock () and seen = Array.make max_slots false in
    List.iter (fun s ->
      if not seen.(s.dst) then clock.buffers <- clock.buffers +. new_buffer costs s;
      seen.(s.dst) <- true;
      begin_stage costs clock s; end_stage costs clock s s.dst) steps;
    finish costs clock

  (* Another buffer takes time once, and can spare the host a wait for the GPU. *)
  let cheapest costs clock s free fresh =
    begin_stage costs clock s;
    let wait slot = if s.device = Host then after costs clock clock.used.(slot) -. clock.host else 0. in
    let first best slot = match best with Some other when wait other <= wait slot -> best | _ -> Some slot in
    let slot = match List.fold_left first None free with
      | Some slot when wait slot <= new_buffer costs s || fresh >= max_slots -> slot
      | _ -> clock.buffers <- clock.buffers +. new_buffer costs s; fresh in
    end_stage costs clock s slot;
    slot

  (* Begins with the best of the four placements by kind. Then it moves stages to the other device, one
     or several in a row, for as long as the estimated run gets shorter. The estimates are not exact, so
     less than one percent is no reason to leave the placement by kind. *)
  let automatic costs ~inputs ~gpu ((stages,_) as outline) ~reuse =
    let count = Array.length stages in
    let steps clock devices =
      assign ~inputs outline ~device:(fun i _ -> devices.(i)) ~choose:(cheapest costs clock) ~reuse in
    let time devices = let clock = clock () in ignore (steps clock devices); finish costs clock in
    let fixed map reduce = Array.map (fun o -> if o.what = Map then map else reduce) stages in
    let best = ref (fixed Host Host) in
    let shortest = ref (time !best) in
    let shorter devices =
      let time = time devices in
      time < !shortest && (best := devices; shortest := time; true) in
    let rec lengths n = if n > count then [] else n :: lengths (max (n+1) (n*3/2)) in
    let lengths = lengths 1 in
    let rec improve () =
      let better = ref false in
      List.iter (fun length ->
        for first = 0 to count-length do
          List.iter (fun device ->
            let moved = Array.mapi (fun i old -> if i >= first && i < first+length then device else old) !best in
            if moved <> !best && shorter moved then better := true) [Host;GPU]
        done) lengths;
      if !better then improve () in
    if gpu then begin
      List.iter (fun devices -> ignore (shorter devices)) [fixed Host GPU;fixed GPU Host;fixed GPU GPU];
      let by_kind = !best and time = !shortest in
      improve ();
      if !shortest > 0.99*.time then best := by_kind
    end;
    steps (clock ()) !best

  let by_kind ~map ~reduce _ = function Map -> map | Pass | Loop | Arrange -> reduce
  (* What callers see of the stages. A stage is needed by the results that it leads to. *)
  let describe steps results =
    let steps = Array.of_list steps in
    let needed = Array.make (Array.length steps) [] in
    let need result (_,version) =
      if version > 0 && not (List.mem result needed.(version-1)) then
        needed.(version-1) <- result :: needed.(version-1) in
    Array.iteri (fun result source -> need result source) results;
    for i = Array.length steps-1 downto 0 do
      List.iter (fun result -> List.iter (need result) steps.(i).sources) needed.(i)
    done;
    Array.mapi (fun i s ->
      { work=s.kind;elements=s.guard;terms=(match s.kind with Map | Arrange -> 1 | Pass -> 2 | Loop -> s.count);
        results=List.sort compare needed.(i);device=s.device }) steps

  let encode s =
    String.concat ":" (List.map string_of_int
      ([(match s.kind with Map -> 0 | Pass -> 1 | Loop -> 2 | Arrange -> 3);s.node;Bool.to_int (s.device=GPU);s.dst;s.count;s.guard;s.columns;s.groups]
       @ List.concat_map (fun (slot,version) -> [slot;version]) s.sources))

  (* The exact input of the kernel parser, or the loop that `host` executes. *)
  let terms (s : step) = if s.kind = Loop then Some s.count else None
  let code (Format (element,float)) s = match s.device with
    | Host -> H.code float s.half s.guard (terms s) s.formula
    | GPU ->
      let name half = if half then "f16" else C.element_name element and text = H.text float true in
      let zero = text (H.Word 0l) in
      let store = match terms s with
        | None -> Printf.sprintf "(store y (global_id 0) %s)\n" (text s.formula)
        | Some n ->
          (* The value of each element of a thread, its place, and a test for the edge. *)
          let lanes = if s.columns = 0 then [s.formula,H.Thread,None] else
            let rows = s.guard/s.columns in
            List.init 8 (fun i ->
              let row = tile_row s.columns (i/2) and column = tile_column s.columns (i mod 2) in
              place_formula (H.Remainder (row,rows)) (H.Remainder (column,s.columns)) s.columns s.formula,
              H.Sum (H.Product (row,s.columns),column),
              Some (Printf.sprintf "(and (lt %s (u32 %d)) (lt %s (u32 %d)))"
                (H.place row) rows (H.place column) s.columns)) in
          let each f = String.concat "" (List.mapi f lanes) in
          String.concat "" [
            each (fun i _ -> Printf.sprintf "(var total%d %s)\n" i zero);
            Printf.sprintf "(for term (u32 0) (sub (u32 %d) (u32 1))\n" n;
            each (fun i (value,_,_) -> Printf.sprintf "(set total%d (add total%d %s))\n" i i (text value));
            ")\n";
            each (fun i (_,at,inside) ->
              let sum = Printf.sprintf "(add total%d %s)" i zero in
              let store = Printf.sprintf "(store y %s %s)\n" (H.place at)
                (if s.half then "(convert f16 " ^ sum ^ ")" else sum) in
              match inside with
              | None -> store
              | Some test -> Printf.sprintf "(if %s (then\n%s))\n" test store)] in
      let each f = String.concat "" (List.mapi f s.limits) in
      String.concat "" [
        "(kernel stage (group 32 1 1)\n";
        String.concat "" (List.mapi (fun k half -> Printf.sprintf "(input x%d %s)\n" k (name half)) s.types);
        Printf.sprintf "(output y %s)\n" (name s.half);
        "(requires (and (eq (group_count 1) (u32 1)) (eq (group_count 2) (u32 1))))\n";
        each (fun k n -> Printf.sprintf "(requires (le (u32 %d) (length x%d)))\n" n k);
        Printf.sprintf "(requires (le (u32 %d) (length y)))\n" s.guard;
        Printf.sprintf "(if (lt (global_id 0) (u32 %d)) (then\n" (if s.columns = 0 then s.guard else 32*s.groups);
        store;
        "))\n)"]

  (* What the backend makes of a kernel, without a pipeline. *)
  let metal_source s text = match s.device with
    | Host -> ""
    | GPU ->
      let kernel = C.create_raw text 0 false in
      Fun.protect ~finally:(fun () -> C.close_raw kernel) (fun () -> C.source_raw kernel)

  (* Checkers that wait for the next request. A run takes one of its path, or
     starts one, so runs at the same time do not wait for each other. A checker
     ends when its socket is closed, at the latest with this process. *)
  type server = { socket : Unix.file_descr; pid : int; owner : int; mutable requests : int }
  external send : Unix.file_descr -> string -> unit = "scone_send"
  let idle : (string,server list) Hashtbl.t = Hashtbl.create 1
  let idle_lock = Mutex.create ()
  let waiting checker = Option.value (Hashtbl.find_opt idle checker) ~default:[]
  let start checker =
    let ours,theirs = Unix.(socketpair ~cloexec:true PF_UNIX SOCK_STREAM 0) in
    Fun.protect ~finally:(fun () -> Unix.close theirs) (fun () ->
      match Unix.create_process checker [|checker;"serve"|] theirs theirs Unix.stderr with
      | pid -> { socket=ours;pid;owner=Unix.getpid ();requests=0 }
      | exception exn -> Unix.close ours; raise exn)
  let stop server =
    Unix.close server.socket;
    (* It can do no more, and may not read to the end. *)
    (try Unix.kill server.pid Sys.sigkill with Unix.Unix_error _ -> ());
    let rec wait () = try ignore (Unix.waitpid [] server.pid) with
      | Unix.Unix_error (Unix.EINTR,_,_) -> wait ()
      | Unix.Unix_error _ -> () in
    wait ()
  let rec take_server checker =
    match with_lock idle_lock (fun () -> match waiting checker with
      | [] -> None
      | server :: rest -> Hashtbl.replace idle checker rest; Some server) with
    | None -> start checker
    (* After a fork both processes have the socket, and it belongs to the first. *)
    | Some server when server.owner <> Unix.getpid () -> Unix.close server.socket; take_server checker
    (* It may have ended since the last answer, as Ctrl-C in a terminal reaches it too. *)
    | Some server -> match Unix.waitpid [Unix.WNOHANG] server.pid with
      | 0,_ -> server
      | _ | exception Unix.Unix_error _ -> Unix.close server.socket; take_server checker

  let ask server args =
    server.requests <- server.requests + 1;
    let number = string_of_int server.requests in
    let sizes = List.map (fun arg -> string_of_int (String.length arg)) args in
    send server.socket (String.concat "" (String.concat " " (number::sizes) :: "\n" :: args));
    let answer = Stdlib.Buffer.create 64 and chunk = Bytes.create 256 in
    let rec read () = match Unix.read server.socket chunk 0 256 with
      | 0 -> failwith "it ended without an answer"
      | n ->
        Stdlib.Buffer.add_subbytes answer chunk 0 n;
        if Bytes.get chunk (n-1) <> '\n' then read ()
      | exception Unix.Unix_error (Unix.EINTR,_,_) -> read () in
    read ();
    let answer = Stdlib.Buffer.contents answer in
    let prefix = number ^ " " in
    if not (String.starts_with ~prefix answer) then failwith "it answered another request";
    String.sub answer (String.length prefix) (String.length answer-String.length prefix-1)

  let rejected mode reason =
    invalid_arg (Printf.sprintf "independent checker rejected %s evidence: %s" mode reason)
  (* All requests of a talk go to the same checker. One that fails in any way gets no other. *)
  let talk checker mode requests =
    let server = take_server checker in
    match requests server with
    | answer ->
      with_lock idle_lock (fun () -> Hashtbl.replace idle checker (server :: waiting checker));
      answer
    | exception Failure reason -> stop server; rejected mode reason
    | exception Unix.Unix_error (error,_,_) -> stop server; rejected mode (Unix.error_message error)
    | exception exn -> stop server; raise exn
  let answer checker mode args = talk checker mode (fun server -> ask server args)
  (* Only the exact words are an acceptance. *)
  let accepted mode answer = if answer <> mode ^ " accepted" then rejected mode answer
  (* A checker keeps the plans that it accepted, each under a name that no other plan
     gets, also in a fork of this process. So a run sends only its events. A checker that does not have the plan, such
     as a new one, gets it first. *)
  let plans = Atomic.make 0
  let protocol = "scone16"
  let check_plan checker name arguments = accepted protocol (answer checker protocol ("plan" :: name :: arguments))
  let check_run checker name arguments mode events =
    let run server = ask server ("with" :: name :: mode :: events) in
    accepted mode (talk checker mode (fun server -> match run server with
      | "unknown plan" ->
        let verdict = ask server ("plan" :: name :: arguments) in
        if verdict = protocol ^ " accepted" then run server else "the plan is no longer accepted: " ^ verdict
      | verdict -> verdict))

  let release code = List.iter (function _,Metal_grid k -> C.close_raw k | _ -> ()) code

  (* Executes the same immutable tree that was serialized. It reads the sources in order, as
     numbers of their type. Only the proven functions of H convert them. *)
  let host float s sources output =
    let single = H.single float s.half (terms s) s.formula in
    let load half count b =
      if half then H.Halves (B.copy_out b 0 (Array1.create Int16_unsigned c_layout count))
      else if single then H.Singles (B.copy_out b 0 (Array1.create Float32 c_layout count))
      else H.Words (B.copy_out b 0 (Array1.create Int32 c_layout count)) in
    let rec loads = function
      | half :: types,count :: limits,b :: sources -> let x = load half count b in x :: loads (types,limits,sources)
      | _ -> [] in
    match H.stage float s.half (Array.of_list (loads (s.types,s.limits,sources))) s.guard (terms s) s.formula with
    | H.Words words -> B.copy_in output 0 words
    | H.Singles singles -> B.copy_in output 0 singles
    | H.Halves halves -> B.copy_in output 0 halves

  let launch grid s sources output =
    let memories = List.map (fun b -> b.B.memory) (sources @ [output]) in
    B.with_all memories (fun () ->
      C.launch_raw Checked grid (Array.of_list (List.map (fun m -> m.B.handle) memories))
        [||] s.groups 1 1)

  (* The code of all stages. The text that Metal compiled must be the one that was checked. *)
  let prepare steps texts sources =
    let code = ref [] in
    try
      List.iter2 (fun s (text,source) ->
        let run = match s.device with
          | Host -> Host_loop
          | GPU when s.groups = 0 -> Empty_grid
          | GPU -> Metal_grid (C.create_raw text 1 false) in
        code := (s,run) :: !code;
        match run with
        | Metal_grid kernel when C.source_raw kernel <> source ->
          invalid_arg "the compiled Metal source was not checked"
        | _ -> ()) steps (List.combine texts sources);
      List.rev !code
    with exn -> release !code; raise exn

  (* Sizes are the maxima of all live prefixes assigned to each slot, in elements of 32 bits.
     Two f16 numbers need one, and a slot can have numbers of both types one after another.
     Slots are private to one run, including exceptional exits, or have [given]
     memory with the state that an earlier run left. *)
  let buffers ?(given=[]) element graph code =
    let last_slot = List.fold_left (fun m (s,_) -> max m s.dst) (Array.length graph.inputs-1) code in
    let sizes = Array.make (last_slot+1) 1 in
    Array.iteri (fun i shape -> sizes.(i) <- max 1 (elements shape)) graph.inputs;
    List.iter (fun (s,_) ->
      sizes.(s.dst) <- max sizes.(s.dst) (if s.half then (s.guard+1)/2 else s.guard)) code;
    Array.mapi (fun i size -> match List.assoc_opt i given with
      | Some memory -> { B.memory;count=memory.B.size/C.element_size element;code=B.code element }
      | None -> B.create element size) sizes

  (* One run: copy the inputs, run the stages, read the results in order. Each has a slot.
     A read or write of the host waits for the launches that it conflicts with, and other
     stages of the GPU can run while the host computes. [overlap] says so to the recorder.
     All of them have completed before the results are read. *)
  let run_stages ?(overlap=ignore) float code slots inputs results =
    List.iter (fun (slot,data) -> B.copy_in slots.(slot) 0 data) inputs;
    overlap true;
    List.iter (fun (s,k) ->
      let sources = List.map (fun (slot,_) -> slots.(slot)) s.sources and output = slots.(s.dst) in
      match k with
      | Host_loop -> host float s sources output
      | Empty_grid -> assert (s.groups=0)
      | Metal_grid grid -> launch grid s sources output) code;
    overlap false;
    List.map (fun (slot,result) -> B.copy_out slots.(slot) 0 result) results

  (* The proofs say which bits a program returns, if a single operation of the device follows
     the definition of f32. So before the first plan that needs this, the checker computes
     small programs by the definition, and the host and the device must give the same bits.
     The numbers are at the edges of the rules: zero, the subnormal and the largest numbers,
     ties, infinity and NaN. 1.5 times 0x3f800001 is a tie that goes up, and 1.5 times
     0x3f800003 one that goes down. The programs are graphs as in the evidence, and planned
     like all others. *)
  let edges = [|0l;1l;0x007fffffl;0x00800000l;0x00800001l;0x00ffffffl;0x01000000l;0x1fffffffl;0x20000000l;
    0x20000001l;0x33800000l;0x34000000l;0x3f000000l;0x3f7fffffl;0x3f800000l;0x3f800001l;0x3f800003l;0x3fc00000l;
    0x40000000l;0x7f7fffffl;0x7f800000l;0x7fc00000l|]
  let probes =
    let n = 2 * Array.length edges in
    let pair nodes root = Printf.sprintf "f32;%dx1,1x%d;%d;0:0,0:1,%s" n n root nodes
    and one nodes root = Printf.sprintf "f32;%dx1;%d;0:0,%s" n root nodes in
    let literal bits operation = one (Printf.sprintf "1:%lu,%s" bits operation) 2 in
    [one (Printf.sprintf "14:0:%d" n) 1; pair "2:0:1" 2; pair "3:0:1" 2; pair "4:0:1" 2; pair "8:0:1" 2; pair "9:0:1" 2;
     (* A product and a sum in one step would round once. *)
     pair "4:0:1,3:2:1" 3;
     (* No operation is left out because an operand is a literal. *)
     literal 0x3f800000l "4:0:1"; literal 0xbf800000l "4:1:0"; literal 0x80000000l "2:0:1"; literal 0l "3:0:1";
     literal 0x80000000l "3:1:0"; literal 0l "9:0:1"; literal 0l "9:1:0"; literal 0x7f800000l "8:0:1"; literal 0l "2:0:1";
     (* Sums of two products, and of three numbers. *)
     Printf.sprintf "f32;%dx2,2x%d;2;0:0,0:1,5:0:1" n n; Printf.sprintf "f32;%dx3;1;0:0,6:0:1" n]
  (* The same for conversions, which only some plans need. The numbers are at the edges of f16:
     the largest one, the first that becomes infinite and the one before it, the smallest normal
     and subnormal ones, their ties, and ties that go down and up. *)
  let half_edges = [|0l;1l;0x007fffffl;0x00800000l;0x33000000l;0x33000001l;0x33800000l;0x33bfffffl;0x33c00000l;0x33c00001l;
    0x387fc000l;0x387fdfffl;0x387fe000l;0x38800000l;0x38801000l;0x3f7fefffl;0x3f7ff000l;0x3f800000l;0x3f801000l;0x3f801001l;0x3f803000l;
    0x477fe000l;0x477fefffl;0x477ff000l;0x47800000l;0x7f7fffffl;0x7f800000l;0x7fc00000l|]
  let half_probes =
    let n = 2 * Array.length half_edges in
    let one nodes root = Printf.sprintf "f32;%d;%d;0:0,%s" n root nodes in
    [one (Printf.sprintf "27:0:2,27:1:1,25:2:2:%d" n) 3;
     (* The numbers go through a buffer of f16 numbers in another order, and no conversion is left out after a sum. *)
     Printf.sprintf "f32;%d;5;0:0,27:0:2,14:1:2:%d,13:2:1:0,27:3:1,14:4:%d" n (n/2) n;
     one "1:2147483648,2:0:1,27:2:2,27:3:1,4:4:4" 5;
     (* Sums of three products. They are added as f32 numbers and rounded once. *)
     Printf.sprintf "f32;%dx3,3x%d;5;0:0,0:1,27:0:2,27:1:2,5:2:3:2,27:4:1" n n]
  (* Every row, or column, begins with another number, so that all pairs meet. *)
  let probe_input edges shape =
    let numbers = Array.append edges (Array.map (Int32.logor 0x80000000l) edges) in
    let n = Array.length numbers in
    Array1.init Int32 c_layout (elements shape) (fun i ->
      let first,k = if Array.length shape > 1 && shape.(0) = n then i / shape.(1),i mod shape.(1) else i mod n,i/n in
      numbers.((first + 5*k) mod n))
  let hex (words : H.words) =
    String.concat "" (List.init (Array1.dim words) (fun i -> Printf.sprintf "%08lx" words.{i}))
  let follows checker edges ~fuse text =
    let graph = parse ~float:true text in
    let inputs = Array.map (probe_input edges) graph.inputs in
    let expected = answer checker "value" ("value" :: text :: Array.to_list (Array.map hex inputs)) in
    let count = elements graph.shapes.(graph.roots.(0)) and start = String.length "value " in
    if not (String.starts_with ~prefix:"value " expected) || String.length expected <> start + 8*count then
      rejected "value" expected;
    let expected i = Int32.of_string ("0x" ^ String.sub expected (start + 8*i) 8) in
    let same a b =
      let nan x = Int32.logand x 0x7fffffffl > 0x7f800000l in
      a = b || (nan a && nan b) in
    let run device =
      let steps,results = plan graph ~place:(fun _ _ -> device) ~fuse ~reuse:true in
      let texts = List.map (code (Format (C.F32,true))) steps in
      let code = prepare steps texts (List.map2 metal_source steps texts) in
      Fun.protect ~finally:(fun () -> release code) (fun () ->
        let slots = buffers C.F32 graph code in
        Fun.protect ~finally:(fun () -> Array.iter B.close slots) (fun () ->
          let found : H.words list = run_stages true code slots (Array.to_list (Array.mapi (fun i x -> i,x) inputs))
            [fst results.(0),Array1.create Int32 c_layout count] in
          List.for_all (fun found -> List.for_all (fun i -> same (expected i) found.{i}) (List.init count Fun.id)) found)) in
    let host = run Host in
    host,run GPU
  (* The verdict for each checker, without and with conversions. It is kept, so it must not come
     from another mode. *)
  let verdicts : (string * bool,bool * bool) Hashtbl.t = Hashtbl.create 1 and verdicts_lock = Mutex.create ()
  let require_device ~conversions checker =
    let host,device = with_lock verdicts_lock (fun () ->
      let verdict conversions probes = match Hashtbl.find_opt verdicts (checker,conversions) with
        | Some verdict -> verdict
        | None ->
          require_nearest ();
          let verdict = List.fold_left (fun (host,device) (edges,fuse,text) ->
            if host && device then follows checker edges ~fuse text else host,device) (true,true) probes in
          Hashtbl.replace verdicts (checker,conversions) verdict; verdict in
      let (host,device) as plain = verdict false (List.map (fun text -> edges,true,text) probes) in
      if not (conversions && host && device) then plain
      else verdict true (List.concat_map (fun fuse -> List.map (fun text -> half_edges,fuse,text) half_probes) [true;false])) in
    if not host then invalid_arg "this processor does not follow the f32 rules of verified plans";
    if not device then invalid_arg
      "this GPU does not follow the f32 rules of verified plans; use ~map:Host ~reduce:Host"

  type 'p source = { text : string; definition : 'p Kernel.t }
  let source text definition = { text;definition }

  let require_proofs () = Atomic.set proofs_required true
  let proofs_required () = Atomic.get proofs_required
  (* The proof of a graph without a text does not say what was meant. *)
  let permit text = permitted (if text = "" then Unchecked else Checked)

  (* The builder has gradients of all operations, and the definition in Lean those of a few. *)
  let explain checker text signature =
    let gradient = List.exists (String.starts_with ~prefix:"grad ") (String.split_on_char '(' text) in
    let inputs = String.concat "," (Array.to_list (Array.map (fun (_,shape) -> shape_text shape) signature)) in
    if gradient then match answer (Unix.realpath checker) "graph" ["graph";text;"f32;" ^ inputs] with
      | "no graph" -> invalid_arg
        "a verified program has no such gradient: the loss must be one f32 number and the name an input, \
         with only +, -, *, sum, matmul, to_f16 and to_f32 between them, no axis of it repeated but the first ones \
         and no f16 value used twice"
      | _ | exception Invalid_argument _ -> ()

  let compile_text text ~checker ~plan (p : 'p program) : 'p t =
    permit text;
    let Format (element,float) as format = format p.result in
    let snapshot = C.element_name element ^ ";" ^ with_lock p.mutex (fun () -> snapshot p.program float) in
    let graph = parse ~float snapshot in
    let steps,results = plan graph in
    let stages = describe steps results and slots = Array.map fst results in
    let checker = Unix.realpath checker in
    if float && List.exists (fun s -> s.device = GPU) steps then
      require_device ~conversions:(Array.mem true graph.half) checker;
    let texts = List.map (code format) steps in
    let sources = List.map2 metal_source steps texts in
    let results f items = String.concat "," (Array.to_list (Array.map f items)) in
    let name = Printf.sprintf "%d.%d" (Unix.getpid ()) (Atomic.fetch_and_add plans 1) in
    let arguments = [protocol;text;snapshot;results string_of_int slots;
        results (fun root -> shape_text graph.shapes.(root)) graph.roots]
      @ List.map encode steps @ texts @ sources in
    check_plan checker name arguments;
    { name;signature=p.signature;format;graph;slots;checker;arguments;stages;code=prepare steps texts sources;
      lock=Mutex.create ();closed=false }

  let compile ~checker ?(map=Host) ?(reduce=Host) ?(fuse=true) ?(reuse=true) p =
    compile_text "" ~checker ~plan:(plan ~place:(by_kind ~map ~reduce) ~fuse ~reuse) p
  let compile_with ~checker ~plan dtype signature source =
    let p = Kernel.compile dtype signature source.definition in
    Fun.protect ~finally:(fun () -> close_program p) (fun () ->
      (* Inputs are found by name, so the checked text must have the same names. *)
      let names = String.concat " " (Array.to_list (Array.map fst p.signature)) in
      if not (String.starts_with ~prefix:("(program (" ^ names ^ ") ") source.text) then
        invalid_arg "the inputs of the plan are not those of the program text";
      (* After (int comes a number, or something else if a variable has this name. *)
      let literal text =
        let digit i = i < String.length text && text.[i] >= '0' && text.[i] <= '9' in
        String.starts_with ~prefix:"int " text && (digit 4 || (digit 5 && text.[4] = '-')) in
      if p.result = 1 && List.exists literal (String.split_on_char '(' source.text) then
        invalid_arg "a verified f32 program has f32 literals, such as 2.0";
      try compile_text source.text ~checker ~plan p
      with (Invalid_argument _ | Error _) as rejection -> explain checker source.text signature; raise rejection)
  let compile_source ~checker ?(map=Host) ?(reduce=Host) ?(fuse=true) ?(reuse=true) dtype signature source =
    compile_with ~checker ~plan:(plan ~place:(by_kind ~map ~reduce) ~fuse ~reuse) dtype signature source
  let compile_placed ~checker ~place ?(fuse=true) ?(reuse=true) dtype signature source =
    compile_with ~checker dtype signature source ~plan:(fun graph ->
      let steps = assign ~inputs:(Array.length graph.inputs) (outline graph ~fuse) ~choose:lowest ~reuse in
      let host,results = steps ~device:(fun _ _ -> Host) in
      let devices = place (describe host results) in
      if Array.length devices <> List.length host then
        invalid_arg (Printf.sprintf "the placement has %d devices for %d stages" (Array.length devices) (List.length host));
      steps ~device:(fun i _ -> devices.(i)))
  let compile_automatic ~checker ?(costs=Costs.m1) ?(fuse=true) ?(reuse=true) dtype signature source =
    Costs.check costs;
    compile_with ~checker dtype signature source ~plan:(fun graph ->
      automatic costs ~inputs:(Array.length graph.inputs) ~gpu:(metal_available ()) (outline graph ~fuse) ~reuse)
  let stages p = Array.copy p.stages
  let waits p = Array.of_list (conflicts (List.map fst p.code))
  let estimate ?(costs=Costs.m1) p = Costs.check costs; estimated costs (List.map fst p.code)

  let evidence p = p.arguments
  let close p = with_lock p.lock (fun () ->
    if not p.closed then (p.closed <- true; release p.code))

  (* The tensors for these inputs, with their slots. They come in any order. *)
  let arrange (p : 'p t) slots inputs =
    let signature = Array.of_list (List.map (fun slot -> p.signature.(slot)) slots) in
    if Array.length inputs <> Array.length signature then
      invalid_arg "a verified plan requires exactly the declared inputs";
    check_inputs signature (Array.map (fun (name,(x : 'p tensor)) -> name,x.type_) inputs);
    List.map (fun slot ->
      let name = fst p.signature.(slot) in
      match List.filter (fun (n,_) -> n = name) (Array.to_list inputs) with
      | [_,(x : 'p tensor)] ->
        if x.dimensions <> p.graph.inputs.(slot) then invalid_arg "verified input shape mismatch";
        slot,x
      | _ -> invalid_arg ("verified plan requires exactly one input named " ^ name)) slots
  let all items = List.init (Array.length items) Fun.id

  (* One run, for the holder of the lock. The slots in [given] already have their data, and
     the host reads only the results at the places in [reads]. [evidence] makes the part of the
     evidence that comes before the plan. The memory of the slots in [keeps] stays after an
     accepted run, and that of [given], which no stage writes, in any case. *)
  let run_checked (p : 'p t) ~given ~inputs ~reads ~keeps ~evidence =
    if p.closed then invalid_arg "verified plan is closed";
    permit (List.nth p.arguments 1);
    let Format (element,float) = p.format in
    if float && List.exists (fun (s,_) -> s.device = Host) p.code then require_nearest ();
    let slots = buffers ~given element p.graph p.code in
    let given = List.map fst given in
    let memory slot = slots.(slot).B.memory in
    let handles kept = Array.of_list (List.map (fun slot -> (memory slot).B.handle) kept) in
    let release ~except = Array.iteri (fun slot b -> if not (List.mem slot except) then B.close b) slots in
    (* Both exist before the run. So whenever a signal handler raises, the state can leave
       the trace again. *)
    let run = trace_new () and before = handles given in
    try
      let shape result = p.graph.shapes.(p.graph.roots.(result)) in
      let results = List.map (fun result ->
        p.slots.(result),Array1.create char c_layout (C.element_size element * elements (shape result))) reads in
      trace_start run (handles (all slots));
      let results = run_stages ~overlap:(trace_overlap run) float p.code slots (List.map (fun (slot,(x : 'p tensor)) -> slot,x.data) inputs) results in
      trace_finish run;
      let stay = keeps @ List.filter (fun slot -> not (List.mem slot keeps)) given in
      if stay <> [] then trace_keep run (handles stay);
      release ~except:stay;
      let mode,events = evidence (trace_events run) in
      check_run p.checker p.name p.arguments mode events;
      Array.of_list (List.map2 (fun result data : 'p tensor ->
        { dimensions = Array.copy (shape result); type_ = slots.(0).B.code; data }) reads results),
      mode :: events @ p.arguments,List.map memory keeps
    with exn ->
      let backtrace = Printexc.get_raw_backtrace () in
      (* This waits for the device. The state comes first, and before any other signal. If the
         run has not begun, or has ended already, it has no slots to give back. *)
      (match given with
       | [] -> (try trace_finish run with Error _ | Invalid_argument _ -> ())
       | _ -> (try trace_keep run before with Error _ | Invalid_argument _ -> ()));
      release ~except:given;
      Printexc.raise_with_backtrace exn backtrace

  let execute_all_with_evidence (p : 'p t) inputs = with_lock p.lock (fun () ->
    let results,arguments,_ = run_checked p ~given:[] ~inputs:(arrange p (all p.signature) inputs)
      ~reads:(all p.slots) ~keeps:[] ~evidence:(fun events -> "queue",[events]) in
    results,arguments)
  let execute_all p inputs = fst (execute_all_with_evidence p inputs)
  let execute_with_evidence p inputs =
    if Array.length p.slots <> 1 then invalid_arg "the program has several results; use execute_all";
    let results,evidence = execute_all_with_evidence p inputs in
    results.(0),evidence
  let execute p inputs = fst (execute_with_evidence p inputs)

  let run_with_evidence p x = match p.signature with
    | [|name,_|] -> execute_with_evidence p [|name,x|]
    | _ -> invalid_arg "the verified plan does not have one input; use execute"
  let run p x = fst (run_with_evidence p x)

  module State = struct
    (* Each part of the state has an input and a result, in the order of the inputs. *)
    type link = { input : int; result : int }
    type 'p contents =
      | Initial of (int * 'p tensor) list (* by slot; no run has used them yet *)
      | Left of (B.memory * string) list (* in the order of the links, with the numbers of the recorder *)
    type 'p t = { plan : 'p plan; links : link list; guard : Mutex.t; mutable contents : 'p contents; mutable over : bool }

    let create (plan : 'p plan) ~next tensors =
      let place (name,result) =
        match List.find_opt (fun i -> fst plan.signature.(i) = name) (all plan.signature) with
        | None -> invalid_arg ("the verified plan has no input named " ^ name)
        | Some _ when result < 0 || result >= Array.length plan.slots ->
          invalid_arg (Printf.sprintf "the verified plan has no result %d" result)
        | Some input ->
          if plan.graph.inputs.(input) <> plan.graph.shapes.(plan.graph.roots.(result)) then
            invalid_arg (Printf.sprintf "result %d does not have the shape of the input %s" result name);
          { input;result } in
      let links = List.sort (fun a b -> compare a.input b.input) (List.map place (Array.to_list next)) in
      let distinct f = List.length (List.sort_uniq compare (List.map f links)) = List.length links in
      if links = [] then invalid_arg "a state has at least one input";
      if not (distinct (fun l -> l.input)) then invalid_arg "a part of the state has two results";
      if not (distinct (fun l -> plan.slots.(l.result))) then invalid_arg "two parts of the state have the same result";
      { plan;links;guard=Mutex.create ();over=false;
        contents=Initial (arrange plan (List.map (fun l -> l.input) links) tensors) }

    let using s f = with_lock s.guard (fun () ->
      if s.over then invalid_arg "the state is closed";
      f ())
    let discard memories = List.iter (fun m -> with_lock m.B.guard (fun () -> B.close_raw m.B.handle)) memories

    (* The numbers that a run left, for the slots that it names first. *)
    let numbers count events =
      List.filteri (fun i _ -> i < count) (List.filter_map (fun event ->
        match String.split_on_char ':' event with
        | ["k";_;number] -> Some number
        | _ -> None) (String.split_on_char ',' events))

    let step_with_evidence s inputs = using s (fun () -> with_lock s.plan.lock (fun () ->
      let p = s.plan in
      let part = List.map (fun l -> l.input) s.links and next = List.map (fun l -> l.result) s.links in
      let inputs = arrange p (List.filter (fun i -> not (List.mem i part)) (all p.signature)) inputs in
      let given,inputs,before = match s.contents with
        | Initial tensors -> [],List.sort (fun (a,_) (b,_) -> compare a b) (tensors @ inputs),[]
        | Left memories -> List.combine part (List.map fst memories),inputs,List.map snd memories in
      let join f items = String.concat "," (List.map f items) in
      let left = ref [] in
      let results,arguments,memories = run_checked p ~given ~inputs
        ~reads:(List.filter (fun r -> not (List.mem r next)) (all p.slots))
        ~keeps:(List.map (fun r -> p.slots.(r)) next)
        ~evidence:(fun events ->
          left := numbers (List.length next) events;
          "steps",join string_of_int part :: join string_of_int next :: [join Fun.id before;"1";events]) in
      (* The state moves on as a whole, and only after the verdict. *)
      s.contents <- Left (List.combine memories !left);
      discard (List.filter_map (fun (_,m) -> if List.memq m memories then None else Some m) given);
      results,arguments))
    let step s inputs = fst (step_with_evidence s inputs)

    let read s = using s (fun () ->
      let named slot tensor = fst s.plan.signature.(slot),tensor in
      Array.of_list (match s.contents with
        | Initial tensors -> List.map (fun (slot,x) -> named slot x) tensors
        | Left memories -> List.map2 (fun l (memory,_) ->
          let dimensions = Array.copy s.plan.graph.inputs.(l.input) in
          let data = Array1.create char c_layout (4 * elements dimensions) in
          with_lock memory.B.guard (fun () -> B.read_raw memory.B.handle 0 data);
          named l.input { dimensions;type_=snd s.plan.signature.(l.input);data }) s.links memories))

    let join steps =
      let parts = List.map (function
        | "steps" :: inputs :: results :: before :: "1" :: events :: plan -> (inputs,results,plan),before,events
        | _ -> invalid_arg "expected the evidence of one step") steps in
      match parts with
      | [] -> invalid_arg "no evidence of a step"
      | ((inputs,results,plan) as first,before,_) :: rest ->
        if List.exists (fun (other,_,_) -> other <> first) rest then
          invalid_arg "the steps are of different plans or states";
        "steps" :: inputs :: results :: before :: string_of_int (List.length parts) ::
          List.map (fun (_,_,events) -> events) parts @ plan

    let close s = with_lock s.guard (fun () ->
      if not s.over then begin
        s.over <- true;
        match s.contents with Left memories -> discard (List.map fst memories) | Initial _ -> ()
      end)
  end
end
