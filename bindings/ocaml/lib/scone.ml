open Bigarray
type i32
type f32
type _ dtype = I32 : i32 dtype | F32 : f32 dtype
type backend = CPU | Metal | Resident | Optimized
type kernel = Baseline | Tiled16 | Blocked | Auto
let kernel_code = function Baseline -> 0 | Tiled16 -> 1 | Blocked -> 2 | Auto -> 3
exception Error of int * string
let () = Callback.register_exception "sconeml.error" (Error (0, ""))
type builder_owner
type program_owner
type result_owner
type storage = (int32, int32_elt, c_layout) Array1.t
external abi_version : unit -> int = "scone_abi_version"
external metal_available : unit -> bool = "scone_metal_available"
external create_raw : int -> (string * int array) array -> builder_owner = "scone_create"
external close_builder_raw : builder_owner -> unit = "scone_close_builder"
external input_raw : builder_owner -> int -> int = "scone_input"
external constant_raw : builder_owner -> int32 -> int = "scone_constant"
external binary_raw : builder_owner -> int -> int -> int -> int = "scone_binary"
external unary_raw : builder_owner -> int -> int -> int = "scone_unary"
external select_raw : builder_owner -> int -> int -> int -> int = "scone_select"
external sum_raw : builder_owner -> int -> int option -> int = "scone_sum"
external transpose_raw : builder_owner -> int -> int array option -> int = "scone_transpose"
external reshape_raw : builder_owner -> int -> int array -> int = "scone_reshape"
external finish_raw : builder_owner -> int -> program_owner = "scone_finish"
external verify_raw : program_owner -> unit = "scone_verify"
external close_program_raw : program_owner -> unit = "scone_close_program"
external execute_raw : program_owner -> (string * int array * storage) array ->
  int -> int -> result_owner = "scone_execute"
external read_result : result_owner -> int * int array * storage = "scone_read_result"
external close_result : result_owner -> unit = "scone_close_result"
let () = if abi_version () <> 1 then failwith "SconeML C ABI 1 required"
type 'a builder = { raw : builder_owner; dtype : 'a dtype; mutex : Mutex.t }
type 'a expr = { owner : 'a builder; id : int }
type 'a program = { program : program_owner; dtype : 'a dtype; mutex : Mutex.t }
type 'a tensor = { dimensions : int array; data : storage }
let dtype_code : type a. a dtype -> int = function I32 -> 0 | F32 -> 1
let with_lock mutex f =
  Mutex.lock mutex;
  Fun.protect ~finally:(fun () -> Mutex.unlock mutex) f
let create dtype signature =
  let signature = Array.map (fun (name, shape) -> name, Array.copy shape) signature in
  { raw = create_raw (dtype_code dtype) signature; dtype; mutex = Mutex.create () }
let close_builder (b : 'a builder) = with_lock b.mutex (fun () -> close_builder_raw b.raw)
let input (owner : 'a builder) index = with_lock owner.mutex (fun () -> { owner; id = input_raw owner.raw index })
let constant_bits (owner : 'a builder) bits = with_lock owner.mutex (fun () -> { owner; id = constant_raw owner.raw bits })
let i32 b x = constant_bits b x
let f32 b x =
  let bits = Int32.bits_of_float x in
  let exp = Int32.logand bits 0x7f800000l in
  let frac = Int32.logand bits 0x007fffffl in
  let bits = if exp = 0l && frac <> 0l then Int32.logand bits 0x80000000l else bits in
  constant_bits b bits
let binary op a b =
  if a.owner != b.owner then invalid_arg "SconeML operands belong to different builders";
  with_lock a.owner.mutex (fun () -> { owner = a.owner; id = binary_raw a.owner.raw op a.id b.id })
let add a b = binary 2 a b
let sub a b = binary 3 a b
let mul a b = binary 4 a b
let matmul (a : f32 expr) (b : f32 expr) = binary 5 a b
let div (a : f32 expr) (b : f32 expr) = binary 7 a b
let minimum a b = binary 8 a b
let maximum a b = binary 9 a b
let less a b = binary 10 a b
let equal a b = binary 11 a b
let unary op a =
  with_lock a.owner.mutex (fun () -> { owner = a.owner; id = unary_raw a.owner.raw op a.id })
let square_root a = unary 15 a
let exponential a = unary 16 a
let logarithm a = unary 17 a
let hyperbolic_tangent a = unary 18 a
let select condition a b =
  if condition.owner != a.owner || a.owner != b.owner then
    invalid_arg "SconeML operands belong to different builders";
  with_lock a.owner.mutex (fun () ->
    { owner = a.owner; id = select_raw a.owner.raw condition.id a.id b.id })
let constant_like : type a. a expr -> int32 -> a expr = fun a value ->
  match a.owner.dtype with
  | I32 -> i32 a.owner value
  | F32 -> f32 a.owner (Int32.to_float value)
let neg a = let minus_one = constant_like a (-1l) in mul a minus_one
let less_equal a b = let l = less a b in let e = equal a b in maximum l e
let not_equal a b = let e = equal a b in let one = constant_like a 1l in sub one e
let sum ?axis a = with_lock a.owner.mutex (fun () -> { owner = a.owner; id = sum_raw a.owner.raw a.id axis })
let transpose ?axes a =
  with_lock a.owner.mutex (fun () -> { owner = a.owner; id = transpose_raw a.owner.raw a.id axes })
let reshape ~shape a =
  with_lock a.owner.mutex (fun () -> { owner = a.owner; id = reshape_raw a.owner.raw a.id shape })
let finish a = with_lock a.owner.mutex (fun () -> { program = finish_raw a.owner.raw a.id; dtype = a.owner.dtype; mutex = Mutex.create () })
let verify p = with_lock p.mutex (fun () -> verify_raw p.program)
let close_program p = with_lock p.mutex (fun () -> close_program_raw p.program)
let elements shape =
  if Array.length shape > 8 then invalid_arg "tensor rank must be at most 8";
  Array.iter (fun d -> if d < 0 || Int64.of_int d > 0xffffffffL then invalid_arg "invalid tensor extent") shape;
  Array.fold_right (fun d count ->
    if d <> 0 && count > Int64.div 0xffffffffL (Int64.of_int d) then invalid_arg "tensor count exceeds u32";
    Int64.mul (Int64.of_int d) count) shape 1L |> Int64.to_int
let tensor_bits (_ : 'a dtype) ~shape values : 'a tensor =
  let shape = Array.copy shape in
  if Array.length values <> elements shape then invalid_arg "tensor storage count does not match shape";
  let data = Array1.create int32 c_layout (Array.length values) in
  Array.iteri (Array1.set data) values;
  { dimensions = Array.copy shape; data }
let tensor_i32 ~shape values = tensor_bits I32 ~shape values
let tensor_f32 ~shape values = tensor_bits F32 ~shape (Array.map Int32.bits_of_float values)
let shape t = Array.copy t.dimensions
let bits t = Array.init (Array1.dim t.data) (Array1.get t.data)
let values_f32 (t : f32 tensor) = Array.map Int32.float_of_bits (bits t)
let execute ?(backend=CPU) ?(kernel=Auto) p inputs =
  let args = Array.map (fun (name,t) -> name,t.dimensions,t.data) inputs in
  let backend = match backend with CPU -> 0 | Metal -> 1 | Resident -> 2 | Optimized -> 3 in
  let kernel = kernel_code kernel in
  let result = with_lock p.mutex (fun () -> execute_raw p.program args backend kernel) in
  Fun.protect ~finally:(fun () -> close_result result) (fun () ->
    let dtype,dimensions,data = read_result result in
    if dtype <> dtype_code p.dtype then failwith "SconeML result dtype mismatch";
    { dimensions; data })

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
  external close_raw : session_owner -> unit = "scone_session_close"
  external compilation_statistics_raw : session_owner -> compilation_statistics = "scone_session_compilation_statistics"
  external execute_raw : session_owner -> (string * int array * storage) array -> (int * int array * storage) * run_statistics = "scone_session_execute"
  type 'a t = { handle : session_owner; dtype : 'a dtype; lock : Mutex.t }
  let create ?(backend=Resident) ?(kernel=Auto) ?(fuse_maps=true) ?(reuse_temporaries=true) (p : 'a program) =
    let backend=match backend with CPU->0 | Metal->1 | Resident->2 | Optimized->3 in
    let kernel=kernel_code kernel in
    let handle=with_lock p.mutex (fun () -> create_raw p.program backend kernel fuse_maps reuse_temporaries) in
    { handle; dtype=p.dtype; lock=Mutex.create () }
  let close session = with_lock session.lock (fun () -> close_raw session.handle)
  let compilation_statistics session = with_lock session.lock (fun () -> compilation_statistics_raw session.handle)
  let run_with_statistics session inputs =
    let args=Array.map (fun (name,t) -> name,t.dimensions,t.data) inputs in
    let (dtype,dimensions,data),stats=with_lock session.lock (fun () -> execute_raw session.handle args) in
    if dtype <> dtype_code session.dtype then failwith "SconeML session result dtype mismatch";
    { dimensions; data },stats
  let run session inputs = fst (run_with_statistics session inputs)
end

module Kernel = struct
  type 'a t = Definition of string list * ('a builder -> 'a expr)
  exception Located of exn
  let make names construct = Definition (Array.to_list names, construct)
  let at file line column f =
    let prefix message = Printf.sprintf "%s:%d:%d: %s" file line column message in
    try f () with
    | Error (code,message) -> raise (Located (Error (code,prefix message)))
    | Invalid_argument message -> raise (Located (Invalid_argument (prefix message)))
  let integer : type a. a builder -> int32 -> a expr = fun builder value ->
    match builder.dtype with
    | I32 -> i32 builder value
    | F32 -> f32 builder (Int32.to_float value)
  let compile dtype signature (Definition (names, construct)) =
    if List.length names > 64 then invalid_arg "kernel input limit exceeded";
    let seen = Hashtbl.create (List.length names) in
    List.iter (fun name ->
      if Hashtbl.mem seen name then invalid_arg "duplicate kernel input name";
      Hashtbl.add seen name ()) names;
    if Array.length signature <> List.length names then
      invalid_arg "kernel signature must contain exactly the declared inputs";
    let signature = Array.map (fun name ->
      match Array.to_list signature |> List.filter (fun (n,_) -> n = name) with
      | [binding] -> binding
      | _ -> invalid_arg ("kernel requires exactly one input named " ^ name)) (Array.of_list names) in
    let builder = create dtype signature in
    try Fun.protect ~finally:(fun () -> close_builder builder) (fun () ->
      let result = construct builder in
      if result.owner != builder then invalid_arg "kernel returned an expression from another builder";
      finish result)
    with Located error -> raise error
end
