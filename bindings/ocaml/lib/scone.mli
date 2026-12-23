(** Synchronous typed graph construction over SconeML C ABI 1.
    Tensors are dense, row-major and of rank 0 to 8.
    Inputs/results contain explicit binary32/i32 bits. Owners are abstract;
    close releases eagerly, GC finalizers provide a fallback. *)
type i32
type f32
type _ dtype = I32 : i32 dtype | F32 : f32 dtype
type 'a builder
type 'a expr
type 'a program
type 'a tensor
type backend = CPU | Metal | Resident | Optimized
(** Matmul kernels produce identical bits. [Auto], the default, selects the
    preferred one; [Tiled16] and [Blocked] require an f32 Metal backend. *)
type kernel = Baseline | Tiled16 | Blocked | Auto
exception Error of int * string
val abi_version : unit -> int
val metal_available : unit -> bool
val create : 'a dtype -> (string * int array) array -> 'a builder
val close_builder : 'a builder -> unit
val input : 'a builder -> int -> 'a expr
val constant_bits : 'a builder -> int32 -> 'a expr
val i32 : i32 builder -> int32 -> i32 expr
val f32 : f32 builder -> float -> f32 expr
val add : 'a expr -> 'a expr -> 'a expr
val sub : 'a expr -> 'a expr -> 'a expr
val mul : 'a expr -> 'a expr -> 'a expr

(** Products over the last two axes; leading axes broadcast. *)
val matmul : f32 expr -> f32 expr -> f32 expr

(** Correctly rounded f32 quotient under the signed-FTZ profile. *)
val div : f32 expr -> f32 expr -> f32 expr

(** [-0.] orders below [+0.]; any NaN operand gives NaN. i32 is signed. *)
val minimum : 'a expr -> 'a expr -> 'a expr
val maximum : 'a expr -> 'a expr -> 'a expr

(** Comparisons give 1 or 0 in the operand dtype. NaN operands make all of them
    0 except [not_equal]. *)
val less : 'a expr -> 'a expr -> 'a expr
val less_equal : 'a expr -> 'a expr -> 'a expr
val equal : 'a expr -> 'a expr -> 'a expr
val not_equal : 'a expr -> 'a expr -> 'a expr

(** The square root is correctly rounded. The other functions have a bounded
    error and return the same bits on every backend. *)
val square_root : f32 expr -> f32 expr

val exponential : f32 expr -> f32 expr
val logarithm : f32 expr -> f32 expr
val hyperbolic_tangent : f32 expr -> f32 expr

(** [select c a b] is [a] where [c] is nonzero or NaN, else [b]. All operands
    broadcast and both branches are evaluated. *)
val select : 'a expr -> 'a expr -> 'a expr -> 'a expr

(** Multiplication by -1. *)
val neg : 'a expr -> 'a expr

val sum : ?axis:int -> 'a expr -> 'a expr

(** Result axis [i] is operand axis [axes.(i)]; all axes are reversed by
    default. Bits are unchanged. *)
val transpose : ?axes:int array -> 'a expr -> 'a expr

(** Same row-major elements in another shape. One extent may be [-1] and is
    inferred. *)
val reshape : shape:int array -> 'a expr -> 'a expr
val finish : 'a expr -> 'a program
val verify : 'a program -> unit
val close_program : 'a program -> unit
val tensor_bits : 'a dtype -> shape:int array -> int32 array -> 'a tensor
val tensor_i32 : shape:int array -> int32 array -> i32 tensor
val tensor_f32 : shape:int array -> float array -> f32 tensor
val shape : 'a tensor -> int array
val bits : 'a tensor -> int32 array
val values_f32 : f32 tensor -> float array
val execute : ?backend:backend -> ?kernel:kernel -> 'a program ->
  (string * 'a tensor) array -> 'a tensor

(** Compiled resident/optimized Metal resources. Shapes, dtype, device and
    policy are fixed. Device buffers are allocated by the first run and kept
    for later runs when they total at most 1 GiB; results never share them.
    Creation copies the program. Close is idempotent; GC provides a fallback. *)
module Session : sig
  type 'a t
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
  val create : ?backend:backend -> ?kernel:kernel -> ?fuse_maps:bool ->
    ?reuse_temporaries:bool -> 'a program -> 'a t
  val close : 'a t -> unit
  val compilation_statistics : 'a t -> compilation_statistics
  val run_with_statistics : 'a t -> (string * 'a tensor) array -> 'a tensor * run_statistics
  val run : 'a t -> (string * 'a tensor) array -> 'a tensor
end

(** Restricted kernels constructed by [sconeml.ppx]. Input names determine the
    canonical signature order. Shape verification occurs during [compile]. *)
module Kernel : sig
  type 'a t = Definition of string list * ('a builder -> 'a expr)
  val make : string array -> ('a builder -> 'a expr) -> 'a t
  val compile : 'a dtype -> (string * int array) array -> 'a t -> 'a program
  val integer : 'a builder -> int32 -> 'a expr

  (** PPX support: attach a construction expression's source position. *)
  val at : string -> int -> int -> (unit -> 'a) -> 'a
end
