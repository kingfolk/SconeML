(** Synchronous typed graph construction over SconeML C ABI 1.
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
type kernel = Baseline | Tiled16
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
val matmul : f32 expr -> f32 expr -> f32 expr
val sum : ?axis:int -> 'a expr -> 'a expr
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
