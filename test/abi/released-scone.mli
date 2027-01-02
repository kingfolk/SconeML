(** Synchronous typed graph construction over SconeML C ABI 1.
    Tensors are dense, row-major and of rank 0 to 8.
    Inputs/results contain explicit binary32/binary16/i32 bits. Owners are abstract;
    close releases eagerly, GC finalizers provide a fallback. *)
type i32

(** Operations such as [matmul] and [div] take any floating type. *)
type !'precision floating
type single
type half
type f32 = single floating
type f16 = half floating

(** A type known only while the program runs, see {!section-mixed}. *)
type any
type _ dtype = I32 : i32 dtype | F32 : f32 dtype | F16 : f16 dtype

(** The parameter is the type of constants, ranges and inputs that name no other. *)
type 'a builder
type 'a expr

(** All inputs and results of an ['a program] have the type ['a]. *)
type 'a program
type 'a tensor
type backend = CPU | Metal | Resident | Optimized
(** Matmul kernels but [Fast] produce identical bits. [Auto], the default,
    selects one from the shape. [Measured] is for sessions: [Session.create]
    times the kernels on the device, once for each shape, and selects the
    fastest. [Tiled16] and [Blocked] require a Metal backend and f32 or f16. [Fast] is
    valid wherever [Auto] is. It permits f32 matmuls on Metal to round
    differently from the CPU, which makes most of them faster. *)
type kernel = Baseline | Tiled16 | Blocked | Auto | Measured | Fast
exception Error of int * string
val abi_version : unit -> int
val metal_available : unit -> bool
val create : 'a dtype -> (string * int array) array -> 'a builder
val close_builder : 'a builder -> unit
val input : 'a builder -> int -> 'a expr
val constant_bits : 'a builder -> int32 -> 'a expr
val i32 : 'a builder -> int32 -> i32 expr
val f32 : 'a builder -> float -> f32 expr
val f16 : 'a builder -> float -> f16 expr

(** Rounds to nearest even; f16 numbers are infinite from 65520 on. Conversions
    to i32 round toward zero and saturate, and NaN gives 0. *)
val cast : 'b dtype -> 'a expr -> 'b expr
val to_i32 : 'a expr -> i32 expr
val to_f32 : 'a expr -> f32 expr
val to_f16 : 'a expr -> f16 expr
val add : 'a expr -> 'a expr -> 'a expr
val sub : 'a expr -> 'a expr -> 'a expr
val mul : 'a expr -> 'a expr -> 'a expr

(** Products over the last two axes; leading axes broadcast. *)
val matmul : 'p floating expr -> 'p floating expr -> 'p floating expr

(** Correctly rounded quotient, for f32 under the signed-FTZ profile. *)
val div : 'p floating expr -> 'p floating expr -> 'p floating expr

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
val square_root : 'p floating expr -> 'p floating expr

val exponential : 'p floating expr -> 'p floating expr
val logarithm : 'p floating expr -> 'p floating expr
val hyperbolic_tangent : 'p floating expr -> 'p floating expr

(** [select c a b] is [a] where [c] is nonzero or NaN, else [b]. All operands
    broadcast and both branches are evaluated. *)
val select : 'a expr -> 'a expr -> 'a expr -> 'a expr

(** Multiplication by -1. *)
val neg : 'a expr -> 'a expr

(** {1 Shapes and reductions}
    Axes from [-1] down count from the last one. Everything here but [sum] keeps
    the bits of elements. *)

val dims : 'a expr -> int array

(** Extent of one axis. *)
val dim : 'a expr -> int -> int

(** Reduce one axis, or all of them. [keep] leaves extent 1 in place of a
    reduced axis. Extrema order elements as [minimum] and [maximum] do; they
    need at least one element, and any NaN gives NaN. *)
val sum : ?axis:int -> ?keep:bool -> 'a expr -> 'a expr

val reduce_min : ?axis:int -> ?keep:bool -> 'a expr -> 'a expr
val reduce_max : ?axis:int -> ?keep:bool -> 'a expr -> 'a expr

(** Result axis [i] is operand axis [axes.(i)]; all axes are reversed by
    default. *)
val transpose : ?axes:int array -> 'a expr -> 'a expr

(** Same row-major elements in another shape. One extent may be [-1] and is
    inferred. *)
val reshape : shape:int array -> 'a expr -> 'a expr

(** Repeats elements along new leading axes and axes of extent 1. *)
val broadcast : shape:int array -> 'a expr -> 'a expr

(** Elements [start <= i < stop] of one axis, by default all of them. Negative
    positions count from the end. *)
val slice : axis:int -> ?start:int -> ?stop:int -> 'a expr -> 'a expr

(** Joins tensors that differ at most in the extent of the axis. *)
val concat : axis:int -> 'a expr list -> 'a expr

(** [gather ~axis a indices] selects elements of one axis of [a]. The shape of
    [indices] replaces that axis. Indices of any type truncate toward zero and are
    clamped to the axis; NaN selects element 0. *)
val gather : axis:int -> 'a expr -> 'i expr -> 'a expr

(** [scatter_add ~axis ~size a indices] is the reverse of [gather]. The shape of
    [a] holds the shape of [indices] from [axis] on; one axis of extent [size]
    replaces it. Each element of [a] is added where [gather ~axis] would select
    it, in ascending order from zero and with the rounding of [sum]. A negative
    [axis] counts from the end of the result. *)
val scatter_add : axis:int -> size:int -> 'a expr -> 'i expr -> 'a expr

(** The numbers from 0 to [count - 1]; at most 2{^24} of them for f32 and
    2{^11} for f16. *)
val range : 'a builder -> int -> 'a expr

(** [gradients loss values] are the derivatives of [loss], which has one element,
    with respect to every element of [values]. They are ordinary expressions:
    other results can use them, and they have gradients as well. [loss] depends
    on a value only through its expression, so a value that did not take part in
    computing it has gradient 0. So have comparisons, indices and casts through i32. [minimum] and
    [maximum] of equal operands follow the first one, and equal extrema of a
    reduction share the gradient. *)
val gradients : 'p floating expr -> 'q floating expr array -> 'q floating expr array

val finish : 'a expr -> 'a program

(** A program with several results, which may repeat. Read them with
    [execute_all], [Session.run_all] or [Session.launch_all]; the functions for
    one result reject such a program. *)
val finish_all : 'a expr array -> 'a program

(** {1:mixed Several types in one program}
    Token numbers are i32 and weights may be f16 in an f32 program. Such inputs
    and results share arrays as values of type [any]. The functions with a [dtype]
    turn them back, and raise [Invalid_argument] if they have another type. *)

type any_dtype = Dtype : 'a dtype -> any_dtype [@@unboxed]
val any : 'a expr -> any expr
val typed : 'a dtype -> any expr -> 'a expr

(** Inputs with their own types. *)
val create_mixed : 'a dtype -> (string * any_dtype * int array) array -> 'a builder

(** The same graph with another type for constants, ranges and inputs. *)
val using : 'b dtype -> 'a builder -> 'b builder
val input_as : 'b dtype -> 'a builder -> int -> 'b expr

(** Takes any inputs and results, while [finish_all] requires one type. *)
val finish_any : any expr array -> any program
val any_tensor : 'a tensor -> any tensor
val typed_tensor : 'a dtype -> any tensor -> 'a tensor
val dtype : 'a tensor -> any_dtype

(** The memory of a tensor: its elements in row-major order, little-endian. Neither
    function copies, so a change of the bytes changes the tensor. *)
type bytes = (char, Bigarray.int8_unsigned_elt, Bigarray.c_layout) Bigarray.Array1.t
val tensor_bytes : 'a tensor -> bytes
val tensor_of_bytes : 'a dtype -> shape:int array -> bytes -> 'a tensor

(** {1 Programs and tensors} *)

val verify : 'a program -> unit
val close_program : 'a program -> unit
val tensor_bits : 'a dtype -> shape:int array -> int32 array -> 'a tensor
val tensor_i32 : shape:int array -> int32 array -> i32 tensor
val tensor_f32 : shape:int array -> float array -> f32 tensor
val tensor_f16 : shape:int array -> float array -> f16 tensor
val shape : 'a tensor -> int array

(** One word for each element; f16 bits are its lower half. *)
val bits : 'a tensor -> int32 array
val values_f32 : f32 tensor -> float array
val values_f16 : f16 tensor -> float array
val execute : ?backend:backend -> ?kernel:kernel -> 'a program ->
  (string * 'a tensor) array -> 'a tensor
val execute_all : ?backend:backend -> ?kernel:kernel -> 'a program ->
  (string * 'a tensor) array -> 'a tensor array

(** Restricted kernels constructed by [sconeml.ppx]. Input names determine the
    canonical signature order. Shape verification occurs during [compile]. *)
module Kernel : sig
  type 'a t =
    | Definition of string list * ('a builder -> 'a expr)
    | Results of string list * ('a builder -> 'a expr array)
    | Mixed of (string * any_dtype option) list * ('a builder -> any expr array)
        (** Inputs that name a type, as in [fun (tokens : i32) x -> ...]. *)
  val make : string array -> ('a builder -> 'a expr) -> 'a t
  val make_all : string array -> ('a builder -> 'a expr array) -> 'a t
  val compile : 'a dtype -> (string * int array) array -> 'a t -> 'a program

  (** For inputs or results of several types. The dtype is that of inputs that
      name none. *)
  val compile_any : 'a dtype -> (string * int array) array -> 'a t -> any program

  (** PPX support: constants of any dtype, and the builder of a value, for the type
      of that value. *)
  val integer : 'a builder -> int32 -> 'a expr
  val host : 'a builder -> int -> 'a expr
  val builder : 'a expr -> 'a builder

  (** PPX support: attach a construction expression's source position. *)
  val at : string -> int -> int -> (unit -> 'a) -> 'a
end

(** Compute kernels over explicit threads, groups and address spaces, written as
    OCaml functions. [let%kernel] of [sconeml.ppx] translates ordinary OCaml
    syntax to these functions; docs/kernels.md defines the language.

    A definition is an OCaml function over kernel values. Running it builds the
    kernel, so OCaml code around the kernel operations specializes it. *)
module Compute : sig
  type u32

  (** Half precision. Host values are rounded to it. *)
  type nonrec f16 = f16
  type two
  type four

  (** Two or four numbers that operations take together. *)
  type (!'a, !'width) vector
  type 'a x2 = ('a, two) vector
  type 'a x4 = ('a, four) vector

  (** Element types, with the host type of their values. The components of a
      vector are numbers. *)
  type ('a, 'host) element =
    | I32 : (i32, int32) element
    | U32 : (u32, int) element
    | F32 : (f32, float) element
    | F16 : (f16, float) element
    | X2 : ('a, 'host) element -> ('a x2, 'host array) element
    | X4 : ('a, 'host) element -> ('a x4, 'host array) element

  (** Device memory, initially zero. Reads and writes copy, and see the results
      of earlier launches. *)
  module Buffer : sig
    type !'a t
    val create : ('a, 'host) element -> int -> 'a t
    val of_array : ('a, 'host) element -> 'host array -> 'a t
    val to_array : ('a, 'host) element -> 'a t -> 'host array
    val write : ('a, 'host) element -> ?offset:int -> 'a t -> 'host array -> unit
    val read : ('a, 'host) element -> ?offset:int -> ?count:int -> 'a t -> 'host array
    val length : 'a t -> int

    (** The same memory with another element type, such as four times fewer
        [X4 F32] in place of [F32]. Its size must fit. *)
    val view : ('b, 'host) element -> 'a t -> 'b t
    val close : 'a t -> unit
  end

  (** {1 Values}
      One value per thread. Arithmetic is total: integers wrap, division by zero
      gives 0, shift counts are taken modulo 32, conversions saturate. It works on
      each component of vectors. The checker of [compile] rejects operations that
      an element type does not have. *)

  type !'a exp
  val number : ('a, 'host) element -> 'host -> 'a exp
  val u32 : int -> u32 exp
  val i32 : int32 -> i32 exp
  val f32 : float -> f32 exp
  val f16 : float -> f16 exp
  val bool : bool -> bool exp
  val add : 'a exp -> 'a exp -> 'a exp
  val sub : 'a exp -> 'a exp -> 'a exp
  val mul : 'a exp -> 'a exp -> 'a exp
  val div : 'a exp -> 'a exp -> 'a exp

  (** i32 and u32. *)
  val rem : 'a exp -> 'a exp -> 'a exp

  (** Not u32. *)
  val neg : 'a exp -> 'a exp
  val abs : 'a exp -> 'a exp

  (** [min a b] is [if b < a then b else a]. *)
  val min : 'a exp -> 'a exp -> 'a exp
  val max : 'a exp -> 'a exp -> 'a exp

  (** [min] and [max] of tensor programs: [-0.] orders below [+0.], any NaN gives NaN, and
      subnormal f32 numbers count as zeros. *)
  val minimum : 'a exp -> 'a exp -> 'a exp
  val maximum : 'a exp -> 'a exp -> 'a exp

  (** Bitwise, or logical on bool. *)
  val logand : 'a exp -> 'a exp -> 'a exp
  val logor : 'a exp -> 'a exp -> 'a exp
  val logxor : 'a exp -> 'a exp -> 'a exp
  val lognot : 'a exp -> 'a exp
  val shift_left : 'a exp -> u32 exp -> 'a exp
  val shift_right_logical : 'a exp -> u32 exp -> 'a exp

  (** Repeats the sign bit. *)
  val shift_right : 'a exp -> u32 exp -> 'a exp

  (** Comparisons are not for vectors. *)
  val less : 'a exp -> 'a exp -> bool exp
  val less_equal : 'a exp -> 'a exp -> bool exp
  val greater : 'a exp -> 'a exp -> bool exp
  val greater_equal : 'a exp -> 'a exp -> bool exp
  val equal : 'a exp -> 'a exp -> bool exp
  val not_equal : 'a exp -> 'a exp -> bool exp

  (** Lazy in the second operand. *)
  val both : bool exp -> bool exp -> bool exp
  val either : bool exp -> bool exp -> bool exp
  val not_ : bool exp -> bool exp

  (** f32, f16 and their vectors. [fma] is rounded once. *)
  val fma : 'a exp -> 'a exp -> 'a exp -> 'a exp
  val floor : 'a exp -> 'a exp
  val square_root : 'a exp -> 'a exp
  val exponential : 'a exp -> 'a exp
  val logarithm : 'a exp -> 'a exp
  val hyperbolic_tangent : 'a exp -> 'a exp

  (** Between numbers, or vectors of the same length. *)
  val convert : ('b, 'host) element -> 'a exp -> 'b exp
  val to_i32 : 'a exp -> i32 exp
  val to_u32 : 'a exp -> u32 exp
  val to_f32 : 'a exp -> f32 exp
  val to_f16 : 'a exp -> f16 exp

  (** The same bits as another type of that size. *)
  val reinterpret : ('b, 'host) element -> 'a exp -> 'b exp

  (** Evaluates one of the two values. *)
  val select : bool exp -> 'a exp -> 'a exp -> 'a exp

  val vec2 : 'a exp -> 'a exp -> 'a x2 exp
  val vec4 : 'a exp -> 'a exp -> 'a exp -> 'a exp -> 'a x4 exp

  (** One number in every component. *)
  val splat2 : 'a exp -> 'a x2 exp
  val splat4 : 'a exp -> 'a x4 exp

  (** Counted from 0. *)
  val component : ('a, 'width) vector exp -> int -> 'a exp

  (** {1 Positions} *)

  type axis = X | Y | Z
  val global_id : axis -> u32 exp
  val local_id : axis -> u32 exp
  val group_id : axis -> u32 exp
  val group_count : axis -> u32 exp

  (** The threads of the launch, [group_count] times the group size. *)
  val global_count : axis -> u32 exp
  val local_index : u32 exp
  val lane : u32 exp
  val lane_count : u32 exp
  val subgroup_id : u32 exp

  (** {1 Memory}
      The second parameter lists what an array permits. By default a load
      outside an array gives 0 and a store there does nothing. *)

  type (!'a, !'access) array
  type 'a input = ('a, [ `read ]) array
  type 'a output = ('a, [ `read | `write | `atomic ]) array

  (** One per group, undefined until written. *)
  type 'a shared = 'a output

  (** One per thread, initially zero. *)
  type 'a local = ('a, [ `read | `write ]) array
  val shared : ?name:string -> ('a, 'host) element -> int -> 'a shared
  val local : ?name:string -> ('a, 'host) element -> int -> 'a local
  val length : ('a, 'access) array -> u32 exp
  val load : ('a, 'access) array -> u32 exp -> 'a exp
  val store : ('a, [> `write ]) array -> u32 exp -> 'a exp -> unit

  (** {1 Statements}
      Valid only while a definition is being built. *)

  (** Evaluates the value once. *)
  val bind : ?name:string -> 'a exp -> 'a exp
  type !'a var
  val var : ?name:string -> 'a exp -> 'a var
  val get : 'a var -> 'a exp
  val assign : 'a var -> 'a exp -> unit
  val when_ : bool exp -> (unit -> unit) -> unit
  val if_ : bool exp -> (unit -> unit) -> (unit -> unit) -> unit

  (** The value of the branch taken, whose statements alone run. *)
  val choose : bool exp -> (unit -> 'a exp) -> (unit -> 'a exp) -> 'a exp

  (** Both bounds are included and are compared as signed integers. *)
  val for_ : ?name:string -> u32 exp -> u32 exp -> (u32 exp -> unit) -> unit
  val for_down : ?name:string -> u32 exp -> u32 exp -> (u32 exp -> unit) -> unit
  val while_ : (unit -> bool exp) -> (unit -> unit) -> unit

  (** Every thread of the group waits, then sees earlier writes to shared
      arrays, or with [storage_barrier] also to device buffers. *)
  val barrier : unit -> unit
  val storage_barrier : unit -> unit

  (** A condition that every launch must meet, and that [verify] may use. It
      compares parameters, lengths, [group_count], [global_count] and literals.
      Its arithmetic is exact: nothing wraps. *)
  val requires : bool exp -> unit

  (** At loop entry and after each iteration. Prefixes refer to a named
      output reduction at the given coordinates, before the next term. *)
  val invariant : bool exp -> unit
  val partial_i32 : i32 output -> u32 exp Stdlib.Array.t -> u32 exp -> i32 exp
  val partial_f32 : 'p floating output -> u32 exp Stdlib.Array.t -> u32 exp -> f32 exp

  (** Single i32 and u32, returning the previous value. *)
  val atomic_add : ('a, [> `atomic ]) array -> u32 exp -> 'a exp -> 'a exp
  val atomic_min : ('a, [> `atomic ]) array -> u32 exp -> 'a exp -> 'a exp
  val atomic_max : ('a, [> `atomic ]) array -> u32 exp -> 'a exp -> 'a exp

  (** Over the threads of a subgroup that execute the statement. *)
  val subgroup_sum : 'a exp -> 'a exp
  val subgroup_min : 'a exp -> 'a exp
  val subgroup_max : 'a exp -> 'a exp

  (** Excludes the thread itself. *)
  val subgroup_prefix_sum : 'a exp -> 'a exp
  val subgroup_any : bool exp -> bool exp
  val subgroup_all : bool exp -> bool exp
  val subgroup_broadcast : 'a exp -> int -> 'a exp
  val subgroup_shuffle : 'a exp -> u32 exp -> 'a exp

  (** {1 Definitions and launches}
      A signature lists the parameters once and gives two function types: the
      body over kernel values and the launch over buffers and numbers. *)

  type ('body, 'launch) signature =
    | Returning : (unit, unit) signature
    | Input : string * ('a, 'host) element * ('body, 'launch) signature ->
      ('a input -> 'body, 'a Buffer.t -> 'launch) signature
    | Output : string * ('a, 'host) element * ('body, 'launch) signature ->
      ('a output -> 'body, 'a Buffer.t -> 'launch) signature
    | Parameter : string * ('a, 'host) element * ('body, 'launch) signature ->
      ('a exp -> 'body, 'host -> 'launch) signature
  type 'launch definition
  val define : string -> ('body, 'launch) signature -> 'body -> 'launch definition

  (** The kernel in the text form of docs/kernels.md. *)
  val text : ?group:int * int * int -> ?subgroup:int -> 'launch definition -> string
  type 'launch t

  (** Builds, verifies and compiles. [Metal], the default, or [CPU], which
      interprets the kernel and reports data races. [~checked:false] removes the
      bounds checks. [subgroup] requires that number of lanes. *)
  val compile : ?backend:backend -> ?checked:bool -> ?group:int * int * int ->
    ?subgroup:int -> 'launch definition -> 'launch t

  type safety
  type results
  type ('launch, 'proof) verified

  (** Require all five safety proofs before compiling an unchecked pipeline. *)
  val compile_verified : ?backend:backend -> ?group:int * int * int ->
    ?subgroup:int -> ?timeout:float -> 'launch definition -> ('launch, safety) verified

  (** Also require exact results for a JSON specification. Only launches explicitly
      listed in [sizes] can run, even if a general proof was requested. *)
  val compile_specified : ?backend:backend -> ?group:int * int * int ->
    ?subgroup:int -> ?timeout:float -> spec:string -> 'launch definition -> ('launch, results) verified
  val launch_verified : ('launch, 'proof) verified -> groups:int * int * int -> 'launch
  val close_verified : ('launch, 'proof) verified -> unit

  (** Starts [groups] groups per axis once all arguments are given. *)
  val launch : 'launch t -> groups:int * int * int -> 'launch

  (** The fewest groups with at least that many threads per axis. *)
  val groups_for : 'launch t -> threads:int * int * int -> int * int * int

  type verdict =
    | Proven  (** For every launch that meets the requirements. *)
    | Refuted of string  (** By this launch and the error it gives on [CPU]. *)
    | Unproven of string  (** The accesses in question. *)

  (** [races]: threads never touch an element without a barrier between them if
      one of them writes, unless both accesses are atomic. [bounds]: no index
      lies outside its array, so that [~checked:false] is safe. [reads]: no thread
      reads an element of a shared array before one is written there. [loops]: every
      loop ends. [lanes]: shuffle and broadcast read participating lanes. *)
  type verification = { races : verdict; bounds : verdict; reads : verdict; loops : verdict; lanes : verdict }

  (** Considers all inputs, sizes and schedules without running the kernel. Needs
      the program z3, whose queries take at most [timeout] seconds each. See
      docs/kernel-verification.md for what a proof assumes. *)
  val verify : ?timeout:float -> 'launch t -> verification

  (** Whether all answers are [Proven]. *)
  val proven : verification -> bool

  (** The generated Metal source. *)
  val source : 'launch t -> string
  val close : 'launch t -> unit

  (** PPX support: attach a source position to later statements. *)
  val at : string -> int -> int -> unit
end

(** Tensors in device memory, shared by sessions and compute kernels without host
    copies. Work on them is asynchronous and takes effect in order. Reading a
    tensor waits for the work that produces it and raises its failure. *)
module Device : sig
  type !'a t

  (** Initially zero. *)
  val create : 'a dtype -> shape:int array -> 'a t
  val of_tensor : 'a tensor -> 'a t
  val to_tensor : 'a t -> 'a tensor
  val shape : 'a t -> int array

  (** The same memory for kernels, in row-major order. *)
  val buffer : 'a t -> 'a Compute.Buffer.t
  val of_buffer : shape:int array -> 'a Compute.Buffer.t -> 'a t

  (** The same memory, for programs of several types. *)
  val any : 'a t -> any t
  val typed : 'a dtype -> any t -> 'a t
  val close : 'a t -> unit

  (** Waits for all device work. Raises if any failed since the last call. *)
  val synchronize : unit -> unit

  (** Memory comes from one pool of the process, and released memory stays there
      up to 1 GiB. [allocations] counts requests to the device. *)
  type memory_statistics = { allocations : int; live_bytes : int; pooled_bytes : int }
  val memory_statistics : unit -> memory_statistics
  val trim_memory : unit -> unit
end

(** Selects the fastest of several implementations of the same computation by
    running them. *)
module Tune : sig
  (** [fastest ~key candidates ~launch] calls [launch] with the candidates in turn
      and returns the one that takes the least device time, or host time if it
      launches nothing on the device. Each candidate needs its own name. The first
      one wins unless others are clearly faster.

      The choice is remembered under the key and the device: later calls with the
      same key return it without launching. So the key must contain whatever
      decides which candidate is fastest, such as the problem size. *)
  val fastest : key:string -> (string * 'a) list -> launch:('a -> unit) -> 'a

  (** Adds the choices in a file to the remembered ones, also those of [Measured]
      sessions. Returns false if there is no such file. *)
  val load : string -> bool

  (** Writes all remembered choices as text. *)
  val save : string -> unit
end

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

  (** All results of a program, which may be one. *)
  val run_all : 'a t -> (string * 'a tensor) array -> 'a tensor array
  val run_all_with_statistics : 'a t -> (string * 'a tensor) array ->
    'a tensor array * run_statistics

  val result_shape : 'a t -> int array
  val result_shapes : 'a t -> int array array

  (** Computes from and into device memory. Returns without waiting or copying:
      later launches and [Device.to_tensor] see the result.
      [into] reuses the memory of a tensor that is not an input; its previous
      contents are lost. *)
  val launch : ?into:'a Device.t -> 'a t -> (string * 'a Device.t) array -> 'a Device.t

  (** One step that a program takes on the device. *)
  type step = {
    operation : string;
        (** Such as ["matmul"], ["sum"] or ["tanh"]; ["map"] for several elementwise
            operations, and ["zero"] for the result of an empty sum or product. *)
    dtype : any_dtype;
    shape : int array;  (** Of the result, or of the first of several. *)
    sources : string list;
        (** What the step computes, as positions ["file:line:column"] of the operations
            in [%scone] and [let%tensor], without repetitions. A gradient names the
            operation that it goes through and ends in [" (gradient)"]. *)
    gpu_ms : float;
  }
  type profile = {
    run_ms : float;  (** Device time of an ordinary run, in which steps may overlap. *)
    steps : step array;  (** In order. A large reduction takes several steps. *)
  }

  (** Measures the device time of each step. Waits while the program runs [runs]
      times, 5 by default, and once before, in turn as [launch] does and with the
      steps strictly one after another. Gives the medians and discards the results.
      Measure while the device is otherwise idle. *)
  val profile : ?runs:int -> 'a t -> (string * 'a Device.t) array -> profile

  (** A table with the slowest steps first. Steps of the same operation, shape and
      source lines, such as those of equal layers, share a row. *)
  val pp_profile : Format.formatter -> profile -> unit

  (** [into] gives distinct memory for each result. *)
  val launch_all : ?into:'a Device.t array -> 'a t -> (string * 'a Device.t) array ->
    'a Device.t array
end

(** Plans checked by the independent Lean executable. The program has tensors
    of i32 or of f32 as inputs and results, and consists of constants, [+], [-],
    [*], [min] and [max] of two tensors, [sum], [matmul] of two matrices (f32),
    [transpose], [reshape] and [broadcast]. An f32 program can convert numbers to
    f16, move, repeat or multiply them with [matmul] and convert them back.
    Tensors have at most 8 axes. *)
module Verified : sig
  type device = Host | GPU

  (** A plan for tensors of i32 or f32. *)
  type 'p t

  (** [checker] is the trusted path to the built sconeml-proof executable.
      The program can be closed after compilation. Keep the checker
      available and trusted for the lifetime of the plan.

      [map] and [reduce] place elementwise stages and those of sums and products.
      [fuse] computes values that are used once within the stage that uses
      them. [reuse] assigns buffers again whose contents are no longer
      needed. No choice changes the result. *)
  val compile : checker:string -> ?map:device -> ?reduce:device ->
    ?fuse:bool -> ?reuse:bool -> 'p program -> 'p t

  (** A program with its syntax tree, written as [[%verified fun x y -> ...]].
      It has [+], [-], [*], [min], [max], [matmul], [sum ?axis ?keep],
      [transpose ?axes], [reshape ~shape], [broadcast ~shape], [to_f16], [to_f32],
      literals, [let] and local functions. Axes and shapes are literals. An f32 program can have
      [grad loss x] for an input [x], if only [+], [-], [*], [sum] of all elements,
      [matmul], [to_f16] and [to_f32] are between them, and no f16 value is used twice.
      The input can be repeated for all rows.
      [grad loss (w, b)] gives several gradients, which [let dw, db = ... in] names.
      A program that ends in a tuple has several results. *)
  type 'p source

  (** Compiles a program for inputs of the given type and shapes. The checker also
      derives the meaning of the program from the syntax tree, so that neither
      the PPX nor the graph that it builds is trusted. *)
  val compile_source : checker:string -> ?map:device -> ?reduce:device ->
    ?fuse:bool -> ?reuse:bool -> 'p dtype -> (string * int array) array -> 'p source -> 'p t

  (** What a stage does for each element that it writes. [Map] computes it, [Pass] adds two
      neighbours on the way to a sum, and [Loop] adds all terms, for a matrix product or an
      i32 sum along an axis. [Arrange] puts the terms of sums along an axis in the order of
      a pass. *)
  type work = Map | Pass | Loop | Arrange

  type stage = {
    work : work;
    elements : int;  (** that the stage writes *)
    terms : int;  (** that it adds for each of them, or 1 *)
    results : int list;  (** the results of the program that need this stage, from 0 *)
    device : device;
  }

  (** As [compile_source], with a device for each stage. [place] gets all stages in the order of
      the plan, still on the [Host], and returns their devices in this order. The stages depend only
      on the program, the shapes, [fuse] and [reuse], so the devices of [stages] can be used again. *)
  val compile_placed : checker:string -> place:(stage array -> device array) ->
    ?fuse:bool -> ?reuse:bool -> 'p dtype -> (string * int array) array -> 'p source -> 'p t

  (** What [compile_automatic] expects of both devices. The times are in microseconds, and those
      for single numbers in nanoseconds. Later versions can have more fields, so change those of
      another value, as in [{ Costs.m1 with host_number = 1.5 }]. *)
  module Costs : sig
    type t = {
      stage : float;  (** the host: each of its own stages *)
      launch : float;  (** the host: each stage that it gives to the GPU *)
      command : float;  (** the host: the first of several GPU stages in a row *)
      start : float;  (** the GPU: from there to the begin of this stage *)
      dispatch : float;  (** the GPU: each stage *)
      wait : float;  (** from the end of GPU stages until the host goes on, if it has waited *)
      buffer : float;  (** each buffer that is not an input *)
      host_number : float;  (** the host: each number of a formula, for each element or term *)
      host_copy : float;  (** the host: each number that a stage reads from a buffer or writes to it *)
      gpu_copy : float;  (** the same for the GPU *)
      gpu_term : float;  (** the GPU: each product that it adds *)
      tiled_term : float;  (** the same for large matrices, which it computes in tiles *)
    }

    (** Measured on an Apple M1. *)
    val m1 : t
  end

  (** As [compile_source], with the devices for which a run should take the least time. This is an
      estimate from the shapes and [costs], by default [Costs.m1]. It runs nothing, so the same
      arguments give the same plan. Without Metal all stages are on the [Host]. With [reuse] a stage
      of the host can get another buffer instead of one that the GPU still uses. *)
  val compile_automatic : checker:string -> ?costs:Costs.t ->
    ?fuse:bool -> ?reuse:bool -> 'p dtype -> (string * int array) array -> 'p source -> 'p t

  (** The stages of the host that wait for the GPU, each with the last stage for which it waits.
      Both are numbers of [stages], from 0. All stages of the GPU before that one have completed too. At the
      end of a run the host waits for all others. *)
  val waits : 'p t -> (int * int) array

  (** The estimated time of a run in microseconds, without the copies of inputs and results and
      without the check. *)
  val estimate : ?costs:Costs.t -> 'p t -> float

  (** The stages of a plan, in the order in which they start. *)
  val stages : 'p t -> stage array

  (** From now on, this process runs only programs of [compile_source], [compile_placed] and
      [compile_automatic]. All other functions that run something raise [Invalid_argument]. There is no way
      back. See docs/trusted-base.md for what the proofs assume. *)
  val require_proofs : unit -> unit
  val proofs_required : unit -> bool

  (** PPX support: the text of the syntax tree, and the definition. *)
  val source : string -> 'p Kernel.t -> 'p source

  (** The complete list of checker arguments, including the original graph
      and emitted instructions. Preserve argument boundaries and newlines. *)
  val evidence : 'p t -> string list

  (** Takes exactly the declared inputs, in any order. The checker also
      validates each run before its results are returned. [execute] is for
      programs with one result. *)
  val execute : 'p t -> (string * 'p tensor) array -> 'p tensor

  (** Returns the same result and the complete replay arguments for this
      run, including device completions and buffer releases. *)
  val execute_with_evidence : 'p t -> (string * 'p tensor) array -> 'p tensor * string list

  (** All results of a program, in their order. A failure or a rejection gives none of them. *)
  val execute_all : 'p t -> (string * 'p tensor) array -> 'p tensor array
  val execute_all_with_evidence : 'p t -> (string * 'p tensor) array -> 'p tensor array * string list

  (** As [execute], for a program with one input. *)
  val run : 'p t -> 'p tensor -> 'p tensor
  val run_with_evidence : 'p t -> 'p tensor -> 'p tensor * string list

  (** Steps of one plan whose state stays on the device: results of a step are
      inputs of the next one, as the weights in training. *)
  module State : sig
    type 'p plan := 'p t
    type 'p t

    (** [next] names the inputs that are state, each with the number of the result
        that replaces it, from 0. Input and result have the same shape. The tensors
        are the first state. *)
    val create : 'p plan -> next:(string * int) array -> (string * 'p tensor) array -> 'p t

    (** One run, for the other inputs. It returns the results that are not state,
        in their order. The checker validates the run, and that it took the state
        which the accepted step before it left. Only then all parts of the state
        move on together. If a step fails or is rejected, the state stays as it
        was, and the step can be tried again. A signal handler that raises can come
        after the verdict, and then the state has moved on; [read] shows it. *)
    val step : 'p t -> (string * 'p tensor) array -> 'p tensor array
    val step_with_evidence : 'p t -> (string * 'p tensor) array -> 'p tensor array * string list

    (** Copies the state to the host, in the order of the inputs. *)
    val read : 'p t -> (string * 'p tensor) array

    (** The evidence of steps one after another as one list for the checker, which
        then also compares the state that each step took with the one left before. *)
    val join : string list list -> string list

    (** The plan stays open. *)
    val close : 'p t -> unit
  end

  val close : 'p t -> unit
end
