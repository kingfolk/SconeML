(** GPT-2 in OCaml: the network, its published files and greedy generation on the
    device. *)
open Scone

type config = { vocabulary : int; positions : int; width : int; heads : int; depth : int }

(** The tensors of a model, or their names and shapes. A matrix has inputs as rows
    and outputs as columns. *)
type 'a linear = { weight : 'a; bias : 'a }
type 'a layer = {
  attention_norm : 'a linear;
  attention : 'a linear;  (** queries, keys and values side by side *)
  output : 'a linear;
  feed_forward_norm : 'a linear;
  up : 'a linear;
  down : 'a linear }
type 'a weights = { tokens : 'a; places : 'a; layers : 'a layer list; norm : 'a linear }

val map : ('a -> 'b) -> 'a weights -> 'b weights
val list : 'a weights -> 'a list

(** Names as in the published files. *)
val signature : config -> (string * int array) weights

(** From the text of config.json. Raises [Failure] for other networks. *)
val config_of_json : string -> config

(** The weights in a file, whose shapes must be those of the config. *)
val read_weights : config -> Safetensors.t -> any tensor weights

type t

(** Moves weights of type f32 or f16 to the device. [half] rounds all of them to f16
    there first. Texts have at most [capacity] tokens, by default all positions. *)
val load : ?backend:backend -> ?kernel:kernel -> ?half:bool -> ?capacity:int -> config ->
  any tensor weights -> t

(** The files config.json and model.safetensors of a directory. *)
val load_directory : ?backend:backend -> ?kernel:kernel -> ?half:bool -> ?capacity:int -> string -> t

val config : t -> config
val close : t -> unit

(** A text on the device and what the network remembers of it. *)
type state

(** Reads a text and chooses the next token: the one with the highest score, or the
    first of equal ones. *)
val start : t -> int array -> state

(** Adds the chosen token and chooses another. Returns without waiting. The memory
    of the given state is used again, so it must not be used any more. *)
val next : t -> state -> state

(** The device time of each step of [next], which leaves the state as it is. *)
val profile : ?runs:int -> t -> state -> Session.profile

(** All tokens including the chosen one. Waits for the device. *)
val tokens : state -> int array

(** Of every token of the vocabulary, as the next after all but the last of
    [tokens]. *)
val scores : state -> float array

(** [count] tokens after the text. *)
val generate : t -> count:int -> int array -> int array

(** The state after a text or a token as programs, for tests: weights come after
    the other inputs. *)
val first_program : config -> any tensor weights -> capacity:int -> count:int -> any program
val next_program : config -> any tensor weights -> capacity:int -> any program
val state_names : config -> string list
