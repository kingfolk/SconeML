(** JSON values from untrusted text. Numbers without fraction and exponent that fit
    an [int] are [Int]. *)
type t =
  | Null
  | Bool of bool
  | Int of int
  | Float of float
  | String of string  (** UTF-8 *)
  | List of t list
  | Object of (string * t) list  (** in the order of the text, with distinct names *)

exception Malformed of string

(** Raises [Malformed] with the byte position, also for more than 64 levels. *)
val parse : string -> t

(** The text of a string, with quotes. The argument is UTF-8. *)
val quote : string -> string

val member : string -> t -> t option
