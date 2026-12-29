(** Files of named tensors in the safetensors format: the size of a JSON header in
    eight bytes, the header with the type, shape and position of each tensor, and
    the elements. *)

module Json = Json

(** A file that does not follow the format. Files are not trusted: every size and
    position is checked before any tensor is read. *)
exception Malformed of string

type t

(** [bytes] counts those of the elements. The format has more types than Scone. *)
type info = { dtype : string; shape : int array; bytes : int }

(** Maps the file into memory without reading the tensors. The file must not change
    or shrink while tensors of it are in use. *)
val read : string -> t

(** In the order of the elements in the file. *)
val names : t -> string list
val mem : t -> string -> bool

(** Raises [Not_found] for an unknown name. *)
val info : t -> string -> info
val metadata : t -> (string * string) list

(** The tensor without a copy; it keeps the file mapped. Raises [Not_found], or
    [Invalid_argument] if the file has another type or Scone does not have it. *)
val tensor : 'a Scone.dtype -> t -> string -> 'a Scone.tensor

val any_tensor : t -> string -> Scone.any Scone.tensor

(** Writes a file with the tensors in the given order. It replaces an existing file
    only once all data is stored, so no reader sees a part. *)
val write : ?metadata:(string * string) list -> string -> (string * Scone.any Scone.tensor) list -> unit
