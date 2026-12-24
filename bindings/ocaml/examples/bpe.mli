(** The byte-level BPE tokens of GPT-2. Any text has tokens, and [decode] gives the
    text back. *)
type t

(** From the texts of vocab.json, which numbers the tokens, and merges.txt, which
    lists the pairs to join, the most important first. Raises [Failure] if they do
    not fit together. *)
val create : vocabulary:string -> merges:string -> t

val load : vocabulary:string -> merges:string -> t
(** The same from files. *)

val size : t -> int
val encode : t -> string -> int array

(** The bytes of the tokens. A character may span several tokens, so parts of a
    text need not be UTF-8. Raises [Invalid_argument] for unknown numbers. *)
val decode : t -> int array -> string

(** The pieces that are encoded on their own: words with the space before them,
    numbers, punctuation and other spaces. *)
val pieces : string -> string list
