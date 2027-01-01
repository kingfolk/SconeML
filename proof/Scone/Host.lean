import Scone.Decimal
import Scone.Half
import Scone.Accesses

/- The host executor. This file writes the OCaml source of the executor, says
what its few forms mean, and proves what it computes. The binding compiles
exactly that text, and a test compares the bytes. To write the file again, run
  .lake/build/bin/sconeml-proof executor > ../bindings/ocaml/lib/host_stage.ml -/
namespace Scone.Host

/-! ## Values and expressions -/

-- The OCaml types `index` and `formula`. Their numbers may be negative.
inductive Place where
  | thread
  | term
  | number (n : Int)
  | sum (a b : Place)
  | product (a : Place) (n : Int)
  | quotient (a : Place) (n : Int)
  | remainder (a : Place) (n : Int)

inductive Tree where
  | load (source : Int) (at_ : Place)
  | constant (bits : Word)
  | binary (op : Arith) (x y : Tree)
  | padded (at_ : Place) (limit : Int)
  | cast (to : Precision) (x : Tree)

inductive Value (α : Type) where
  | int (n : Int)
  | word (bits : Word)            -- an int32
  | number (x : α)                -- an element of a tensor
  | bool (b : Bool)
  | string (s : String)
  | array (xs : List α)
  | arrays (xss : List (List α))
  deriving BEq

inductive Exp where
  | var (x : String)
  | int (n : Nat)
  | wide (n : Word)               -- 0x00800000, a native integer
  | zero                          -- 0l
  | quote (s : String)
  | first                         -- the call for the left operand, and
  | second                        -- for the right one, with the same arguments
  | inner                         -- the call for the index of a load
  | plus (a b : Exp)
  | times (a b : Exp)
  | quotient (a b : Exp)
  | remainder (a b : Exp)
  | minus (a b : Exp)
  | power (a : Exp)               -- 1 lsl a
  | less (a b : Exp)
  | get (a i : Exp)               -- a.(i), one of the sources
  | element (a i : Exp)           -- get a i, an element of a source
  | constant (a : Exp)            -- the number with these bits, which is the same int32
  | arith (op : Arith) (a b : Exp) -- numbers.add
  | rounded (a : Exp)             -- numbers.half
  | natural (a : Exp)             -- Int32.to_int a land 0xffffffff
  | word (a : Exp)                -- Int32.of_int a
  | scaled (a : Exp)              -- the bits of the f32 number a * 2^-24, as a native integer
  | concat (a b : Exp)
  | decimal (a : Exp)             -- string_of_int
  | signed (a : Exp)              -- Int32.to_string
  | unsigned (a : Exp)            -- Printf.sprintf "%lu"
  | hex (a : Exp)                 -- Printf.sprintf "%08lx"
  | cond (c a b : Exp)
  | bind (x : String) (a b : Exp)

-- A function that takes an index apart, and one for formulas that calls it.
-- Constructor arguments have the names of the patterns below.
structure IndexFun where
  name : String
  params : List String
  thread : Exp
  term : Exp
  number : Exp
  sum : Exp
  product : Exp
  quotient : Exp
  remainder : Exp

structure Fun where
  name : String
  params : List String
  index : IndexFun
  load : Exp
  constant : Exp
  binary : Arith → Exp
  padded : Exp
  cast : Precision → Exp

/-! ## The meaning -/

-- Native integers have 63 bits. An overflow, an index outside of an array or
-- a value of another type has no meaning here, though OCaml defines some.
def native (n : Int) : Option (Value α) := if n.natAbs < 2^62 then some (.int n) else none

def at_ (xs : List α) (i : Int) : Option α := if 0 ≤ i then xs[i.toNat]? else none

abbrev Env (α : Type) := List (String × Value α)

variable {α : Type} [Arithmetic α]

-- OCaml computes with numbers of binary64, where n * 2^-24 is exact.
def scaledBits (n : Nat) : Word := bitsOfFloat (.finite false (2^binary16.least * n))
def float24 (x : Int) : Option (Value α) :=
  if 0 ≤ x ∧ x < 2^24 then native (scaledBits x.toNat).toNat else none

-- The record `numbers` has the operations of the type of the elements, on the bits of
-- numbers. The one for i32 consists of functions of Int32. For f32 see `Bits` below.
def Exp.eval (left right inner : Option (Value α)) (env : Env α) : Exp → Option (Value α)
  | .var x => env.lookup x
  | .int n => native n
  | .wide n => native n.toNat
  | .zero => some (.word 0)
  | .quote s => some (.string s)
  | .first => left
  | .second => right
  | .inner => inner
  | .plus a b => do
    let .int x ← a.eval left right inner env | none
    let .int y ← b.eval left right inner env | none
    native (x + y)
  | .times a b => do
    let .int x ← a.eval left right inner env | none
    let .int y ← b.eval left right inner env | none
    native (x * y)
  | .quotient a b => do
    let .int x ← a.eval left right inner env | none
    let .int y ← b.eval left right inner env | none
    if 0 ≤ x ∧ 0 < y then native (x / y) else none
  | .remainder a b => do
    let .int x ← a.eval left right inner env | none
    let .int y ← b.eval left right inner env | none
    if 0 ≤ x ∧ 0 < y then native (x % y) else none
  | .minus a b => do
    let .int x ← a.eval left right inner env | none
    let .int y ← b.eval left right inner env | none
    native (x - y)
  | .power a => do
    let .int x ← a.eval left right inner env | none
    if 0 ≤ x ∧ x < 62 then native (2^x.toNat) else none
  | .less a b => do
    let .int x ← a.eval left right inner env | none
    let .int y ← b.eval left right inner env | none
    return .bool (decide (x < y))
  | .get a i => do
    let .arrays xss ← a.eval left right inner env | none
    let .int i ← i.eval left right inner env | none
    (at_ xss i).map .array
  | .element a i => do
    let .array xs ← a.eval left right inner env | none
    let .int i ← i.eval left right inner env | none
    (at_ xs i).map .number
  | .constant a => do
    let .word x ← a.eval left right inner env | none
    return .number (Arithmetic.word x)
  | .arith op a b => do
    let .number x ← a.eval left right inner env | none
    let .number y ← b.eval left right inner env | none
    return .number (op.apply x y)
  | .rounded a => do
    let .number x ← a.eval left right inner env | none
    return .number (Arithmetic.half x)
  | .natural a => do
    let .word x ← a.eval left right inner env | none
    native x.toNat
  | .word a => do
    let .int x ← a.eval left right inner env | none
    return .word (BitVec.ofInt 32 x)
  | .scaled a => do
    let .int x ← a.eval left right inner env | none
    float24 x
  | .concat a b => do
    let .string x ← a.eval left right inner env | none
    let .string y ← b.eval left right inner env | none
    return .string (x ++ y)
  | .decimal a => do
    let .int x ← a.eval left right inner env | none
    return .string (Scone.decimal x)
  | .signed a => do
    let .word x ← a.eval left right inner env | none
    return .string (Scone.decimal x.toInt)
  | .unsigned a => do
    let .word x ← a.eval left right inner env | none
    return .string (Scone.decimal x.toNat)
  | .hex a => do
    let .word x ← a.eval left right inner env | none
    return .string (Scone.hex x)
  | .cond c a b => do
    let .bool c ← c.eval left right inner env | none
    if c then a.eval left right inner env else b.eval left right inner env
  | .bind x a b => do
    let v ← a.eval left right inner env
    b.eval left right inner ((x, v) :: env)

def IndexFun.eval (f : IndexFun) (args : Env α) : Place → Option (Value α)
  | .thread => f.thread.eval none none none args
  | .term => f.term.eval none none none args
  | .number n => f.number.eval none none none (("n", .int n) :: args)
  | .sum a b => f.sum.eval (f.eval args a) (f.eval args b) none args
  | .product a n => f.product.eval (f.eval args a) none none (("n", .int n) :: args)
  | .quotient a n => f.quotient.eval (f.eval args a) none none (("n", .int n) :: args)
  | .remainder a n => f.remainder.eval (f.eval args a) none none (("n", .int n) :: args)

-- The inner function gets those arguments that have the names of its parameters.
def Fun.inner (f : Fun) (args : Env α) : Place → Option (Value α) :=
  f.index.eval (args.filter fun a => f.index.params.contains a.1)

def Fun.eval (f : Fun) (args : Env α) : Tree → Option (Value α)
  | .load k e => f.load.eval none none (f.inner args e) (("k", .int k) :: args)
  | .constant v => f.constant.eval none none none (("bits", .word v) :: args)
  | .binary op a b => (f.binary op).eval (f.eval args a) (f.eval args b) none args
  | .padded e n => f.padded.eval none none (f.inner args e) (("n", .int n) :: args)
  | .cast to a => (f.cast to).eval (f.eval args a) none none args

/-! ## The text -/

def Exp.atomic : Exp → Bool
  | .var _ | .int _ | .wide _ | .zero | .quote _ | .get _ _ => true
  | .constant a => a.atomic
  | _ => false

def Exp.isConcat : Exp → Bool
  | .concat .. => true
  | _ => false

def Exp.isBind : Exp → Bool
  | .bind .. => true
  | _ => false

def paren (closed : Bool) (s : String) : String := if closed then s else "(" ++ s ++ ")"

-- Operands that are not atomic get parentheses. Only a chain of ^ needs none.
def Exp.text (call inner : String) : Exp → String
  | .var x => x
  | .int n => toString n
  | .wide n => "0x" ++ Scone.hex n
  | .zero => "0l"
  | .quote s => "\"" ++ s ++ "\""
  | .first => call ++ " a"
  | .second => call ++ " b"
  | .inner => inner ++ " at"
  | .plus a b => paren a.atomic (a.text call inner) ++ " + " ++ paren b.atomic (b.text call inner)
  | .times a b => paren a.atomic (a.text call inner) ++ " * " ++ paren b.atomic (b.text call inner)
  | .quotient a b => paren a.atomic (a.text call inner) ++ " / " ++ paren b.atomic (b.text call inner)
  | .remainder a b =>
    paren a.atomic (a.text call inner) ++ " mod " ++ paren b.atomic (b.text call inner)
  | .minus a b => paren a.atomic (a.text call inner) ++ " - " ++ paren b.atomic (b.text call inner)
  | .power a => "1 lsl " ++ paren a.atomic (a.text call inner)
  | .less a b => paren a.atomic (a.text call inner) ++ " < " ++ paren b.atomic (b.text call inner)
  | .get a i => paren a.atomic (a.text call inner) ++ ".(" ++ i.text call inner ++ ")"
  | .element a i => "get " ++ paren a.atomic (a.text call inner) ++ " " ++ paren i.atomic (i.text call inner)
  | .constant a => a.text call inner
  | .arith op a b => "numbers." ++ op.name ++ " " ++ paren a.atomic (a.text call inner) ++ " " ++
    paren b.atomic (b.text call inner)
  | .rounded a => "numbers.half " ++ paren a.atomic (a.text call inner)
  | .natural a => "Int32.to_int " ++ paren a.atomic (a.text call inner) ++ " land 0xffffffff"
  | .word a => "Int32.of_int " ++ paren a.atomic (a.text call inner)
  | .scaled a => "Int32.to_int (Int32.bits_of_float (Float.of_int " ++ paren a.atomic (a.text call inner) ++
    " *. 0x1p-24))"
  | .concat a b => paren a.atomic (a.text call inner) ++ " ^ " ++
    paren (b.atomic || b.isConcat) (b.text call inner)
  | .decimal a => "string_of_int " ++ paren a.atomic (a.text call inner)
  | .signed a => "Int32.to_string " ++ paren a.atomic (a.text call inner)
  | .unsigned a => "Printf.sprintf \"%lu\" " ++ paren a.atomic (a.text call inner)
  | .hex a => "Printf.sprintf \"%08lx\" " ++ paren a.atomic (a.text call inner)
  | .cond c a b => "if " ++ c.text call inner ++ " then " ++ paren a.atomic (a.text call inner) ++
    " else " ++ paren b.atomic (b.text call inner)
  | .bind x a b => "let " ++ x ++ " = " ++ a.text call inner ++ " in\n    " ++ b.text call inner

-- The same text with lines, for an expression that ends where its text ends. So the last part
-- of it needs no parentheses.
def Exp.lines : Exp → String
  | .bind x a b => "let " ++ x ++ " = " ++ a.lines ++ " in\n  " ++ b.lines
  | .cond c a b => "if " ++ c.text "" "" ++ " then " ++ paren a.atomic (a.text "" "") ++ "\n  else " ++ b.lines
  | e => e.text "" ""

private def arm (call inner pattern : String) (e : Exp) : String :=
  "  | " ++ pattern ++ " ->" ++ (if e.isBind then "\n    " else " ") ++ e.text call inner ++ "\n"

def IndexFun.call (f : IndexFun) : String := " ".intercalate (f.name :: f.params)

def IndexFun.text (f : IndexFun) : String :=
  let arm := arm f.call ""
  "let rec " ++ f.call ++ " = function\n" ++
  arm "Thread" f.thread ++
  arm "Term" f.term ++
  arm "Number n" f.number ++
  arm "Sum (a,b)" f.sum ++
  arm "Product (a,n)" f.product ++
  arm "Quotient (a,n)" f.quotient ++
  arm "Remainder (a,n)" f.remainder

def Fun.text (f : Fun) : String :=
  let call := " ".intercalate (f.name :: f.params)
  let arm := arm call f.index.call
  "let rec " ++ call ++ " = function\n" ++
  arm "Load (k,at)" f.load ++
  arm "Word bits" f.constant ++
  arm "Apply (Plus,a,b)" (f.binary .add) ++
  arm "Apply (Minus,a,b)" (f.binary .sub) ++
  arm "Apply (Times,a,b)" (f.binary .mul) ++
  arm "Apply (Minimum,a,b)" (f.binary .minimum) ++
  arm "Apply (Maximum,a,b)" (f.binary .maximum) ++
  arm "Padded (at,n)" f.padded ++
  arm "Half a" (f.cast .half) ++
  arm "Full a" (f.cast .full)

/-! ## The program -/

private def quotes (parts : List Exp) : Exp := match parts.reverse with
  | [] => .quote ""
  | last :: rest => rest.foldl (fun e part => .concat part e) last

def placeFun : IndexFun where
  name := "place"
  params := []
  thread := .quote gid
  term := .quote counter
  number := quotes [.quote "(u32 ", .decimal (.var "n"), .quote ")"]
  sum := quotes [.quote "(add ", .first, .quote " ", .second, .quote ")"]
  product := step "(mul "
  quotient := step "(div "
  remainder := step "(rem "
where step (name : String) : Exp :=
  quotes [.quote name, .first, .quote " (u32 ", .decimal (.var "n"), .quote "))"]

def indexFun : IndexFun where
  name := "index"
  params := ["i", "term"]
  thread := .var "i"
  term := .var "term"
  number := .var "n"
  sum := .plus .first .second
  product := .times .first (.var "n")
  quotient := .quotient .first (.var "n")
  remainder := .remainder .first (.var "n")

def textFun : Fun where
  name := "text"
  params := ["float", "gpu"]
  index := placeFun
  load := quotes [.quote "(load x", .decimal (.var "k"), .quote " ", .inner, .quote ")"]
  constant := .cond (.var "float")
    (.cond (.var "gpu")
      (quotes [.quote "(bits f32 (add (u32 ", .unsigned (.var "bits"),
        .quote ") (sub (group_count 1) (u32 1))))"])
      (quotes [.quote "(f32 0x", .hex (.var "bits"), .quote ")"]))
    (quotes [.quote "(i32 ", .signed (.var "bits"), .quote ")"])
  binary op := quotes [.quote s!"({op.name} ", .first, .quote " ", .second, .quote ")"]
  padded := .bind "j" .inner
    (quotes [.quote "(select (lt ", .var "j", .quote " (u32 ", .decimal (.var "n"),
      .quote ")) (load x0 ", .var "j",
      .cond (.var "float")
        (.cond (.var "gpu") (.quote ") (bits f32 (add (u32 0) (sub (group_count 1) (u32 1)))))")
          (.quote ") (f32 0x00000000))"))
        (.quote ") (i32 0))")])
  cast to := quotes [.quote s!"(convert {to.name} ", .first, .quote ")"]

def evalFun : Fun where
  name := "eval"
  params := ["numbers", "sources", "i", "term"]
  index := indexFun
  load := .element (.get (.var "sources") (.var "k")) .inner
  constant := .constant (.var "bits")
  binary op := .arith op .first .second
  padded := .bind "j" .inner
    (.cond (.less (.var "j") (.var "n")) (.element (.get (.var "sources") (.int 0)) (.var "j"))
      (.constant .zero))
  cast
    | .half => .rounded .first
    | .full => .first

-- The bits of an f16 number, from those of an f32 number. The digits are divided by `step`,
-- and the rest decides. What is halfway goes to the even number.
def narrowBody : Exp :=
  .bind "bits" (.natural (.var "word")) <|
  .bind "sign" (.times (.quotient (.var "bits") (.wide 0x80000000)) (.int 32768)) <|
  .bind "a" (.remainder (.var "bits") (.wide 0x80000000)) <|
  .cond (.less (.wide 0x7f800000) (.var "a")) (.int 32256) <|
  .cond (.less (.wide 0x477fefff) (.var "a")) (.plus (.var "sign") (.int 31744)) <|
  .cond (.less (.var "a") (.wide 0x33000000)) (.var "sign") <|
  .bind "e" (.quotient (.var "a") (.wide 0x00800000)) <|
  .bind "d" (.plus (.wide 0x00800000) (.remainder (.var "a") (.wide 0x00800000))) <|
  .bind "k" (.cond (.less (.var "e") (.int 113)) (.int 113) (.var "e")) <|
  .bind "step" (.power (.minus (.plus (.var "k") (.int 13)) (.var "e"))) <|
  .bind "q" (.quotient (.var "d") (.var "step")) <|
  .bind "r" (.times (.int 2) (.remainder (.var "d") (.var "step"))) <|
  .bind "up" (.cond (.less (.var "step") (.var "r")) (.int 1)
    (.cond (.less (.var "r") (.var "step")) (.int 0) (.remainder (.var "q") (.int 2)))) <|
  .plus (.plus (.var "sign") (.times (.minus (.var "k") (.int 113)) (.int 1024))) (.plus (.var "q") (.var "up"))

-- The other way. Every f16 number is an f32 number.
def widenBody : Exp :=
  .bind "sign" (.times (.quotient (.var "bits") (.int 32768)) (.wide 0x80000000)) <|
  .bind "e" (.remainder (.quotient (.var "bits") (.int 1024)) (.int 32)) <|
  .bind "d" (.remainder (.var "bits") (.int 1024)) <|
  .bind "a" (
    .cond (.less (.int 30) (.var "e")) (.cond (.less (.var "d") (.int 1)) (.wide 0x7f800000) (.wide 0x7fc00000)) <|
    .cond (.less (.var "e") (.int 1)) (.scaled (.var "d")) <|
    .plus (.times (.plus (.var "e") (.int 112)) (.wide 0x00800000)) (.times (.var "d") (.int 8192))) <|
  .word (.plus (.var "sign") (.var "a"))

def narrow (word : Word) : Option Int :=
  match narrowBody.eval (α := Word) none none none [("word", .word word)] with
  | some (.int n) => some n
  | _ => none

def widen (bits : Int) : Option Word :=
  match widenBody.eval (α := Word) none none none [("bits", .int bits)] with
  | some (.word w) => some w
  | _ => none

-- What is left of an f32 number after both.
def half (word : Word) : Option Word := do widen (← narrow word)

-- The instructions of a host stage, and its execution. OCaml calls the function
-- of Array1.init for all indices below the length, which must not be negative.
-- The function `sum` of the program calls its argument for 0, 1 and so on, and
-- adds zero to the last total.
def code (e : Element) (out : Precision) (guard : Int) (terms : Option Int) (t : Tree) : Option String := do
  let .string s ← textFun.eval (α := Word) [("float", .bool (e == .f32)), ("gpu", .bool false)] t | none
  return "host " ++ e.buffer out ++ " " ++ Scone.decimal guard ++ " " ++ (match terms with
    | none => ""
    | some n => "sum " ++ Scone.decimal n ++ " ") ++ s

def element (sources : List (List α)) (t : Tree) (i term : Nat) : Option α := do
  let .number v ← evalFun.eval
    [("sources", .arrays sources), ("i", .int i), ("term", .int term)] t | none
  return v

def sum (n : Int) (f : Nat → Option α) : Option α :=
  ((List.range n.toNat).foldlM (fun total term => do return Arith.add.apply total (← f term))
    zero).map (Arith.add.apply · zero)

-- The buffers have the type of the record of operations, e.
def stage (e : Element) (sources : List (List α)) (guard : Int) (terms : Option Int) (t : Tree) :
    Option (List α) :=
  if e ≠ Element.of α ∨ guard < 0 then none else
    (List.range guard.toNat).mapM fun i => match terms with
      | none => element sources t i 0
      | some n => sum n (element sources t i)

def program : String :=
  "(* Written by proof/Scone/Host.lean, which also proves what it computes. *)\n" ++
  "type operation = Plus | Minus | Times | Minimum | Maximum\n" ++
  "type index =\n" ++
  "  | Thread (* i, the element of the output *)\n" ++
  "  | Term (* the position in a sum *)\n" ++
  "  | Number of int\n" ++
  "  | Sum of index * index\n" ++
  "  | Product of index * int\n" ++
  "  | Quotient of index * int\n" ++
  "  | Remainder of index * int\n" ++
  "type formula =\n" ++
  "  | Load of int * index (* an element of a source *)\n" ++
  "  | Word of int32 (* the number with these bits *)\n" ++
  "  | Apply of operation * formula * formula\n" ++
  "  | Padded of index * int (* one of the first source, or zero past the length *)\n" ++
  "  | Half of formula (* the closest f16 number, which is an f32 number too *)\n" ++
  "  | Full of formula (* an f16 number as an f32 number *)\n\n" ++
  "(* From the bits of an f32 number to those of the closest f16 number, and back. *)\n" ++
  "let narrow word =\n  " ++ narrowBody.lines ++ "\n" ++
  "let widen bits =\n  " ++ widenBody.lines ++ "\n\n" ++
  "(* The elements of a tensor, as the bits of the numbers. All f16 numbers are converted to\n" ++
  "   f32 when they are read, and a number is rounded when it is stored as f16. *)\n" ++
  "type words = (int32, Bigarray.int32_elt, Bigarray.c_layout) Bigarray.Array1.t\n" ++
  "type halves = (int, Bigarray.int16_unsigned_elt, Bigarray.c_layout) Bigarray.Array1.t\n" ++
  "type elements = Words of words | Halves of halves\n" ++
  "let get elements i = match elements with\n" ++
  "  | Words words -> words.{i}\n" ++
  "  | Halves halves -> widen halves.{i}\n\n" ++
  "(* The operations on them. *)\n" ++
  "type numbers = {\n" ++
  "  float : bool;\n" ++
  "  add : int32 -> int32 -> int32;\n" ++
  "  sub : int32 -> int32 -> int32;\n" ++
  "  mul : int32 -> int32 -> int32;\n" ++
  "  minimum : int32 -> int32 -> int32;\n" ++
  "  maximum : int32 -> int32 -> int32;\n" ++
  "  half : int32 -> int32;\n" ++
  "}\n\n" ++
  "let i32 =\n" ++
  "  { float = false; add = Int32.add; sub = Int32.sub; mul = Int32.mul;\n" ++
  "    minimum = Int32.min; maximum = Int32.max; half = Fun.id }\n\n" ++
  calculation ++ "\n" ++
  placeFun.text ++ "\n" ++ indexFun.text ++ "\n" ++ textFun.text ++ "\n" ++ evalFun.text ++ "\n" ++
  "(* With `half` the output has f16 numbers. Only f32 stages have such an output. *)\n" ++
  "let code numbers half guard terms formula =\n" ++
  "  \"host \" ^ (if numbers.float then \"f\" else \"i\") ^ (if half then \"16 \" else \"32 \")\n" ++
  "  ^ string_of_int guard ^ \" \"\n" ++
  "  ^ (match terms with None -> \"\" | Some n -> \"sum \" ^ string_of_int n ^ \" \")\n" ++
  "  ^ text numbers.float false formula\n\n" ++
  "let sum numbers n f =\n" ++
  "  let rec from term total =\n" ++
  "    if term < n then from (term + 1) (numbers.add total (f term))\n" ++
  "    else numbers.add total 0l\n" ++
  "  in\n" ++
  "  from 0 0l\n\n" ++
  "let stage numbers half sources guard terms formula =\n" ++
  "  let value i = match terms with\n" ++
  "    | None -> eval numbers sources i 0 formula\n" ++
  "    | Some n -> sum numbers n (fun term -> eval numbers sources i term formula)\n" ++
  "  in\n" ++
  "  if half then\n" ++
  "    Halves (Bigarray.(Array1.init Int16_unsigned C_layout) guard (fun i -> narrow (value i)))\n" ++
  "  else Words (Bigarray.(Array1.init Int32 C_layout) guard value)\n"

/-! ## The text of a tree determines it -/

def Place.text : Place → String
  | .thread => gid
  | .term => counter
  | .number n => "(u32 " ++ (decimal n ++ ")")
  | .sum a b => "(add " ++ (a.text ++ (" " ++ (b.text ++ ")")))
  | .product a n => "(mul " ++ (a.text ++ (" (u32 " ++ (decimal n ++ "))")))
  | .quotient a n => "(div " ++ (a.text ++ (" (u32 " ++ (decimal n ++ "))")))
  | .remainder a n => "(rem " ++ (a.text ++ (" (u32 " ++ (decimal n ++ "))")))

def Tree.text (t : Element) : Tree → String
  | .load k e => "(load x" ++ (decimal k ++ (" " ++ (e.text ++ ")")))
  | .constant v => t.literal v
  | .binary op a b => s!"({op.name} " ++ (a.text t ++ (" " ++ (b.text t ++ ")")))
  | .padded e n => "(select (lt " ++ (e.text ++ (" (u32 " ++ (decimal n ++ (")) (load x0 " ++
      (e.text ++ (") " ++ (t.literal 0 ++ ")")))))))
  | .cast to x => s!"(convert {to.name} " ++ (x.text t ++ ")")

theorem place_eval (e : Place) : placeFun.eval (α := α) [] e = some (.string e.text) := by
  induction e with
  | thread => rfl
  | term => rfl
  | number n => rfl
  | sum a b ha hb => simp only [IndexFun.eval, ha, hb]; rfl
  | product a n ha => simp only [IndexFun.eval, ha]; rfl
  | quotient a n ha => simp only [IndexFun.eval, ha]; rfl
  | remainder a n ha => simp only [IndexFun.eval, ha]; rfl

theorem text_eval (e : Element) (t : Tree) :
    textFun.eval (α := α) [("float", .bool (e == .f32)), ("gpu", .bool false)] t = some (.string (t.text e)) := by
  have inner : ∀ p, textFun.inner (α := α) [("float", .bool (e == .f32)), ("gpu", .bool false)] p =
    some (.string p.text) := place_eval
  induction t with
  | load k e => simp only [Fun.eval, inner]; rfl
  | constant v => cases e <;> rfl
  | binary op a b ha hb =>
    simp only [Fun.eval, ha, hb]
    cases op <;> rfl
  | padded e' n => simp only [Fun.eval, inner]; cases e <;> rfl
  | cast to x hx =>
    simp only [Fun.eval, hx]
    cases to <;> rfl

def place : Index → Place
  | .thread => .thread
  | .term => .term
  | .number n => .number n
  | .plus a b => .sum (place a) (place b)
  | .times a n => .product (place a) n
  | .quotient a n => .quotient (place a) n
  | .remainder a n => .remainder (place a) n

def embed : Formula → Tree
  | .load k e => .load k (place e)
  | .constant v => .constant v
  | .binary op a b => .binary op (embed a) (embed b)
  | .padded e n => .padded (place e) n
  | .cast to x => .cast to (embed x)

-- Texts are compared as lists of characters, where literals compute.
private theorem place_text (e : Index) : (place e).text = e.text := by
  apply String.ext
  induction e with
  | thread => rfl
  | term => rfl
  | number n => simp only [place, Place.text, Index.text, decimal, u32, String.data_append]; rfl
  | plus a b ha hb =>
    simp only [place, Place.text, Index.text, String.data_append, ha, hb, List.append_assoc]
  | _ a n ha =>
    simp only [place, Place.text, Index.text, decimal, u32, String.data_append, ha,
      List.append_assoc]
    rfl

private theorem embed_text (t : Element) (f : Formula) : (embed f).text t = f.text t false := by
  induction f with
  | load k e =>
    apply String.ext
    simp only [embed, Tree.text, Formula.text, place_text, decimal, String.data_append,
      List.append_assoc]
    rfl
  | constant v => rfl
  | binary op a b ha hb =>
    simp only [embed, Tree.text, Formula.text, ha, hb, String.append_assoc]
  | padded e n =>
    apply String.ext
    simp only [embed, Tree.text, Formula.text, place_text, decimal, u32, String.data_append,
      List.append_assoc]
    rfl
  | cast to x hx =>
    simp only [embed, Tree.text, Formula.text, hx, String.append_assoc]
    cases to <;> rfl

private theorem space_ends (cs : List Char) : Ends (' ' :: cs) := by simp [Ends]
private theorem close_ends (cs : List Char) : Ends (')' :: cs) := by simp [Ends]

-- The first three characters name the constructor.
private def Place.tag : Place → List Char
  | .thread => ['(', 'g', 'l']
  | .term => ['t', 'e', 'r']
  | .number _ => ['(', 'u', '3']
  | .sum .. => ['(', 'a', 'd']
  | .product .. => ['(', 'm', 'u']
  | .quotient .. => ['(', 'd', 'i']
  | .remainder .. => ['(', 'r', 'e']

private def Tree.tag (e : Element) : Tree → List Char
  | .load .. => ['(', 'l', 'o']
  | .constant _ => match e with
    | .i32 => ['(', 'i', '3']
    | .f32 => ['(', 'f', '3']
  | .binary .add .. => ['(', 'a', 'd']
  | .binary .sub .. => ['(', 's', 'u']
  | .binary .mul .. => ['(', 'm', 'u']
  | .binary .minimum .. => ['(', 'm', 'i']
  | .binary .maximum .. => ['(', 'm', 'a']
  | .padded .. => ['(', 's', 'e']
  | .cast .. => ['(', 'c', 'o']

private theorem place_tag (e : Place) : ∃ rest, e.text.data = e.tag ++ rest := by
  cases e <;> exact ⟨_, by simp only [Place.text, String.data_append]; rfl⟩

private theorem tag_text (e : Element) (t : Tree) : ∃ rest, (t.text e).data = t.tag e ++ rest := by
  cases t with
  | binary op a b =>
    cases op <;> exact ⟨_, by simp only [Tree.text, String.data_append, List.append_assoc]; rfl⟩
  | constant v =>
    cases e <;> exact ⟨_, by
      simp only [Tree.text, Element.literal, String.data_append, List.append_assoc]; rfl⟩
  | _ => exact ⟨_, by simp only [Tree.text, String.data_append]; rfl⟩

private theorem prefix_same {a b x y r s : List Char} (hx : x.length = 3) (hy : y.length = 3)
    (h : (x ++ a) ++ r = (y ++ b) ++ s) : x = y := by
  rw [List.append_assoc, List.append_assoc] at h
  exact (List.append_inj h (hx.trans hy.symm)).1

private theorem same_place (e f : Place) (r s : List Char)
    (h : e.text.data ++ r = f.text.data ++ s) : e.tag = f.tag := by
  obtain ⟨x, hx⟩ := place_tag e
  obtain ⟨y, hy⟩ := place_tag f
  rw [hx, hy] at h
  exact prefix_same (by cases e <;> rfl) (by cases f <;> rfl) h

private theorem same_tag (e : Element) (t u : Tree) (r s : List Char)
    (h : (t.text e).data ++ r = (u.text e).data ++ s) : t.tag e = u.tag e := by
  obtain ⟨x, hx⟩ := tag_text e t
  obtain ⟨y, hy⟩ := tag_text e u
  rw [hx, hy] at h
  have length : ∀ t : Tree, (t.tag e).length = 3 := fun t => by
    cases t <;> first | rfl | (cases e <;> rfl) | (rename_i op _ _; cases op <;> rfl)
  exact prefix_same (length t) (length u) h

-- What follows an index or a tree in the text stays as it is, so that they can nest.
theorem place_unique (e f : Place) (r s : List Char)
    (h : e.text.data ++ r = f.text.data ++ s) : e = f ∧ r = s := by
  have tag := same_place e f r s h
  induction e generalizing f r s with
  | thread =>
    cases f <;> first | exact ⟨rfl, List.append_cancel_left h⟩ | simp [Place.tag] at tag
  | term =>
    cases f <;> first | exact ⟨rfl, List.append_cancel_left h⟩ | simp [Place.tag] at tag
  | number n =>
    cases f <;> try simp [Place.tag] at tag
    simp only [Place.text, String.data_append, List.append_assoc] at h
    obtain ⟨rfl, rest⟩ := int_unique _ _ _ _ (close_ends _) (close_ends _)
      (List.append_cancel_left h)
    exact ⟨rfl, List.append_cancel_left (as := ")".data) rest⟩
  | sum a b ha hb =>
    cases f <;> try simp [Place.tag] at tag
    simp only [Place.text, String.data_append, List.append_assoc] at h
    have left := List.append_cancel_left h
    obtain ⟨rfl, middle⟩ := ha _ _ _ left (same_place _ _ _ _ left)
    have right := List.append_cancel_left middle
    obtain ⟨rfl, last⟩ := hb _ _ _ right (same_place _ _ _ _ right)
    exact ⟨rfl, List.append_cancel_left last⟩
  | _ a n ha =>
    cases f <;> try simp [Place.tag] at tag
    simp only [Place.text, String.data_append, List.append_assoc] at h
    have left := List.append_cancel_left h
    obtain ⟨rfl, middle⟩ := ha _ _ _ left (same_place _ _ _ _ left)
    obtain ⟨rfl, last⟩ := int_unique _ _ _ _ (close_ends _) (close_ends _)
      (List.append_cancel_left middle)
    exact ⟨rfl, List.append_cancel_left (as := "))".data) last⟩

theorem text_unique (ty : Element) (t u : Tree) (r s : List Char)
    (h : (t.text ty).data ++ r = (u.text ty).data ++ s) : t = u ∧ r = s := by
  have tag := same_tag ty t u r s h
  induction t generalizing u r s with
  | load k e =>
    cases u with
    | load k' e' =>
      simp only [Tree.text, String.data_append, List.append_assoc] at h
      obtain ⟨rfl, rest⟩ := int_unique _ _ _ _ (space_ends _) (space_ends _)
        (List.append_cancel_left h)
      obtain ⟨rfl, last⟩ := place_unique _ _ _ _ (List.append_cancel_left (as := " ".data) rest)
      exact ⟨rfl, List.append_cancel_left last⟩
    | binary op => cases op <;> simp [Tree.tag] at tag
    | constant => cases ty <;> simp [Tree.tag] at tag
    | _ => simp [Tree.tag] at tag
  | constant v =>
    cases u with
    | constant v' =>
      cases ty <;>
        simp only [Tree.text, Element.literal, String.data_append, List.append_assoc] at h
      · obtain ⟨same, rest⟩ := int_unique _ _ _ _ (close_ends _) (close_ends _)
          (List.append_cancel_left h)
        exact ⟨by rw [BitVec.eq_of_toInt_eq same], List.append_cancel_left (as := ")".data) rest⟩
      · obtain ⟨rfl, rest⟩ := hex_unique _ _ _ _ (List.append_cancel_left h)
        exact ⟨rfl, List.append_cancel_left (as := ")".data) rest⟩
    | binary op => cases ty <;> cases op <;> simp [Tree.tag] at tag
    | _ => cases ty <;> simp [Tree.tag] at tag
  | binary op a b ha hb =>
    cases u with
    | binary op' a' b' =>
      obtain rfl : op = op' := by cases op <;> cases op' <;> first | rfl | simp [Tree.tag] at tag
      simp only [Tree.text, String.data_append, List.append_assoc] at h
      have left := List.append_cancel_left (List.append_cancel_left (List.append_cancel_left h))
      obtain ⟨rfl, middle⟩ := ha _ _ _ left (same_tag _ _ _ _ _ left)
      have right := List.append_cancel_left middle
      obtain ⟨rfl, last⟩ := hb _ _ _ right (same_tag _ _ _ _ _ right)
      exact ⟨rfl, List.append_cancel_left last⟩
    | constant => cases ty <;> cases op <;> simp [Tree.tag] at tag
    | _ => cases op <;> simp [Tree.tag] at tag
  | padded e n =>
    cases u with
    | padded e' n' =>
      simp only [Tree.text, String.data_append, List.append_assoc] at h
      obtain ⟨rfl, more⟩ := place_unique _ _ _ _ (List.append_cancel_left h)
      obtain ⟨rfl, rest⟩ := int_unique _ _ _ _ (close_ends _) (close_ends _)
        (List.append_cancel_left more)
      have last := List.append_cancel_left (as := ")) (load x0 ".data) rest
      exact ⟨rfl, List.append_cancel_left (List.append_cancel_left (List.append_cancel_left
        (List.append_cancel_left last)))⟩
    | binary op => cases op <;> simp [Tree.tag] at tag
    | constant => cases ty <;> simp [Tree.tag] at tag
    | _ => simp [Tree.tag] at tag
  | cast to x hx =>
    cases u with
    | cast to' x' =>
      simp only [Tree.text, String.data_append, List.append_assoc] at h
      obtain rfl : to = to' := by
        cases to <;> cases to' <;> first
          | rfl
          | exact absurd (List.cons.inj (List.append_cancel_left (as := "(convert f".data)
              (h : "(convert f".data ++ '3' :: _ = "(convert f".data ++ '1' :: _))).1 (by decide)
          | exact absurd (List.cons.inj (List.append_cancel_left (as := "(convert f".data)
              (h : "(convert f".data ++ '1' :: _ = "(convert f".data ++ '3' :: _))).1 (by decide)
      have left := List.append_cancel_left (List.append_cancel_left (List.append_cancel_left h))
      obtain ⟨rfl, last⟩ := hx _ _ _ left (same_tag _ _ _ _ _ left)
      exact ⟨rfl, List.append_cancel_left last⟩
    | binary op => cases op <;> simp [Tree.tag] at tag
    | constant => cases ty <;> simp [Tree.tag] at tag
    | _ => simp [Tree.tag] at tag

/-! ## Execution -/

-- Indices fit into native integers. All arrays are much shorter.
omit [Arithmetic α] in
private theorem native_small (n : Nat) (h : n < 2^32) : native (α := α) n = some (.int n) := by
  unfold native
  rw [if_pos (by omega)]

private theorem sum_step (x y : Int) (env : Env α) :
    indexFun.sum.eval (some (.int x)) (some (.int y)) none env = native (x + y) := rfl
private theorem product_step (x n : Int) (env : Env α) :
    indexFun.product.eval (some (.int x)) none none (("n", .int n) :: env) = native (x * n) := rfl
private theorem quotient_step (x n : Int) (env : Env α) :
    indexFun.quotient.eval (some (.int x)) none none (("n", .int n) :: env) =
      if 0 ≤ x ∧ 0 < n then native (x / n) else none := rfl
private theorem remainder_step (x n : Int) (env : Env α) :
    indexFun.remainder.eval (some (.int x)) none none (("n", .int n) :: env) =
      if 0 ≤ x ∧ 0 < n then native (x % n) else none := rfl

theorem index_sound (limit p : Point) (active : p.Below limit) (e : Index)
    (fits : e.fits limit = true) :
    indexFun.eval (α := α) [("i", .int p.thread), ("term", .int p.term)] (place e) =
      some (.int (e.eval p)) := by
  have small := e.eval_small limit p active fits
  induction e with
  | thread => rfl
  | term => rfl
  | number n => rfl
  | plus a b ha hb =>
    simp only [Index.fits, Bool.and_eq_true] at fits
    have ha := ha fits.2.1 (a.eval_small limit p active fits.2.1)
    have hb := hb fits.2.2 (b.eval_small limit p active fits.2.2)
    have := native_small (α := α) _ small
    simp only [Index.eval, Int.natCast_add] at this
    simp only [place, IndexFun.eval, ha, hb, sum_step, this, Index.eval, Int.natCast_add]
  | times a n ha =>
    simp only [Index.fits, Bool.and_eq_true] at fits
    have ha := ha fits.2.1 (a.eval_small limit p active fits.2.1)
    have := native_small (α := α) _ small
    simp only [Index.eval, Int.natCast_mul] at this
    simp only [place, IndexFun.eval, ha, product_step, this, Index.eval, Int.natCast_mul]
  | quotient a n ha =>
    simp only [Index.fits, Bool.and_eq_true, decide_eq_true_eq] at fits
    have ha := ha fits.2.1 (a.eval_small limit p active fits.2.1)
    have := native_small (α := α) _ small
    simp only [Index.eval, Int.natCast_ediv] at this
    simp only [place, IndexFun.eval, ha, quotient_step, Index.eval, Int.natCast_ediv]
    rw [if_pos (by omega), this]
  | remainder a n ha =>
    simp only [Index.fits, Bool.and_eq_true, decide_eq_true_eq] at fits
    have ha := ha fits.2.1 (a.eval_small limit p active fits.2.1)
    have := native_small (α := α) _ small
    simp only [Index.eval, Int.natCast_emod] at this
    simp only [place, IndexFun.eval, ha, remainder_step, Index.eval, Int.natCast_emod]
    rw [if_pos (by omega), this]

theorem eval_sound (sources : List (List α)) (limit p : Point) (active : p.Below limit)
    (f : Formula) (fits : f.fits limit = true)
    (inside : ∀ k j, f.reads p k j → ∃ xs, sources[k]? = some xs ∧ j < xs.length) :
    evalFun.eval [("sources", .arrays sources), ("i", .int p.thread), ("term", .int p.term)]
        (embed f) =
      some (.number (f.eval sources p)) := by
  have inner : ∀ e : Index, e.fits limit = true →
      evalFun.inner [("sources", .arrays sources), ("i", .int p.thread), ("term", .int p.term)]
        (place e) =
        some (.int (e.eval p)) := fun e fits => index_sound limit p active e fits
  induction f with
  | load k e =>
    obtain ⟨xs, source, bound⟩ := inside k _ ⟨rfl, rfl⟩
    simp only [embed, Fun.eval, inner e fits]
    simp [evalFun, Exp.eval, List.lookup, Formula.eval, Formula.evalAt, at_, fetchFrom, readZero,
      source, bound]
  | constant v => rfl
  | binary op a b ha hb =>
    simp only [Formula.fits, Bool.and_eq_true] at fits
    simp only [embed, Fun.eval, ha fits.1 fun k j h => inside k j (.inl h),
      hb fits.2 fun k j h => inside k j (.inr h)]
    rfl
  | padded e n =>
    simp only [Formula.fits, Bool.and_eq_true] at fits
    have bound := fun live => inside 0 _ ⟨rfl, rfl, live⟩
    have zero : native (α := α) 0 = some (.int 0) := by simp [native]
    simp only [embed, Fun.eval, inner e fits.1, Formula.eval, Formula.evalAt]
    generalize e.eval p = j at bound
    by_cases live : j < n
    · obtain ⟨xs, source, short⟩ := bound live
      simp [evalFun, Exp.eval, List.lookup, zero, live, at_, source, fetchFrom, readZero, short]
    · simp [evalFun, Exp.eval, List.lookup, live]
      rfl
  | cast to x hx =>
    simp only [embed, Fun.eval, hx fits inside]
    cases to <;> rfl

theorem mapM_some {β γ : Type} {f : β → Option γ} (g : β → γ) (xs : List β)
    (h : ∀ x ∈ xs, f x = some (g x)) : xs.mapM f = some (xs.map g) := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    rw [List.mapM_cons, h x (by simp), ih fun y hy => h y (by simp [hy])]
    rfl

theorem sum_some (n : Nat) (f : Nat → Option α) (g : Nat → α)
    (h : ∀ k < n, f k = some (g k)) :
    sum n f = some (Arith.add.apply (fold n g) zero) := by
  have : ∀ (ks : List Nat) (total : α), (∀ k ∈ ks, k < n) →
      ks.foldlM (fun total term => do return Arith.add.apply total (← f term)) total =
        some (ks.foldl (fun total k => Arith.add.apply total (g k)) total) := by
    intro ks
    induction ks with
    | nil => intros; rfl
    | cons k ks ih =>
      intro total inside
      rw [List.foldlM_cons, h k (inside k (by simp))]
      exact ih _ fun k hk => inside k (by simp [hk])
  exact congrArg (Option.map (Arith.add.apply · zero))
    (this _ _ fun k hk => List.mem_range.mp hk)

-- No other type, length, number of terms and tree have the accepted text.
theorem code_unique (e : Element) (s : Stage) (host : s.step.gpu = false) (e' : Element)
    (out : Precision) (guard : Int) (terms : Option Int) (t : Tree)
    (text : code e' out guard terms t = some (emit e s)) :
    e' = e ∧ out = s.out ∧ guard = s.step.guard ∧ terms = s.step.terms.map Int.ofNat ∧ t = embed s.formula := by
  simp only [code, text_eval, emit, host, Bool.not_false, if_true, ← embed_text e s.formula] at text
  have h := congrArg String.data (Option.some.inj text)
  simp only [String.data_append, List.append_assoc] at h
  have h := List.append_cancel_left (as := "host ".data) h
  obtain ⟨rfl, rfl⟩ : e' = e ∧ out = s.out := by
    generalize s.out = p at h
    cases e' <;> cases e <;> cases out <;> cases p <;> first
      | exact ⟨rfl, rfl⟩
      | exact absurd (List.cons.inj (h : 'i' :: _ = 'f' :: _)).1 (by decide)
      | exact absurd (List.cons.inj (h : 'f' :: _ = 'i' :: _)).1 (by decide)
      | exact absurd (List.cons.inj (List.cons.inj (h : _ :: '1' :: _ = _ :: '3' :: _)).2).1 (by decide)
      | exact absurd (List.cons.inj (List.cons.inj (h : _ :: '3' :: _ = _ :: '1' :: _)).2).1 (by decide)
  obtain ⟨same, rest⟩ := int_unique guard s.step.guard _ _ (space_ends _) (space_ends _)
    (List.append_cancel_left (as := " ".data) (List.append_cancel_left (as := (e'.buffer s.out).data) h))
  have rest := List.append_cancel_left (as := " ".data) rest
  have opens : ∀ t : Tree, ∃ cs, (t.text e').data = '(' :: cs := fun t => by
    obtain ⟨cs, h⟩ := tag_text e' t
    rw [h]
    cases t <;> first
      | exact ⟨_, rfl⟩
      | (cases e' <;> exact ⟨_, rfl⟩)
      | (rename_i op _ _; cases op <;> exact ⟨_, rfl⟩)
  refine ⟨rfl, rfl, same, ?_⟩
  cases terms with
  | none =>
    cases count : s.step.terms with
    | none =>
      rw [count] at rest
      exact ⟨rfl, (text_unique e' t _ [] [] (by simpa [Scone.terms] using rest)).1⟩
    | some n =>
      obtain ⟨cs, first⟩ := opens t
      rw [count, first] at rest
      exact absurd (List.cons.inj (rest : '(' :: cs = 's' :: _)).1 (by decide)
  | some m =>
    cases count : s.step.terms with
    | none =>
      obtain ⟨cs, first⟩ := opens (embed s.formula)
      rw [count, first] at rest
      exact absurd (List.cons.inj (rest : 's' :: _ = '(' :: cs)).1 (by decide)
    | some n =>
      rw [count] at rest
      have rest : ("sum ".data ++ ((decimal m).data ++ (' ' :: (t.text e').data))) =
          "sum ".data ++ ((decimal n).data ++ (' ' :: ((embed s.formula).text e').data)) := by
        simp only [Scone.terms, String.data_append, List.append_assoc] at rest
        exact rest
      obtain ⟨rfl, last⟩ := int_unique m n _ _ (space_ends _) (space_ends _)
        (List.append_cancel_left rest)
      exact ⟨rfl, (text_unique e' t _ [] [] (by simpa using last)).1⟩

-- The executor computes the output of the stage whose text was accepted. It rounds sums where it
-- stores them as f16 numbers.
theorem stage_sound (s : Stage) (host : s.step.gpu = false) (bounded : s.Bounded)
    (sources : List (List α)) (enough : ∀ k, s.limit k ≤ (sources[k]?.getD []).length)
    (e : Element) (out : Precision) (guard : Int) (terms : Option Int) (t : Tree)
    (text : code e out guard terms t = some (emit (Element.of α) s)) :
    stage e sources guard terms t = some (s.exacts sources) := by
  obtain ⟨rfl, rfl, rfl, rfl, rfl⟩ := code_unique _ s host e out guard terms t text
  have value : ∀ p : Point, p.Below s.step.limit →
      element sources (embed s.formula) p.thread p.term = some (s.formula.eval sources p) := by
    intro p below
    rw [element, eval_sound sources s.step.limit p below s.formula bounded.sized.1
      fun k j reads => ?_]
    · rfl
    · have inside := Nat.lt_of_lt_of_le (bounded.inside p k j below reads) (enough k)
      cases source : sources[k]? with
      | none => simp [source] at inside
      | some xs => exact ⟨xs, rfl, by simpa [source] using inside⟩
  have valid : ¬(Element.of α ≠ Element.of α ∨ (s.step.guard : Int) < 0) := by simp
  rw [stage, if_neg valid, Int.toNat_natCast, mapM_some (s.exact (fetchFrom sources))]
  · congr 1
    apply List.ext_getElem <;> simp [Stage.exacts]
  · intro i member
    have below := s.step.below i (List.mem_range.mp member)
    unfold Stage.exact
    cases terms : s.step.terms with
    | none => exact value ⟨i, 0⟩ (below.1 terms)
    | some n => exact sum_some n _ _ fun k hk => value ⟨i, k⟩ (below.2 n terms k hk)

/-! ## The conversions -/

-- What `narrow` computes, in natural numbers.
private def narrowed (b : Nat) : Nat :=
  let sign := b / 2^31 * 32768
  let a := b % 2^31
  if 0x7f800000 < a then 32256
  else if 0x477fefff < a then sign + 31744
  else if a < 0x33000000 then sign
  else
    let e := a / 2^23
    let k := if e < 113 then 113 else e
    sign + (k - 113) * 1024 + nearest (2^23 + a % 2^23) (k + 13 - e)

private theorem native_nat (n : Nat) (h : n < 2^62) : native (α := Word) n = some (.int n) := by
  unfold native
  rw [if_pos (by omega)]

section
variable (env : Env Word)
private abbrev run (env : Env Word) (e : Exp) := e.eval (α := Word) none none none env
private theorem run_bind (x : String) (a b : Exp) (v : Value Word) (h : run env a = some v) :
    run env (.bind x a b) = run ((x, v) :: env) b := by
  simp only [run] at h ⊢
  rw [Exp.eval, h]; rfl
private theorem run_times (a b : Exp) (x y : Nat) (ha : run env a = some (.int x)) (hb : run env b = some (.int y))
    (small : x * y < 2^62) : run env (.times a b) = some (.int (x * y : Nat)) := by
  simp only [run] at ha hb ⊢
  rw [Exp.eval, ha, hb]; exact native_nat _ small
private theorem run_plus (a b : Exp) (x y : Nat) (ha : run env a = some (.int x)) (hb : run env b = some (.int y))
    (small : x + y < 2^62) : run env (.plus a b) = some (.int (x + y : Nat)) := by
  simp only [run] at ha hb ⊢
  rw [Exp.eval, ha, hb]; exact native_nat _ small
private theorem run_minus (a b : Exp) (x y : Nat) (ha : run env a = some (.int x)) (hb : run env b = some (.int y))
    (order : y ≤ x) (small : x < 2^62) : run env (.minus a b) = some (.int (x - y : Nat)) := by
  simp only [run] at ha hb ⊢
  rw [Exp.eval, ha, hb]
  show native ((x : Int) - y) = _
  rw [← Int.ofNat_sub order]; exact native_nat _ (by omega)
private theorem run_quotient (a b : Exp) (x y : Nat) (ha : run env a = some (.int x)) (hb : run env b = some (.int y))
    (some_ : 0 < y) (small : x < 2^62) : run env (.quotient a b) = some (.int (x / y : Nat)) := by
  simp only [run] at ha hb ⊢
  rw [Exp.eval, ha, hb]
  show (if 0 ≤ (x : Int) ∧ 0 < (y : Int) then native ((x : Int) / y) else none) = _
  rw [if_pos (by omega)]; exact native_nat _ (Nat.lt_of_le_of_lt (Nat.div_le_self ..) small)
private theorem run_remainder (a b : Exp) (x y : Nat) (ha : run env a = some (.int x)) (hb : run env b = some (.int y))
    (some_ : 0 < y) (small : x < 2^62) : run env (.remainder a b) = some (.int (x % y : Nat)) := by
  simp only [run] at ha hb ⊢
  rw [Exp.eval, ha, hb]
  show (if 0 ≤ (x : Int) ∧ 0 < (y : Int) then native ((x : Int) % y) else none) = _
  rw [if_pos (by omega)]; exact native_nat _ (Nat.lt_of_le_of_lt (Nat.mod_le ..) small)
private theorem run_power (a : Exp) (x : Nat) (ha : run env a = some (.int x)) (small : x < 62) :
    run env (.power a) = some (.int (2^x : Nat)) := by
  simp only [run] at ha ⊢
  rw [Exp.eval, ha]
  show (if 0 ≤ (x : Int) ∧ (x : Int) < 62 then native (2^(x : Int).toNat) else none) = _
  rw [if_pos (by omega), Int.toNat_natCast, show (2 : Int)^x = ((2^x : Nat) : Int) by simp]
  exact native_nat _ (Nat.pow_lt_pow_right (by decide) small)
private theorem run_cond (a b c d : Exp) (x y : Nat) (ha : run env a = some (.int x)) (hb : run env b = some (.int y)) :
    run env (.cond (.less a b) c d) = if x < y then run env c else run env d := by
  simp only [run] at ha hb ⊢
  rw [Exp.eval, Exp.eval, ha, hb]
  by_cases h : x < y <;> simp [h]
private theorem scaled_eval (x : Nat) (small : x < 2^24) :
    float24 (α := Word) x = some (.int (scaledBits x).toNat) := by
  have inside : 0 ≤ (x : Int) ∧ (x : Int) < 2^24 := by omega
  rw [float24, if_pos inside, Int.toNat_natCast]
  generalize scaledBits x = w
  exact native_nat _ (by omega)
private theorem run_scaled (a : Exp) (x : Nat) (ha : run env a = some (.int x)) (small : x < 2^24) :
    run env (.scaled a) = some (.int (scaledBits x).toNat) := by
  rw [← scaled_eval x small]
  simp only [run] at ha ⊢
  -- Nothing unfolds the large numbers in `float24` with explicit proofs.
  simp (implicitDefEqProofs := false) only [Exp.eval, ha, Option.bind_eq_bind, Option.bind_some]
private theorem run_int (n : Nat) (small : n < 2^62) : run env (.int n) = some (.int n) := native_nat n small
private theorem run_wide (n : Word) : run env (.wide n) = some (.int n.toNat) := native_nat _ (by omega)
end

private theorem narrow_eval (w : Word) : narrow w = some (narrowed w.toNat : Int) := by
  have bound : w.toNat < 2^32 := w.isLt
  have start : run [("word", .word w)] (.natural (.var "word")) = some (.int w.toNat) := native_nat _ (by omega)
  have whole : run [("word", .word w)] narrowBody = some (.int (narrowed w.toNat)) := by
    unfold narrowBody narrowed
    generalize w.toNat = b at *
    rw [run_bind _ _ _ _ _ start]
    rw [run_bind _ _ _ _ _ (run_times _ _ _ (b / 2^31) 32768
      (run_quotient _ _ _ b (2^31) rfl (run_wide _ 0x80000000) (by decide) (by omega)) (run_int _ _ (by decide)) (by omega))]
    rw [run_bind _ _ _ _ _ (run_remainder _ _ _ b (2^31) rfl (run_wide _ 0x80000000) (by decide) (by omega))]
    have sign_ : b / 2^31 * 32768 ≤ 32768 := by omega
    have a_ : b % 2^31 < 2^31 := Nat.mod_lt _ (by decide)
    generalize b / 2^31 * 32768 = sign at *
    generalize b % 2^31 = a at *
    rw [run_cond _ _ _ _ _ 0x7f800000 a (run_wide _ _) rfl]
    dsimp only
    split
    · exact run_int _ 32256 (by decide)
    rw [run_cond _ _ _ _ _ 0x477fefff a (run_wide _ _) rfl]
    split
    · exact run_plus _ _ _ sign 31744 rfl (run_int _ _ (by decide)) (by omega)
    rw [run_cond _ _ _ _ _ a 0x33000000 rfl (run_wide _ _)]
    split
    · rfl
    rw [run_bind _ _ _ _ _ (run_quotient _ _ _ a (2^23) rfl (run_wide _ 0x00800000) (by decide) (by omega))]
    rw [run_bind _ _ _ _ _ (run_plus _ _ _ (2^23) (a % 2^23) (run_wide _ 0x00800000)
      (run_remainder _ _ _ a (2^23) rfl (run_wide _ 0x00800000) (by decide) (by omega)) (by omega))]
    have low : 102 ≤ a / 2^23 := by omega
    have high : a / 2^23 ≤ 142 := by omega
    have digits : a % 2^23 < 2^23 := Nat.mod_lt _ (by decide)
    generalize a / 2^23 = e at *
    generalize a % 2^23 = d at *
    have k_ : run (("d", .int (2^23 + d : Nat)) :: ("e", .int e) :: ("a", .int a) :: ("sign", .int sign) ::
        ("bits", .int b) :: [("word", .word w)]) (.cond (.less (.var "e") (.int 113)) (.int 113) (.var "e")) =
        some (.int (if e < 113 then 113 else e : Nat)) := by
      rw [run_cond _ _ _ _ _ e 113 rfl (run_int _ _ (by decide))]
      split
      · exact run_int _ _ (by decide)
      · rfl
    rw [run_bind _ _ _ _ _ k_]
    clear k_
    have k_ : (if e < 113 then 113 else e) ≤ 142 ∧ 113 ≤ (if e < 113 then 113 else e) ∧
      e ≤ (if e < 113 then 113 else e) := by split <;> omega
    generalize (if e < 113 then 113 else e) = k at *
    rw [run_bind _ _ _ _ _ (run_power _ _ (k + 13 - e) (run_minus _ _ _ (k + 13) e
      (run_plus _ _ _ k 13 rfl (run_int _ _ (by decide)) (by omega)) rfl (by omega) (by omega)) (by omega))]
    have pos := Nat.two_pow_pos (k + 13 - e)
    unfold nearest
    generalize 2^(k + 13 - e) = step at *
    rw [run_bind _ _ _ _ _ (run_quotient _ _ _ (2^23 + d) step rfl rfl pos (by omega))]
    rw [run_bind _ _ _ _ _ (run_times _ _ _ 2 ((2^23 + d) % step) (run_int _ _ (by decide))
      (run_remainder _ _ _ (2^23 + d) step rfl rfl pos (by omega))
      (by have := Nat.mod_le (2^23 + d) step; omega))]
    have q_ : (2^23 + d) / step ≤ 2^23 + d := Nat.div_le_self ..
    dsimp only
    generalize (2^23 + d) / step = q at *
    generalize (2^23 + d) % step = r at *
    have up : ∀ env : Env Word, env.lookup "step" = some (.int step) → env.lookup "r" = some (.int (2 * r : Nat)) →
        env.lookup "q" = some (.int q) → run env (.cond (.less (.var "step") (.var "r")) (.int 1)
          (.cond (.less (.var "r") (.var "step")) (.int 0) (.remainder (.var "q") (.int 2)))) =
        some (.int (if step < 2 * r then 1 else if 2 * r < step then 0 else q % 2 : Nat)) := by
      intro env hs hr hq
      replace hs : run env (.var "step") = some (.int step) := hs
      replace hr : run env (.var "r") = some (.int (2 * r : Nat)) := hr
      rw [run_cond _ _ _ _ _ step (2 * r) hs hr]
      split
      · exact run_int _ 1 (by decide)
      rw [run_cond _ _ _ _ _ (2 * r) step hr hs]
      split
      · exact run_int _ 0 (by decide)
      · exact run_remainder _ _ _ q 2 hq (run_int _ _ (by decide)) (by decide) (by omega)
    rw [run_bind _ _ _ _ _ (up _ rfl rfl rfl)]
    have round : (if step < 2 * r ∨ 2 * r = step ∧ q % 2 = 1 then q + 1 else q) =
        q + (if step < 2 * r then 1 else if 2 * r < step then 0 else q % 2) := by
      repeat' split
      all_goals omega
    rw [round]
    have small : (if step < 2 * r then 1 else if 2 * r < step then 0 else q % 2) ≤ 1 := by
      repeat' split
      all_goals omega
    generalize (if step < 2 * r then 1 else if 2 * r < step then 0 else q % 2) = last at *
    exact run_plus _ _ _ (sign + (k - 113) * 1024) (q + last)
      (run_plus _ _ _ sign ((k - 113) * 1024) rfl (run_times _ _ _ (k - 113) 1024
        (run_minus _ _ _ k 113 rfl (run_int _ _ (by decide)) (by omega) (by omega)) (run_int _ _ (by decide))
        (by omega)) (by omega)) (run_plus _ _ _ q last rfl rfl (by omega)) (by omega)
  show (match run _ narrowBody with | some (.int n) => some n | _ => none) = _
  rw [whole]

set_option exponentiation.threshold 3200

-- The number q * 2^k * 2^-24. If the digits are 2^11, it is the next power of two.
private theorem finite_bits (a : Bool) (q k : Nat) (digits : q ≤ 2^11) (normal : k ≠ 0 → 2^10 ≤ q)
    (small : q * 2^k < 2^40) :
    encode16 (.finite a (q * 2^k * 2^binary16.least)) = BitVec.ofNat 16 (a.toNat * 32768 + k * 1024 + q) := by
  have least : ∀ m j, 2^10 ≤ m → m * 2^j < 2^40 → j < 30 := by
    intro m j low high
    have := Nat.lt_of_le_of_lt (Nat.mul_le_mul_right (2^j) low) high
    rw [← Nat.pow_add] at this
    have := (Nat.pow_lt_pow_iff_right (by decide)).mp this
    omega
  apply BitVec.eq_of_toNat_eq
  by_cases whole : q = 2^11
  · subst whole
    have next : 2^11 * 2^k = 2^10 * 2^(k+1) := by rw [← Nat.pow_add, ← Nat.pow_add]; congr 1; omega
    rw [next] at small ⊢
    have range := least _ _ (Nat.le_refl _) small
    rw [encode16_finite a (2^10) (k+1) (by decide) range (fun _ => Nat.le_refl _), BitVec.toNat_ofNat]
    cases a <;> simp only [Bool.toNat_true, Bool.toNat_false] <;> omega
  · have range : k < 30 := by
      by_cases none_ : k = 0
      · omega
      · exact least q k (normal none_) small
    rw [encode16_finite a q k (by omega) range normal, BitVec.toNat_ofNat]
    cases a <;> simp only [Bool.toNat_true, Bool.toNat_false] <;> omega

-- An f32 number that is not tiny, from 2^-25 on.
private theorem normal_bits (a : Bool) (e d : Nat) (digits : d < 2^23) (least : 1 ≤ e) (most : e < 255) :
    encode16 (Real.half (.finite a ((2^23 + d) * 2^(e-1) * 2^binary32.least))) =
      BitVec.ofNat 16 (if 0x477fefff < e * 2^23 + d then a.toNat * 32768 + 31744
        else a.toNat * 32768 + ((if e < 113 then 113 else e) - 113) * 1024 +
          nearest (2^23 + d) ((if e < 113 then 113 else e) + 13 - e)) := by
  have value : (2^23 + d) * 2^(e-1) * 2^binary32.least = (2^23 + d) * 2^(e + 924) := by
    rw [Nat.mul_assoc, ← Nat.pow_add, show e - 1 + binary32.least = e + 924 by show e - 1 + 925 = _; omega]
  rw [value]
  have far := half_infinite a ((2^23 + d) * 2^(e + 924))
  rw [show 65520 * 2^1074 = 0xfff000 * 2^1066 by decide] at far
  have digit : ((2^23 + d) * 2^(e + 924)).log2 = e + 947 := by
    apply log2_unique
    · have : 2^23 ≤ 2^23 + d := by omega
      have := Nat.mul_le_mul_right (2^(e + 924)) this
      rwa [← Nat.pow_add, show 23 + (e + 924) = e + 947 by omega] at this
    · have : 2^23 + d < 2^24 := by omega
      have := Nat.mul_lt_mul_of_pos_right this (Nat.two_pow_pos (e + 924))
      rwa [← Nat.pow_add, show 24 + (e + 924) = e + 947 + 1 by omega] at this
  -- The step of f16 at this number, in units of the last digit of the f32 number.
  have steps : 113 ≤ (if e < 113 then 113 else e) ∧
      ((if e < 113 then 113 else e) = e ∨ ((if e < 113 then 113 else e) = 113 ∧ e < 113)) ∧
      max (e + 947 - binary16.digits) (binary16.least + 0) = (if e < 113 then 113 else e) + 13 - e + (e + 924) := by
    show _ ∧ _ ∧ max (e + 947 - 10) (1050 + 0) = _
    split <;> omega
  generalize (if e < 113 then 113 else e) = k at *
  obtain ⟨from_, above, step⟩ := steps
  have join : 2^(k + 13 - e + (e + 924)) = 2^(k - 113) * 2^binary16.least := by
    have : k + 13 - e + (e + 924) = k - 113 + binary16.least := by show _ = k - 113 + 1050; omega
    rw [this, Nat.pow_add]
  have top : (2 : Nat)^binary16.top = 2^40 * 2^binary16.least := by rw [← Nat.pow_add]; rfl
  have round : binary16.round 0 a ((2^23 + d) * 2^(e + 924)) =
      if nearest (2^23 + d) (k + 13 - e) * 2^(k - 113) < 2^40 then
        .finite a (nearest (2^23 + d) (k + 13 - e) * 2^(k - 113) * 2^binary16.least) else .infinite a := by
    unfold Format.round
    dsimp only
    rw [digit, step, nearest_scale, Nat.sub_zero, join, top, ← Nat.mul_assoc]
    simp only [Nat.mul_lt_mul_right (Nat.two_pow_pos binary16.least)]
  have limit : 0xfff000 * 2^1066 ≤ (2^23 + d) * 2^(e + 924) ↔ 0x477fefff < e * 2^23 + d := by
    rcases Nat.lt_trichotomy e 142 with less | same | more
    · have : 2^(e + 924) ≤ 2^1065 := Nat.pow_le_pow_right (by decide) (by omega)
      have := Nat.mul_le_mul (show 2^23 + d ≤ 2^24 by omega) this
      rw [Nat.pow_succ 2 1065]
      have := Nat.two_pow_pos 1065
      generalize 2^1065 = H at *
      generalize (2^23 + d) * 2^(e + 924) = n at *
      omega
    · subst same
      rw [Nat.mul_le_mul_right_iff (Nat.two_pow_pos _)]
      omega
    · have : 2^1067 ≤ 2^(e + 924) := Nat.pow_le_pow_right (by decide) (by omega)
      have := Nat.mul_le_mul (show 2^23 ≤ 2^23 + d by omega) this
      rw [Nat.pow_succ 2 1066] at this
      generalize 2^1066 = H at *
      generalize (2^23 + d) * 2^(e + 924) = n at *
      omega
  rw [limit] at far
  simp only [Real.half]
  by_cases large : 0x477fefff < e * 2^23 + d
  · rw [if_pos large, far.mpr large]
    rfl
  rw [if_neg large, round]
  split
  · rename_i small
    refine finite_bits a _ (k - 113) ?_ (fun some_ => ?_) small
    · refine nearest_le _ _ _ ?_
      have : 2^13 ≤ 2^(k + 13 - e) := Nat.pow_le_pow_right (by decide) (by omega)
      have := Nat.mul_le_mul_left (2^11) this
      omega
    · refine le_nearest _ _ _ ?_
      rw [show k + 13 - e = 13 by omega]
      omega
  · rename_i big
    rw [if_neg big] at round
    exact absurd (far.mp round) large

private theorem narrowed_bits (w : Word) : BitVec.ofNat 16 (narrowed w.toNat) = encode16 (decode w).half := by
  have bound : w.toNat < 2^32 := w.isLt
  unfold narrowed decode
  have exponent : w.toNat / 2^23 % 2^8 < 2^8 := Nat.mod_lt _ (by decide)
  have digits : w.toNat % 2^23 < 2^23 := Nat.mod_lt _ (by decide)
  have parts : w.toNat % 2^31 = w.toNat / 2^23 % 2^8 * 2^23 + w.toNat % 2^23 := by omega
  have negative : w.toNat / 2^31 = (decide (w.toNat / 2^31 = 1)).toNat := by
    by_cases h : w.toNat / 2^31 = 1
    · simp [h]
    · simp only [h, decide_false, Bool.toNat_false]; omega
  dsimp only
  generalize decide (w.toNat / 2^31 = 1) = a at *
  rw [negative, parts]
  generalize w.toNat / 2^23 % 2^8 = e at *
  generalize w.toNat % 2^23 = d at *
  clear negative parts bound
  have top : (e * 2^23 + d) / 2^23 = e := by omega
  have rest : (e * 2^23 + d) % 2^23 = d := by omega
  rw [top, rest]
  have zero_ : BitVec.ofNat 16 (a.toNat * 32768) = encode16 (.finite a 0) := by cases a <;> decide +kernel
  by_cases special : e = 255
  · subst special
    rw [if_pos rfl]
    by_cases none_ : d = 0
    · subst none_
      rw [if_neg (by decide), if_pos (by decide), if_pos rfl]
      rfl
    · rw [if_pos (by omega), if_neg none_]
      rfl
  rw [if_neg (show ¬0x7f800000 < e * 2^23 + d by omega), if_neg special]
  by_cases tiny_ : e = 0
  · subst tiny_
    rw [if_neg (by omega), if_pos (by omega), if_pos rfl, zero_]
    have small : d * 2^binary32.least < tiny := by
      have := Nat.mul_lt_mul_of_pos_right digits (Nat.two_pow_pos binary32.least)
      rw [← Nat.pow_add] at this
      exact this
    exact congrArg encode16 (half_zero a _ small).symm
  rw [if_neg tiny_, normal_bits a e d digits (by omega) (by omega)]
  split
  · rfl
  rename_i large
  split
  · rename_i small
    have : nearest (2^23 + d) ((if e < 113 then 113 else e) + 13 - e) = 0 := by
      rw [if_pos (by omega), show 113 + 13 - e = 126 - e by omega]
      have : 2^25 ≤ 2^(126 - e) := Nat.pow_le_pow_right (by decide) (by omega)
      have := nearest_spec (2^23 + d) (126 - e)
      have := nearest_le (2^23 + d) (126 - e) 1 (by omega)
      generalize nearest (2^23 + d) (126 - e) = q at *
      have : q = 0 ∨ q = 1 := by omega
      rcases this with rfl | rfl <;> omega
    rw [this, if_pos (by omega)]
    simp
  · rfl

-- What `widen` computes.
private def widened (b : Nat) : Nat :=
  let e := b / 1024 % 32
  let d := b % 1024
  b / 32768 * 2^31 +
    if 30 < e then if d < 1 then 0x7f800000 else 0x7fc00000
    else if e < 1 then (scaledBits d).toNat
    else (e + 112) * 2^23 + d * 8192

private theorem widen_eval (b : Nat) (bound : b < 2^16) : widen b = some (BitVec.ofNat 32 (widened b)) := by
  have whole : run [("bits", .int b)] widenBody = some (.word (BitVec.ofNat 32 (widened b))) := by
    unfold widenBody widened
    rw [run_bind _ _ _ _ _ (run_times _ _ _ (b / 32768) (2^31)
      (run_quotient _ _ _ b 32768 rfl (run_int _ _ (by decide)) (by decide) (by omega)) (run_wide _ 0x80000000) (by omega))]
    rw [run_bind _ _ _ _ _ (run_remainder _ _ _ (b / 1024) 32
      (run_quotient _ _ _ b 1024 rfl (run_int _ _ (by decide)) (by decide) (by omega)) (run_int _ _ (by decide))
      (by decide) (by omega))]
    rw [run_bind _ _ _ _ _ (run_remainder _ _ _ b 1024 rfl (run_int _ _ (by decide)) (by decide) (by omega))]
    have sign_ : b / 32768 * 2^31 ≤ 2^31 := by omega
    have e_ : b / 1024 % 32 < 32 := Nat.mod_lt _ (by decide)
    have d_ : b % 1024 < 1024 := Nat.mod_lt _ (by decide)
    generalize b / 32768 * 2^31 = sign at *
    generalize b / 1024 % 32 = e at *
    generalize b % 1024 = d at *
    dsimp only
    have word : ∀ env (a : Exp) (n : Nat), run env a = some (.int n) → run env (.word a) = some (.word (BitVec.ofNat 32 n)) := by
      intro env a n h
      simp only [run] at h ⊢
      rw [Exp.eval, h]
      rfl
    have float : (scaledBits d).toNat < 2^32 := BitVec.isLt _
    refine (run_bind _ _ _ _ (.int ((if 30 < e then if d < 1 then 0x7f800000 else 0x7fc00000
      else if e < 1 then (scaledBits d).toNat else (e + 112) * 2^23 + d * 8192 : Nat) : Int)) ?_).trans
      (word _ _ _ (run_plus _ _ _ sign _ rfl rfl ?_))
    · rw [run_cond _ _ _ _ _ 30 e (run_int _ _ (by decide)) rfl]
      split
      · rw [run_cond _ _ _ _ _ d 1 rfl (run_int _ _ (by decide))]
        split <;> exact run_wide _ _
      rw [run_cond _ _ _ _ _ e 1 rfl (run_int _ _ (by decide))]
      split
      · exact run_scaled _ _ d rfl (by omega)
      · exact run_plus _ _ _ ((e + 112) * 2^23) (d * 8192)
          (run_times _ _ _ (e + 112) (2^23) (run_plus _ _ _ e 112 rfl (run_int _ _ (by decide)) (by omega))
            (run_wide _ 0x00800000) (by omega))
          (run_times _ _ _ d 8192 rfl (run_int _ _ (by decide)) (by omega)) (by omega)
    · repeat' split
      all_goals omega
  show (match run _ widenBody with | some (.word w) => some w | _ => none) = _
  rw [whole]

private theorem widened_bits (h : BitVec 16) : F32.word (BitVec.ofNat 32 (widened h.toNat)) = F32.ofF16 h := by
  have bound : h.toNat < 2^16 := h.isLt
  unfold widened F32.ofF16 decode16
  have exponent : h.toNat / 2^10 % 2^5 < 2^5 := Nat.mod_lt _ (by decide)
  have digits : h.toNat % 2^10 < 2^10 := Nat.mod_lt _ (by decide)
  have negative : h.toNat / 32768 = (decide (h.toNat / 2^15 = 1)).toNat := by
    by_cases one : h.toNat / 2^15 = 1
    · simp only [one, decide_true, Bool.toNat_true]
    · simp only [one, decide_false, Bool.toNat_false]; omega
  dsimp only
  generalize decide (h.toNat / 2^15 = 1) = a at *
  rw [negative]
  generalize h.toNat / 2^10 % 2^5 = e at *
  generalize h.toNat % 2^10 = d at *
  clear negative bound
  by_cases special : e = 31
  · subst special
    rw [if_pos (by decide), if_pos rfl]
    by_cases none_ : d = 0
    · subst none_
      rw [if_pos (by decide), if_pos rfl]
      rfl
    · rw [if_neg (by omega), if_neg none_]
      cases a <;> decide +kernel
  rw [if_neg (by omega), if_neg special]
  by_cases small : e = 0
  · subst small
    have top : d * 2^binary16.least < 2^binary32.top := by
      have := Nat.mul_lt_mul_of_pos_right digits (Nat.two_pow_pos binary16.least)
      rw [← Nat.pow_add] at this
      exact Nat.lt_of_lt_of_le this (Nat.pow_le_pow_right (by decide) (by decide))
    have exact_ : binary32.round 0 false (d * 2^binary16.least) = .finite false (d * 2^binary16.least) :=
      round_exact binary32 false d _ (Nat.lt_trans digits (by decide)) (by decide) top
    rw [if_pos (by decide), if_pos rfl, scaledBits, Nat.mul_comm (2^binary16.least), bits_finite, exact_]
    congr 1
    apply BitVec.eq_of_toNat_eq
    simp only [encode, BitVec.toNat_ofNat, Bool.toNat_false, Nat.zero_mul, Nat.zero_add, Nat.add_mod_mod]
  rw [if_neg (by omega), if_neg small]
  have value : (2^10 + d) * 2^(e-1) * 2^binary16.least = (2^10 + d) * 2^13 * 2^(e + 111) * 2^binary32.least := by
    simp only [Nat.mul_assoc, ← Nat.pow_add]
    have : e - 1 + binary16.least = 13 + (e + 111) + binary32.least := by show e - 1 + 1050 = 13 + (e + 111) + 925; omega
    rw [this]
  rw [value]
  refine congrArg F32.word (BitVec.eq_of_toNat_eq ?_)
  rw [encode_finite a _ (e + 111) (by omega) (by omega) (fun _ => by omega), BitVec.toNat_ofNat]
  cases a <;> simp only [Bool.toNat_true, Bool.toNat_false] <;> omega

/-- The bits that an f16 buffer gets for the bits of an f32 number are those of the closest
f16 number. -/
theorem narrow_sound (w : Word) : ∃ n : Nat, n < 2^16 ∧ narrow w = some (n : Int) ∧
    F32.ofF16 (BitVec.ofNat 16 n) = Arithmetic.half (F32.word w) := by
  refine ⟨narrowed w.toNat, ?_, narrow_eval w, ?_⟩
  · have bound : w.toNat < 2^32 := w.isLt
    unfold narrowed
    dsimp only
    have sign_ : w.toNat / 2^31 < 2 := by omega
    generalize w.toNat / 2^31 = sign at *
    have a_ : w.toNat % 2^31 < 2^31 := Nat.mod_lt _ (by decide)
    generalize w.toNat % 2^31 = a at *
    have near : ∀ s, 13 ≤ s → nearest (2^23 + a % 2^23) s ≤ 2^11 := by
      intro s h
      have : 2^13 ≤ 2^s := Nat.pow_le_pow_right (by decide) h
      exact nearest_le _ _ _ (by omega)
    split
    · decide
    split
    · omega
    split
    · omega
    have := near ((if a / 2^23 < 113 then 113 else a / 2^23) + 13 - a / 2^23) (by split <;> omega)
    have : (if a / 2^23 < 113 then 113 else a / 2^23) ≤ 142 := by split <;> omega
    omega
  · rw [narrowed_bits]
    show _ = F32.ofF16 (encode16 (decode (canonical w)).half)
    rw [decode_canonical]

/-- The bits that the executor gets for the bits of an f16 number are those of this number. -/
theorem widen_sound (h : BitVec 16) : ∃ w, widen (h.toNat : Int) = some w ∧ F32.word w = F32.ofF16 h :=
  ⟨_, widen_eval _ h.isLt, widened_bits h⟩

theorem half_sound (w : Word) : ∃ r, half w = some r ∧ F32.word r = Arithmetic.half (F32.word w) := by
  obtain ⟨n, bound, run, same⟩ := narrow_sound w
  obtain ⟨r, back, number⟩ := widen_sound (BitVec.ofNat 16 n)
  rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt bound] at back
  exact ⟨r, by simp [half, run, back], number.trans same⟩

/-! ## Numbers and their bits -/

-- What an f32 stage computes with: the record `f32` on the bits. The functions of
-- Double.lean have a result for all of them (`apply_sound`), so the zero is never used.
structure Bits where
  bits : Word
  deriving BEq

instance : Arithmetic Bits :=
  ⟨.f32, Bits.mk, fun op x y => ⟨(apply op x.bits y.bits).getD 0⟩, fun x => ⟨(half x.bits).getD 0⟩, nofun, nofun⟩

-- What OCaml holds for a number of a program.
def Number : Element → Type
  | .i32 => Word
  | .f32 => Bits

instance : (t : Element) → Arithmetic (Number t)
  | .i32 => inferInstanceAs (Arithmetic Word)
  | .f32 => inferInstanceAs (Arithmetic Bits)

variable {t : Element}

theorem number_element (t : Element) : Element.of (Number t) = t := by cases t <;> rfl

def number : {t : Element} → Number t → t.Number
  | .i32, x => x
  | .f32, x => F32.word x.bits

def bits : {t : Element} → t.Number → Number t
  | .i32, x => x
  | .f32, x => ⟨x.1⟩

theorem number_bits (x : t.Number) : number (bits x) = x := by
  cases t with
  | i32 => rfl
  | f32 => exact Subtype.ext x.2

-- This is where the proofs about binary64 enter.
theorem number_apply (op : Arith) (x y : Number t) :
    number (op.apply x y) = op.apply (number x) (number y) := by
  cases t with
  | i32 => rfl
  | f32 =>
    show F32.word ((apply op x.bits y.bits).getD 0) = F32.apply op (.word x.bits) (.word y.bits)
    rw [apply_sound]
    exact Subtype.ext (F32.apply op _ _).2

theorem number_word (v : Word) : number (Arithmetic.word v : Number t) = Arithmetic.word v := by
  cases t <;> rfl

theorem number_half (x : Number t) : number (Arithmetic.half x) = Arithmetic.half (number x) := by
  cases t with
  | i32 => rfl
  | f32 =>
    obtain ⟨w, run, same⟩ := half_sound x.bits
    show F32.word ((half x.bits).getD 0) = _
    rw [run]
    exact same

theorem number_formula (data : Nat → Nat → Number t) (p : Point) (f : Formula) :
    number (f.evalAt data p) = f.evalAt (fun k i => number (data k i)) p := by
  induction f with
  | load k e => rfl
  | constant v => exact number_word v
  | binary op a b ha hb => simp only [Formula.evalAt, number_apply, ha, hb]
  | cast to x hx =>
    cases to with
    | full => exact hx
    | half => exact (number_half _).trans (congrArg Arithmetic.half hx)
  | padded e n =>
    simp only [Formula.evalAt]
    split
    · rfl
    · exact number_word 0

theorem number_fold (n : Nat) (f : Nat → Number t) : number (fold n f) = fold n fun k => number (f k) := by
  have : ∀ (ks : List Nat) (total : Number t),
      number (ks.foldl (fun total k => Arith.add.apply total (f k)) total) =
        ks.foldl (fun total k => Arith.add.apply total (number (f k))) (number total) := by
    intro ks
    induction ks with
    | nil => intros; rfl
    | cons k ks ih => intro total; simp only [List.foldl_cons, ih, number_apply]
  exact (this _ _).trans (by rw [zero, number_word]; rfl)

theorem number_exact (s : Stage) (data : Nat → Nat → Number t) (i : Nat) :
    number (s.exact data i) = s.exact (fun k i => number (data k i)) i := by
  unfold Stage.exact
  cases s.step.terms with
  | none => exact number_formula data _ _
  | some n =>
    simp only [number_apply, number_fold, number_formula]
    rw [zero, number_word]; rfl

theorem number_exacts (s : Stage) (sources : List (List (Number t))) :
    (s.exacts sources).map number = s.exacts (sources.map (·.map number)) := by
  apply List.ext_getElem (by simp [Stage.exacts])
  intro i _ _
  simp only [Stage.exacts, List.getElem_map, List.getElem_ofFn, number_exact]
  congr 1
  funext k j
  simp only [fetchFrom, readZero, List.getElem?_map]
  cases sources[k]? with
  | none => exact number_word 0
  | some xs =>
    simp only [Option.map_some, Option.getD_some, List.getElem?_map]
    cases xs[j]? with
    | none => exact number_word 0
    | some x => rfl

-- For all bits of the sources, also for every form of a NaN, the executor computes the bits of
-- the numbers that the stage means.
theorem bits_sound (s : Stage) (host : s.step.gpu = false) (bounded : s.Bounded)
    (sources : List (List (Number t))) (enough : ∀ k, s.limit k ≤ (sources[k]?.getD []).length)
    (e : Element) (out : Precision) (guard : Int) (terms : Option Int) (tree : Tree)
    (text : code e out guard terms tree = some (emit t s)) :
    (stage e sources guard terms tree).map (·.map number) = some (s.exacts (sources.map (·.map number))) := by
  rw [stage_sound s host bounded sources enough e out guard terms tree (by rw [number_element]; exact text),
    Option.map_some, number_exacts]

end Scone.Host
