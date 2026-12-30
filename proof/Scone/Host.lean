import Scone.Decimal
import Scone.Double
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
  | zero                          -- 0l
  | quote (s : String)
  | first                         -- the call for the left operand, and
  | second                        -- for the right one, with the same arguments
  | inner                         -- the call for the index of a load
  | plus (a b : Exp)
  | times (a b : Exp)
  | quotient (a b : Exp)
  | remainder (a b : Exp)
  | less (a b : Exp)
  | get (a i : Exp)               -- a.(i), one of the sources
  | element (a i : Exp)           -- get a i, an element of a source
  | constant (a : Exp)            -- the number with these bits, which is the same int32
  | arith (op : Arith) (a b : Exp) -- numbers.add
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

/-! ## The meaning -/

-- Native integers have 63 bits. An overflow, an index outside of an array or
-- a value of another type has no meaning here, though OCaml defines some.
def native (n : Int) : Option (Value α) := if n.natAbs < 2^62 then some (.int n) else none

def at_ (xs : List α) (i : Int) : Option α := if 0 ≤ i then xs[i.toNat]? else none

abbrev Env (α : Type) := List (String × Value α)

variable {α : Type} [Arithmetic α]

-- The record `numbers` has the operations of the type of the elements, on the bits of
-- numbers. The one for i32 consists of functions of Int32. For f32 see `Bits` below.
def Exp.eval (left right inner : Option (Value α)) (env : Env α) : Exp → Option (Value α)
  | .var x => env.lookup x
  | .int n => native n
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

/-! ## The text -/

def Exp.atomic : Exp → Bool
  | .var _ | .int _ | .zero | .quote _ | .get _ _ => true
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
  | .less a b => paren a.atomic (a.text call inner) ++ " < " ++ paren b.atomic (b.text call inner)
  | .get a i => paren a.atomic (a.text call inner) ++ ".(" ++ i.text call inner ++ ")"
  | .element a i => "get " ++ paren a.atomic (a.text call inner) ++ " " ++ paren i.atomic (i.text call inner)
  | .constant a => a.text call inner
  | .arith op a b => "numbers." ++ op.name ++ " " ++ paren a.atomic (a.text call inner) ++ " " ++
    paren b.atomic (b.text call inner)
  | .concat a b => paren a.atomic (a.text call inner) ++ " ^ " ++
    paren (b.atomic || b.isConcat) (b.text call inner)
  | .decimal a => "string_of_int " ++ paren a.atomic (a.text call inner)
  | .signed a => "Int32.to_string " ++ paren a.atomic (a.text call inner)
  | .unsigned a => "Printf.sprintf \"%lu\" " ++ paren a.atomic (a.text call inner)
  | .hex a => "Printf.sprintf \"%08lx\" " ++ paren a.atomic (a.text call inner)
  | .cond c a b => "if " ++ c.text call inner ++ " then " ++ paren a.atomic (a.text call inner) ++
    " else " ++ paren b.atomic (b.text call inner)
  | .bind x a b => "let " ++ x ++ " = " ++ a.text call inner ++ " in\n    " ++ b.text call inner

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
  arm "Padded (at,n)" f.padded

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

-- The instructions of a host stage, and its execution. OCaml calls the function
-- of Array1.init for all indices below the length, which must not be negative.
-- The function `sum` of the program calls its argument for 0, 1 and so on, and
-- adds zero to the last total.
def code (e : Element) (guard : Int) (terms : Option Int) (t : Tree) : Option String := do
  let .string s ← textFun.eval (α := Word) [("float", .bool (e == .f32)), ("gpu", .bool false)] t | none
  return "host " ++ e.name ++ " " ++ Scone.decimal guard ++ " " ++ (match terms with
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
  "  | Padded of index * int (* one of the first source, or zero past the length *)\n\n" ++
  "(* The elements of a tensor, as the bits of the numbers. Nothing converts them. *)\n" ++
  "type words = (int32, Bigarray.int32_elt, Bigarray.c_layout) Bigarray.Array1.t\n" ++
  "let get (words : words) i = words.{i}\n\n" ++
  "(* The operations on them. *)\n" ++
  "type numbers = {\n" ++
  "  float : bool;\n" ++
  "  add : int32 -> int32 -> int32;\n" ++
  "  sub : int32 -> int32 -> int32;\n" ++
  "  mul : int32 -> int32 -> int32;\n" ++
  "  minimum : int32 -> int32 -> int32;\n" ++
  "  maximum : int32 -> int32 -> int32;\n" ++
  "}\n\n" ++
  "let i32 =\n" ++
  "  { float = false; add = Int32.add; sub = Int32.sub; mul = Int32.mul;\n" ++
  "    minimum = Int32.min; maximum = Int32.max }\n\n" ++
  calculation ++ "\n" ++
  placeFun.text ++ "\n" ++ indexFun.text ++ "\n" ++ textFun.text ++ "\n" ++ evalFun.text ++ "\n" ++
  "let code numbers guard terms formula =\n" ++
  "  \"host \" ^ (if numbers.float then \"f32\" else \"i32\") ^ \" \" ^ string_of_int guard ^ \" \"\n" ++
  "  ^ (match terms with None -> \"\" | Some n -> \"sum \" ^ string_of_int n ^ \" \")\n" ++
  "  ^ text numbers.float false formula\n\n" ++
  "let sum numbers n f =\n" ++
  "  let rec from term total =\n" ++
  "    if term < n then from (term + 1) (numbers.add total (f term))\n" ++
  "    else numbers.add total 0l\n" ++
  "  in\n" ++
  "  from 0 0l\n\n" ++
  "let stage numbers sources guard terms formula =\n" ++
  "  Bigarray.(Array1.init Int32 C_layout) guard (fun i ->\n" ++
  "      match terms with\n" ++
  "      | None -> eval numbers sources i 0 formula\n" ++
  "      | Some n -> sum numbers n (fun term -> eval numbers sources i term formula))\n"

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
    (guard : Int) (terms : Option Int) (t : Tree) (text : code e' guard terms t = some (emit e s)) :
    e' = e ∧ guard = s.step.guard ∧ terms = s.step.terms.map Int.ofNat ∧ t = embed s.formula := by
  simp only [code, text_eval, emit, host, Bool.not_false, if_true, ← embed_text e s.formula] at text
  have h := congrArg String.data (Option.some.inj text)
  simp only [String.data_append, List.append_assoc] at h
  have h := List.append_cancel_left (as := "host ".data) h
  obtain rfl : e' = e := by
    cases e' <;> cases e <;> first
      | rfl
      | exact absurd (List.cons.inj (h : 'i' :: _ = 'f' :: _)).1 (by decide)
      | exact absurd (List.cons.inj (h : 'f' :: _ = 'i' :: _)).1 (by decide)
  obtain ⟨same, rest⟩ := int_unique guard s.step.guard _ _ (space_ends _) (space_ends _)
    (List.append_cancel_left (as := " ".data) (List.append_cancel_left (as := e'.name.data) h))
  have rest := List.append_cancel_left (as := " ".data) rest
  have opens : ∀ t : Tree, ∃ cs, (t.text e').data = '(' :: cs := fun t => by
    obtain ⟨cs, h⟩ := tag_text e' t
    rw [h]
    cases t <;> first
      | exact ⟨_, rfl⟩
      | (cases e' <;> exact ⟨_, rfl⟩)
      | (rename_i op _ _; cases op <;> exact ⟨_, rfl⟩)
  refine ⟨rfl, same, ?_⟩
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

-- The executor returns the output of the stage whose text was accepted.
theorem stage_sound (s : Stage) (host : s.step.gpu = false) (bounded : s.Bounded)
    (sources : List (List α)) (enough : ∀ k, s.limit k ≤ (sources[k]?.getD []).length)
    (e : Element) (guard : Int) (terms : Option Int) (t : Tree)
    (text : code e guard terms t = some (emit (Element.of α) s)) :
    stage e sources guard terms t = some (s.output sources) := by
  obtain ⟨rfl, rfl, rfl, rfl⟩ := code_unique _ s host e guard terms t text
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
  rw [stage, if_neg valid, Int.toNat_natCast, mapM_some (s.value (fetchFrom sources))]
  · congr 1
    apply List.ext_getElem <;> simp [Stage.output]
  · intro i member
    have below := s.step.below i (List.mem_range.mp member)
    unfold Stage.value
    cases terms : s.step.terms with
    | none => exact value ⟨i, 0⟩ (below.1 terms)
    | some n => exact sum_some n _ _ fun k hk => value ⟨i, k⟩ (below.2 n terms k hk)

/-! ## Numbers and their bits -/

-- What an f32 stage computes with: the record `f32` on the bits. The functions of
-- Double.lean have a result for all of them (`apply_sound`), so the zero is never used.
structure Bits where
  bits : Word
  deriving BEq

instance : Arithmetic Bits :=
  ⟨.f32, Bits.mk, fun op x y => ⟨(apply op x.bits y.bits).getD 0⟩, nofun, nofun⟩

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

theorem number_formula (data : Nat → Nat → Number t) (p : Point) (f : Formula) :
    number (f.evalAt data p) = f.evalAt (fun k i => number (data k i)) p := by
  induction f with
  | load k e => rfl
  | constant v => exact number_word v
  | binary op a b ha hb => simp only [Formula.evalAt, number_apply, ha, hb]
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

theorem number_value (s : Stage) (data : Nat → Nat → Number t) (i : Nat) :
    number (s.value data i) = s.value (fun k i => number (data k i)) i := by
  unfold Stage.value
  cases s.step.terms with
  | none => exact number_formula data _ _
  | some n =>
    simp only [number_apply, number_fold, number_formula]
    rw [zero, number_word]; rfl

theorem number_output (s : Stage) (sources : List (List (Number t))) :
    (s.output sources).map number = s.output (sources.map (·.map number)) := by
  apply List.ext_getElem (by simp [Stage.output])
  intro i _ _
  simp only [Stage.output, List.getElem_map, List.getElem_ofFn, number_value]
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

-- For all bits of the sources, also for every form of a NaN, the output has the bits of the
-- numbers that the stage means.
theorem bits_sound (s : Stage) (host : s.step.gpu = false) (bounded : s.Bounded)
    (sources : List (List (Number t))) (enough : ∀ k, s.limit k ≤ (sources[k]?.getD []).length)
    (e : Element) (guard : Int) (terms : Option Int) (tree : Tree)
    (text : code e guard terms tree = some (emit t s)) :
    (stage e sources guard terms tree).map (·.map number) = some (s.output (sources.map (·.map number))) := by
  rw [stage_sound s host bounded sources enough e guard terms tree (by rw [number_element]; exact text),
    Option.map_some, number_output]

end Scone.Host
