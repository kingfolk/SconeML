import Scone.Decimal
import Scone.Interleaving

/- The host executor. This file writes the OCaml source of the executor, says
what its few forms mean, and proves what it computes. The binding compiles
exactly that text, and a test compares the bytes. To write the file again, run
  .lake/build/bin/sconeml-proof executor > ../bindings/ocaml/lib/host_stage.ml -/
namespace Scone.Host

/-! ## Values and expressions -/

-- The OCaml type `formula`. Its numbers may be negative.
inductive Tree where
  | load (source : Int) (scalar : Bool)
  | constant (bits : Word)
  | binary (op : Arith) (x y : Tree)
  | padded (right : Bool) (limit : Int)

inductive Value where
  | int (n : Int)
  | word (bits : Word)
  | bool (b : Bool)
  | string (s : String)
  | array (xs : List Word)
  | arrays (xss : List (List Word))
  deriving BEq

inductive Exp where
  | var (x : String)
  | int (n : Nat)
  | zero                          -- 0l
  | quote (s : String)
  | first                         -- the call for the left operand, and
  | second                        -- for the right one, with the same arguments
  | plus (a b : Exp)
  | times (a b : Exp)
  | less (a b : Exp)
  | get (a i : Exp)
  | word (op : Arith) (a b : Exp)
  | concat (a b : Exp)
  | decimal (a : Exp)             -- string_of_int
  | signed (a : Exp)              -- Int32.to_string
  | cond (c a b : Exp)
  | bind (x : String) (a b : Exp)

-- A function that takes a formula apart. Constructor arguments have the names
-- of the patterns below.
structure Fun where
  name : String
  params : List String
  load : Exp
  constant : Exp
  binary : Arith → Exp
  padded : Exp

/-! ## The meaning -/

-- Native integers have 63 bits. An overflow, an index outside of an array or
-- a value of another type has no meaning here, though OCaml defines some.
def native (n : Int) : Option Value := if n.natAbs < 2^62 then some (.int n) else none

def at_ (xs : List α) (i : Int) : Option α := if 0 ≤ i then xs[i.toNat]? else none

abbrev Env := List (String × Value)

def Exp.eval (left right : Option Value) (env : Env) : Exp → Option Value
  | .var x => env.lookup x
  | .int n => native n
  | .zero => some (.word 0)
  | .quote s => some (.string s)
  | .first => left
  | .second => right
  | .plus a b => do
    let .int x ← a.eval left right env | none
    let .int y ← b.eval left right env | none
    native (x + y)
  | .times a b => do
    let .int x ← a.eval left right env | none
    let .int y ← b.eval left right env | none
    native (x * y)
  | .less a b => do
    let .int x ← a.eval left right env | none
    let .int y ← b.eval left right env | none
    return .bool (decide (x < y))
  | .get a i => do
    let xs ← a.eval left right env
    let .int i ← i.eval left right env | none
    match xs with
    | .array xs => (at_ xs i).map .word
    | .arrays xss => (at_ xss i).map .array
    | _ => none
  | .word op a b => do
    let .word x ← a.eval left right env | none
    let .word y ← b.eval left right env | none
    return .word (op.apply x y)
  | .concat a b => do
    let .string x ← a.eval left right env | none
    let .string y ← b.eval left right env | none
    return .string (x ++ y)
  | .decimal a => do
    let .int x ← a.eval left right env | none
    return .string (Scone.decimal x)
  | .signed a => do
    let .word x ← a.eval left right env | none
    return .string (Scone.decimal x.toInt)
  | .cond c a b => do
    let .bool c ← c.eval left right env | none
    if c then a.eval left right env else b.eval left right env
  | .bind x a b => do
    let v ← a.eval left right env
    b.eval left right ((x, v) :: env)

def Fun.eval (f : Fun) (args : Env) : Tree → Option Value
  | .load k s => f.load.eval none none ([("k", .int k), ("scalar", .bool s)] ++ args)
  | .constant v => f.constant.eval none none ([("bits", .word v)] ++ args)
  | .binary op a b => (f.binary op).eval (f.eval args a) (f.eval args b) args
  | .padded r n => f.padded.eval none none ([("right", .bool r), ("n", .int n)] ++ args)

/-! ## The text -/

def Exp.atomic : Exp → Bool
  | .var _ | .int _ | .zero | .quote _ | .get _ _ => true
  | _ => false

def Exp.isConcat : Exp → Bool
  | .concat .. => true
  | _ => false

def Exp.isBind : Exp → Bool
  | .bind .. => true
  | _ => false

def paren (closed : Bool) (s : String) : String := if closed then s else "(" ++ s ++ ")"

-- Operands that are not atomic get parentheses. Only a chain of ^ needs none.
def Exp.text (call : String) : Exp → String
  | .var x => x
  | .int n => toString n
  | .zero => "0l"
  | .quote s => "\"" ++ s ++ "\""
  | .first => call ++ " a"
  | .second => call ++ " b"
  | .plus a b => paren a.atomic (a.text call) ++ " + " ++ paren b.atomic (b.text call)
  | .times a b => paren a.atomic (a.text call) ++ " * " ++ paren b.atomic (b.text call)
  | .less a b => paren a.atomic (a.text call) ++ " < " ++ paren b.atomic (b.text call)
  | .get a i => paren a.atomic (a.text call) ++ ".(" ++ i.text call ++ ")"
  | .word op a b => "Int32." ++ op.name ++ " " ++ paren a.atomic (a.text call) ++ " " ++
    paren b.atomic (b.text call)
  | .concat a b => paren a.atomic (a.text call) ++ " ^ " ++
    paren (b.atomic || b.isConcat) (b.text call)
  | .decimal a => "string_of_int " ++ paren a.atomic (a.text call)
  | .signed a => "Int32.to_string " ++ paren a.atomic (a.text call)
  | .cond c a b => "if " ++ c.text call ++ " then " ++ paren a.atomic (a.text call) ++
    " else " ++ paren b.atomic (b.text call)
  | .bind x a b => "let " ++ x ++ " = " ++ a.text call ++ " in\n    " ++ b.text call

def Fun.text (f : Fun) : String :=
  let call := " ".intercalate (f.name :: f.params)
  let arm (pattern : String) (e : Exp) :=
    "  | " ++ pattern ++ " ->" ++ (if e.isBind then "\n    " else " ") ++ e.text call ++ "\n"
  "let rec " ++ call ++ " = function\n" ++
  arm "Load (k,scalar)" f.load ++
  arm "Word bits" f.constant ++
  arm "Apply (Plus,a,b)" (f.binary .add) ++
  arm "Apply (Minus,a,b)" (f.binary .sub) ++
  arm "Apply (Times,a,b)" (f.binary .mul) ++
  arm "Padded (right,n)" f.padded

/-! ## The program -/

private def quotes (parts : List Exp) : Exp := match parts.reverse with
  | [] => .quote ""
  | last :: rest => rest.foldl (fun e part => .concat part e) last

private def even := s!"(mul {gid} (u32 2))"
private def odd := s!"(add {even} (u32 1))"

def textFun : Fun where
  name := "text"
  params := []
  load := quotes [.quote "(load x", .decimal (.var "k"),
    .cond (.var "scalar") (.quote " (u32 0))") (.quote s!" {gid})")]
  constant := quotes [.quote "(i32 ", .signed (.var "bits"), .quote ")"]
  binary op := quotes [.quote s!"({op.name} ", .first, .quote " ", .second, .quote ")"]
  padded := .bind "j" (.cond (.var "right") (.quote odd) (.quote even))
    (quotes [.quote "(select (lt ", .var "j", .quote " (u32 ", .decimal (.var "n"),
      .quote ")) (load x0 ", .var "j", .quote ") (i32 0))"])

def evalFun : Fun where
  name := "eval"
  params := ["sources", "i"]
  load := .get (.get (.var "sources") (.var "k")) (.cond (.var "scalar") (.int 0) (.var "i"))
  constant := .var "bits"
  binary op := .word op .first .second
  padded := .bind "j" (.cond (.var "right") (.plus (.times (.int 2) (.var "i")) (.int 1))
      (.times (.int 2) (.var "i")))
    (.cond (.less (.var "j") (.var "n")) (.get (.get (.var "sources") (.int 0)) (.var "j")) .zero)

-- The instructions of a host stage, and its execution. OCaml calls the function
-- of Array.init for all indices below the length, which must not be negative.
def code (guard : Int) (t : Tree) : Option String := do
  let .string s ← textFun.eval [] t | none
  return "host " ++ Scone.decimal guard ++ " " ++ s

def stage (sources : List (List Word)) (guard : Int) (t : Tree) : Option (List Word) :=
  if guard < 0 then none else
    (List.range guard.toNat).mapM fun i : Nat => do
      let .word v ← evalFun.eval [("sources", .arrays sources), ("i", .int i)] t | none
      return v

def program : String :=
  "(* Written by proof/Scone/Host.lean, which also proves what it computes. *)\n" ++
  "type operation = Plus | Minus | Times\n" ++
  "type formula =\n" ++
  "  | Load of int * bool (* element i of a source, or the only one of a scalar *)\n" ++
  "  | Word of int32\n" ++
  "  | Apply of operation * formula * formula\n" ++
  "  | Padded of bool * int (* element 2i or 2i+1, or zero past the length *)\n\n" ++
  textFun.text ++ "\n" ++ evalFun.text ++ "\n" ++
  "let code guard formula = \"host \" ^ string_of_int guard ^ \" \" ^ text formula\n" ++
  "let stage sources guard formula = Array.init guard (fun i -> eval sources i formula)\n"

/-! ## The text of a tree determines it -/

def Tree.text : Tree → String
  | .load k scalar => "(load x" ++ decimal k ++ (if scalar then " (u32 0))" else s!" {gid})")
  | .constant v => "(i32 " ++ decimal v.toInt ++ ")"
  | .binary op a b => s!"({op.name} " ++ (a.text ++ (" " ++ (b.text ++ ")")))
  | .padded right n =>
    let j := if right then odd else even
    "(select (lt " ++ (j ++ (" (u32 " ++ (decimal n ++ (")) (load x0 " ++ (j ++ ") (i32 0))")))))

theorem text_eval (t : Tree) : textFun.eval [] t = some (.string t.text) := by
  induction t with
  | load k scalar => cases scalar <;> rfl
  | constant v => rfl
  | binary op a b ha hb =>
    simp only [Fun.eval, ha, hb]
    cases op <;> rfl
  | padded right n => cases right <;> rfl

def embed : Formula → Tree
  | .load k scalar => .load k scalar
  | .constant v => .constant v
  | .binary op a b => .binary op (embed a) (embed b)
  | .padded right n => .padded right n

-- Texts are compared as lists of characters, where literals compute.
private theorem embed_text (f : Formula) : (embed f).text = f.text := by
  induction f with
  | load k scalar =>
    apply String.ext
    cases scalar <;>
      simp only [embed, Tree.text, Formula.text, decimal, u32, gid, String.data_append,
        List.append_assoc, if_true, if_false, Bool.false_eq_true] <;> rfl
  | constant v => rfl
  | binary op a b ha hb =>
    simp only [embed, Tree.text, Formula.text, ha, hb, String.append_assoc]
  | padded right n =>
    apply String.ext
    cases right <;>
      simp only [embed, Tree.text, Formula.text, decimal, even, odd, u32, gid, String.data_append,
        List.append_assoc, if_true, if_false, Bool.false_eq_true] <;> rfl

private theorem space_ends (cs : List Char) : Ends (' ' :: cs) := by simp [Ends]
private theorem close_ends (cs : List Char) : Ends (')' :: cs) := by simp [Ends]

-- The first three characters name the constructor.
private def Tree.tag : Tree → List Char
  | .load .. => ['(', 'l', 'o']
  | .constant _ => ['(', 'i', '3']
  | .binary .add .. => ['(', 'a', 'd']
  | .binary .sub .. => ['(', 's', 'u']
  | .binary .mul .. => ['(', 'm', 'u']
  | .padded .. => ['(', 's', 'e']

private theorem tag_text (t : Tree) : ∃ rest, t.text.data = t.tag ++ rest := by
  cases t with
  | load k scalar => exact ⟨_, by simp only [Tree.text, String.data_append, List.append_assoc]; rfl⟩
  | constant v => exact ⟨_, by simp only [Tree.text, String.data_append]; rfl⟩
  | binary op a b =>
    cases op <;> exact ⟨_, by simp only [Tree.text, String.data_append, List.append_assoc]; rfl⟩
  | padded right n => exact ⟨_, by simp only [Tree.text, String.data_append]; rfl⟩

private theorem same_tag (t u : Tree) (r s : List Char)
    (h : t.text.data ++ r = u.text.data ++ s) : t.tag = u.tag := by
  obtain ⟨x, hx⟩ := tag_text t
  obtain ⟨y, hy⟩ := tag_text u
  rw [hx, hy, List.append_assoc, List.append_assoc] at h
  exact (List.append_inj h (by
    have length : ∀ t : Tree, t.tag.length = 3 := fun t => by
      cases t <;> first | rfl | (rename_i op _ _; cases op <;> rfl)
    rw [length, length])).1

-- What follows a tree in the text stays as it is, so that trees can nest.
theorem text_unique (t u : Tree) (r s : List Char)
    (h : t.text.data ++ r = u.text.data ++ s) : t = u ∧ r = s := by
  have tag := same_tag t u r s h
  induction t generalizing u r s with
  | load k scalar =>
    cases u with
    | load k' scalar' =>
      simp only [Tree.text, String.data_append, List.append_assoc] at h
      have h := List.append_cancel_left h
      cases scalar <;> cases scalar' <;>
        obtain ⟨rfl, rest⟩ := int_unique _ _ _ _ (space_ends _) (space_ends _) h
      · exact ⟨rfl, List.append_cancel_left (as := " (global_id 0))".data) rest⟩
      · exact absurd (List.cons.inj (List.cons.inj (List.cons.inj rest).2).2).1 (by decide)
      · exact absurd (List.cons.inj (List.cons.inj (List.cons.inj rest).2).2).1 (by decide)
      · exact ⟨rfl, List.append_cancel_left (as := " (u32 0))".data) rest⟩
    | binary op => cases op <;> simp [Tree.tag] at tag
    | _ => simp [Tree.tag] at tag
  | constant v =>
    cases u with
    | constant v' =>
      simp only [Tree.text, String.data_append, List.append_assoc] at h
      obtain ⟨same, rest⟩ := int_unique _ _ _ _ (close_ends _) (close_ends _)
        (List.append_cancel_left h)
      exact ⟨by rw [BitVec.eq_of_toInt_eq same], List.append_cancel_left (as := ")".data) rest⟩
    | binary op => cases op <;> simp [Tree.tag] at tag
    | _ => simp [Tree.tag] at tag
  | binary op a b ha hb =>
    cases u with
    | binary op' a' b' =>
      obtain rfl : op = op' := by cases op <;> cases op' <;> first | rfl | simp [Tree.tag] at tag
      simp only [Tree.text, String.data_append, List.append_assoc] at h
      have left := List.append_cancel_left (List.append_cancel_left (List.append_cancel_left h))
      obtain ⟨rfl, middle⟩ := ha _ _ _ left (same_tag _ _ _ _ left)
      have right := List.append_cancel_left middle
      obtain ⟨rfl, last⟩ := hb _ _ _ right (same_tag _ _ _ _ right)
      exact ⟨rfl, List.append_cancel_left last⟩
    | _ => cases op <;> simp [Tree.tag] at tag
  | padded right n =>
    cases u with
    | padded right' n' =>
      simp only [Tree.text, String.data_append, List.append_assoc] at h
      have h := List.append_cancel_left h
      cases right <;> cases right'
      · have h := List.append_cancel_left (List.append_cancel_left h)
        obtain ⟨rfl, rest⟩ := int_unique _ _ _ _ (close_ends _) (close_ends _) h
        have rest := List.append_cancel_left (as := ")) (load x0 ".data) rest
        exact ⟨rfl, List.append_cancel_left (List.append_cancel_left (as := even.data) rest)⟩
      · exact absurd (List.cons.inj (List.cons.inj h).2).1 (by decide)
      · exact absurd (List.cons.inj (List.cons.inj h).2).1 (by decide)
      · have h := List.append_cancel_left (List.append_cancel_left h)
        obtain ⟨rfl, rest⟩ := int_unique _ _ _ _ (close_ends _) (close_ends _) h
        have rest := List.append_cancel_left (as := ")) (load x0 ".data) rest
        exact ⟨rfl, List.append_cancel_left (List.append_cancel_left (as := odd.data) rest)⟩
    | binary op => cases op <;> simp [Tree.tag] at tag
    | _ => simp [Tree.tag] at tag

/-! ## Execution -/

-- Indices fit into native integers. All arrays are much shorter.
private theorem native_small (n : Nat) (h : n < 2^62) : native n = some (.int n) := by
  unfold native
  rw [if_pos (by omega)]

private theorem number_eval (left right : Option Value) (env : Env) (n : Nat) (h : n < 2^62) :
    (Exp.int n).eval left right env = some (.int n) := by
  rw [Exp.eval, native_small n h]

private theorem plus_eval (left right : Option Value) (env : Env) (a b : Exp) (x y : Nat)
    (ha : a.eval left right env = some (.int x)) (hb : b.eval left right env = some (.int y))
    (small : x + y < 2^62) : (Exp.plus a b).eval left right env = some (.int (x+y : Nat)) := by
  rw [Exp.eval, ha, hb]
  simp only [Option.bind_eq_bind, Option.bind_some]
  rw [← Int.natCast_add, native_small _ small]

private theorem times_eval (left right : Option Value) (env : Env) (a b : Exp) (x y : Nat)
    (ha : a.eval left right env = some (.int x)) (hb : b.eval left right env = some (.int y))
    (small : x * y < 2^62) : (Exp.times a b).eval left right env = some (.int (x*y : Nat)) := by
  rw [Exp.eval, ha, hb]
  simp only [Option.bind_eq_bind, Option.bind_some]
  rw [← Int.natCast_mul, native_small _ small]

-- The index of a padded load, as OCaml computes it.
private theorem index_eval (env : Env) (i : Nat) (right : Bool) (small : 2*i+1 < 2^62)
    (hr : env.lookup "right" = some (.bool right)) (hi : env.lookup "i" = some (.int i)) :
    (Exp.cond (.var "right") (.plus (.times (.int 2) (.var "i")) (.int 1))
      (.times (.int 2) (.var "i"))).eval none none env =
      some (.int ((if right then 2*i+1 else 2*i : Nat) : Int)) := by
  have var : (Exp.var "i").eval none none env = some (.int i) := by rw [Exp.eval, hi]
  have even := times_eval none none env _ _ 2 i (number_eval none none env 2 (by omega)) var
    (by omega)
  have odd := plus_eval none none env _ _ (2*i) 1 even (number_eval none none env 1 (by omega)) small
  rw [Exp.eval, Exp.eval, hr]
  cases right
  · simpa only [Option.bind_eq_bind, Option.bind_some, Bool.false_eq_true, if_false] using even
  · simpa only [Option.bind_eq_bind, Option.bind_some, if_true] using odd

theorem eval_sound (sources : List (List Word)) (i : Nat) (f : Formula) (small : 2*i+1 < 2^62)
    (inside : ∀ k j, f.reads i k j → ∃ xs, sources[k]? = some xs ∧ j < xs.length) :
    evalFun.eval [("sources", .arrays sources), ("i", .int i)] (embed f) =
      some (.word (f.eval sources i)) := by
  induction f with
  | load k scalar =>
    have zero : native 0 = some (.int 0) := by simp [native]
    obtain ⟨xs, source, bound⟩ := inside k _ ⟨rfl, rfl⟩
    cases scalar <;>
      simp_all [embed, Fun.eval, evalFun, Exp.eval, List.lookup, Formula.eval,
        Formula.evalAt, at_, fetchFrom, readZero]
  | constant v => rfl
  | binary op a b ha hb =>
    simp only [embed, Fun.eval, evalFun, Exp.eval] at ha hb ⊢
    simp [ha fun k j h => inside k j (.inl h), hb fun k j h => inside k j (.inr h),
      Formula.eval, Formula.evalAt]
  | padded right n =>
    have index := index_eval
      [("right", .bool right), ("n", .int n), ("sources", .arrays sources), ("i", .int i)]
      i right small rfl rfl
    have bound := fun live => inside 0 _ ⟨rfl, rfl, live⟩
    have zero : native 0 = some (.int 0) := by simp [native]
    simp only [embed, Fun.eval, evalFun, List.cons_append, List.nil_append]
    rw [Exp.eval, index]
    simp only [Formula.eval, Formula.evalAt]
    generalize (if right = true then 2*i+1 else 2*i) = j at bound
    by_cases live : j < n
    · obtain ⟨xs, source, short⟩ := bound live
      simp [Exp.eval, List.lookup, zero, live, at_, source, fetchFrom, readZero, short]
    · simp [Exp.eval, List.lookup, live]

theorem mapM_some {f : α → Option β} (g : α → β) (xs : List α)
    (h : ∀ x ∈ xs, f x = some (g x)) : xs.mapM f = some (xs.map g) := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    rw [List.mapM_cons, h x (by simp), ih fun y hy => h y (by simp [hy])]
    rfl

-- No other length and tree have the accepted text.
theorem code_unique (s : Stage) (host : s.step.gpu = false) (guard : Int) (t : Tree)
    (text : code guard t = some (emit s)) : guard = s.step.guard ∧ t = embed s.formula := by
  simp only [code, text_eval, emit, host, Bool.not_false, if_true, ← embed_text s.formula] at text
  have h := congrArg String.data (Option.some.inj text)
  simp only [String.data_append, List.append_assoc] at h
  obtain ⟨same, rest⟩ := int_unique guard s.step.guard _ _ (space_ends _) (space_ends _)
    (List.append_cancel_left (as := "host ".data) h)
  have rest := List.append_cancel_left (as := " ".data) rest
  exact ⟨same, (text_unique t _ [] [] (by simpa using rest)).1⟩

-- The executor returns the output of the stage whose text was accepted.
theorem stage_sound (s : Stage) (host : s.step.gpu = false) (bounded : s.Bounded)
    (sources : List (List Word)) (enough : ∀ k, s.limit k ≤ (sources[k]?.getD []).length)
    (guard : Int) (t : Tree) (text : code guard t = some (emit s)) :
    stage sources guard t = some (s.output sources) := by
  obtain ⟨rfl, rfl⟩ := code_unique s host guard t text
  have small := Nat.lt_of_le_of_lt bounded.covered bounded.indexed
  rw [stage, if_neg (by omega), Int.toNat_natCast,
    mapM_some (fun i => s.formula.eval sources i)]
  · congr 1
    apply List.ext_getElem <;> simp [Stage.output]
  · intro i member
    have active := List.mem_range.mp member
    rw [eval_sound sources i s.formula (by omega) fun k j reads => ?_]
    · rfl
    · have inside := Nat.lt_of_lt_of_le (bounded.inside i k j active reads) (enough k)
      cases source : sources[k]? with
      | none => simp [source] at inside
      | some xs => exact ⟨xs, rfl, by simpa [source] using inside⟩

end Scone.Host
