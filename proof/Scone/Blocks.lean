import Scone.Host

/- The host executor. It computes up to 256 elements with each operation before it goes on
to the next one. The statements below are both the OCaml text of its loops and what they
mean. `program` is the whole file, and `stage_sound` and `bits_sound` say what it computes. -/
namespace Scone.Host

variable {α : Type} [Arithmetic α]

/-! ## Statements -/

-- The parts of a formula that a statement can compute: both operands, or all of it.
inductive Part where
  | left
  | right
  | whole

def Part.text : Part → String
  | .left => "a"
  | .right => "b"
  | .whole => "formula"

inductive Stmt where
  | set (output : Bool) (i v : Exp)                    -- s.{i} <- v, or y.{i} <- v
  | seq (a b : Stmt)
  | bind (x : String) (e : Exp) (a : Stmt)             -- let x = e in a
  | index (x : String) (args : List Exp) (a : Stmt)    -- let x = index args at in a
  | step (x : String) (args : List Exp) (a : Stmt)     -- let x = step args at in a
  | cond (c : Exp) (a b : Stmt)
  | loop (x : String) (count : Exp) (a : Stmt)         -- for x = 0 to count - 1 do a done
  | block (part : Part) (args : List Exp)              -- block s sources args a
  -- A function with its name, the memory and the index that it gets, its parameters and its body.
  | call (name memory index : String) (params : List String) (body : Stmt) (args : List Exp)

-- The memory for blocks and the output. Loops change them, and nothing else does.
structure Cell (α : Type) where
  s : List α
  y : List α

def put (xs : List α) (i : Int) (v : α) : Option (List α) :=
  if 0 ≤ i ∧ i.toNat < xs.length then some (xs.set i.toNat v) else none

-- The values of a statement: its variables, and the contents of all arrays at this time.
def Cell.env (m : Cell α) (sources : List (List α)) (env : Env α) : Env α :=
  ("s", .array m.s) :: ("y", .array m.y) :: ("sources", .arrays sources) :: env

def Exp.value (e : Exp) (env : Env α) : Option (Value α) := e.eval none none none env

def indexOf (args : List (Value α)) : Place → Option (Value α) :=
  indexFun.eval (fun _ => none) (indexFun.params.zip args)

-- How much the index grows from one element of a block to the next one, if this is the same for
-- all of them, and a negative number otherwise.
def stepFun : IndexFun where
  name := "step"
  params := ["i", "term", "di", "dt", "count"]
  thread := .var "di"
  term := .var "dt"
  number := .times (.var "n") (.int 0)
  sum := .bind "s" .first (.bind "t" .second
    (.cond (.less (.var "s") (.int 0)) (.var "s")
      (.cond (.less (.var "t") (.int 0)) (.var "t") (.plus (.var "s") (.var "t")))))
  product := .bind "s" .first (.cond (.less (.var "s") (.int 0)) (.var "s") (.times (.var "s") (.var "n")))
  quotient := apart (.quotient (.var "s") (.var "n")) (.int 0)
  remainder := apart (.int 0) (.var "s")
-- A quotient or remainder of numbers with the same distance. All of them are multiples of n
-- apart, or have the same quotient.
where apart (multiple same : Exp) : Exp :=
  .bind "s" .first <|
  .cond (.less (.var "s") (.int 0)) (.var "s") <|
  .cond (.less (.remainder (.var "s") (.var "n")) (.int 1)) multiple <|
  .cond (.less (.plus (.remainder .inner (.var "n")) (.times (.var "s") (.minus (.var "count") (.int 1)))) (.var "n")) same <|
  .minus (.int 0) (.int 1)

def stepOf (args : List (Value α)) : Place → Option (Value α) :=
  stepFun.eval (indexOf args) (stepFun.params.zip args)

abbrev Run (α : Type) := Cell α → Option (Cell α)

-- `part` computes a part of the formula with the given arguments, and `at_` is the index of a load.
def Stmt.run (sources : List (List α)) (part : Part → List (Value α) → Run α) (at_ : Option Place) :
    Stmt → Env α → Run α
  | .set output i v, env, m => do
    let .int i ← i.value (m.env sources env) | none
    let .number v ← v.value (m.env sources env) | none
    if output then return { m with y := ← put m.y i v } else return { m with s := ← put m.s i v }
  | .seq a b, env, m => do b.run sources part at_ env (← a.run sources part at_ env m)
  | .bind x e a, env, m => do a.run sources part at_ ((x, ← e.value (m.env sources env)) :: env) m
  | .index x args a, env, m => do
    let v ← indexOf (← args.mapM (·.value (m.env sources env))) (← at_)
    a.run sources part at_ ((x, v) :: env) m
  | .step x args a, env, m => do
    let v ← stepOf (← args.mapM (·.value (m.env sources env))) (← at_)
    a.run sources part at_ ((x, v) :: env) m
  | .cond c a b, env, m => do
    let .bool c ← c.value (m.env sources env) | none
    if c then a.run sources part at_ env m else b.run sources part at_ env m
  | .loop x count a, env, m => do
    let .int n ← count.value (m.env sources env) | none
    (List.range n.toNat).foldlM (fun m (j : Nat) => a.run sources part at_ ((x, .int j) :: env) m) m
  | .block p args, env, m => do part p (← args.mapM (·.value (m.env sources env))) m
  | .call _ _ _ params body args, env, m => do
    body.run sources part at_ (params.zip (← args.mapM (·.value (m.env sources env)))) m

/-! ## Their text -/

def Exp.closed (cells : String → Cells) (e : Exp) : String := paren e.atomic (e.text "" "" cells)

def Stmt.text (cells : String → Cells) (space : String) : Stmt → String
  | .set output i v =>
    let y := if output then "y" else "s"
    y ++ ".{" ++ i.text "" "" ++ "} <- " ++ (match cells y with
      | .words | .singles => v.text "" "" cells
      | .halves => "narrow (Int32.bits_of_float " ++ v.closed cells ++ ")")
  | .seq a b => a.text cells space ++ ";\n" ++ space ++ b.text cells space
  | .bind x e a => "let " ++ x ++ " = " ++ e.text "" "" cells ++ " in\n" ++ space ++ a.text cells space
  | .index x args a => "let " ++ x ++ " = " ++ " ".intercalate ("index" :: args.map (·.closed cells)) ++ " at in\n" ++
    space ++ a.text cells space
  | .step x args a => "let " ++ x ++ " = " ++ " ".intercalate ("step" :: args.map (·.closed cells)) ++ " at in\n" ++
    space ++ a.text cells space
  | .cond c a b => "if " ++ c.text "" "" cells ++ " then begin\n  " ++ space ++ a.text cells (space ++ "  ") ++ "\n" ++
    space ++ "end else begin\n  " ++ space ++ b.text cells (space ++ "  ") ++ "\n" ++ space ++ "end"
  | .loop x count a => "for " ++ x ++ " = 0 to " ++ count.closed cells ++ " - 1 do\n  " ++ space ++
    a.text cells (space ++ "  ") ++ "\n" ++ space ++ "done"
  | .block p args => " ".intercalate ("block s sources" :: args.map (·.closed cells) ++ [p.text])
  | .call name memory last _ _ args => " ".intercalate ([name, memory] ++ args.map (·.closed cells)) ++ last

-- A function of the program. One with accesses to elements has its text once for each combination
-- of their types.
structure Function where
  name : String
  memory : String
  index : String := ""
  params : List String
  arrays : List String := []
  types : List (List Cells) := []
  body : Stmt

def Function.call (f : Function) (args : List Exp) : Stmt := .call f.name f.memory f.index f.params f.body args

def Cells.text : Cells → String
  | .words => "Words"
  | .singles => "Singles"
  | .halves => "Halves"

def Function.text (f : Function) : String :=
  let head := " ".intercalate (["let", f.name, f.memory] ++ f.params) ++ f.index ++ " ="
  if f.arrays.isEmpty then head ++ "\n  " ++ f.body.text (fun _ => .words) "  " ++ "\n" else
    head ++ " match " ++ ",".intercalate f.arrays ++ " with\n" ++
    String.join (f.types.map fun types =>
      let named := f.arrays.zip types
      "  | " ++ ",".intercalate (named.map fun (x, c) => c.text ++ " " ++ x) ++ " ->\n    " ++
      f.body.text (fun x => (named.lookup x).getD .words) "    " ++ "\n") ++
    "  | _ -> invalid_arg \"" ++ f.name ++ "\"\n"

/-! ## The loops -/

def blockSize : Nat := 256

private def along (x by_ : String) : Exp := .plus (.var x) (.times (.var "j") (.var by_))
private def next (x : String) : Exp := .plus (.var x) (.var "j")
private def same : List (List Cells) := [[.words], [.singles]]

-- count elements of x, from `start` on, or zero for those past the limit.
def loadFun : Function where
  name := "load"
  memory := "s"
  params := ["x", "into", "start", "by", "limit", "count"]
  arrays := ["s", "x"]
  types := [[.words, .words], [.singles, .singles], [.singles, .halves]]
  body := .loop "j" (.var "count") <| .bind "k" (along "start" "by") <|
    .set false (next "into") (.cond (.less (.var "k") (.var "limit")) (.cell "x" (.var "k")) (.constant .zero))

def fillFun : Function where
  name := "fill"
  memory := "s"
  params := ["into", "bits", "count"]
  arrays := ["s"]
  types := same
  body := .loop "j" (.var "count") <| .set false (next "into") (.constant (.var "bits"))

def operationName : Arith → String
  | .add => "plus"
  | .sub => "minus"
  | .mul => "times"
  | .minimum => "minimum"
  | .maximum => "maximum"

-- With the elements from `start` on. If `by` is 0, all of them go into one number.
def operationFun (op : Arith) : Function where
  name := operationName op
  memory := "s"
  params := ["into", "by", "start", "count"]
  arrays := ["s"]
  types := same
  body := .loop "j" (.var "count") <| .bind "k" (along "into" "by") <|
    .set false (.var "k") (.arith op (.cell "s" (.var "k")) (.cell "s" (next "start")))

def roundFun : Function where
  name := "round"
  memory := "s"
  params := ["into", "count"]
  arrays := ["s"]
  types := same
  body := .loop "j" (.var "count") <| .set false (next "into") (.rounded (.cell "s" (next "into")))

def storeFun : Function where
  name := "store"
  memory := "s y"
  params := ["into", "start", "count"]
  arrays := ["s", "y"]
  types := [[.words, .words], [.singles, .singles], [.singles, .halves]]
  body := .loop "j" (.var "count") <| .set true (next "into") (.cell "s" (next "start"))

/-! ## A block of a formula -/

-- The elements of a source for one block. Most indices grow by the same number.
def pickFun : Function where
  name := "pick"
  memory := "s"
  index := " at"
  params := ["x", "limit", "i", "term", "di", "dt", "count", "into"]
  body :=
    .cond (.less (.var "count") (.int 2)) (straight (.int 0)) <|
    .step "by" [.var "i", .var "term", .var "di", .var "dt", .var "count"] <|
    .cond (.less (.var "by") (.int 0))
      (.loop "j" (.var "count") <|
        .index "start" [along "i" "di", along "term" "dt"] <|
        loadFun.call [.var "x", next "into", .var "start", .int 0, .var "limit", .int 1])
      (straight (.var "by"))
where straight (by_ : Exp) : Stmt :=
  .index "start" [.var "i", .var "term"] <|
  loadFun.call [.var "x", .var "into", .var "start", by_, .var "limit", .var "count"]

def blockParams : List String := ["i", "term", "di", "dt", "count", "into"]

private def area (into : Exp) : List Exp := [.var "i", .var "term", .var "di", .var "dt", .var "count", into]
private def above : Exp := .plus (.var "into") (.int blockSize)

def loadArm : Stmt := pickFun.call (.get (.var "sources") (.var "k") :: .most :: area (.var "into"))
def wordArm : Stmt := fillFun.call [.var "into", .var "bits", .var "count"]
def applyArm (op : Arith) : Stmt :=
  .seq (.block .left (area (.var "into"))) <| .seq (.block .right (area above)) <|
  (operationFun op).call [.var "into", .int 1, above, .var "count"]
def paddedArm : Stmt := pickFun.call (.get (.var "sources") (.int 0) :: .var "n" :: area (.var "into"))
def castArm : Precision → Stmt
  | .half => .seq (.block .left (area (.var "into"))) (roundFun.call [.var "into", .var "count"])
  | .full => .block .left (area (.var "into"))

-- The function `block`, which calls itself for the operands.
def Tree.run (sources : List (List α)) : Tree → List (Value α) → Run α
  | .load k e, args => loadArm.run sources (fun _ _ _ => none) (some e) (("k", .int k) :: blockParams.zip args)
  | .constant v, args => wordArm.run sources (fun _ _ _ => none) none (("bits", .word v) :: blockParams.zip args)
  | .binary op a b, args => (applyArm op).run sources (fun
      | .left => a.run sources
      | .right => b.run sources
      | .whole => fun _ _ => none) none (blockParams.zip args)
  | .padded e n, args => paddedArm.run sources (fun _ _ _ => none) (some e) (("n", .int n) :: blockParams.zip args)
  | .cast to a, args => (castArm to).run sources (fun
      | .left => a.run sources
      | _ => fun _ _ => none) none (blockParams.zip args)

def blockText : String :=
  let arm (pattern : String) (a : Stmt) := "  | " ++ pattern ++ " ->\n    " ++ a.text (fun _ => .words) "    " ++ "\n"
  " ".intercalate (["let rec block s sources"] ++ blockParams) ++ " = function\n" ++
  arm "Load (k,at)" loadArm ++
  arm "Word bits" wordArm ++
  arm "Apply (Plus,a,b)" (applyArm .add) ++
  arm "Apply (Minus,a,b)" (applyArm .sub) ++
  arm "Apply (Times,a,b)" (applyArm .mul) ++
  arm "Apply (Minimum,a,b)" (applyArm .minimum) ++
  arm "Apply (Maximum,a,b)" (applyArm .maximum) ++
  arm "Padded (at,n)" paddedArm ++
  arm "Half a" (castArm .half) ++
  arm "Full a" (castArm .full)

/-! ## A stage -/

private def blocks (x total : String) (body : Stmt) : Stmt :=
  .loop "b" (.quotient (.plus (.var total) (.int (blockSize - 1))) (.int blockSize)) <|
  .bind x (.times (.var "b") (.int blockSize)) <|
  .bind "count" (.cond (.less (.minus (.var total) (.var x)) (.int blockSize)) (.minus (.var total) (.var x)) (.int blockSize)) body

-- Blocks of elements.
def elementsFun : Function where
  name := "elements"
  memory := "s y sources formula"
  params := ["guard"]
  body := blocks "i" "guard" <|
    .seq (.block .whole [.var "i", .int 0, .int 1, .int 0, .var "count", .int 0]) <|
    storeFun.call [.var "i", .int 0, .var "count"]

-- One sum after the other, each with blocks of terms. Its total is the first number in s. It
-- begins with zero, and gets one more at the end.
def sumsFun : Function where
  name := "sums"
  memory := "s y sources formula"
  params := ["guard", "n"]
  body := .loop "i" (.var "guard") <|
    .seq (fillFun.call [.int 0, .zero, .int 1]) <|
    .seq (blocks "term" "n" <|
      .seq (.block .whole [.var "i", .var "term", .int 0, .int 1, .var "count", .int 1]) <|
      (operationFun .add).call [.int 0, .int 0, .int 1, .var "count"]) <|
    .seq (fillFun.call [.int 1, .zero, .int 1]) <|
    .seq ((operationFun .add).call [.int 0, .int 0, .int 1, .int 1]) <|
    storeFun.call [.var "i", .int 0, .int 1]

def Tree.depth : Tree → Nat
  | .load .. | .constant _ | .padded .. => 1
  | .binary _ a b => max a.depth (b.depth + 1)
  | .cast _ a => a.depth

-- The function `stage`. Both arrays are zero at the start. All elements have the type of the
-- operations, and an output of f16 rounds them when it stores them, see `Precision.stores`.
def stage (e : Element) (sources : List (List α)) (guard : Int) (terms : Option Int) (t : Tree) :
    Option (List α) :=
  if e ≠ Element.of α ∨ guard < 0 then none else
    let m : Cell α := ⟨List.replicate (blockSize * t.depth + 1) zero, List.replicate guard.toNat zero⟩
    let part : Part → List (Value α) → Run α := fun
      | .whole => t.run sources
      | _ => fun _ _ => none
    (match terms with
      | none => elementsFun.body.run sources part none [("guard", .int guard)] m
      | some n => sumsFun.body.run sources part none [("guard", .int guard), ("n", .int n)] m).map Cell.y

def program : String :=
  "(* Written by proof/Scone/Blocks.lean, which also proves what it computes. *)\n" ++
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
  placeFun.text ++ "\n" ++ textFun.text ++ "\n" ++
  "(* With `half` the output has f16 numbers. Only f32 stages have such an output. *)\n" ++
  "let code float half guard terms formula =\n" ++
  "  \"host \" ^ (if float then \"f\" else \"i\") ^ (if half then \"16 \" else \"32 \")\n" ++
  "  ^ string_of_int guard ^ \" \"\n" ++
  "  ^ (match terms with None -> \"\" | Some n -> \"sum \" ^ string_of_int n ^ \" \")\n" ++
  "  ^ text float false formula\n\n" ++
  "(* From the bits of an f32 number to those of the closest f16 number, and back. *)\n" ++
  "let[@inline] narrow word =\n  " ++ narrowBody.lines ++ "\n" ++
  "let[@inline] widen bits =\n  " ++ widenBody.lines ++ "\n\n" ++
  calculation ++ "\n" ++
  "(* The elements of a tensor. All f16 numbers are converted to f32 when they are read, and a\n" ++
  "   number is rounded when it is stored as f16. *)\n" ++
  "type words = (int32, Bigarray.int32_elt, Bigarray.c_layout) Bigarray.Array1.t\n" ++
  "type singles = (float, Bigarray.float32_elt, Bigarray.c_layout) Bigarray.Array1.t\n" ++
  "type halves = (int, Bigarray.int16_unsigned_elt, Bigarray.c_layout) Bigarray.Array1.t\n" ++
  "type elements = Words of words | Singles of singles | Halves of halves\n\n" ++
  "(* The numbers of a block from `into` on. `s` is the memory for blocks, and `y` the output. *)\n" ++
  loadFun.text ++ fillFun.text ++
  String.join ([Arith.add, .sub, .mul, .minimum, .maximum].map fun op => (operationFun op).text) ++
  roundFun.text ++ storeFun.text ++ "\n" ++
  indexFun.text ++ "\n" ++
  "(* How much the index grows from one element of the block to the next one. It is negative if this\n" ++
  "   is not the same for all of them. *)\n" ++
  stepFun.text (indexFun.call ++ " a") ++ "\n" ++
  pickFun.text ++ "\n" ++
  "(* Element j of a block is for thread i + j*di and term + j*dt. The right operand of an operation\n" ++
  "   is in the block above the left one. *)\n" ++
  blockText ++ "\n" ++
  elementsFun.text ++ "\n" ++ sumsFun.text ++ "\n" ++
  "let rec depth = function\n" ++
  "  | Load _ | Word _ | Padded _ -> 1\n" ++
  "  | Apply (_,a,b) -> max (depth a) (depth b + 1)\n" ++
  "  | Half a | Full a -> depth a\n\n" ++
  "let zeros kind zero n =\n" ++
  "  let a = Bigarray.(Array1.create kind C_layout n) in\n" ++
  "  Bigarray.Array1.fill a zero; a\n" ++
  "let numbers single n = if single then Singles (zeros Float32 0. n) else Words (zeros Int32 0l n)\n\n" ++
  "(* If the sources are `Singles` and not `Words`. A stage that only moves f32 numbers moves their\n" ++
  "   bits, which are then the same in every mode of the processor. *)\n" ++
  "let single float half terms = function\n" ++
  "  | Load _ | Word _ | Padded _ -> float && (half || terms <> None)\n" ++
  "  | Apply _ | Half _ | Full _ -> float\n\n" ++
  "let stage float half sources guard terms formula =\n" ++
  "  let single = single float half terms formula in\n" ++
  "  let s = numbers single (" ++ toString blockSize ++ " * depth formula + 1) in\n" ++
  "  let y = if half then Halves (zeros Int16_unsigned 0 guard) else numbers single guard in\n" ++
  "  (match terms with\n" ++
  "  | None -> elements s y sources formula guard\n" ++
  "  | Some n -> sums s y sources formula guard n);\n" ++
  "  y\n"

/-! ## Loops -/

omit [Arithmetic α] in
theorem native_of (x : Int) (h : x.natAbs < 2^62) : native (α := α) x = some (.int x) := if_pos h

omit [Arithmetic α] in
theorem native_add (a b : Nat) (h : a + b < 2^62) : native (α := α) ((a:Int) + b) = some (.int (a + b : Nat)) :=
  native_of _ (by omega)

omit [Arithmetic α] in
theorem native_mul (a b : Nat) (h : a * b < 2^62) : native (α := α) ((a:Int) * b) = some (.int (a * b : Nat)) := by
  rw [← Int.natCast_mul]; exact native_of _ (by omega)

omit [Arithmetic α] in
theorem put_of (xs : List α) (i : Nat) (v : α) (h : i < xs.length) : put xs i v = some (xs.set i v) := by
  simp [put, h]

theorem loop_ends {σ : Type} (P : Nat → σ → Prop) (F : σ → Nat → Option σ) (n : Nat) (x : σ) (start : P 0 x)
    (step : ∀ j < n, ∀ x, P j x → ∃ y, F x j = some y ∧ P (j+1) y) :
    ∃ y, (List.range n).foldlM F x = some y ∧ P n y := by
  induction n with
  | zero => exact ⟨x, rfl, start⟩
  | succ n ih =>
    obtain ⟨y, run, holds⟩ := ih fun j less => step j (by omega)
    obtain ⟨z, last, holds⟩ := step n (by omega) y holds
    exact ⟨z, by simp [List.range_succ, List.foldlM_append, run, last], holds⟩

-- ys is xs with new elements at count places from `into` on.
def Wrote (xs ys : List α) (into count : Nat) (g : Nat → α) : Prop :=
  ys.length = xs.length ∧ ∀ a, ys[a]? = if into ≤ a ∧ a < into + count then some (g (a - into)) else xs[a]?

omit [Arithmetic α] in
theorem Wrote.none (xs : List α) (into : Nat) (g : Nat → α) : Wrote xs xs into 0 g :=
  ⟨rfl, fun a => by rw [if_neg (by omega)]⟩

omit [Arithmetic α] in
theorem Wrote.next {xs ys zs : List α} {into j : Nat} {g : Nat → α} (h : Wrote xs ys into j g)
    (one : Wrote ys zs (into + j) 1 fun _ => g j) : Wrote xs zs into (j+1) g := by
  refine ⟨one.1.trans h.1, fun a => ?_⟩
  rw [one.2, h.2]
  by_cases at_ : a = into + j
  · subst at_
    rw [if_pos (by omega), if_pos (by omega), Nat.add_sub_cancel_left]
  · rw [if_neg (by omega)]
    by_cases old : into ≤ a ∧ a < into + j
    · rw [if_pos old, if_pos (by omega)]
    · rw [if_neg old, if_neg (by omega)]

omit [Arithmetic α] in
theorem Wrote.set (xs : List α) (i : Nat) (v : α) (h : i < xs.length) : Wrote xs (xs.set i v) i 1 fun _ => v := by
  refine ⟨by simp, fun a => ?_⟩
  rw [List.getElem?_set]
  by_cases same : i = a
  · subst same; simp [h]
  · rw [if_neg same, if_neg (by omega)]

omit [Arithmetic α] in
theorem Wrote.at {xs ys : List α} {into count : Nat} {g : Nat → α} (h : Wrote xs ys into count g) (j : Nat)
    (less : j < count) : ys[into + j]? = some (g j) := by
  rw [h.2, if_pos (by omega), Nat.add_sub_cancel_left]

omit [Arithmetic α] in
theorem Wrote.before {xs ys : List α} {into count : Nat} {g : Nat → α} (h : Wrote xs ys into count g) (a : Nat)
    (less : a < into) : ys[a]? = xs[a]? := by
  rw [h.2, if_neg (by omega)]

omit [Arithmetic α] in
theorem at_cast (xs : List α) (k : Nat) : Host.at_ xs k = xs[k]? := by simp [Host.at_]

-- Evaluates the statements of a function for given arguments.
local macro "evaluate" "[" ts:Lean.Parser.Tactic.simpLemma,* "]" : tactic =>
  `(tactic| simp only [Stmt.run, along, next, Exp.value, Exp.eval, Cell.env, List.lookup, List.zip_cons_cons, List.zip_nil_left,
    List.mapM_cons, List.mapM_nil, String.reduceBEq, Option.bind_eq_bind, Option.bind_some, Option.pure_def, at_cast,
    Bool.false_eq_true, if_false, if_true, $ts,*])

section
variable (sources : List (List α)) (part : Part → List (Value α) → Run α) (at_ : Option Place) (m : Cell α)

omit [Arithmetic α] in
theorem Cell.env_eq (sources : List (List α)) (env : Env α) :
    m.env sources env = ("s", .array m.s) :: ("y", .array m.y) :: ("sources", .arrays sources) :: env := rfl

theorem run_loop (x : String) (count : Exp) (a : Stmt) (env : Env α) (n : Nat) (P : Nat → Cell α → Prop)
    (amount : count.value (m.env sources env) = some (.int n)) (start : P 0 m)
    (step : ∀ j < n, ∀ z, P j z → ∃ z', a.run sources part at_ ((x, .int j) :: env) z = some z' ∧ P (j+1) z') :
    ∃ z, (Stmt.loop x count a).run sources part at_ env m = some z ∧ P n z := by
  obtain ⟨z, run, holds⟩ := loop_ends P (fun z j => a.run sources part at_ ((x, .int j) :: env) z) n m start step
  refine ⟨z, ?_, holds⟩
  simp only [Stmt.run, amount, Option.bind_eq_bind, Option.bind_some, Int.toNat_natCast]
  exact run

-- The same for a loop that stores one new element each time.
theorem run_writes (x : String) (count : Exp) (a : Stmt) (env : Env α) (n into : Nat) (g : Nat → α)
    (amount : count.value (m.env sources env) = some (.int n)) (room : into + n ≤ m.s.length)
    (step : ∀ j < n, ∀ s, Wrote m.s s into j g →
      a.run sources part at_ ((x, .int j) :: env) ⟨s, m.y⟩ = some ⟨s.set (into + j) (g j), m.y⟩) :
    ∃ s, (Stmt.loop x count a).run sources part at_ env m = some ⟨s, m.y⟩ ∧ Wrote m.s s into n g := by
  obtain ⟨⟨s, y⟩, run, same, wrote⟩ := run_loop sources part at_ m x count a env n
    (fun j z => z.y = m.y ∧ Wrote m.s z.s into j g) amount ⟨rfl, .none ..⟩ fun j less z ⟨same, wrote⟩ => by
      obtain ⟨s, y⟩ := z
      cases same
      exact ⟨_, step j less s wrote, rfl, wrote.next (.set _ _ _ (Nat.lt_of_lt_of_eq (by omega) wrote.1.symm))⟩
  cases same
  exact ⟨s, run, wrote⟩

-- Each element that is read exists, unless it is past the limit.
theorem load_run (xs : List α) (into start by_ limit count : Nat) (g : Nat → α)
    (room : into + count ≤ m.s.length) (short : m.s.length < 2^61) (small : ∀ j < count, start + j * by_ < 2^61)
    (read : ∀ j < count, (if start + j * by_ < limit then xs[start + j * by_]? else some zero) = some (g j)) :
    ∃ s, loadFun.body.run sources part at_
        (loadFun.params.zip [.array xs, .int into, .int start, .int by_, .int limit, .int count]) m = some ⟨s, m.y⟩ ∧
      Wrote m.s s into count g := by
  apply run_writes (amount := rfl) (room := room)
  intro j less s wrote
  have small := small j less
  have read := read j less
  have long := wrote.1
  evaluate [loadFun, native_mul j by_ (by omega), native_add start (j * by_) (by omega), native_add into j (by omega),
    Int.ofNat_lt, decide_eq_true_eq]
  by_cases live : start + j * by_ < limit
  · rw [if_pos live] at read ⊢
    simp only [read, Option.map_some, Option.bind_some, put_of s (into + j) _ (by omega)]
  · rw [if_neg live] at read ⊢
    rw [← Option.some.inj read]
    simp only [Option.bind_some, put_of s (into + j) _ (show into + j < s.length by omega)]; rfl

theorem fill_run (bits : Word) (into count : Nat) (room : into + count ≤ m.s.length) (short : m.s.length < 2^61) :
    ∃ s, fillFun.body.run sources part at_ (fillFun.params.zip [.int into, .word bits, .int count]) m = some ⟨s, m.y⟩ ∧
      Wrote m.s s into count fun _ => Arithmetic.word bits := by
  apply run_writes (amount := rfl) (room := room)
  intro j less s wrote
  have long := wrote.1
  evaluate [fillFun, native_add into j (by omega), put_of s (into + j) _ (show into + j < s.length by omega)]

theorem round_run (into count : Nat) (g : Nat → α) (room : into + count ≤ m.s.length) (short : m.s.length < 2^61)
    (held : ∀ j < count, m.s[into + j]? = some (g j)) :
    ∃ s, roundFun.body.run sources part at_ (roundFun.params.zip [.int into, .int count]) m = some ⟨s, m.y⟩ ∧
      Wrote m.s s into count fun j => Arithmetic.half (g j) := by
  apply run_writes (amount := rfl) (room := room)
  intro j less s wrote
  have long := wrote.1
  have same : s[into + j]? = some (g j) := by rw [wrote.2, if_neg (by omega), held j less]
  evaluate [roundFun, native_add into j (by omega), same, Option.map_some, put_of s (into + j) _ (show into + j < s.length by omega)]

theorem operation_run (op : Arith) (into start count : Nat) (g h : Nat → α) (apart : into + count ≤ start)
    (room : start + count ≤ m.s.length) (short : m.s.length < 2^61)
    (left : ∀ j < count, m.s[into + j]? = some (g j)) (right : ∀ j < count, m.s[start + j]? = some (h j)) :
    ∃ s, (operationFun op).body.run sources part at_
        ((operationFun op).params.zip [.int into, .int (1:Nat), .int start, .int count]) m = some ⟨s, m.y⟩ ∧
      Wrote m.s s into count fun j => op.apply (g j) (h j) := by
  apply run_writes (amount := rfl) (room := by omega)
  intro j less s wrote
  have long := wrote.1
  have a : s[into + j]? = some (g j) := by rw [wrote.2, if_neg (by omega), left j less]
  have b : s[start + j]? = some (h j) := by rw [wrote.2, if_neg (by omega), right j less]
  evaluate [operationFun, native_mul j 1 (by omega), Nat.mul_one, native_add into j (by omega), native_add start j (by omega), a, b, Option.map_some,
    put_of s (into + j) _ (show into + j < s.length by omega)]

-- With `by` = 0 the numbers go into one, which has T j after j of them.
theorem total_run (into start count : Nat) (h T : Nat → α) (apart : into < start)
    (room : start + count ≤ m.s.length) (short : m.s.length < 2^61) (first : m.s[into]? = some (T 0))
    (next_ : ∀ j < count, T (j+1) = Arith.add.apply (T j) (h j)) (right : ∀ j < count, m.s[start + j]? = some (h j)) :
    ∃ s, (operationFun .add).body.run sources part at_
        ((operationFun .add).params.zip [.int into, .int (0:Nat), .int start, .int count]) m = some ⟨s, m.y⟩ ∧
      Wrote m.s s into 1 fun _ => T count := by
  obtain ⟨⟨s, y⟩, run, same, wrote⟩ : ∃ z, (operationFun .add).body.run sources part at_
      ((operationFun .add).params.zip [.int into, .int (0:Nat), .int start, .int count]) m = some z ∧
      z.y = m.y ∧ Wrote m.s z.s into 1 fun _ => T count := by
    apply run_loop (P := fun j z => z.y = m.y ∧ Wrote m.s z.s into 1 fun _ => T j) (amount := rfl)
    · refine ⟨rfl, rfl, fun a => ?_⟩
      split
      · rw [show a = into by omega, first]
      · rfl
    · intro j less ⟨s, y⟩ ⟨same, wrote⟩
      cases same
      have long : s.length = m.s.length := wrote.1
      have a : s[into]? = some (T j) := wrote.at 0 (by omega)
      have b : s[start + j]? = some (h j) := by rw [wrote.2, if_neg (by omega), right j less]
      refine ⟨⟨s.set into (T (j+1)), m.y⟩, ?_, rfl, by simpa using long, fun a => ?_⟩
      · evaluate [operationFun, native_mul j 0 (by omega), Nat.mul_zero, native_add into 0 (by omega), native_add start j (by omega), Nat.add_zero, a, b, Option.map_some,
          put_of s into _ (show into < s.length by omega), next_ j less]
      · have one := (Wrote.set s into (T (j+1)) (by omega)).2 a
        rw [one, wrote.2]
        split <;> rfl
  cases same
  exact ⟨s, run, wrote⟩

theorem store_run (into start count : Nat) (g : Nat → α) (room : into + count ≤ m.y.length) (short : m.y.length < 2^61)
    (small : start + count < 2^61) (held : ∀ j < count, m.s[start + j]? = some (g j)) :
    ∃ y, storeFun.body.run sources part at_ (storeFun.params.zip [.int into, .int start, .int count]) m = some ⟨m.s, y⟩ ∧
      Wrote m.y y into count g := by
  obtain ⟨⟨s, y⟩, run, same, wrote⟩ : ∃ z, storeFun.body.run sources part at_
      (storeFun.params.zip [.int into, .int start, .int count]) m = some z ∧ z.s = m.s ∧ Wrote m.y z.y into count g := by
    apply run_loop (P := fun j z => z.s = m.s ∧ Wrote m.y z.y into j g) (amount := rfl)
    · exact ⟨rfl, .none ..⟩
    · intro j less ⟨s, y⟩ ⟨same, wrote⟩
      cases same
      have long : y.length = m.y.length := wrote.1
      refine ⟨⟨m.s, y.set (into + j) (g j)⟩, ?_, rfl, wrote.next (.set _ _ _ (show into + j < y.length by omega))⟩
      evaluate [storeFun, native_add into j (by omega), native_add start j (by omega), held j less, Option.map_some,
        put_of y (into + j) _ (show into + j < y.length by omega)]
  cases same
  exact ⟨y, run, wrote⟩

/-! ## Indices of a block -/

private theorem same_quotient (x n d : Nat) (h : x % n + d < n) : (x + d) / n = x / n := by
  conv => lhs; rw [← Nat.div_add_mod x n]
  rw [Nat.add_assoc, Nat.mul_add_div (by omega), Nat.div_eq_of_lt h, Nat.add_zero]

-- How the executor finds the elements of a source: n after each other, or one by one.
theorem step_sound (limit : Point) (i term di dt count : Nat) (many : 2 ≤ count) (few : count ≤ blockSize)
    (below : ∀ j < count, Point.Below ⟨i + j * di, term + j * dt⟩ limit) (e : Index) (fits : e.fits limit = true) :
    ∃ s : Int, stepOf (α := α) [.int i, .int term, .int di, .int dt, .int count] (place e) = some (.int s) ∧
      (s = -1 ∨ ∃ n : Nat, s = n ∧ ∀ j < count, e.eval ⟨i + j * di, term + j * dt⟩ = e.eval ⟨i, term⟩ + j * n) := by
  have few : count ≤ 256 := few
  have first : Point.Below ⟨i, term⟩ limit := by simpa using below 0 (by omega)
  have value : ∀ e : Index, e.fits limit = true →
      indexOf (α := α) [.int i, .int term, .int di, .int dt, .int count] (place e) = some (.int (e.eval ⟨i, term⟩)) := fun e fits =>
    index_sound limit ⟨i, term⟩ first e fits
  -- The last value is small, and so is the distance.
  have near : ∀ (e : Index) (n : Nat), e.fits limit = true →
      (∀ j < count, e.eval ⟨i + j * di, term + j * dt⟩ = e.eval ⟨i, term⟩ + j * n) → e.eval ⟨i, term⟩ + (count-1) * n < 2^32 ∧
      n ≤ (count-1) * n := fun e n fits grows => by
    have := e.eval_small limit _ (below (count-1) (by omega)) fits
    rw [grows (count-1) (by omega)] at this
    exact ⟨this, Nat.le_mul_of_pos_left _ (by omega)⟩
  induction e with
  | thread => exact ⟨di, rfl, .inr ⟨di, rfl, fun j _ => rfl⟩⟩
  | term => exact ⟨dt, rfl, .inr ⟨dt, rfl, fun j _ => rfl⟩⟩
  | number n =>
    refine ⟨0, ?_, .inr ⟨0, rfl, fun j _ => rfl⟩⟩
    show stepFun.number.eval none none none (("n", .int n) :: _) = _
    evaluate [stepFun, native_of 0 (by decide), Int.mul_zero, Int.natCast_zero]
  | plus a b ha hb =>
    simp only [Index.fits, Bool.and_eq_true] at fits
    obtain ⟨s, left, hs⟩ := ha fits.2.1
    obtain ⟨t, right, ht⟩ := hb fits.2.2
    have step : ∀ s t, stepFun.sum.eval (α := α) (some (.int s)) (some (.int t)) none
        (stepFun.params.zip [.int i, .int term, .int di, .int dt, .int count]) =
        if s < 0 then some (.int s) else if t < 0 then some (.int t) else native (s + t) := fun s t => by
      evaluate [stepFun, native_of 0 (by decide), Int.natCast_zero, decide_eq_true_eq]
    show ∃ s, stepFun.sum.eval (stepOf _ (place a)) (stepOf _ (place b)) none _ = some (.int s) ∧ _
    rw [left, right, step]
    rcases hs with rfl | ⟨n, rfl, hs⟩
    · exact ⟨-1, rfl, .inl rfl⟩
    rcases ht with rfl | ⟨k, rfl, ht⟩
    · exact ⟨-1, by rw [if_neg (by omega)]; rfl, .inl rfl⟩
    have := near a n fits.2.1 hs
    have := near b k fits.2.2 ht
    refine ⟨(n + k : Nat), by rw [if_neg (by omega), if_neg (by omega), native_add n k (by omega)], .inr ⟨n + k, rfl, fun j less => ?_⟩⟩
    simp only [Index.eval, hs j less, ht j less, Nat.mul_add]; omega
  | times a n ha =>
    have whole := fits
    simp only [Index.fits, Bool.and_eq_true] at fits
    obtain ⟨s, left, hs⟩ := ha fits.2.1
    have step : ∀ s x, stepFun.product.eval (α := α) (some (.int s)) none x
        (("n", .int n) :: stepFun.params.zip [.int i, .int term, .int di, .int dt, .int count]) =
        if s < 0 then some (.int s) else native (s * n) := fun s x => by
      evaluate [stepFun, native_of 0 (by decide), Int.natCast_zero, decide_eq_true_eq]
    show ∃ s, stepFun.product.eval (stepOf _ (place a)) none (indexOf _ (place a)) _ = some (.int s) ∧ _
    rw [left, step]
    rcases hs with rfl | ⟨k, rfl, hs⟩
    · exact ⟨-1, rfl, .inl rfl⟩
    have grows : ∀ j < count, (a.times n).eval ⟨i + j * di, term + j * dt⟩ = (a.times n).eval ⟨i, term⟩ + j * (k * n) := fun j less => by
      simp only [Index.eval, hs j less, Nat.add_mul, Nat.mul_assoc]
    have := near _ _ whole grows
    exact ⟨(k * n : Nat), by rw [if_neg (by omega), native_mul k n (by omega)], .inr ⟨k * n, rfl, grows⟩⟩
  | quotient a n ha =>
    have whole := fits
    simp only [Index.fits, Bool.and_eq_true, decide_eq_true_eq] at fits
    obtain ⟨s, left, hs⟩ := ha fits.2.1
    show ∃ s, stepFun.quotient.eval (stepOf _ (place a)) none (indexOf _ (place a)) _ = some (.int s) ∧ _
    rw [left, value a fits.2.1]
    rcases hs with rfl | ⟨k, rfl, hs⟩
    · refine ⟨-1, ?_, .inl rfl⟩
      evaluate [stepFun, stepFun.apart, native_of 0 (by decide), Int.natCast_zero, show ((-1 : Int) < 0) from by decide, decide_true]
    have small := near a k fits.2.1 hs
    have rest : a.eval ⟨i, term⟩ % n < n := Nat.mod_lt _ fits.2.2.1
    have order : (count - 1) * k = k * (count - 1) := Nat.mul_comm ..
    generalize hx : a.eval ⟨i, term⟩ = x at small rest
    have rem (u : Nat) (h : u < 2^32) : (if 0 ≤ (u:Int) ∧ 0 < (n:Int) then native (α := α) ((u:Int) % n) else none) = some (.int (u % n : Nat)) := by
      rw [if_pos (by omega), ← Int.natCast_emod, native_of _ (by rw [Int.natAbs_natCast]; exact Nat.lt_of_le_of_lt (Nat.mod_le u n) (by omega))]
    have quo : (if 0 ≤ (k:Int) ∧ 0 < (n:Int) then native (α := α) ((k:Int) / n) else none) = some (.int (k / n : Nat)) := by
      rw [if_pos (by omega), ← Int.natCast_ediv, native_of _ (by rw [Int.natAbs_natCast]; exact Nat.lt_of_le_of_lt (Nat.div_le_self k n) (by omega))]
    have before : native (α := α) ((count:Int) - (1:Nat)) = some (.int (count - 1 : Nat)) := by
      rw [show (count:Int) - (1:Nat) = (count - 1 : Nat) by omega]; exact native_of _ (by omega)
    evaluate [stepFun, stepFun.apart, native_of ((0:Nat):Int) (by decide), native_of ((1:Nat):Int) (by decide), native_of ((0:Nat)-(1:Nat):Int) (by decide),
      rem k (by omega), rem x (by omega), quo, before, native_mul k (count-1) (by omega),
      native_add (x % n) (k * (count-1)) (by omega), decide_eq_true_eq]
    rw [if_neg (by omega)]
    by_cases apart : k % n < 1
    · rw [if_pos (by omega)]
      obtain ⟨q, rfl⟩ : n ∣ k := Nat.dvd_of_mod_eq_zero (by omega)
      refine ⟨(n * q / n : Nat), rfl, .inr ⟨_, rfl, fun j less => ?_⟩⟩
      simp only [Index.eval, hs j less, hx, Nat.mul_left_comm j n q, Nat.add_mul_div_left _ _ fits.2.2.1, Nat.mul_div_cancel_left _ fits.2.2.1]
    rw [if_neg (by omega)]
    by_cases together : x % n + k * (count - 1) < n
    · rw [if_pos (by omega)]
      refine ⟨(0 : Nat), rfl, .inr ⟨0, rfl, fun j less => ?_⟩⟩
      simp only [Index.eval, hs j less, hx, Nat.mul_zero, Nat.add_zero]
      have near : j * k ≤ k * (count - 1) := by rw [Nat.mul_comm]; exact Nat.mul_le_mul_left _ (by omega)
      exact same_quotient x n _ (by omega)
    · rw [if_neg (by omega)]
      exact ⟨-1, rfl, .inl rfl⟩
  | remainder a n ha =>
    have whole := fits
    simp only [Index.fits, Bool.and_eq_true, decide_eq_true_eq] at fits
    obtain ⟨s, left, hs⟩ := ha fits.2.1
    show ∃ s, stepFun.remainder.eval (stepOf _ (place a)) none (indexOf _ (place a)) _ = some (.int s) ∧ _
    rw [left, value a fits.2.1]
    rcases hs with rfl | ⟨k, rfl, hs⟩
    · refine ⟨-1, ?_, .inl rfl⟩
      evaluate [stepFun, stepFun.apart, native_of 0 (by decide), Int.natCast_zero, show ((-1 : Int) < 0) from by decide, decide_true]
    have small := near a k fits.2.1 hs
    have rest : a.eval ⟨i, term⟩ % n < n := Nat.mod_lt _ fits.2.2.1
    have order : (count - 1) * k = k * (count - 1) := Nat.mul_comm ..
    generalize hx : a.eval ⟨i, term⟩ = x at small rest
    have rem (u : Nat) (h : u < 2^32) : (if 0 ≤ (u:Int) ∧ 0 < (n:Int) then native (α := α) ((u:Int) % n) else none) = some (.int (u % n : Nat)) := by
      rw [if_pos (by omega), ← Int.natCast_emod, native_of _ (by rw [Int.natAbs_natCast]; exact Nat.lt_of_le_of_lt (Nat.mod_le u n) (by omega))]
    have quo : (if 0 ≤ (k:Int) ∧ 0 < (n:Int) then native (α := α) ((k:Int) / n) else none) = some (.int (k / n : Nat)) := by
      rw [if_pos (by omega), ← Int.natCast_ediv, native_of _ (by rw [Int.natAbs_natCast]; exact Nat.lt_of_le_of_lt (Nat.div_le_self k n) (by omega))]
    have before : native (α := α) ((count:Int) - (1:Nat)) = some (.int (count - 1 : Nat)) := by
      rw [show (count:Int) - (1:Nat) = (count - 1 : Nat) by omega]; exact native_of _ (by omega)
    evaluate [stepFun, stepFun.apart, native_of ((0:Nat):Int) (by decide), native_of ((1:Nat):Int) (by decide), native_of ((0:Nat)-(1:Nat):Int) (by decide),
      rem k (by omega), rem x (by omega), quo, before, native_mul k (count-1) (by omega),
      native_add (x % n) (k * (count-1)) (by omega), decide_eq_true_eq]
    rw [if_neg (by omega)]
    by_cases apart : k % n < 1
    · rw [if_pos (by omega)]
      obtain ⟨q, rfl⟩ : n ∣ k := Nat.dvd_of_mod_eq_zero (by omega)
      refine ⟨(0 : Nat), rfl, .inr ⟨_, rfl, fun j less => ?_⟩⟩
      simp only [Index.eval, hs j less, hx, Nat.mul_left_comm j n q, Nat.add_mul_mod_self_left, Nat.mul_zero, Nat.add_zero]
    rw [if_neg (by omega)]
    by_cases together : x % n + k * (count - 1) < n
    · rw [if_pos (by omega)]
      refine ⟨k, rfl, .inr ⟨k, rfl, fun j less => ?_⟩⟩
      simp only [Index.eval, hs j less, hx]
      have near : j * k ≤ k * (count - 1) := by rw [Nat.mul_comm]; exact Nat.mul_le_mul_left _ (by omega)
      rw [Nat.add_mod, Nat.mod_eq_of_lt (show j * k < n by omega), Nat.mod_eq_of_lt (by omega)]
    · rw [if_neg (by omega)]
      exact ⟨-1, rfl, .inl rfl⟩

/-! ## A block of a formula -/

omit [Arithmetic α] in
private theorem most : native (α := α) (2^62 - 1) = some (.int (2^62 - 1 : Nat)) := native_of _ (by decide)

omit [Arithmetic α] in
private theorem only_s {x : Option (Cell α)} {y : List α} {W : List α → Prop} (h : ∃ z, x = some z ∧ z.y = y ∧ W z.s) :
    ∃ s, x = some ⟨s, y⟩ ∧ W s := by
  obtain ⟨⟨s, y⟩, run, rfl, holds⟩ := h
  exact ⟨s, run, holds⟩

-- The element at index e for each thread and term of the block, or zero past the limit.
theorem pick_run (xs : List α) (bound : Point) (i term di dt count into limit : Nat) (some_ : 0 < count) (few : count ≤ blockSize)
    (below : ∀ j < count, Point.Below ⟨i + j * di, term + j * dt⟩ bound) (near : ∀ j < count, i + j * di < 2^61 ∧ term + j * dt < 2^61)
    (e : Index) (fits : e.fits bound = true) (g : Nat → α)
    (room : into + count ≤ m.s.length) (short : m.s.length < 2^61)
    (read : ∀ j < count, (if e.eval ⟨i + j * di, term + j * dt⟩ < limit then xs[e.eval ⟨i + j * di, term + j * dt⟩]? else some zero) = some (g j)) :
    ∃ s, pickFun.body.run sources part (some (place e))
        (pickFun.params.zip [.array xs, .int limit, .int i, .int term, .int di, .int dt, .int count, .int into]) m = some ⟨s, m.y⟩ ∧
      Wrote m.s s into count g := by
  have few : count ≤ 256 := few
  have first : Point.Below ⟨i, term⟩ bound := by simpa using below 0 some_
  have value : indexOf (α := α) [.int i, .int term] (place e) = some (.int (e.eval ⟨i, term⟩)) :=
    index_sound bound ⟨i, term⟩ first e fits
  have small := fun j less => e.eval_small bound _ (below j less) fits
  have zero_ : native (α := α) ((0:Nat):Int) = some (.int (0:Nat)) := native_of _ (by decide)
  have one : native (α := α) ((1:Nat):Int) = some (.int (1:Nat)) := native_of _ (by decide)
  have two : native (α := α) ((2:Nat):Int) = some (.int (2:Nat)) := native_of _ (by decide)
  by_cases single : count < 2
  · evaluate [pickFun, pickFun.straight, Function.call, zero_, two, Int.ofNat_lt, single, decide_true, value]
    apply load_run sources part _ m xs into _ 0 limit count g room short
    · intro j less
      have := small 0 some_
      simp only [Nat.zero_mul, Nat.add_zero] at this
      omega
    · intro j less
      have := read j less
      rw [show j = 0 by omega] at this ⊢
      simpa using this
  obtain ⟨s, step, known⟩ := step_sound (α := α) bound i term di dt count (by omega) few below e fits
  rcases known with rfl | ⟨n, rfl, grows⟩
  · evaluate [pickFun, pickFun.straight, Function.call, zero_, one, two, Int.ofNat_lt, single, decide_false, step,
      show ((-1 : Int) < (0 : Nat)) from by decide, decide_true, Int.toNat_natCast]
    apply only_s
    apply loop_ends (P := fun j (z : Cell α) => z.y = m.y ∧ Wrote m.s z.s into j g)
    · exact ⟨rfl, .none ..⟩
    · intro j less ⟨s, y⟩ ⟨same, wrote⟩
      cases same
      have near := near j less
      have long : s.length = m.s.length := wrote.1
      have at_j : indexOf (α := α) [.int (i + j * di : Nat), .int (term + j * dt : Nat)] (place e) =
        some (.int (e.eval ⟨i + j * di, term + j * dt⟩)) := index_sound bound _ (below j less) e fits
      evaluate [native_mul j di (by omega), native_mul j dt (by omega), native_add i (j * di) (by omega), native_add term (j * dt) (by omega),
        native_add into j (by omega), at_j]
      obtain ⟨s', run, one⟩ := load_run sources part (some (place e)) ⟨s, m.y⟩ xs (into + j)
        (e.eval ⟨i + j * di, term + j * dt⟩) 0 limit 1 (fun _ => g j)
        (show into + j + 1 ≤ s.length by omega) (show s.length < 2^61 by omega) (fun k _ => by have := small j less; omega) fun k single => by
          simpa [show k = 0 by omega] using read j less
      exact ⟨⟨s', m.y⟩, run, rfl, wrote.next one⟩
  · evaluate [pickFun, pickFun.straight, Function.call, zero_, two, Int.ofNat_lt, single, decide_false, step, Nat.not_lt_zero, value]
    apply load_run sources part _ m xs into _ n limit count g room short
    · intro j less
      have := small j less
      rw [grows j less] at this
      omega
    · intro j less
      rw [← grows j less]
      exact read j less
end

variable (sources : List (List α))

-- What the memory has after a part of a formula: its numbers from `into` on. What is below stays.
def Holds (m : Cell α) (run : Option (Cell α)) (into count : Nat) (g : Nat → α) : Prop :=
  ∃ s, run = some ⟨s, m.y⟩ ∧ s.length = m.s.length ∧ (∀ a < into, s[a]? = m.s[a]?) ∧ ∀ j < count, s[into + j]? = some (g j)

omit [Arithmetic α] in
theorem Holds.of {m : Cell α} {run : Option (Cell α)} {into count : Nat} {g : Nat → α}
    (h : ∃ s, run = some ⟨s, m.y⟩ ∧ Wrote m.s s into count g) : Holds m run into count g := by
  obtain ⟨s, run, wrote⟩ := h
  exact ⟨s, run, wrote.1, wrote.before, wrote.at⟩

private theorem depth_some (f : Formula) : 1 ≤ f.depth := by
  induction f <;> simp only [Formula.depth] <;> omega

theorem block_run (bound : Point) (i term di dt count : Nat) (some_ : 0 < count) (few : count ≤ blockSize)
    (below : ∀ j < count, Point.Below ⟨i + j * di, term + j * dt⟩ bound) (near : ∀ j < count, i + j * di < 2^61 ∧ term + j * dt < 2^61)
    (types : List Precision) (named : sources.length = types.length) (f : Formula) (p : Precision) (typed : f.typed types p = true)
    (fits : f.fits bound = true) (inside : ∀ j < count, ∀ k a, f.reads ⟨i + j * di, term + j * dt⟩ k a → a < (sources[k]?.getD []).length)
    (m : Cell α) (into : Nat) (room : into + blockSize * f.depth ≤ m.s.length) (short : m.s.length < 2^61) :
    Holds m ((embed f).run sources [.int i, .int term, .int di, .int dt, .int count, .int into] m) into count
      fun j => f.eval sources ⟨i + j * di, term + j * dt⟩ := by
  have few' : count ≤ 256 := few
  have size : blockSize = 256 := rfl
  have zero_ : native (α := α) ((0:Nat):Int) = some (.int (0:Nat)) := native_of _ (by decide)
  have one : native (α := α) ((1:Nat):Int) = some (.int (1:Nat)) := native_of _ (by decide)
  have step : native (α := α) ((blockSize:Nat):Int) = some (.int (blockSize:Nat)) := native_of _ (by decide)
  induction f generalizing p m into with
  | load k e =>
    have room : into + 256 * 1 ≤ m.s.length := room
    obtain ⟨xs, source⟩ : ∃ xs, sources[k]? = some xs := by
      have : k < types.length := by
        simp only [Formula.typed, beq_iff_eq] at typed
        exact (List.getElem?_eq_some_iff.mp typed).1
      exact ⟨sources[k], List.getElem?_eq_getElem (by omega)⟩
    apply Holds.of
    show ∃ s, loadArm.run sources _ (some (place e)) (("k", .int k) :: blockParams.zip _) m = _ ∧ _
    evaluate [loadArm, blockParams, area, Function.call, most, source, Option.map_some]
    apply pick_run sources _ m xs bound i term di dt count into _ some_ few below near e fits _ (by omega) short
    intro j less
    have small := e.eval_small bound _ (below j less) fits
    have inside := inside j less k _ ⟨rfl, rfl⟩
    rw [source, Option.getD_some] at inside
    rw [if_pos (by omega), List.getElem?_eq_getElem inside]
    simp [Formula.eval, Formula.evalAt, fetchFrom, readZero, source, List.getElem?_eq_getElem inside]
  | constant v =>
    have room : into + 256 * 1 ≤ m.s.length := room
    apply Holds.of
    show ∃ s, wordArm.run sources _ none (("bits", .word v) :: blockParams.zip _) m = _ ∧ _
    evaluate [wordArm, blockParams, Function.call]
    exact fill_run sources _ _ m v into count (by omega) short
  | padded e n =>
    have room : into + 256 * 1 ≤ m.s.length := room
    simp only [Formula.fits, Bool.and_eq_true] at fits
    obtain ⟨xs, source⟩ : ∃ xs, sources[0]? = some xs := by
      have : 0 < types.length := by
        simp only [Formula.typed, Bool.and_eq_true, beq_iff_eq] at typed
        exact (List.getElem?_eq_some_iff.mp typed.2).1
      exact ⟨sources[0], List.getElem?_eq_getElem (by omega)⟩
    apply Holds.of
    show ∃ s, paddedArm.run sources _ (some (place e)) (("n", .int n) :: blockParams.zip _) m = _ ∧ _
    evaluate [paddedArm, blockParams, area, Function.call, zero_, source, Option.map_some]
    apply pick_run sources _ m xs bound i term di dt count into _ some_ few below near e fits.1 _ (by omega) short
    intro j less
    have inside := inside j less 0 (e.eval ⟨i + j * di, term + j * dt⟩)
    simp only [Formula.reads, true_and, source, Option.getD_some] at inside
    simp only [Formula.eval, Formula.evalAt, fetchFrom, readZero, source, Option.getD_some]
    split
    · rename_i live
      rw [List.getElem?_eq_getElem (inside live)]; rfl
    · rfl
  | binary op a b ha hb =>
    simp only [Formula.fits, Formula.typed, Bool.and_eq_true] at fits typed
    have depth : blockSize * (Formula.binary op a b).depth = max (256 * a.depth) (256 * b.depth + 256) := by
      simp only [Formula.depth, size]; omega
    rw [depth] at room
    have some_ := depth_some b
    obtain ⟨s₁, run₁, long₁, low₁, held₁⟩ := ha .full typed.2.1 fits.1 (fun j less k x h => inside j less k x (.inl h)) m into (by rw [size]; omega) short
    obtain ⟨s₂, run₂, long₂, low₂, held₂⟩ := hb .full typed.2.2 fits.2 (fun j less k x h => inside j less k x (.inr h)) ⟨s₁, m.y⟩ (into + blockSize)
      (by simp only [long₁, size]; omega) (by simpa only [long₁] using short)
    simp only at long₂ low₂
    obtain ⟨s₃, run₃, wrote⟩ := operation_run sources (fun
      | .left => (embed a).run sources
      | .right => (embed b).run sources
      | .whole => fun _ _ => none) none ⟨s₂, m.y⟩ op into (into + blockSize) count
      (fun j => a.eval sources ⟨i + j * di, term + j * dt⟩) (fun j => b.eval sources ⟨i + j * di, term + j * dt⟩) (by omega)
      (by simp only [long₂, long₁]; omega) (by simpa only [long₂, long₁] using short)
      (fun j less => by rw [low₂ _ (by omega)]; exact held₁ j less) held₂
    refine ⟨s₃, ?_, by rw [wrote.1]; simp only [long₂, long₁], fun x less => by rw [wrote.before x less, low₂ x (by omega), low₁ x less], wrote.at⟩
    show (applyArm op).run sources _ none (blockParams.zip _) m = _
    evaluate [applyArm, blockParams, area, above, Function.call, step, one, native_add into blockSize (by omega), run₁, run₂]
    exact run₃
  | cast to a ha =>
    simp only [Formula.typed, Bool.and_eq_true] at typed
    obtain ⟨s₁, run₁, long₁, low₁, held₁⟩ := ha _ typed.2 fits inside m into room short
    cases to with
    | full =>
      refine ⟨s₁, ?_, long₁, low₁, held₁⟩
      show (castArm .full).run sources _ none (blockParams.zip _) m = _
      evaluate [castArm, blockParams, area, run₁]
    | half =>
      have some_ := depth_some a
      have room : into + 256 * a.depth ≤ m.s.length := room
      obtain ⟨s₂, run₂, wrote⟩ := round_run sources (fun
        | .left => (embed a).run sources
        | _ => fun _ _ => none) none ⟨s₁, m.y⟩ into count _ (by simp only [long₁]; omega) (by simpa only [long₁] using short) held₁
      refine ⟨s₂, ?_, by rw [wrote.1]; exact long₁, fun x less => by rw [wrote.before x less, low₁ x less], wrote.at⟩
      show (castArm .half).run sources _ none (blockParams.zip _) m = _
      evaluate [castArm, blockParams, area, Function.call, run₁]
      exact run₂

/-! ## A stage -/

-- A loop over blocks, if each of them goes from P a to P (a + count).
theorem blocks_run (part : Part → List (Value α) → Run α) (x total : String) (body : Stmt) (env : Env α) (n : Nat) (small : n < 2^61)
    (P : Nat → Cell α → Prop) (m : Cell α) (amount : (m.env sources env).lookup total = some (.int n))
    (amount' : ∀ (z : Cell α) b v, (z.env sources ((x, v) :: ("b", b) :: env)).lookup total = some (.int n))
    (value : ∀ (z : Cell α) b v, (z.env sources ((x, v) :: ("b", b) :: env)).lookup x = some v) (start : P 0 m)
    (step : ∀ a count, 0 < count → count ≤ blockSize → a + count ≤ n → ∀ b z, P a z →
      ∃ z', body.run sources part none (("count", .int count) :: (x, .int a) :: ("b", b) :: env) z = some z' ∧ P (a + count) z') :
    ∃ z, (blocks x total body).run sources part none env m = some z ∧ P n z := by
  have size : blockSize = 256 := rfl
  have number (k : Nat) (h : k < 2^61) : native (α := α) ((k:Nat):Int) = some (.int (k:Nat)) := native_of _ (by omega)
  have quotient (u : Nat) (h : u < 2^62) : (if 0 ≤ (u:Int) ∧ 0 < ((blockSize : Nat) : Int) then native (α := α) ((u:Int) / (blockSize : Nat)) else none) =
      some (.int (u / blockSize : Nat)) := by
    rw [if_pos (by omega), ← Int.natCast_ediv, native_of _ (by rw [Int.natAbs_natCast]; exact Nat.lt_of_le_of_lt (Nat.div_le_self ..) h)]
  have all : min ((n + (blockSize-1)) / blockSize * blockSize) n = n := by rw [size]; omega
  rw [← all]
  apply run_loop sources part none m "b" _ _ env ((n + (blockSize-1)) / blockSize) (fun b z => P (min (b * blockSize) n) z)
  · simp only [Exp.value, Exp.eval, amount, number (blockSize-1) (by decide), number blockSize (by decide), native_add n (blockSize-1) (by rw [size]; omega),
      quotient _ (show n + (blockSize-1) < 2^62 by rw [size]; omega), Option.bind_eq_bind, Option.bind_some]
  · simpa using start
  · intro b less z holds
    rw [size] at less holds
    have before : b * 256 < n := by omega
    rw [Nat.min_eq_left (by omega)] at holds
    obtain ⟨z', run, next⟩ := step (b * 256) (min (n - b * 256) 256) (by omega) (by rw [size]; omega) (by omega) (.int b) z holds
    refine ⟨z', ?_, by rw [size, show min ((b+1) * 256) n = b * 256 + min (n - b * 256) 256 by omega]; exact next⟩
    have b_ : (z.env sources (("b", .int b) :: env)).lookup "b" = some (.int b) := rfl
    have rest : native (α := α) ((n:Int) - (b * 256 : Nat)) = some (.int (n - b * 256 : Nat)) := by
      rw [show (n:Int) - (b * 256 : Nat) = (n - b * 256 : Nat) by omega]; exact number _ (by omega)
    simp only [Stmt.run, Exp.value, Exp.eval, b_, size, number 256 (by decide), native_mul b 256 (by omega), amount', value, rest,
      Option.bind_eq_bind, Option.bind_some, Option.pure_def, Int.ofNat_lt, decide_eq_true_eq]
    by_cases last : n - b * 256 < 256
    · rw [if_pos last]
      rw [Nat.min_eq_left (by omega)] at run
      exact run
    · rw [if_neg last]
      rw [Nat.min_eq_right (by omega)] at run
      exact run

theorem fold_next (n : Nat) (h : Nat → α) : fold (n+1) h = Arith.add.apply (fold n h) (h n) := by
  simp [fold, List.range_succ]

omit [Arithmetic α] in
private theorem stored {xs ys : List α} {i count : Nat} {g : Nat → α} (wrote : Wrote xs ys i count g) (value : Nat → α)
    (before : ∀ a < i, xs[a]? = some (value a)) (new : ∀ j < count, g j = value (i + j)) : ∀ a < i + count, ys[a]? = some (value a) := by
  intro a less
  by_cases old : a < i
  · rw [wrote.before a old, before a old]
  · have := wrote.at (a - i) (by omega)
    rwa [new _ (by omega), show i + (a - i) = a by omega] at this

theorem elements_run (part : Part → List (Value α) → Run α) (guard L : Nat) (value : Nat → α)
    (short : guard < 2^32) (m : Cell α) (long : m.s.length = L) (output : m.y.length = guard)
    (whole : ∀ a count, 0 < count → count ≤ blockSize → a + count ≤ guard → ∀ z : Cell α, z.s.length = L →
      Holds z (part .whole [.int a, .int (0:Nat), .int (1:Nat), .int (0:Nat), .int count, .int (0:Nat)] z) 0 count fun j => value (a + j)) :
    ∃ z, elementsFun.body.run sources part none [("guard", .int guard)] m = some z ∧ z.y.length = guard ∧
      ∀ a < guard, z.y[a]? = some (value a) := by
  have size : blockSize = 256 := rfl
  have zero_ : native (α := α) ((0:Nat):Int) = some (.int (0:Nat)) := native_of _ (by decide)
  have one : native (α := α) ((1:Nat):Int) = some (.int (1:Nat)) := native_of _ (by decide)
  obtain ⟨z, run, _, result⟩ := blocks_run sources part "i" "guard" [("guard", .int guard)] guard (by omega)
    (fun a (z : Cell α) => z.s.length = L ∧ z.y.length = guard ∧ ∀ i < a, z.y[i]? = some (value i)) m rfl (fun _ _ _ => rfl) (fun _ _ _ => rfl)
    ⟨long, output, fun _ h => absurd h (Nat.not_lt_zero _)⟩ (body :=
      .seq (.block .whole [.var "i", .int 0, .int 1, .int 0, .var "count", .int 0]) (storeFun.call [.var "i", .int 0, .var "count"]))
    fun a count some_ few fits b z ⟨long, output, before⟩ => by
      obtain ⟨s, run, long', _, held⟩ := whole a count some_ few fits z long
      obtain ⟨y, last, wrote⟩ := store_run sources part none ⟨s, z.y⟩ a 0 count (fun j => value (a + j)) (by simp only [output]; exact fits)
        (by simp only [output]; omega) (by omega) held
      refine ⟨⟨s, y⟩, ?_, long'.trans long, wrote.1.trans output, stored wrote value before fun _ _ => rfl⟩
      evaluate [Function.call, zero_, one, run]
      exact last
  exact ⟨z, run, result⟩

theorem sums_run (part : Part → List (Value α) → Run α) (guard n L : Nat) (term : Nat → Nat → α) (deep : blockSize + 1 ≤ L) (small : L < 2^61)
    (short : guard < 2^32) (few : n < 2^32) (m : Cell α) (long : m.s.length = L) (output : m.y.length = guard)
    (whole : ∀ i < guard, ∀ a count, 0 < count → count ≤ blockSize → a + count ≤ n → ∀ z : Cell α, z.s.length = L →
      Holds z (part .whole [.int i, .int a, .int (0:Nat), .int (1:Nat), .int count, .int (1:Nat)] z) 1 count fun j => term i (a + j)) :
    ∃ z, sumsFun.body.run sources part none [("guard", .int guard), ("n", .int n)] m = some z ∧ z.y.length = guard ∧
      ∀ i < guard, z.y[i]? = some (Arith.add.apply (fold n (term i)) zero) := by
  have size : blockSize = 256 := rfl
  have zero_ : native (α := α) ((0:Nat):Int) = some (.int (0:Nat)) := native_of _ (by decide)
  have one : native (α := α) ((1:Nat):Int) = some (.int (1:Nat)) := native_of _ (by decide)
  obtain ⟨z, run, _, result⟩ : ∃ z, sumsFun.body.run sources part none [("guard", .int guard), ("n", .int n)] m = some z ∧
      z.s.length = L ∧ z.y.length = guard ∧ ∀ i < guard, z.y[i]? = some (Arith.add.apply (fold n (term i)) zero) := by
    apply run_loop (P := fun i z => z.s.length = L ∧ z.y.length = guard ∧ ∀ a < i, z.y[a]? = some (Arith.add.apply (fold n (term a)) zero))
      (amount := rfl)
    · exact ⟨long, output, fun _ h => absurd h (Nat.not_lt_zero _)⟩
    · intro i less z ⟨long, output, before⟩
      obtain ⟨s₁, run₁, wrote₁⟩ := fill_run sources part none z 0 0 1 (by omega) (by omega)
      obtain ⟨⟨s₂, y₂⟩, run₂, same, long₂, total⟩ := blocks_run sources part "term" "n" [("i", .int i), ("guard", .int guard), ("n", .int n)] n (by omega)
        (fun a (x : Cell α) => x.y = z.y ∧ x.s.length = L ∧ x.s[0]? = some (fold a (term i))) ⟨s₁, z.y⟩ rfl (fun _ _ _ => rfl) (fun _ _ _ => rfl)
        ⟨rfl, wrote₁.1.trans long, wrote₁.at 0 (by omega)⟩ (body :=
          .seq (.block .whole [.var "i", .var "term", .int 0, .int 1, .var "count", .int 1]) ((operationFun .add).call [.int 0, .int 0, .int 1, .var "count"]))
        fun a count some_ few fits b x ⟨same, long, first⟩ => by
          obtain ⟨s, run, long', low, held⟩ := whole i less a count some_ few fits x long
          obtain ⟨s', last, wrote⟩ := total_run sources part none ⟨s, x.y⟩ 0 1 count (fun j => term i (a + j)) (fun j => fold (a + j) (term i)) (by omega)
            (by simp only [long', long]; omega) (by simp only [long', long]; omega) (by rw [low 0 (by omega), first]; rfl)
            (fun j _ => fold_next _ _) held
          refine ⟨⟨s', x.y⟩, ?_, same, by rw [wrote.1]; exact long'.trans long, wrote.at 0 (by omega)⟩
          evaluate [Function.call, zero_, one, run]
          exact last
      cases same
      simp only at long₂ total
      obtain ⟨s₃, run₃, wrote₃⟩ := fill_run sources part none ⟨s₂, z.y⟩ 0 1 1 (by simp only [long₂]; omega) (by simp only [long₂]; omega)
      obtain ⟨s₄, run₄, wrote₄⟩ := total_run sources part none ⟨s₃, z.y⟩ 0 1 1 (fun _ => zero)
        (fun j => if j = 0 then fold n (term i) else Arith.add.apply (fold n (term i)) zero) (by omega)
        (by simp only [wrote₃.1, long₂]; omega) (by simp only [wrote₃.1, long₂]; omega) (by rw [wrote₃.before 0 (by omega)]; simpa using total)
        (fun j single => by simp [show j = 0 by omega]) (fun j single => wrote₃.at j single)
      obtain ⟨y, run₅, wrote₅⟩ := store_run sources part none ⟨s₄, z.y⟩ i 0 1 (fun _ => Arith.add.apply (fold n (term i)) zero)
        (by simp only [output]; omega) (by simp only [output]; omega) (by omega) (fun j single => by
          have := wrote₄.at 0 (by omega)
          rw [show 0 + j = 0 + 0 by omega]; simpa using this)
      refine ⟨⟨s₄, y⟩, ?_, by rw [wrote₄.1, wrote₃.1]; exact long₂, wrote₅.1.trans output,
        stored wrote₅ (fun i => Arith.add.apply (fold n (term i)) zero) before fun j single => by rw [show i + j = i by omega]⟩
      simp only [Function.call] at run₂
      evaluate [Function.call, zero_, one, run₁, run₂, run₃, run₄]
      exact run₅
  exact ⟨z, run, result⟩

private theorem depth_eq (f : Formula) : (embed f).depth = f.depth := by
  induction f <;> simp_all [embed, Tree.depth, Formula.depth]

-- The executor computes the output of the stage whose text was accepted. It rounds sums where it
-- stores them as f16 numbers.
theorem stage_sound (s : Stage) (host : s.step.gpu = false) (bounded : s.Bounded)
    (sources : List (List α)) (named : sources.length = s.types.length) (enough : ∀ k, s.limit k ≤ (sources[k]?.getD []).length)
    (e : Element) (out : Precision) (guard : Int) (terms : Option Int) (t : Tree)
    (text : code e out guard terms t = some (emit (Element.of α) s)) :
    stage e sources guard terms t = some (s.exacts sources) := by
  obtain ⟨rfl, rfl, rfl, rfl, rfl⟩ := code_unique _ s host e out guard terms t text
  have size : blockSize = 256 := rfl
  have zero_ : native (α := α) ((0:Nat):Int) = some (.int (0:Nat)) := native_of _ (by decide)
  have one : native (α := α) ((1:Nat):Int) = some (.int (1:Nat)) := native_of _ (by decide)
  have valid : ¬(Element.of α ≠ Element.of α ∨ (s.step.guard : Int) < 0) := by simp
  have short : s.step.guard < 2^32 := by
    have divided := bounded.divided
    have indexed := bounded.indexed
    simp only [Step.Divided, host, width, Bool.false_eq_true, if_false, false_and, if_false_right] at divided indexed
    omega
  have deep : s.formula.depth < 2^32 := bounded.sized.2.2.2.2
  have some_ := depth_some s.formula
  have inside : ∀ p : Point, p.Below s.step.limit → ∀ k a, s.formula.reads p k a → a < (sources[k]?.getD []).length := fun p below k a reads =>
    Nat.lt_of_lt_of_le (bounded.inside p k a below reads) (enough k)
  have block := block_run sources s.step.limit (types := s.types) (named := named) (f := s.formula) (p := s.inner) (typed := bounded.typed) (fits := bounded.sized.1)
  have length : ∀ y : List α, y.length = s.step.guard → (∀ i < s.step.guard, y[i]? = some (s.exact (fetchFrom sources) i)) → y = s.exacts sources := by
    intro y long all
    apply List.ext_getElem (by simp [Stage.exacts, long])
    intro i h _
    have := all i (by omega)
    rw [List.getElem?_eq_getElem h] at this
    simpa [Stage.exacts] using Option.some.inj this
  rw [stage, if_neg valid]
  simp only [depth_eq, Int.toNat_natCast]
  cases terms : s.step.terms with
  | none =>
    obtain ⟨z, run, long, all⟩ := elements_run sources (fun | .whole => (embed s.formula).run sources | _ => fun _ _ => none) s.step.guard
      (blockSize * s.formula.depth + 1) (fun i => s.exact (fetchFrom sources) i) short ⟨List.replicate (blockSize * s.formula.depth + 1) zero, List.replicate s.step.guard zero⟩
      (by simp) (by simp) fun a count some_ few fits z long => by
        have at_ (j : Nat) : (⟨a + j * 1, 0 + j * 0⟩ : Point) = ⟨a + j, 0⟩ := by simp
        have holds := block a 0 1 0 count some_ few (fun j less => by rw [at_]; exact (s.step.below (a + j) (by omega)).1 terms)
          (fun j less => by omega) (fun j less => inside _ (by rw [at_]; exact (s.step.below (a + j) (by omega)).1 terms)) z 0
          (by rw [long]; omega) (by rw [long, size]; omega)
        simp only [at_] at holds
        simpa only [Stage.exact, terms] using holds
    exact (congrArg (Option.map Cell.y) run).trans (congrArg some (length z.y long all))
  | some n =>
    have few : n < 2^31 := by simpa [terms] using bounded.sized.2.1
    obtain ⟨z, run, long, all⟩ := sums_run sources (fun | .whole => (embed s.formula).run sources | _ => fun _ _ => none) s.step.guard n
      (blockSize * s.formula.depth + 1) (fun i k => s.formula.eval sources ⟨i, k⟩) (by rw [size]; omega) (by rw [size]; omega) short (by omega)
      ⟨List.replicate (blockSize * s.formula.depth + 1) zero, List.replicate s.step.guard zero⟩
      (by simp) (by simp) fun i less a count some_ few fits z long => by
        have at_ (j : Nat) : (⟨i + j * 0, a + j * 1⟩ : Point) = ⟨i, a + j⟩ := by simp
        have holds := block i a 0 1 count some_ few (fun j less' => by rw [at_]; exact (s.step.below i less).2 n terms (a + j) (by omega))
          (fun j less => by omega) (fun j less' => inside _ (by rw [at_]; exact (s.step.below i less).2 n terms (a + j) (by omega))) z 1
          (by rw [long]; omega) (by rw [long, size]; omega)
        simpa only [at_] using holds
    exact (congrArg (Option.map Cell.y) run).trans (congrArg some (length z.y long fun i less => by
      rw [all i less]; simp only [Stage.exact, terms]; rfl))

-- For all bits of the sources, also for every form of a NaN, the executor computes the bits of
-- the numbers that the stage means.
theorem bits_sound (s : Stage) (host : s.step.gpu = false) (bounded : s.Bounded)
    (sources : List (List (Number t))) (named : sources.length = s.types.length) (enough : ∀ k, s.limit k ≤ (sources[k]?.getD []).length)
    (e : Element) (out : Precision) (guard : Int) (terms : Option Int) (tree : Tree)
    (text : code e out guard terms tree = some (emit t s)) :
    (stage e sources guard terms tree).map (·.map number) = some (s.exacts (sources.map (·.map number))) := by
  rw [stage_sound s host bounded sources named enough e out guard terms tree (by rw [number_element]; exact text),
    Option.map_some, number_exacts]

/-! ## Lengths

They stay as they are for every tree, also for one without a proof. -/

def Cell.Like (m z : Cell α) : Prop := z.s.length = m.s.length ∧ z.y.length = m.y.length

omit [Arithmetic α] in
private theorem put_length (xs ys : List α) (i : Int) (v : α) (h : put xs i v = some ys) : ys.length = xs.length := by
  unfold put at h
  split at h
  · cases h; simp
  · contradiction

omit [Arithmetic α] in
private theorem folds (F : Cell α → Nat → Option (Cell α)) (keeps : ∀ m j z, F m j = some z → m.Like z) (js : List Nat) (m z : Cell α)
    (h : js.foldlM F m = some z) : m.Like z := by
  induction js generalizing m with
  | nil => cases h; exact ⟨rfl, rfl⟩
  | cons j js ih =>
    rw [List.foldlM_cons] at h
    obtain ⟨x, first, rest⟩ := Option.bind_eq_some_iff.mp h
    exact ⟨(ih x rest).1.trans (keeps m j x first).1, (ih x rest).2.trans (keeps m j x first).2⟩

theorem Stmt.run_like (part : Part → List (Value α) → Run α) (at_ : Option Place) (keeps : ∀ p args m z, part p args m = some z → m.Like z)
    (a : Stmt) (env : Env α) (m z : Cell α) (h : a.run sources part at_ env m = some z) : m.Like z := by
  induction a generalizing env m z with
  | set output i v =>
    simp only [Stmt.run, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
    obtain ⟨_, _, h⟩ := h
    split at h
    · obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
      split at h
      · split at h
        · obtain ⟨y, stored, h⟩ := Option.bind_eq_some_iff.mp h
          cases h; exact ⟨rfl, put_length _ _ _ _ stored⟩
        · obtain ⟨s, stored, h⟩ := Option.bind_eq_some_iff.mp h
          cases h; exact ⟨put_length _ _ _ _ stored, rfl⟩
      · contradiction
    · contradiction
  | seq a b ha hb =>
    obtain ⟨x, first, rest⟩ := Option.bind_eq_some_iff.mp h
    exact ⟨(hb env x z rest).1.trans (ha env m x first).1, (hb env x z rest).2.trans (ha env m x first).2⟩
  | bind x e a ha =>
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    exact ha _ _ _ h
  | index x args a ha =>
    simp only [Stmt.run, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
    obtain ⟨_, _, _, _, _, _, h⟩ := h
    exact ha _ _ _ h
  | step x args a ha =>
    simp only [Stmt.run, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
    obtain ⟨_, _, _, _, _, _, h⟩ := h
    exact ha _ _ _ h
  | cond c a b ha hb =>
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    split at h
    · split at h
      · exact ha _ _ _ h
      · exact hb _ _ _ h
    · contradiction
  | loop x count a ha =>
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    split at h
    · exact folds _ (fun m j z h => ha _ m z h) _ m z h
    · contradiction
  | block p args =>
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    exact keeps _ _ _ _ h
  | call name memory index params body args ha =>
    obtain ⟨_, _, h⟩ := Option.bind_eq_some_iff.mp h
    exact ha _ _ _ h

private theorem tree_like (t : Tree) (args : List (Value α)) (m z : Cell α) (h : t.run sources args m = some z) : m.Like z := by
  induction t generalizing args m z with
  | load k e => exact Stmt.run_like sources _ _ (fun _ _ _ _ h => by contradiction) _ _ m z h
  | constant v => exact Stmt.run_like sources _ _ (fun _ _ _ _ h => by contradiction) _ _ m z h
  | padded e n => exact Stmt.run_like sources _ _ (fun _ _ _ _ h => by contradiction) _ _ m z h
  | binary op a b ha hb =>
    refine Stmt.run_like sources _ _ (fun p args m z h => ?_) _ _ m z h
    cases p with
    | left => exact ha _ _ _ h
    | right => exact hb _ _ _ h
    | whole => contradiction
  | cast to a ha =>
    refine Stmt.run_like sources _ _ (fun p args m z h => ?_) _ _ m z h
    cases p with
    | left => exact ha _ _ _ h
    | right | whole => contradiction

theorem stage_length (e : Element) (guard : Int) (terms : Option Int) (t : Tree) (xs : List α)
    (h : stage e sources guard terms t = some xs) : xs.length = guard.toNat := by
  unfold stage at h
  split at h
  · contradiction
  obtain ⟨z, run, rfl⟩ := Option.map_eq_some_iff.mp h
  have keeps : ∀ (p : Part) args (m z : Cell α), (match (motive := Part → List (Value α) → Run α) p with
      | .whole => t.run sources
      | _ => fun _ _ => none) args m = some z → m.Like z := fun p args m z h => by
    cases p with
    | whole => exact tree_like sources t args m z h
    | left | right => contradiction
  cases terms with
  | none => exact (Stmt.run_like sources _ _ keeps _ _ _ z run).2.trans (by simp)
  | some n => exact (Stmt.run_like sources _ _ keeps _ _ _ z run).2.trans (by simp)

end Scone.Host
