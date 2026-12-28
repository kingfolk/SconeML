import Scone.Interleaving

/- The Metal source of a stage. The checker writes the complete shader itself
and compares bytes with the text that the backend gives to the Metal compiler.
Here is what that text means, and a proof that it is the checked stage. -/
namespace Scone.Metal

/-! ## The part of the language that stages use -/

-- The type of the data is int or float. It is the same in the whole shader.
inductive Ty where
  | uint
  | data
  | bool

-- Each constructor is one closed form of the text, with its own parentheses.
-- No rule of precedence is needed to read it. The data are int in these examples.
inductive Expr : Ty → Type where
  | thread : Expr .uint                                 -- global_id.x
  | rows : Expr .uint                                   -- group_count.y
  | term : Expr .uint                                   -- v1, the counter of the loop
  | number (n : Word) : Expr .uint                      -- 65u
  | binary (op : Arith) (a b : Expr .uint) : Expr .uint -- (a + b)
  | quotient (a b : Expr .uint) : Expr .uint            -- k_div(a, b)
  | remainder (a b : Expr .uint) : Expr .uint           -- k_rem(a, b)
  | bits (a : Expr .uint) : Expr .data                  -- as_type<int>(5u)
  | arith (op : Arith) (a b : Expr .data) : Expr .data  -- k_int(k_uint(a) + k_uint(b))
  | load (k : Nat) (i : Expr .uint) : Expr .data        -- a0[i]
  | less (a b : Expr .uint) : Expr .bool                -- (a < b)
  | choose (c : Expr .bool) (a b : Expr .data) : Expr .data -- (c ? a : b)

-- An int is a signed number, not its bits. as_type converts between them.
def asInt (bits : Word) : Int := bits.toInt
def asUint (n : Int) : Word := BitVec.ofInt 32 n

variable {F : Floats} {t : Element}

abbrev Data (F : Floats) : Element → Type
  | .i32 => Int
  | .f32 => F.Number

-- A number of the program in a variable of the shader, and back.
def hold : {t : Element} → t.Number F → Data F t
  | .i32, bits => asInt bits
  | .f32, x => x
def number : {t : Element} → Data F t → t.Number F
  | .i32, n => asUint n
  | .f32, x => x

-- Signed overflow is undefined, so i32 numbers are added as unsigned ones. An
-- operation on float is what `Floats` says, since nothing may contract it with
-- another one: see the pragma, and the options of the compiler.
def compute (op : Arith) : {t : Element} → Data F t → Data F t → Data F t
  | .i32, a, b => asInt (op.apply (asUint a) (asUint b))
  | .f32, a, b => F.apply op a b

theorem number_hold (x : t.Number F) : number (hold x) = x := by
  cases t with
  | i32 => exact BitVec.ofInt_toInt
  | f32 => rfl

theorem compute_hold (op : Arith) (x y : t.Number F) :
    compute op (hold x) (hold y) = hold (op.apply x y) := by
  cases t with
  | i32 => exact congr (congrArg (asInt <| op.apply · ·) BitVec.ofInt_toInt) BitVec.ofInt_toInt
  | f32 => rfl

abbrev Ty.Value (F : Floats) (t : Element) : Ty → Type
  | .uint => Word
  | .data => Data F t
  | .bool => Bool

-- The operators / and % have no defined result for a zero divisor, so the
-- helpers never use them with one. These are the bodies of the helpers, with
-- isZero b for uint(b == 0u).
def divide (a b : Word) : Option Word := if b = 0 then none else some (a / b)
def modulo (a b : Word) : Option Word := if b = 0 then none else some (a % b)
def isZero (b : Word) : Word := if b = 0 then 1 else 0
def kDiv (a b : Word) : Option Word := do return (← divide a (b ||| isZero b)) &&& (isZero b - 1)
def kRem (a b : Word) : Option Word := modulo a (b ||| isZero b)

theorem kDiv_eq (a b : Word) (h : b ≠ 0) : kDiv a b = some (a / b) := by
  have ones : (0 : Word) - 1 = BitVec.allOnes 32 := rfl
  have same : b ||| (0 : Word) = b := BitVec.or_zero
  simp only [kDiv, isZero, if_neg h, same, divide, ones, Option.bind_eq_bind,
    Option.bind_some, Option.pure_def, BitVec.and_allOnes]

theorem kRem_eq (a b : Word) (h : b ≠ 0) : kRem a b = some (a % b) := by
  have same : b ||| (0 : Word) = b := BitVec.or_zero
  simp only [kRem, isZero, if_neg h, same, modulo]

-- Bound buffers: how many elements each has, and all of them.
structure Buffers (α : Type) where
  capacity : Nat → Nat
  data : Nat → Storage α

-- What a thread knows when it evaluates an expression. Only the body of a loop
-- has a counter.
structure Registers where
  thread : Word
  rows : Word
  term : Option Word := none

-- None is undefined behavior, here a load outside of a buffer. The operator
-- ?: evaluates only the operand that it selects. Unsigned arithmetic wraps.
def Expr.eval (b : Buffers (t.Number F)) (r : Registers) :
    {y : Ty} → Expr y → Option (y.Value F t)
  | _, .thread => some r.thread
  | _, .rows => some r.rows
  | _, .term => r.term
  | _, .number n => some n
  | _, .binary op x y => do return op.apply (← x.eval b r) (← y.eval b r)
  | _, .quotient x y => do kDiv (← x.eval b r) (← y.eval b r)
  | _, .remainder x y => do kRem (← x.eval b r) (← y.eval b r)
  | _, .bits x => do return hold (Arithmetic.word (← x.eval b r))
  | _, .arith op x y => do return compute op (← x.eval b r) (← y.eval b r)
  | _, .load k i => do
    let j ← i.eval b r
    if j.toNat < b.capacity k then some (hold (b.data k j.toNat)) else none
  | _, .less x y => do return decide ((← x.eval b r).toNat < (← y.eval b r).toNat)
  | _, .choose c x y => do if (← c.eval b r) then x.eval b r else y.eval b r

structure Shader where
  sources : Nat
  guard : Word
  terms : Option Word                                   -- the end of the loop
  value : Expr .data

-- The number with these bits, see `Element.hidden`.
def constant : Element → Word → Expr .data
  | .i32, n => .bits (.number n)
  | .f32, n => .bits (.binary .add (.number n) (.binary .sub .rows (.number 1)))

-- The loop, from any value of its counter:
--   for (; v1 < end; ++v1) v0 = k_int(k_uint(v0) + k_uint(value));
def loop (b : Buffers (t.Number F)) (r : Registers) (value : Expr .data) (last : Word)
    (v0 : Data F t) (v1 : Word) : Option (Data F t) :=
  if v1.toNat < last.toNat then do
    let v ← value.eval b { r with term := some v1 }
    loop b r value last (compute .add v0 v) (v1 + 1)
  else some v0
termination_by last.toNat - v1.toNat
decreasing_by
  have := last.isLt
  have : (v1 + 1).toNat = v1.toNat + 1 := by
    rw [BitVec.toNat_add]; exact Nat.mod_eq_of_lt (by simp; omega)
  omega

def Shader.result (s : Shader) (b : Buffers (t.Number F)) (r : Registers) : Option (Data F t) :=
  match s.terms with
  | none => s.value.eval b r
  | some last => do
    let total ← loop b r s.value last (← (constant t 0).eval b r) 0
    return compute .add total (← (constant t 0).eval b r)

-- One thread of the grid: if (global_id.x < guard) output[global_id.x] = result;
def Shader.thread (s : Shader) (b : Buffers (t.Number F)) (rows capacity : Nat)
    (out : Storage (t.Number F)) (id : Nat) : Option (Storage (t.Number F)) := do
  let thread : Word := BitVec.ofNat 32 id
  if thread.toNat < s.guard.toNat then
    let v ← s.result b { thread, rows := BitVec.ofNat 32 rows }
    if thread.toNat < capacity then
      some fun i => if i = thread.toNat then number v else out i
    else none
  else some out

/-! ## The text -/

def symbol : Arith → String
  | .add => " + "
  | .sub => " - "
  | .mul => " * "

def Element.metal : Element → String
  | .i32 => "int"
  | .f32 => "float"

def Element.combine (op : Arith) (a b : String) : Element → String
  | .i32 => "k_int(k_uint(" ++ a ++ ")" ++ symbol op ++ "k_uint(" ++ b ++ "))"
  | .f32 => "(" ++ a ++ symbol op ++ b ++ ")"

def Expr.text (t : Element) : {y : Ty} → Expr y → String
  | _, .thread => "global_id.x"
  | _, .rows => "group_count.y"
  | _, .term => "v1"
  | _, .number n => s!"{n.toNat}u"
  | _, .binary op a b => "(" ++ a.text t ++ symbol op ++ b.text t ++ ")"
  | _, .quotient a b => "k_div(" ++ a.text t ++ ", " ++ b.text t ++ ")"
  | _, .remainder a b => "k_rem(" ++ a.text t ++ ", " ++ b.text t ++ ")"
  | _, .bits a => s!"as_type<{Element.metal t}>(" ++ a.text t ++ ")"
  | _, .arith op a b => Element.combine op (a.text t) (b.text t) t
  | _, .load k i => s!"a{k}[" ++ i.text t ++ "]"
  | _, .less a b => "(" ++ a.text t ++ " < " ++ b.text t ++ ")"
  | _, .choose c a b => "(" ++ c.text t ++ " ? " ++ a.text t ++ " : " ++ b.text t ++ ")"

-- The backend writes those helpers that the expression calls, also through
-- others. It has each of the two divisions for uint and for int.
inductive Helper where
  | convert
  | quotient
  | remainder
  deriving DecidableEq

def Expr.calls (t : Element) : {y : Ty} → Expr y → List Helper
  | _, .thread | _, .rows | _, .term | _, .number _ => []
  | _, .binary _ a b | _, .less a b => a.calls t ++ b.calls t
  | _, .quotient a b => .quotient :: (a.calls t ++ b.calls t)
  | _, .remainder a b => .remainder :: (a.calls t ++ b.calls t)
  | _, .arith _ a b => (if t = .i32 then [.convert] else []) ++ (a.calls t ++ b.calls t)
  | _, .bits a | _, .load _ a => a.calls t
  | _, .choose c a b => c.calls t ++ (a.calls t ++ b.calls t)

def helpers (calls : List Helper) : String :=
  let quotient := calls.contains .quotient
  let remainder := calls.contains .remainder
  (if calls.isEmpty then "" else
    "inline int k_int(uint x) { return as_type<int>(x); }\n" ++
    "inline uint k_uint(int x) { return as_type<uint>(x); }\n") ++
  (if quotient then
    "// The Metal compiler divides before it tests a condition and then assumes that\n" ++
    "// the divisor was valid. So the division never gets an invalid one, and masks\n" ++
    "// instead of conditions correct its result.\n" ++
    "inline uint k_div(uint a, uint b) {\n" ++
    "  const uint zero = uint(b == 0u);\n" ++
    "  return a / (b | zero) & (zero - 1u);\n}\n" else "") ++
  (if remainder then
    "inline uint k_rem(uint a, uint b) { return a % (b | uint(b == 0u)); }\n" else "") ++
  (if quotient || remainder then
    "inline int k_divisor(int b) { // 1 in place of 0 and -1\n" ++
    "  const uint one = uint(b == 0 || b == -1);\n" ++
    "  return k_int(k_uint(b) & (one - 1u) | one);\n}\n" else "") ++
  (if quotient then
    "inline int k_div(int a, int b) {\n" ++
    "  const uint zero = uint(b == 0), minus = uint(b == -1);\n" ++
    "  const uint result = k_uint(a / k_divisor(b));\n" ++
    "  return k_int(((result ^ (0u - minus)) + minus) & (zero - 1u));\n}\n" else "") ++
  (if remainder then
    "inline int k_rem(int a, int b) { return a % k_divisor(b); }\n" else "")

def Shader.calls (t : Element) (s : Shader) : List Helper := match s.terms with
  | none => s.value.calls t
  | some _ => (if t = .i32 then [.convert] else []) ++ s.value.calls t

-- The statements of an active thread.
def Shader.body (t : Element) (s : Shader) : String := match s.terms with
  | none => s!"    a{s.sources}[global_id.x] = " ++ s.value.text t ++ ";\n"
  | some last =>
    s!"    {Element.metal t} v0 = " ++ (constant t 0).text t ++ ";\n" ++
    s!"    const uint v1_end = {last.toNat}u;\n" ++
    "    for (uint v1 = 0u; v1 < v1_end; ++v1) {\n" ++
    "      v0 = " ++ Element.combine .add "v0" (s.value.text t) t ++ ";\n    }\n" ++
    s!"    a{s.sources}[global_id.x] = " ++
      Element.combine .add "v0" ((constant t 0).text t) t ++ ";\n"

def Shader.text (t : Element) (s : Shader) : String :=
  "#include <metal_stdlib>\nusing namespace metal;\n#pragma STDC FP_CONTRACT OFF\n" ++
  helpers (s.calls t) ++
  "kernel void compute_kernel(\n" ++
  String.join ((List.range s.sources).map fun k =>
    s!"    device const {Element.metal t} *a{k} [[buffer({k})]],\n") ++
  s!"    device {Element.metal t} *a{s.sources} [[buffer({s.sources})]],\n" ++
  s!"    constant uint *arguments [[buffer({s.sources+1})]],\n" ++
  "    uint3 global_id [[thread_position_in_grid]],\n" ++
  "    uint3 local_id [[thread_position_in_threadgroup]],\n" ++
  "    uint3 group_id [[threadgroup_position_in_grid]],\n" ++
  "    uint3 group_count [[threadgroups_per_grid]],\n" ++
  "    uint local_index [[thread_index_in_threadgroup]]) {\n" ++
  s!"  if ((global_id.x < {s.guard.toNat}u)) " ++ "{\n" ++
  s.body t ++ "  }\n}\n"

/-! ## The shader of a stage -/

def index : Index → Expr .uint
  | .thread => .thread
  | .term => .term
  | .number n => .number (BitVec.ofNat 32 n)
  | .plus a b => .binary .add (index a) (index b)
  | .times a n => .binary .mul (index a) (.number (BitVec.ofNat 32 n))
  | .quotient a n => .quotient (index a) (.number (BitVec.ofNat 32 n))
  | .remainder a n => .remainder (index a) (.number (BitVec.ofNat 32 n))

def translate (t : Element) : Formula → Expr .data
  | .load k e => .load k (index e)
  | .constant v => constant t v
  | .binary op a b => .arith op (translate t a) (translate t b)
  | .padded e n =>
    .choose (.less (index e) (.number (BitVec.ofNat 32 n))) (.load 0 (index e)) (constant t 0)

def shader (t : Element) (s : Stage) : Shader :=
  ⟨s.limits.length, BitVec.ofNat 32 s.step.guard, s.step.terms.map (BitVec.ofNat 32),
    translate t s.formula⟩

-- Host stages have no Metal source.
def source (t : Element) (s : Stage) : String := if s.step.gpu then (shader t s).text t else ""

def validateSources (t : Element) (stages : List Stage) (sources : List String) : Bool :=
  decide (sources = stages.map (source t))

/-! ## The shader computes the stage -/

private theorem toNat_small {n : Nat} (h : n < 2^32) : (BitVec.ofNat 32 n).toNat = n := by
  rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt h]

private theorem not_zero {n : Nat} (some_ : 0 < n) (h : n < 2^32) : BitVec.ofNat 32 n ≠ 0 := by
  intro e
  have := congrArg BitVec.toNat e
  rw [toNat_small h] at this
  exact absurd this (by simp; omega)

-- The registers of a thread at a point. A shader without a loop has no counter.
def Registers.At (r : Registers) (p : Point) (counts : Bool) : Prop :=
  r.thread = BitVec.ofNat 32 p.thread ∧ r.rows = 1 ∧ (counts = true → r.term = some (BitVec.ofNat 32 p.term))

private theorem at_left {r : Registers} {p : Point} {x y : Bool} (h : r.At p (x || y)) :
    r.At p x := ⟨h.1, h.2.1, fun e => h.2.2 (by simp [e])⟩

private theorem at_right {r : Registers} {p : Point} {x y : Bool} (h : r.At p (x || y)) :
    r.At p y := ⟨h.1, h.2.1, fun e => h.2.2 (by simp [e])⟩

-- Nothing wraps, since all parts of an index that fits are 32-bit words.
theorem index_sound (b : Buffers (t.Number F)) (r : Registers) (limit p : Point) (active : p.Below limit)
    (e : Index) (fits : e.fits limit = true) (known : r.At p e.counts) :
    (index e).eval b r = some (BitVec.ofNat 32 (e.eval p)) := by
  induction e with
  | thread => exact congrArg some known.1
  | term => exact known.2.2 rfl
  | number n => rfl
  | plus x y hx hy =>
    simp only [Index.fits, Bool.and_eq_true] at fits
    simp only [index, Expr.eval, hx fits.2.1 (at_left known), hy fits.2.2 (at_right known), Arith.apply, Index.eval,
      Option.bind_eq_bind, Option.bind_some, Option.pure_def, BitVec.ofNat_add]
    rfl
  | times x n hx =>
    simp only [Index.fits, Bool.and_eq_true] at fits
    simp only [index, Expr.eval, hx fits.2.1 known, Arith.apply, Index.eval,
      Option.bind_eq_bind, Option.bind_some, Option.pure_def, BitVec.ofNat_mul]
    rfl
  | quotient x n hx =>
    simp only [Index.fits, Bool.and_eq_true, decide_eq_true_eq] at fits
    have small := x.eval_small limit p active fits.2.1
    have result := Nat.lt_of_le_of_lt (Nat.div_le_self (x.eval p) n) small
    simp only [index, Expr.eval, hx fits.2.1 known, Index.eval, Option.bind_eq_bind, Option.bind_some,
      kDiv_eq _ _ (not_zero fits.2.2.1 fits.2.2.2), Option.some.injEq]
    apply BitVec.eq_of_toNat_eq
    rw [BitVec.toNat_udiv, toNat_small small, toNat_small fits.2.2.2, toNat_small result]
  | remainder x n hx =>
    simp only [Index.fits, Bool.and_eq_true, decide_eq_true_eq] at fits
    have small := x.eval_small limit p active fits.2.1
    have result := Nat.lt_of_le_of_lt (Nat.mod_le (x.eval p) n) small
    simp only [index, Expr.eval, hx fits.2.1 known, Index.eval, Option.bind_eq_bind, Option.bind_some,
      kRem_eq _ _ (not_zero fits.2.2.1 fits.2.2.2), Option.some.injEq]
    apply BitVec.eq_of_toNat_eq
    rw [BitVec.toNat_umod, toNat_small small, toNat_small fits.2.2.2, toNat_small result]

-- A stage has one row of groups, so nothing is added to the bits of a number.
theorem constant_sound (b : Buffers (t.Number F)) (r : Registers) (one : r.rows = 1) (v : Word) :
    (constant t v).eval b r = some (hold (Arithmetic.word v)) := by
  cases t with
  | i32 => rfl
  | f32 =>
    simp only [constant, Expr.eval, one, Option.bind_eq_bind, Option.bind_some, Option.pure_def,
      Arith.apply]
    exact congrArg (fun w => some (hold (Arithmetic.word w))) (BitVec.add_zero v)

-- Wrapping on the unsigned bits is the arithmetic of the source language, and
-- every load that a selected branch performs is inside of its buffer.
theorem translate_sound (b : Buffers (t.Number F)) (r : Registers) (limit p : Point) (f : Formula)
    (active : p.Below limit) (fits : f.fits limit = true) (known : r.At p f.counts)
    (inside : ∀ k j, f.reads p k j → j < b.capacity k) :
    (translate t f).eval b r = some (hold (f.evalAt b.data p)) := by
  induction f with
  | load k e =>
    have bound := inside k _ ⟨rfl, rfl⟩
    simp only [Formula.fits] at fits
    simp [translate, Expr.eval, index_sound b r limit p active e fits known,
      Nat.mod_eq_of_lt (e.eval_small limit p active fits), bound, Formula.evalAt]
  | constant v => exact constant_sound b r known.2.1 v
  | binary op x y hx hy =>
    simp only [Formula.fits, Bool.and_eq_true] at fits
    simp only [translate, Expr.eval, hx fits.1 (at_left known) (fun k j h => inside k j (.inl h)),
      hy fits.2 (at_right known) (fun k j h => inside k j (.inr h)), Formula.evalAt, Option.bind_eq_bind,
      Option.bind_some, Option.pure_def, compute_hold]
  | padded e n =>
    simp only [Formula.fits, Bool.and_eq_true, decide_eq_true_eq] at fits
    have small := e.eval_small limit p active fits.1
    have bound := fun live => inside 0 _ ⟨rfl, rfl, live⟩
    simp only [translate, Expr.eval, index_sound b r limit p active e fits.1 known, toNat_small small,
      toNat_small fits.2, Formula.evalAt, Option.bind_eq_bind, Option.bind_some, Option.pure_def]
    by_cases live : e.eval p < n
    · simp [live, bound live]
    · simp only [live, decide_false, Bool.false_eq_true, if_false]
      exact constant_sound b r known.2.1 0

-- The loop adds the terms from its counter up to the end.
theorem loop_sound (s : Stage) (b : Buffers (t.Number F)) (bounded : s.Bounded) (n i : Nat)
    (terms : s.step.terms = some n) (active : i < s.step.guard)
    (sources : ∀ k, s.limit k ≤ b.capacity k) (k : Nat) (below : k ≤ n) (total : t.Number F) :
    loop b ⟨BitVec.ofNat 32 i, 1, none⟩ (translate t s.formula) (BitVec.ofNat 32 n) (hold total)
        (BitVec.ofNat 32 k) =
      some (hold ((List.range' k (n - k)).foldl
        (fun total k => Arith.add.apply total (s.formula.evalAt b.data ⟨i, k⟩)) total)) := by
  have small : n < 2^31 := by simpa [terms] using bounded.sized.2.1
  generalize left : n - k = m
  induction m generalizing k total with
  | zero =>
    rw [loop, toNat_small (by omega), toNat_small (by omega), if_neg (by omega)]
    rfl
  | succ m ih =>
    have point := (s.step.below i active).2 n terms k (by omega)
    rw [loop, toNat_small (by omega), toNat_small (by omega), if_pos (by omega),
      translate_sound b _ s.step.limit ⟨i, k⟩ s.formula point bounded.sized.1
        ⟨rfl, rfl, fun _ => rfl⟩ fun k' j h => Nat.lt_of_lt_of_le (bounded.inside _ k' j point h)
          (sources k')]
    have next : BitVec.ofNat 32 k + 1 = BitVec.ofNat 32 (k+1) := (BitVec.ofNat_add k 1).symm
    simp only [Option.bind_eq_bind, Option.bind_some, compute_hold, next]
    rw [ih (k+1) (by omega) _ (by omega), List.range'_succ, List.foldl_cons]

theorem result_sound (s : Stage) (b : Buffers (t.Number F)) (bounded : s.Bounded) (i : Nat)
    (active : i < s.step.guard) (sources : ∀ k, s.limit k ≤ b.capacity k) :
    (shader t s).result b ⟨BitVec.ofNat 32 i, 1, none⟩ = some (hold (s.value b.data i)) := by
  unfold Shader.result Stage.value
  simp only [shader]
  cases terms : s.step.terms with
  | none =>
    have point := (s.step.below i active).1 terms
    simp only [Option.map_none]
    exact translate_sound b _ s.step.limit ⟨i, 0⟩ s.formula point bounded.sized.1
      ⟨rfl, rfl, fun counts => absurd counts (by simp [bounded.sized.2.2 terms])⟩
      fun k j h => Nat.lt_of_lt_of_le (bounded.inside _ k j point h) (sources k)
  | some n =>
    simp only [Option.map_some, fold, List.range_eq_range']
    have sum := loop_sound s b bounded n i terms active sources 0 (by omega) zero
    have start : (constant t 0).eval b ⟨BitVec.ofNat 32 i, 1, none⟩ =
        some (hold (zero : t.Number F)) := constant_sound b _ rfl 0
    simp only [start, Option.bind_eq_bind, Option.bind_some]
    rw [show (0 : Word) = BitVec.ofNat 32 0 from rfl, sum]
    simp only [Option.bind_some, Option.pure_def, compute_hold, Nat.sub_zero]

theorem thread_sound (s : Stage) (b : Buffers (t.Number F)) (capacity : Nat) (out : Storage (t.Number F)) (id : Nat)
    (bounded : s.Bounded)
    (sources : ∀ k, s.limit k ≤ b.capacity k) (output : s.step.guard ≤ capacity)
    (launched : id < s.step.groups * width s.step.gpu) :
    (shader t s).thread b 1 capacity out id = some (storeLane s b.data out id) := by
  have word := Nat.lt_trans launched bounded.indexed
  have guard := Nat.lt_of_le_of_lt bounded.covered bounded.indexed
  have same : (shader t s).guard = BitVec.ofNat 32 s.step.guard := rfl
  simp only [Shader.thread, same, show BitVec.ofNat 32 1 = 1 from rfl, toNat_small word, toNat_small guard]
  by_cases active : id < s.step.guard
  · rw [if_pos active, result_sound s b bounded id active sources]
    simp only [Option.bind_eq_bind, Option.bind_some, if_pos (Nat.lt_of_lt_of_le active output),
      number_hold]
    congr 1
    funext j
    simp [storeLane, active]
  · rw [if_neg active]
    congr 1
    funext j
    simp [storeLane, active]

-- All threads of a grid, one after another in the given order.
def Shader.run (s : Shader) (b : Buffers (t.Number F)) (rows capacity : Nat) (ids : List Nat)
    (old : Storage (t.Number F)) : Option (Storage (t.Number F)) :=
  ids.foldlM (s.thread b rows capacity) old

theorem run_sound (s : Stage) (order : List Lane) (b : Buffers (t.Number F)) (capacity : Nat)
    (old : Storage (t.Number F)) (bounded : s.Bounded)
    (sources : ∀ k, s.limit k ≤ b.capacity k) (output : s.step.guard ≤ capacity)
    (perm : order.Perm s.step.grid.lanes) :
    (shader t s).run b s.step.grid.gy capacity (order.map s.step.grid.globalId) old =
      some (stores s b.data order old) := by
  unfold Shader.run stores
  have launched : ∀ id ∈ order.map s.step.grid.globalId,
      id < s.step.groups * width s.step.gpu := fun id member =>
    List.mem_range.mp ((global_ids s.step order perm).mem_iff.mp member)
  revert launched
  generalize order.map s.step.grid.globalId = ids
  intro launched
  induction ids generalizing old with
  | nil => rfl
  | cons id ids ih =>
    rw [List.foldlM_cons, show s.step.grid.gy = 1 from rfl,
      thread_sound s b capacity old id bounded sources output (launched id (by simp))]
    exact ih _ fun x hx => launched x (List.mem_cons_of_mem _ hx)

end Scone.Metal
