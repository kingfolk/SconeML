import Scone.Accesses
import Scone.Threads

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

-- What the evaluation of an expression does: loads of the element i of the
-- buffer k, one after another, and then a result. Other threads can access the
-- memory between two loads.
inductive Reads (α β : Type) where
  | value (x : β)
  | undefined
  | load (k i : Nat) (next : α → Reads α β)

def Reads.bind : Reads α β → (β → Reads α γ) → Reads α γ
  | .value x, f => f x
  | .undefined, _ => .undefined
  | .load k i next, f => .load k i fun x => (next x).bind f

instance : Monad (Reads α) where
  pure := .value
  bind := .bind

def Reads.of : Option β → Reads α β
  | some x => .value x
  | none => .undefined

-- The operator ?: evaluates only the operand that it selects. Unsigned
-- arithmetic wraps.
def Expr.reads (r : Registers) : {y : Ty} → Expr y → Reads (t.Number F) (y.Value F t)
  | _, .thread => .value r.thread
  | _, .rows => .value r.rows
  | _, .term => .of r.term
  | _, .number n => .value n
  | _, .binary op x y => do return op.apply (← x.reads r) (← y.reads r)
  | _, .quotient x y => do .of (kDiv (← x.reads r) (← y.reads r))
  | _, .remainder x y => do .of (kRem (← x.reads r) (← y.reads r))
  | _, .bits x => do return hold (Arithmetic.word (← x.reads r))
  | _, .arith op x y => do return compute op (← x.reads r) (← y.reads r)
  | _, .load k i => do
    let j ← i.reads r
    .load k j.toNat fun x => .value (hold x)
  | _, .less x y => do return decide ((← x.reads r).toNat < (← y.reads r).toNat)
  | _, .choose c x y => do if (← c.reads r) then x.reads r else y.reads r

-- The result if nothing changes the buffers. A load outside of a buffer is
-- undefined behavior.
def Reads.eval (b : Buffers α) : Reads α β → Option β
  | .value x => some x
  | .undefined => none
  | .load k i next => if i < b.capacity k then (next (b.data k i)).eval b else none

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
def loop (r : Registers) (value : Expr .data) (last : Word) (v0 : Data F t) (v1 : Word) :
    Reads (t.Number F) (Data F t) :=
  if v1.toNat < last.toNat then do
    let v ← value.reads { r with term := some v1 }
    loop r value last (compute .add v0 v) (v1 + 1)
  else .value v0
termination_by last.toNat - v1.toNat
decreasing_by
  have := last.isLt
  have : (v1 + 1).toNat = v1.toNat + 1 := by
    rw [BitVec.toNat_add]; exact Nat.mod_eq_of_lt (by simp; omega)
  omega

def Shader.result (s : Shader) (r : Registers) : Reads (t.Number F) (Data F t) :=
  match s.terms with
  | none => s.value.reads r
  | some last => do
    let total ← loop r s.value last (← (constant t 0).reads r) 0
    return compute .add total (← (constant t 0).reads r)

-- A buffer is a range of the memory of the device.
structure Range where
  start : Nat
  length : Nat

def Reads.andThen (sources : Nat → Range) (finish : β → Thread α) : Reads α β → Thread α
  | .value x => finish x
  | .undefined => .undefined
  | .load k i next =>
    if i < (sources k).length then
      .load ((sources k).start + i) fun x => (next x).andThen sources finish
    else .undefined

-- One thread of the grid: if (global_id.x < guard) output[global_id.x] = result;
def Shader.thread (s : Shader) (sources : Nat → Range) (output : Range) (rows id : Nat) :
    Thread (t.Number F) :=
  let thread : Word := BitVec.ofNat 32 id
  if thread.toNat < s.guard.toNat then
    (s.result { thread, rows := BitVec.ofNat 32 rows }).andThen sources fun v =>
      if thread.toNat < output.length then .store (output.start + thread.toNat) (number v) .done
      else .undefined
  else .done

-- All threads of a grid at the same time, see `Threads.step`.
def Shader.run (s : Shader) (sources : Nat → Range) (output : Range) (grid : Grid)
    (turns : List Nat) (m : Flat (t.Number F)) : Option (Flat (t.Number F)) :=
  Threads.run ⟨m, grid.gx * grid.tx, s.thread sources output grid.gy⟩ turns

def Expr.loads : {y : Ty} → Expr y → Nat
  | _, .thread | _, .rows | _, .term | _, .number _ => 0
  | _, .binary _ a b | _, .quotient a b | _, .remainder a b | _, .arith _ a b | _, .less a b =>
    a.loads + b.loads
  | _, .bits a => a.loads
  | _, .load _ i => i.loads + 1
  | _, .choose c a b => c.loads + (a.loads + b.loads)

-- No thread has more accesses than this.
def Shader.accesses (s : Shader) : Nat := match s.terms with
  | none => s.value.loads + 1
  | some last => last.toNat * s.value.loads + 1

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

theorem eval_bind (b : Buffers α) (x : Reads α β) (f : β → Reads α γ) :
    (x >>= f).eval b = (x.eval b).bind fun v => (f v).eval b := by
  show (x.bind f).eval b = _
  induction x with
  | value x => rfl
  | undefined => rfl
  | load k i next ih =>
    simp only [Reads.bind, Reads.eval]
    split
    · exact ih _
    · rfl

theorem eval_pure (b : Buffers α) (x : β) : (pure x : Reads α β).eval b = some x := rfl

theorem eval_value (b : Buffers α) (x : β) : (Reads.value x : Reads α β).eval b = some x := rfl

theorem eval_load (b : Buffers α) (k i : Nat) (next : α → Reads α β) (inside : i < b.capacity k) :
    (Reads.load k i next).eval b = (next (b.data k i)).eval b := if_pos inside

theorem eval_of (b : Buffers α) (x : Option β) : (Reads.of x : Reads α β).eval b = x := by
  cases x <;> rfl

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
    ((index e).reads r).eval b = some (BitVec.ofNat 32 (e.eval p)) := by
  induction e with
  | thread => exact congrArg some known.1
  | term => exact (eval_of b r.term).trans (known.2.2 rfl)
  | number n => rfl
  | plus x y hx hy =>
    simp only [Index.fits, Bool.and_eq_true] at fits
    simp only [index, Expr.reads, eval_bind, eval_pure, hx fits.2.1 (at_left known),
      hy fits.2.2 (at_right known), Arith.apply, Index.eval, Option.bind_some, BitVec.ofNat_add]
    rfl
  | times x n hx =>
    simp only [Index.fits, Bool.and_eq_true] at fits
    simp only [index, Expr.reads, eval_bind, eval_pure, eval_value, hx fits.2.1 known, Arith.apply,
      Index.eval, Option.bind_some, BitVec.ofNat_mul]
    rfl
  | quotient x n hx =>
    simp only [Index.fits, Bool.and_eq_true, decide_eq_true_eq] at fits
    have small := x.eval_small limit p active fits.2.1
    have result := Nat.lt_of_le_of_lt (Nat.div_le_self (x.eval p) n) small
    simp only [index, Expr.reads, eval_bind, eval_value, eval_of, hx fits.2.1 known, Index.eval, Option.bind_some,
      kDiv_eq _ _ (not_zero fits.2.2.1 fits.2.2.2), Option.some.injEq]
    apply BitVec.eq_of_toNat_eq
    rw [BitVec.toNat_udiv, toNat_small small, toNat_small fits.2.2.2, toNat_small result]
  | remainder x n hx =>
    simp only [Index.fits, Bool.and_eq_true, decide_eq_true_eq] at fits
    have small := x.eval_small limit p active fits.2.1
    have result := Nat.lt_of_le_of_lt (Nat.mod_le (x.eval p) n) small
    simp only [index, Expr.reads, eval_bind, eval_value, eval_of, hx fits.2.1 known, Index.eval, Option.bind_some,
      kRem_eq _ _ (not_zero fits.2.2.1 fits.2.2.2), Option.some.injEq]
    apply BitVec.eq_of_toNat_eq
    rw [BitVec.toNat_umod, toNat_small small, toNat_small fits.2.2.2, toNat_small result]

-- A stage has one row of groups, so nothing is added to the bits of a number.
theorem constant_sound (b : Buffers (t.Number F)) (r : Registers) (one : r.rows = 1) (v : Word) :
    ((constant t v).reads r).eval b = some (hold (Arithmetic.word v)) := by
  cases t with
  | i32 => rfl
  | f32 =>
    simp only [constant, Expr.reads, eval_bind, eval_pure, one, Arith.apply]
    exact congrArg (fun w => some (hold (Arithmetic.word w))) (BitVec.add_zero v)

-- Wrapping on the unsigned bits is the arithmetic of the source language, and
-- every load that a selected branch performs is inside of its buffer.
theorem translate_sound (b : Buffers (t.Number F)) (r : Registers) (limit p : Point) (f : Formula)
    (active : p.Below limit) (fits : f.fits limit = true) (known : r.At p f.counts)
    (inside : ∀ k j, f.reads p k j → j < b.capacity k) :
    ((translate t f).reads r).eval b = some (hold (f.evalAt b.data p)) := by
  induction f with
  | load k e =>
    have bound := inside k _ ⟨rfl, rfl⟩
    simp only [Formula.fits] at fits
    simp only [translate, Expr.reads, eval_bind, index_sound b r limit p active e fits known,
      Option.bind_some, toNat_small (e.eval_small limit p active fits), eval_load b k _ _ bound,
      eval_value, Formula.evalAt]
  | constant v => exact constant_sound b r known.2.1 v
  | binary op x y hx hy =>
    simp only [Formula.fits, Bool.and_eq_true] at fits
    simp only [translate, Expr.reads, eval_bind, eval_pure,
      hx fits.1 (at_left known) (fun k j h => inside k j (.inl h)),
      hy fits.2 (at_right known) (fun k j h => inside k j (.inr h)), Formula.evalAt,
      Option.bind_some, compute_hold]
  | padded e n =>
    simp only [Formula.fits, Bool.and_eq_true, decide_eq_true_eq] at fits
    have small := e.eval_small limit p active fits.1
    have bound := fun live => inside 0 _ ⟨rfl, rfl, live⟩
    have index := index_sound b r limit p active e fits.1 known
    simp only [translate, Expr.reads, eval_bind, eval_pure, eval_value, index, toNat_small small,
      toNat_small fits.2, Formula.evalAt, Option.bind_some]
    by_cases live : e.eval p < n
    · simp only [live, decide_true, if_true, eval_bind, index, Option.bind_some, toNat_small small,
        eval_load b 0 _ _ (bound live), eval_value]
    · simp only [live, decide_false, Bool.false_eq_true, if_false]
      exact constant_sound b r known.2.1 0

-- The loop adds the terms from its counter up to the end.
theorem loop_sound (s : Stage) (b : Buffers (t.Number F)) (bounded : s.Bounded) (n i : Nat)
    (terms : s.step.terms = some n) (active : i < s.step.guard)
    (sources : ∀ k, s.limit k ≤ b.capacity k) (k : Nat) (below : k ≤ n) (total : t.Number F) :
    (loop ⟨BitVec.ofNat 32 i, 1, none⟩ (translate t s.formula) (BitVec.ofNat 32 n) (hold total)
        (BitVec.ofNat 32 k)).eval b =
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
    rw [loop, toNat_small (by omega), toNat_small (by omega), if_pos (by omega), eval_bind,
      translate_sound b _ s.step.limit ⟨i, k⟩ s.formula point bounded.sized.1
        ⟨rfl, rfl, fun _ => rfl⟩ fun k' j h => Nat.lt_of_lt_of_le (bounded.inside _ k' j point h)
          (sources k')]
    have next : BitVec.ofNat 32 k + 1 = BitVec.ofNat 32 (k+1) := (BitVec.ofNat_add k 1).symm
    simp only [Option.bind_some, compute_hold, next]
    rw [ih (k+1) (by omega) _ (by omega), List.range'_succ, List.foldl_cons]

theorem result_sound (s : Stage) (b : Buffers (t.Number F)) (bounded : s.Bounded) (i : Nat)
    (active : i < s.step.guard) (sources : ∀ k, s.limit k ≤ b.capacity k) :
    ((shader t s).result ⟨BitVec.ofNat 32 i, 1, none⟩).eval b = some (hold (s.value b.data i)) := by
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
    have start : ((constant t 0).reads ⟨BitVec.ofNat 32 i, 1, none⟩).eval b =
        some (hold (zero : t.Number F)) := constant_sound b _ rfl 0
    simp only [eval_bind, start, Option.bind_some]
    rw [show (0 : Word) = BitVec.ofNat 32 0 from rfl, sum]
    simp only [eval_pure, Option.bind_some, compute_hold, Nat.sub_zero]

/-! ## All threads of a stage -/

theorem andThen_bind (sources : Nat → Range) (x : Reads α β) (f : β → Reads α γ)
    (finish : γ → Thread α) :
    (x >>= f).andThen sources finish = x.andThen sources fun v => (f v).andThen sources finish := by
  show (x.bind f).andThen sources finish = _
  induction x with
  | value x => rfl
  | undefined => rfl
  | load k i next ih => simp only [Reads.bind, Reads.andThen, ih]

-- With the memory of a thread alone, the loads give the value, and all of them are
-- in the checked parts of the sources.
theorem andThen_sound {R W : Nat → Prop} (sources : Nat → Range) (finish : β → Thread α)
    (m : Flat α) (limit : Nat → Nat) (x : Reads α β) (v : β)
    (value : x.eval ⟨limit, fun k i => m ((sources k).start + i)⟩ = some v)
    (room : ∀ k, limit k ≤ (sources k).length)
    (reads : ∀ k i, i < limit k → R ((sources k).start + i)) (next : (finish v).Within R W m) :
    (x.andThen sources finish).Within R W m ∧
      (x.andThen sources finish).alone m = (finish v).alone m := by
  induction x with
  | value x =>
    obtain rfl := Option.some.inj value
    exact ⟨next, rfl⟩
  | undefined => contradiction
  | load k i f ih =>
    simp only [Reads.eval] at value
    split at value
    · rename_i inside
      obtain ⟨within, result⟩ := ih _ value
      rw [Reads.andThen, if_pos (Nat.lt_of_lt_of_le inside (room k))]
      exact ⟨⟨reads k i inside, within⟩, result⟩
    · contradiction

theorem of_ends (sources : Nat → Range) (finish : β → Thread α) (n : Nat) (x : Option β)
    (h : ∀ v, (finish v).Ends n) : ((Reads.of x).andThen sources finish).Ends n := by
  cases x with
  | none => cases n <;> trivial
  | some v => exact h v

theorem reads_ends (sources : Nat → Range) (r : Registers) {y : Ty} (e : Expr y) (n : Nat)
    (finish : y.Value F t → Thread (t.Number F)) (h : ∀ v, (finish v).Ends n) :
    ((e.reads r).andThen sources finish).Ends (e.loads + n) := by
  induction e generalizing n with
  | thread | rows | number => rw [Expr.loads, Nat.zero_add]; exact h _
  | term => rw [Expr.loads, Nat.zero_add]; exact of_ends sources finish n _ h
  | binary _ a b ha hb | arith _ a b ha hb | less a b ha hb =>
    simp only [Expr.reads, andThen_bind, Expr.loads, Nat.add_assoc]
    exact ha _ _ fun _ => hb _ _ fun _ => h _
  | quotient a b ha hb | remainder a b ha hb =>
    simp only [Expr.reads, andThen_bind, Expr.loads, Nat.add_assoc]
    exact ha _ _ fun _ => hb _ _ fun _ => of_ends sources finish n _ h
  | bits a ha =>
    simp only [Expr.reads, andThen_bind, Expr.loads]
    exact ha _ _ fun _ => h _
  | load k i hi =>
    simp only [Expr.reads, andThen_bind, Expr.loads, Nat.add_assoc]
    refine hi _ _ fun j => ?_
    rw [Reads.andThen, Nat.add_comm]
    split
    · exact fun x => h _
    · trivial
  | choose c a b hc ha hb =>
    simp only [Expr.reads, andThen_bind, Expr.loads, Nat.add_assoc]
    refine hc _ _ fun v => ?_
    cases v with
    | true => exact (ha _ _ h).more (by omega)
    | false => exact (hb _ _ h).more (by omega)

theorem loop_ends (sources : Nat → Range) (r : Registers) (value : Expr .data) (last : Word) (n : Nat)
    (finish : Data F t → Thread (t.Number F)) (h : ∀ v, (finish v).Ends n) (left : Nat)
    (v0 : Data F t) (v1 : Word) (enough : last.toNat - v1.toNat = left) :
    ((loop r value last v0 v1).andThen sources finish).Ends (left * value.loads + n) := by
  induction left generalizing v0 v1 with
  | zero =>
    rw [loop, if_neg (by omega), Nat.zero_mul, Nat.zero_add]
    exact h v0
  | succ left ih =>
    have := last.isLt
    have next : (v1 + 1).toNat = v1.toNat + 1 := by
      rw [BitVec.toNat_add]; exact Nat.mod_eq_of_lt (by simp; omega)
    rw [loop, if_pos (by omega), andThen_bind, Nat.succ_mul, Nat.add_comm (left * _), Nat.add_assoc]
    exact reads_ends sources _ value _ _ fun v => ih _ _ (by omega)

theorem constant_loads (t : Element) (v : Word) : (constant t v).loads = 0 := by cases t <;> rfl

theorem thread_ends (s : Shader) (sources : Nat → Range) (output : Range) (rows id : Nat) :
    (s.thread sources output rows id : Thread (t.Number F)).Ends s.accesses := by
  unfold Shader.thread
  simp only
  split
  case isFalse => cases s.accesses <;> trivial
  have store : ∀ v : Data F t, Thread.Ends 1 (if (BitVec.ofNat 32 id).toNat < output.length then
      .store (output.start + (BitVec.ofNat 32 id).toNat) (number v) .done else .undefined) := by
    intro v
    split <;> trivial
  have free (r : Registers) (n : Nat) (finish : Data F t → Thread (t.Number F))
      (h : ∀ v, (finish v).Ends n) :
      (((constant t 0).reads r).andThen sources finish).Ends n := by
    have := reads_ends sources r (constant t 0) n finish h
    rwa [constant_loads, Nat.zero_add] at this
  unfold Shader.result Shader.accesses
  cases s.terms with
  | none => exact reads_ends sources _ s.value 1 _ store
  | some last =>
    simp only [andThen_bind]
    exact free _ _ _ fun v => loop_ends sources _ s.value last 1 _
      (fun total => free _ _ _ fun z => store _) last.toNat v 0 rfl

-- The addresses that the threads of a stage use: the checked parts of all
-- sources, and one element of the output for each thread.
def Loads (s : Stage) (sources : Nat → Range) (_ a : Nat) : Prop :=
  ∃ k i, i < s.limit k ∧ a = (sources k).start + i
def Stores (s : Stage) (output : Range) (id a : Nat) : Prop :=
  id < s.step.guard ∧ a = output.start + id

theorem thread_sound (s : Stage) (sources : Nat → Range) (output : Range) (m : Flat (t.Number F))
    (bounded : s.Bounded) (room : ∀ k, s.limit k ≤ (sources k).length)
    (space : s.step.guard ≤ output.length) (id : Nat)
    (launched : id < s.step.groups * width s.step.gpu) :
    ((shader t s).thread sources output 1 id).Within (Loads s sources id) (Stores s output id) m ∧
    (id < s.step.guard → ((shader t s).thread sources output 1 id).alone m (output.start + id) =
      s.value (fun k i => m ((sources k).start + i)) id) := by
  have word := Nat.lt_trans launched bounded.indexed
  have guard := Nat.lt_of_le_of_lt bounded.covered bounded.indexed
  have same : (shader t s).guard = BitVec.ofNat 32 s.step.guard := rfl
  simp only [Shader.thread, same, show BitVec.ofNat 32 1 = 1 from rfl, toNat_small word,
    toNat_small guard]
  by_cases active : id < s.step.guard
  · have value := result_sound s ⟨s.limit, fun k i => m ((sources k).start + i)⟩ bounded id active
      fun _ => Nat.le_refl _
    rw [if_pos active]
    simp only [if_pos (Nat.lt_of_lt_of_le active space)]
    obtain ⟨within, result⟩ := andThen_sound (R := Loads s sources id) (W := Stores s output id)
      sources (fun v => .store (output.start + id) (number v) .done) m s.limit _ _ value room
      (fun k i inside => ⟨k, i, inside, rfl⟩) ⟨⟨active, rfl⟩, trivial⟩
    refine ⟨within, fun _ => ?_⟩
    rw [result]
    simp [Thread.alone, Flat.set, number_hold]
  · rw [if_neg active]
    exact ⟨trivial, fun h => absurd h active⟩

-- For every order of all loads and stores, no two threads race, and the output has
-- the values of the stage. All other memory stays as it is.
theorem run_sound (s : Stage) (sources : Nat → Range) (output : Range) (turns : List Nat)
    (m : Flat (t.Number F)) (bounded : s.Bounded) (room : ∀ k, s.limit k ≤ (sources k).length)
    (space : s.step.guard ≤ output.length)
    (apart : ∀ k i j, i < s.limit k → j < output.length → (sources k).start + i ≠ output.start + j)
    (enough : ∀ id < s.step.groups * width s.step.gpu, (shader t s).accesses ≤ turns.count id) :
    ∃ m', (shader t s).run sources output s.step.grid turns m = some m' ∧
      (∀ i < s.step.guard, m' (output.start + i) =
        s.value (fun k j => m ((sources k).start + j)) i) ∧
      ∀ a, (∀ i < s.step.guard, a ≠ output.start + i) → m' a = m a := by
  have sound := thread_sound s sources output m bounded room space
  obtain ⟨m', run, own, rest⟩ := race_free (R := Loads s sources) (W := Stores s output)
    ⟨m, s.step.groups * width s.step.gpu, (shader t s).thread sources output 1⟩
    (by
      rintro i j a hi hj ne ⟨active, rfl⟩
      constructor
      · rintro ⟨k, l, inside, eq⟩
        exact apart k l i inside (Nat.lt_of_lt_of_le active space) eq.symm
      · rintro ⟨_, eq⟩
        exact ne (Nat.add_left_cancel eq))
    (fun i hi => (sound i hi).1) turns
    fun i hi => (thread_ends _ _ _ _ _).more (enough i hi)
  refine ⟨m', run, fun i active => ?_, fun a outside => ?_⟩
  · have launched := Nat.lt_of_lt_of_le active bounded.covered
    rw [own i launched _ ⟨active, rfl⟩]
    exact (sound i launched).2 active
  · exact rest a fun i _ stores => outside i stores.1 stores.2

end Scone.Metal
