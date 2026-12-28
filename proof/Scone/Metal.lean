import Scone.Interleaving

/- The Metal source of a stage. The checker writes the complete shader itself
and compares bytes with the text that the backend gives to the Metal compiler.
Here is what that text means, and a proof that it is the checked stage. -/
namespace Scone.Metal

/-! ## The part of the language that stages use -/

inductive Ty where
  | uint
  | int
  | bool

-- Each constructor is one closed form of the text, with its own parentheses.
-- No rule of precedence is needed to read it.
inductive Expr : Ty → Type where
  | thread : Expr .uint                                 -- global_id.x
  | number (n : Word) : Expr .uint                      -- 65u
  | binary (op : Arith) (a b : Expr .uint) : Expr .uint -- (a + b)
  | quotient (a b : Expr .uint) : Expr .uint            -- k_div(a, b)
  | remainder (a b : Expr .uint) : Expr .uint           -- k_rem(a, b)
  | signed (n : Word) : Expr .int                       -- as_type<int>(5u)
  | wrap (op : Arith) (a b : Expr .int) : Expr .int     -- k_int(k_uint(a) + k_uint(b))
  | load (k : Nat) (i : Expr .uint) : Expr .int         -- a0[i]
  | less (a b : Expr .uint) : Expr .bool                -- (a < b)
  | choose (c : Expr .bool) (a b : Expr .int) : Expr .int -- (c ? a : b)

-- An int is a signed number, not its bits. as_type converts between them.
abbrev Ty.Value : Ty → Type
  | .uint => Word
  | .int => Int
  | .bool => Bool

def asInt (bits : Word) : Int := bits.toInt
def asUint (n : Int) : Word := BitVec.ofInt 32 n

theorem asUint_asInt (bits : Word) : asUint (asInt bits) = bits := BitVec.ofInt_toInt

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

-- Bound buffers: how many elements each has, and the bits of all of them.
structure Buffers where
  capacity : Nat → Nat
  data : Nat → Storage

-- None is undefined behavior, here a load outside of a buffer. The operator
-- ?: evaluates only the operand that it selects. Unsigned arithmetic wraps.
def Expr.eval (b : Buffers) (thread : Word) : {t : Ty} → Expr t → Option t.Value
  | _, .thread => some thread
  | _, .number n => some n
  | _, .binary op x y => do return op.apply (← x.eval b thread) (← y.eval b thread)
  | _, .quotient x y => do kDiv (← x.eval b thread) (← y.eval b thread)
  | _, .remainder x y => do kRem (← x.eval b thread) (← y.eval b thread)
  | _, .signed n => some (asInt n)
  | _, .wrap op x y => do
    return asInt (op.apply (asUint (← x.eval b thread)) (asUint (← y.eval b thread)))
  | _, .load k i => do
    let j ← i.eval b thread
    if j.toNat < b.capacity k then some (asInt (b.data k j.toNat)) else none
  | _, .less x y => do return decide ((← x.eval b thread).toNat < (← y.eval b thread).toNat)
  | _, .choose c x y => do
    if (← c.eval b thread) then x.eval b thread else y.eval b thread

structure Shader where
  sources : Nat
  guard : Word
  value : Expr .int

-- One thread of the grid: if (global_id.x < guard) output[global_id.x] = value;
def Shader.thread (s : Shader) (b : Buffers) (capacity : Nat) (out : Storage) (id : Nat) :
    Option Storage := do
  let thread : Word := BitVec.ofNat 32 id
  if thread.toNat < s.guard.toNat then
    let v ← s.value.eval b thread
    if thread.toNat < capacity then
      some fun i => if i = thread.toNat then asUint v else out i
    else none
  else some out

/-! ## The text -/

def symbol : Arith → String
  | .add => " + "
  | .sub => " - "
  | .mul => " * "

def Expr.text : {t : Ty} → Expr t → String
  | _, .thread => "global_id.x"
  | _, .number n => s!"{n.toNat}u"
  | _, .binary op a b => "(" ++ a.text ++ symbol op ++ b.text ++ ")"
  | _, .quotient a b => "k_div(" ++ a.text ++ ", " ++ b.text ++ ")"
  | _, .remainder a b => "k_rem(" ++ a.text ++ ", " ++ b.text ++ ")"
  | _, .signed n => s!"as_type<int>({n.toNat}u)"
  | _, .wrap op a b => "k_int(k_uint(" ++ a.text ++ ")" ++ symbol op ++ "k_uint(" ++ b.text ++ "))"
  | _, .load k i => s!"a{k}[" ++ i.text ++ "]"
  | _, .less a b => "(" ++ a.text ++ " < " ++ b.text ++ ")"
  | _, .choose c a b => "(" ++ c.text ++ " ? " ++ a.text ++ " : " ++ b.text ++ ")"

-- The backend writes those helpers that the expression calls, also through
-- others. It has each of the two divisions for uint and for int.
inductive Helper where
  | convert
  | quotient
  | remainder
  deriving DecidableEq

def Expr.calls : {t : Ty} → Expr t → List Helper
  | _, .thread | _, .number _ | _, .signed _ => []
  | _, .binary _ a b | _, .less a b => a.calls ++ b.calls
  | _, .quotient a b => .quotient :: (a.calls ++ b.calls)
  | _, .remainder a b => .remainder :: (a.calls ++ b.calls)
  | _, .wrap _ a b => .convert :: (a.calls ++ b.calls)
  | _, .load _ i => i.calls
  | _, .choose c a b => c.calls ++ (a.calls ++ b.calls)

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

def Shader.text (s : Shader) : String :=
  "#include <metal_stdlib>\nusing namespace metal;\n#pragma STDC FP_CONTRACT OFF\n" ++
  helpers s.value.calls ++
  "kernel void compute_kernel(\n" ++
  String.join ((List.range s.sources).map fun k =>
    s!"    device const int *a{k} [[buffer({k})]],\n") ++
  s!"    device int *a{s.sources} [[buffer({s.sources})]],\n" ++
  s!"    constant uint *arguments [[buffer({s.sources+1})]],\n" ++
  "    uint3 global_id [[thread_position_in_grid]],\n" ++
  "    uint3 local_id [[thread_position_in_threadgroup]],\n" ++
  "    uint3 group_id [[threadgroup_position_in_grid]],\n" ++
  "    uint3 group_count [[threadgroups_per_grid]],\n" ++
  "    uint local_index [[thread_index_in_threadgroup]]) {\n" ++
  s!"  if ((global_id.x < {s.guard.toNat}u)) " ++ "{\n" ++
  s!"    a{s.sources}[global_id.x] = " ++ s.value.text ++ ";\n  }\n}\n"

/-! ## The shader of a stage -/

def index : Index → Expr .uint
  | .thread => .thread
  | .number n => .number (BitVec.ofNat 32 n)
  | .plus a b => .binary .add (index a) (index b)
  | .times a n => .binary .mul (index a) (.number (BitVec.ofNat 32 n))
  | .quotient a n => .quotient (index a) (.number (BitVec.ofNat 32 n))
  | .remainder a n => .remainder (index a) (.number (BitVec.ofNat 32 n))

def translate : Formula → Expr .int
  | .load k e => .load k (index e)
  | .constant v => .signed v
  | .binary op a b => .wrap op (translate a) (translate b)
  | .padded e n =>
    .choose (.less (index e) (.number (BitVec.ofNat 32 n))) (.load 0 (index e)) (.signed 0)

def shader (s : Stage) : Shader :=
  ⟨s.limits.length, BitVec.ofNat 32 s.step.guard, translate s.formula⟩

-- Host stages have no Metal source.
def source (s : Stage) : String := if s.step.gpu then (shader s).text else ""

def validateSources (stages : List Stage) (sources : List String) : Bool :=
  decide (sources = stages.map source)

/-! ## The shader computes the stage -/

private theorem toNat_small {n : Nat} (h : n < 2^32) : (BitVec.ofNat 32 n).toNat = n := by
  rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt h]

private theorem not_zero {n : Nat} (some_ : 0 < n) (h : n < 2^32) : BitVec.ofNat 32 n ≠ 0 := by
  intro e
  have := congrArg BitVec.toNat e
  rw [toNat_small h] at this
  exact absurd this (by simp; omega)

-- Nothing wraps, since all parts of an index that fits are 32-bit words.
theorem index_sound (b : Buffers) (limit i : Nat) (active : i < limit) (e : Index)
    (fits : e.fits limit = true) :
    (index e).eval b (BitVec.ofNat 32 i) = some (BitVec.ofNat 32 (e.eval i)) := by
  induction e with
  | thread => rfl
  | number n => rfl
  | plus x y hx hy =>
    simp only [Index.fits, Bool.and_eq_true] at fits
    simp only [index, Expr.eval, hx fits.2.1, hy fits.2.2, Arith.apply, Index.eval,
      Option.bind_eq_bind, Option.bind_some, Option.pure_def, BitVec.ofNat_add]
  | times x n hx =>
    simp only [Index.fits, Bool.and_eq_true] at fits
    simp only [index, Expr.eval, hx fits.2.1, Arith.apply, Index.eval,
      Option.bind_eq_bind, Option.bind_some, Option.pure_def, BitVec.ofNat_mul]
  | quotient x n hx =>
    simp only [Index.fits, Bool.and_eq_true, decide_eq_true_eq] at fits
    have small := x.eval_small limit i active fits.2.1
    have result := Nat.lt_of_le_of_lt (Nat.div_le_self (x.eval i) n) small
    simp only [index, Expr.eval, hx fits.2.1, Index.eval, Option.bind_eq_bind, Option.bind_some,
      kDiv_eq _ _ (not_zero fits.2.2.1 fits.2.2.2), Option.some.injEq]
    apply BitVec.eq_of_toNat_eq
    rw [BitVec.toNat_udiv, toNat_small small, toNat_small fits.2.2.2, toNat_small result]
  | remainder x n hx =>
    simp only [Index.fits, Bool.and_eq_true, decide_eq_true_eq] at fits
    have small := x.eval_small limit i active fits.2.1
    have result := Nat.lt_of_le_of_lt (Nat.mod_le (x.eval i) n) small
    simp only [index, Expr.eval, hx fits.2.1, Index.eval, Option.bind_eq_bind, Option.bind_some,
      kRem_eq _ _ (not_zero fits.2.2.1 fits.2.2.2), Option.some.injEq]
    apply BitVec.eq_of_toNat_eq
    rw [BitVec.toNat_umod, toNat_small small, toNat_small fits.2.2.2, toNat_small result]

-- Wrapping on the unsigned bits is the arithmetic of the source language, and
-- every load that a selected branch performs is inside of its buffer.
theorem translate_sound (b : Buffers) (limit i : Nat) (f : Formula) (active : i < limit)
    (fits : f.fits limit = true) (inside : ∀ k j, f.reads i k j → j < b.capacity k) :
    (translate f).eval b (BitVec.ofNat 32 i) = some (asInt (f.evalAt b.data i)) := by
  induction f with
  | load k e =>
    have bound := inside k _ ⟨rfl, rfl⟩
    simp only [Formula.fits] at fits
    simp [translate, Expr.eval, index_sound b limit i active e fits,
      Nat.mod_eq_of_lt (e.eval_small limit i active fits), bound, Formula.evalAt]
  | constant v => rfl
  | binary op x y hx hy =>
    simp only [Formula.fits, Bool.and_eq_true] at fits
    simp only [translate, Expr.eval, hx fits.1 (fun k j h => inside k j (.inl h)),
      hy fits.2 (fun k j h => inside k j (.inr h)), Formula.evalAt, Option.bind_eq_bind,
      Option.bind_some, Option.pure_def, asUint_asInt]
  | padded e n =>
    simp only [Formula.fits, Bool.and_eq_true, decide_eq_true_eq] at fits
    have small := e.eval_small limit i active fits.1
    have bound := fun live => inside 0 _ ⟨rfl, rfl, live⟩
    simp only [translate, Expr.eval, index_sound b limit i active e fits.1, toNat_small small,
      toNat_small fits.2, Formula.evalAt, Option.bind_eq_bind, Option.bind_some, Option.pure_def]
    by_cases live : e.eval i < n
    · simp [live, bound live]
    · simp [live]

theorem thread_sound (s : Stage) (b : Buffers) (capacity : Nat) (out : Storage) (id : Nat)
    (bounded : s.Bounded)
    (sources : ∀ k, s.limit k ≤ b.capacity k) (output : s.step.guard ≤ capacity)
    (launched : id < s.step.groups * width s.step.gpu) :
    (shader s).thread b capacity out id = some (storeLane s b.data out id) := by
  have word := Nat.lt_trans launched bounded.indexed
  have guard := Nat.lt_of_le_of_lt bounded.covered bounded.indexed
  simp only [Shader.thread, shader, toNat_small word, toNat_small guard]
  by_cases active : id < s.step.guard
  · rw [if_pos active, translate_sound b s.step.guard id s.formula active bounded.fits
      fun k j h => Nat.lt_of_lt_of_le (bounded.inside id k j active h) (sources k)]
    simp only [Option.bind_eq_bind, Option.bind_some, if_pos (Nat.lt_of_lt_of_le active output),
      asUint_asInt]
    congr 1
    funext j
    simp [storeLane, active]
  · rw [if_neg active]
    congr 1
    funext j
    simp [storeLane, active]

-- All threads of a grid, one after another in the given order.
def Shader.run (s : Shader) (b : Buffers) (capacity : Nat) (ids : List Nat) (old : Storage) :
    Option Storage :=
  ids.foldlM (s.thread b capacity) old

theorem run_sound (s : Stage) (order : List Lane) (b : Buffers) (capacity : Nat)
    (old : Storage) (bounded : s.Bounded)
    (sources : ∀ k, s.limit k ≤ b.capacity k) (output : s.step.guard ≤ capacity)
    (perm : order.Perm s.step.grid.lanes) :
    (shader s).run b capacity (order.map s.step.grid.globalId) old =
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
    rw [List.foldlM_cons, thread_sound s b capacity old id bounded sources output
      (launched id (by simp))]
    exact ih _ fun x hx => launched x (List.mem_cons_of_mem _ hx)

end Scone.Metal
