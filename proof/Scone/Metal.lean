import Scone.Accesses
import Scone.Extrema
import Scone.Half
import Scone.Memory

/- The Metal source of a stage. The checker writes the complete shader itself
and compares bytes with the text that the backend gives to the Metal compiler.
Here is what that text means, and a proof that it is the checked stage. -/
namespace Scone.Metal

/-! ## The part of the language that stages use -/

-- The type of the data is int or float, which is the same in the whole shader, or half.
inductive Ty where
  | uint
  | data (type : Precision)
  | bool

-- The operators that all numbers have. The extrema are calls of helpers.
inductive Operator where
  | plus
  | minus
  | times

-- Each constructor is one closed form of the text, with its own parentheses.
-- No rule of precedence is needed to read it. The data are int in these examples.
inductive Expr : Ty → Type where
  | thread : Expr .uint                                 -- global_id.x
  | rows : Expr .uint                                   -- group_count.y
  | term : Expr .uint                                   -- v1, the counter of the loop after v0
  | number (n : Word) : Expr .uint                      -- 65u
  | binary (op : Operator) (a b : Expr .uint) : Expr .uint -- (a + b)
  | quotient (a b : Expr .uint) : Expr .uint            -- k_div(a, b)
  | remainder (a b : Expr .uint) : Expr .uint           -- k_rem(a, b)
  | bits (a : Expr .uint) : Expr (.data .full)          -- as_type<int>(5u)
  -- k_int(k_uint(a) + k_uint(b)), k_min(a, b)
  | arith (op : Arith) (a b : Expr (.data .full)) : Expr (.data .full)
  | load {p : Precision} (k : Nat) (i : Expr .uint) : Expr (.data p) -- a0[i]
  | narrow (a : Expr (.data .full)) : Expr (.data .half) -- k_to_half(a)
  | widen (a : Expr (.data .half)) : Expr (.data .full) -- float(a)
  | less (a b : Expr .uint) : Expr .bool                -- (a < b)
  | both (a b : Expr .bool) : Expr .bool                -- (a && b)
  | choose (c : Expr .bool) (a b : Expr (.data .full)) : Expr (.data .full) -- (c ? a : b)

-- An int is a signed number, not its bits. as_type converts between them.
def asInt (bits : Word) : Int := bits.toInt
def asUint (n : Int) : Word := BitVec.ofInt 32 n

variable {t : Element}

abbrev Data : Element → Type
  | .i32 => Int
  | .f32 => F32

-- A number of the program in a variable of the shader, and back. A half is also the f32
-- number that it stands for.
def hold : {t : Element} → t.Number → Data t
  | .i32, bits => asInt bits
  | .f32, x => x
def number : {t : Element} → Data t → t.Number
  | .i32, n => asUint n
  | .f32, x => x

def Operator.apply : Operator → Word → Word → Word
  | .plus, a, b => a + b
  | .minus, a, b => a - b
  | .times, a, b => a * b

-- The bodies of the helpers for int.
def kMin (a b : Int) : Int := if b < a then b else a
def kMax (a b : Int) : Int := if a < b then b else a

def Operator.arith : Operator → Arith
  | .plus => .add
  | .minus => .sub
  | .times => .mul

-- From here on no number of binary16 is the closest one.
def beyond : Real → Bool
  | .nan => false
  | .infinite _ => true
  | .finite _ n => decide (65520 * 2^1074 ≤ n)

-- What the device gives for a single `+`, `-` or `*` of float, and for the conversions. The
-- proofs do not know how it computes this: `Rounds` is the assumption that it follows the
-- rules of f32.
class Device where
  single : Operator → F32 → F32 → F32
  narrow : F32 → F32                   -- half(x)
  widen : F32 → F32                    -- float(x), for a half
  beyond : F32 → Bool                  -- fabs(x) >= 65520.0f

-- Nothing is assumed about half(x) for the finite numbers that lead to an infinity. The Metal
-- compiler drops this conversion and the one back in some places, and then the number stays.
class Rounds [Device] (t : Element) : Prop where
  exact : t = .f32 → ∀ (o : Operator) (x y : F32), Device.single o x y = F32.apply o.arith x y
  narrow : t = .f32 → ∀ x : F32, (∀ a n, x.real = .finite a n → n < 65520 * 2^1074) →
    Device.narrow x = Arithmetic.half x
  widen : t = .f32 → ∀ x : F32, Device.widen x = x
  beyond : t = .f32 → ∀ x : F32, Device.beyond x = Metal.beyond x.real

-- Nothing is assumed for i32.
instance [Device] : Rounds .i32 := ⟨nofun, nofun, nofun, nofun⟩

variable [Device]

-- copysign(INFINITY, x)
def infinityLike (x : F32) : F32 := .word (encode (match x.real with
  | .nan => .nan
  | .infinite a | .finite a _ => .infinite a))

-- The body of k_to_half.
def kHalf (x : F32) : F32 := if Device.beyond x then Device.narrow (infinityLike x) else Device.narrow x

def narrow : {t : Element} → Data t → Data t
  | .i32, n => n
  | .f32, x => kHalf x
def widen : {t : Element} → Data t → Data t
  | .i32, n => n
  | .f32, x => Device.widen x

-- Signed overflow is undefined, so i32 numbers are added as unsigned ones. An
-- operation on float is a single one of the device, since nothing may contract it with
-- another one: see the pragma, and the options of the compiler. The helpers k_minimum and
-- k_maximum are in Extrema.lean, and any bits of a NaN lead to the same result.
def compute (op : Arith) : {t : Element} → Data t → Data t → Data t
  | .i32, a, b => match op with
    | .add => asInt (Operator.plus.apply (asUint a) (asUint b))
    | .sub => asInt (Operator.minus.apply (asUint a) (asUint b))
    | .mul => asInt (Operator.times.apply (asUint a) (asUint b))
    | .minimum => kMin a b
    | .maximum => kMax a b
  | .f32, a, b => match op with
    | .add => Device.single .plus a b
    | .sub => Device.single .minus a b
    | .mul => Device.single .times a b
    | .minimum => F32.word (kOrdered a.1 b.1 true)
    | .maximum => F32.word (kOrdered a.1 b.1 false)

omit [Device] in
theorem number_hold (x : t.Number) : number (hold x) = x := by
  cases t with
  | i32 => exact BitVec.ofInt_toInt
  | f32 => rfl

theorem compute_hold [Rounds t] (op : Arith) (x y : t.Number) :
    compute op (hold x) (hold y) = hold (op.apply x y) := by
  cases t with
  | i32 =>
    have wraps (o : Operator) : asInt (o.apply (asUint (asInt x)) (asUint (asInt y))) =
        asInt (o.apply x y) := by
      rw [show asUint (asInt x) = x from BitVec.ofInt_toInt,
        show asUint (asInt y) = y from BitVec.ofInt_toInt]
    cases op with
    | add => exact wraps .plus
    | sub => exact wraps .minus
    | mul => exact wraps .times
    | minimum => exact (apply_ite asInt (y.toInt < x.toInt) y x).symm
    | maximum => exact (apply_ite asInt (x.toInt < y.toInt) y x).symm
  | f32 =>
    have bits : ∀ z : F32, F32.word z.1 = z := fun z => Subtype.ext z.2
    cases op with
    | add => exact Rounds.exact rfl .plus x y
    | sub => exact Rounds.exact rfl .minus x y
    | mul => exact Rounds.exact rfl .times x y
    | minimum => exact (kOrdered_sound x.1 y.1 true).trans (by rw [bits, bits]; rfl)
    | maximum => exact (kOrdered_sound x.1 y.1 false).trans (by rw [bits, bits]; rfl)

omit [Device] in
private theorem infinite_real (a : Bool) : (F32.word (encode (.infinite a))).real = .infinite a := by
  cases a <;> decide +kernel

set_option exponentiation.threshold 1200 in
theorem kHalf_sound [Rounds .f32] (x : F32) : kHalf x = Arithmetic.half x := by
  unfold kHalf
  rw [Rounds.beyond (t := .f32) rfl]
  cases real : x.real with
  | nan => exact Rounds.narrow (t := .f32) rfl x (by rw [real]; exact nofun)
  | infinite a =>
    have same : infinityLike x = F32.word (encode (.infinite a)) := by rw [infinityLike, real]
    rw [if_pos (by rfl), Rounds.narrow (t := .f32) rfl _ (by rw [same, infinite_real]; exact nofun), same]
    show F32.ofF16 (encode16 (F32.real _).half) = F32.ofF16 (encode16 x.real.half)
    rw [infinite_real, real]
  | finite a n =>
    by_cases far : 65520 * 2^1074 ≤ n
    · have same : infinityLike x = F32.word (encode (.infinite a)) := by rw [infinityLike, real]
      rw [if_pos (by simpa [beyond] using far), Rounds.narrow (t := .f32) rfl _
        (by rw [same, infinite_real]; exact nofun), same]
      show F32.ofF16 (encode16 (F32.real _).half) = F32.ofF16 (encode16 x.real.half)
      rw [infinite_real, real]
      simp only [Real.half, (half_infinite a n).mpr far]
    · rw [if_neg (by simpa [beyond] using far)]
      refine Rounds.narrow (t := .f32) rfl x fun b m h => ?_
      rw [real] at h
      cases h
      omega

theorem narrow_hold [Rounds t] (x : t.Number) : narrow (hold x) = hold (Arithmetic.half x) := by
  cases t with
  | i32 => rfl
  | f32 => exact kHalf_sound x

theorem widen_hold [Rounds t] (x : t.Number) : widen (hold x) = hold x := by
  cases t with
  | i32 => rfl
  | f32 => exact Rounds.widen (t := .f32) rfl x

abbrev Ty.Value (t : Element) : Ty → Type
  | .uint => Word
  | .data _ => Data t
  | .bool => Bool

-- The operators / and % have no defined result for a zero divisor, so the
-- helpers never use them with one. These are the bodies of the helpers, with
-- isZero b for uint(b == 0u).
def divide (a b : Word) : Option Word := if b = 0 then none else some (a / b)
def modulo (a b : Word) : Option Word := if b = 0 then none else some (a % b)
def isZero (b : Word) : Word := if b = 0 then 1 else 0
def kDiv (a b : Word) : Option Word := do return (← divide a (b ||| isZero b)) &&& (isZero b - 1)
def kRem (a b : Word) : Option Word := modulo a (b ||| isZero b)

omit [Device] in
theorem kDiv_eq (a b : Word) (h : b ≠ 0) : kDiv a b = some (a / b) := by
  have ones : (0 : Word) - 1 = BitVec.allOnes 32 := rfl
  have same : b ||| (0 : Word) = b := BitVec.or_zero
  simp only [kDiv, isZero, if_neg h, same, divide, ones, Option.bind_eq_bind,
    Option.bind_some, Option.pure_def, BitVec.and_allOnes]

omit [Device] in
theorem kRem_eq (a b : Word) (h : b ≠ 0) : kRem a b = some (a % b) := by
  have same : b ||| (0 : Word) = b := BitVec.or_zero
  simp only [kRem, isZero, if_neg h, same, modulo]

-- Bound buffers: how many elements each has, of which type, and all of them.
structure Buffers (α : Type) where
  capacity : Nat → Nat
  types : List Precision
  data : Nat → Storage α

-- What a thread knows when it evaluates an expression. Only the body of a loop
-- has a counter.
structure Registers where
  thread : Word
  rows : Word
  term : Option Word := none

-- What the evaluation of an expression does: loads of the element i of the
-- buffer k, one after another, and then a result. Other threads can access the
-- memory between two loads. A load has the type of the expression, which must be that of
-- the buffer: no conversion is hidden here.
inductive Reads (α β : Type) where
  | value (x : β)
  | undefined
  | load (p : Precision) (k i : Nat) (next : α → Reads α β)

def Reads.bind : Reads α β → (β → Reads α γ) → Reads α γ
  | .value x, f => f x
  | .undefined, _ => .undefined
  | .load p k i next, f => .load p k i fun x => (next x).bind f

instance : Monad (Reads α) where
  pure := .value
  bind := .bind

def Reads.of : Option β → Reads α β
  | some x => .value x
  | none => .undefined

-- The operator ?: evaluates only the operand that it selects, and && its second
-- one only if the first is true. Unsigned arithmetic wraps.
def Expr.reads (r : Registers) : {y : Ty} → Expr y → Reads (t.Number) (y.Value t)
  | _, .thread => .value r.thread
  | _, .rows => .value r.rows
  | _, .term => .of r.term
  | _, .number n => .value n
  | _, .binary op x y => do return op.apply (← x.reads r) (← y.reads r)
  | _, .quotient x y => do .of (kDiv (← x.reads r) (← y.reads r))
  | _, .remainder x y => do .of (kRem (← x.reads r) (← y.reads r))
  | _, .bits x => do return hold (Arithmetic.word (← x.reads r))
  | _, .arith op x y => do return compute op (← x.reads r) (← y.reads r)
  | _, .load (p := p) k i => do
    let j ← i.reads r
    .load p k j.toNat fun x => .value (hold x)
  | _, .narrow x => do return Metal.narrow (← x.reads r)
  | _, .widen x => do return Metal.widen (← x.reads r)
  | _, .less x y => do return decide ((← x.reads r).toNat < (← y.reads r).toNat)
  | _, .both x y => do if (← x.reads r) then y.reads r else .value false
  | _, .choose c x y => do if (← c.reads r) then x.reads r else y.reads r

-- The result if nothing changes the buffers. A load outside of a buffer is
-- undefined behavior.
def Reads.eval (b : Buffers α) : Reads α β → Option β
  | .value x => some x
  | .undefined => none
  | .load p k i next =>
    if b.types[k]? = some p ∧ i < b.capacity k then (next (b.data k i)).eval b else none

-- One of the sums of a thread, with the number of its variable:
--   if (inside) a2[element] = k_int(k_uint(v0) + 0);
--   if (inside) a2[element] = k_to_half((v0 + 0));
structure Sum where
  term : Expr (.data .full)
  element : Expr .uint
  inside : Option (Expr .bool)

inductive Body where
  | value {p : Precision} (value : Expr (.data p))      -- a2[global_id.x] = value;
  -- A loop up to this end, then the stores. They round the sums if the output has type half.
  | sums (out : Precision) (last : Word) (sums : List Sum)

structure Shader where
  sources : List Precision                              -- device const float *a0, or half
  guard : Word
  body : Body

-- The output has the type of the value.
def Body.type : Body → Precision
  | .value (p := p) _ => p
  | .sums out .. => out

-- The number with these bits, see `Element.hidden`.
def constant : Element → Word → Expr (.data .full)
  | .i32, n => .bits (.number n)
  | .f32, n => .bits (.binary .plus (.number n) (.binary .minus .rows (.number 1)))

-- The body of the loop:
--   v0 = k_int(k_uint(v0) + k_uint(term));
--   v1 = k_int(k_uint(v1) + k_uint(term));
def advance (r : Registers) : List (Expr (.data .full)) → List (Data t) →
    Reads (t.Number) (List (Data t))
  | e :: es, v :: vs => do
    let x ← e.reads r
    let rest ← advance r es vs
    return compute .add v x :: rest
  | _, _ => .value []

-- The loop, from any value of its counter: for (; v2 < end; ++v2) { ... }
def loop (r : Registers) (terms : List (Expr (.data .full))) (last : Word) (vs : List (Data t)) (count : Word) :
    Reads (t.Number) (List (Data t)) :=
  if count.toNat < last.toNat then do
    let vs ← advance { r with term := some count } terms vs
    loop r terms last vs (count + 1)
  else .value vs
termination_by last.toNat - count.toNat
decreasing_by
  have := last.isLt
  have : (count + 1).toNat = count.toNat + 1 := by
    rw [BitVec.toNat_add]; exact Nat.mod_eq_of_lt (by simp; omega)
  omega

-- A buffer is a range of the memory of the device. The shader says which type its numbers
-- have. An access past the end is undefined behavior.
structure Range where
  start : Nat
  length : Nat

def Range.store [Arithmetic α] (output : Range) (p : Precision) (i : Nat) (x : α) (next : Thread (Cell α)) : Thread (Cell α) :=
  if (i+1) * p.cells ≤ output.length then p.store (output.start + i * p.cells) x next else .undefined

def Reads.andThen [DecidableEq α] (types : List Precision) (sources : Nat → Range) (finish : β → Thread (Cell α)) :
    Reads α β → Thread (Cell α)
  | .value x => finish x
  | .undefined => .undefined
  | .load p k i next =>
    if types[k]? = some p ∧ (i+1) * p.cells ≤ (sources k).length then
      p.load ((sources k).start + i * p.cells) fun x => (next x).andThen types sources finish
    else .undefined

def Sum.test (s : Sum) (r : Registers) : Reads (t.Number) Bool := match s.inside with
  | none => .value true
  | some c => c.reads r

-- A full number as one of the output.
def convert : Precision → Data t → Data t
  | .full, v => v
  | .half, v => narrow v

-- The statements after the loop, with the final value of each sum.
def finish (types : List Precision) (sources : Nat → Range) (output : Range) (p : Precision) (r : Registers) :
    List (Sum × Data t) → Thread (Cell t.Number)
  | [] => .done
  | (s, v) :: rest =>
    (s.test r).andThen types sources fun inside =>
      if inside then (s.element.reads r).andThen types sources fun i =>
        output.store p i.toNat (number v) (finish types sources output p r rest)
      else finish types sources output p r rest

-- One thread of the grid: if (global_id.x < guard) { body }
def Shader.thread (s : Shader) (sources : Nat → Range) (output : Range) (rows id : Nat) :
    Thread (Cell t.Number) :=
  let r : Registers := { thread := BitVec.ofNat 32 id, rows := BitVec.ofNat 32 rows }
  if r.thread.toNat < s.guard.toNat then match s.body with
    | .value (p := p) value => (value.reads r).andThen s.sources sources fun v =>
      output.store p r.thread.toNat (number v) .done
    | .sums out last sums => ((constant t 0).reads r).andThen s.sources sources fun zero =>
      (loop r (sums.map Sum.term) last (sums.map fun _ => zero) 0).andThen s.sources sources fun vs =>
        finish s.sources sources output out r (sums.zip (vs.map fun v => convert out (compute .add v zero)))
  else .done

-- All threads of a grid at the same time, see `Threads.step`.
def Shader.run (s : Shader) (sources : Nat → Range) (output : Range) (grid : Grid)
    (turns : List Nat) (m : Flat (Cell t.Number)) : Option (Flat (Cell t.Number)) :=
  Threads.run ⟨m, grid.gx * grid.tx, s.thread sources output grid.gy⟩ turns

-- The addresses that an expression reads, at most two for each number.
def Expr.loads : {y : Ty} → Expr y → Nat
  | _, .thread | _, .rows | _, .term | _, .number _ => 0
  | _, .binary _ a b | _, .quotient a b | _, .remainder a b | _, .arith _ a b | _, .less a b
  | _, .both a b => a.loads + b.loads
  | _, .bits a | _, .narrow a | _, .widen a => a.loads
  | _, .load _ i => i.loads + 2
  | _, .choose c a b => c.loads + (a.loads + b.loads)

def Sum.accesses (s : Sum) : Nat := (match s.inside with | none => 0 | some c => c.loads) + (s.element.loads + 2)

-- No thread has more accesses than this.
def Shader.accesses (s : Shader) : Nat := match s.body with
  | .value value => value.loads + 2
  | .sums _ last sums => last.toNat * (sums.map (·.term.loads)).sum + (sums.map Sum.accesses).sum

/-! ## The text -/

def Operator.symbol : Operator → String
  | .plus => " + "
  | .minus => " - "
  | .times => " * "

def Element.metal : Element → String
  | .i32 => "int"
  | .f32 => "float"

def Precision.metal (t : Element) : Precision → String
  | .full => Element.metal t
  | .half => "half"

def Element.combine (op : Arith) (a b : String) (t : Element) : String :=
  let wrapped (o : Operator) := match t with
    | .i32 => "k_int(k_uint(" ++ a ++ ")" ++ o.symbol ++ "k_uint(" ++ b ++ "))"
    | .f32 => "(" ++ a ++ o.symbol ++ b ++ ")"
  let call (name : String) := name ++ "(" ++ a ++ ", " ++ b ++ ")"
  match op with
  | .add => wrapped .plus
  | .sub => wrapped .minus
  | .mul => wrapped .times
  | .minimum => call (match t with | .i32 => "k_min" | .f32 => "k_minimum")
  | .maximum => call (match t with | .i32 => "k_max" | .f32 => "k_maximum")

-- The variables of the sums are v0, v1 and so on, and the counter follows them.
def Expr.text (t : Element) (sums : Nat) : {y : Ty} → Expr y → String
  | _, .thread => "global_id.x"
  | _, .rows => "group_count.y"
  | _, .term => s!"v{sums}"
  | _, .number n => s!"{n.toNat}u"
  | _, .binary op a b => "(" ++ a.text t sums ++ op.symbol ++ b.text t sums ++ ")"
  | _, .quotient a b => "k_div(" ++ a.text t sums ++ ", " ++ b.text t sums ++ ")"
  | _, .remainder a b => "k_rem(" ++ a.text t sums ++ ", " ++ b.text t sums ++ ")"
  | _, .bits a => s!"as_type<{Element.metal t}>(" ++ a.text t sums ++ ")"
  | _, .arith op a b => Element.combine op (a.text t sums) (b.text t sums) t
  | _, .load k i => s!"a{k}[" ++ i.text t sums ++ "]"
  | _, .narrow a => "k_to_half(" ++ a.text t sums ++ ")"
  | _, .widen a => s!"{Element.metal t}(" ++ a.text t sums ++ ")"
  | _, .less a b => "(" ++ a.text t sums ++ " < " ++ b.text t sums ++ ")"
  | _, .both a b => "(" ++ a.text t sums ++ " && " ++ b.text t sums ++ ")"
  | _, .choose c a b => "(" ++ c.text t sums ++ " ? " ++ a.text t sums ++ " : " ++ b.text t sums ++ ")"

-- The backend writes those helpers that the expression calls, also through
-- others. It has each of the two divisions for uint and for int.
inductive Helper where
  | convert
  | quotient
  | remainder
  | narrow
  | minimum
  | maximum
  deriving DecidableEq

def Element.helper (op : Arith) (t : Element) : List Helper := match op with
  | .add | .sub | .mul => if t = .i32 then [.convert] else []
  | .minimum => [.minimum]
  | .maximum => [.maximum]

def Expr.calls (t : Element) : {y : Ty} → Expr y → List Helper
  | _, .thread | _, .rows | _, .term | _, .number _ => []
  | _, .binary _ a b | _, .less a b | _, .both a b => a.calls t ++ b.calls t
  | _, .quotient a b => .quotient :: (a.calls t ++ b.calls t)
  | _, .remainder a b => .remainder :: (a.calls t ++ b.calls t)
  | _, .arith op a b => Element.helper op t ++ (a.calls t ++ b.calls t)
  | _, .narrow a => .narrow :: a.calls t
  | _, .bits a | _, .load _ a | _, .widen a => a.calls t
  | _, .choose c a b => c.calls t ++ (a.calls t ++ b.calls t)

-- The helpers for float read the bits. They make subnormal numbers zeros, and
-- compare integers. Extrema.lean has the meaning of k_flush and k_ordered.
def helpers (t : Element) (calls : List Helper) : String :=
  let quotient := calls.contains .quotient
  let remainder := calls.contains .remainder
  let minimum := calls.contains .minimum
  let maximum := calls.contains .maximum
  (if calls.contains .convert || quotient || remainder then
    "inline int k_int(uint x) { return as_type<int>(x); }\n" ++
    "inline uint k_uint(int x) { return as_type<uint>(x); }\n" else "") ++
  (if t = .f32 && (minimum || maximum) then
    "inline float k_flush(float x) {\n" ++
    "  const uint bits = as_type<uint>(x);\n" ++
    "  return as_type<float>((bits & 0x7fffffffu) < 0x00800000u ? bits & 0x80000000u\n" ++
    "                                                           : bits);\n}\n" else "") ++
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
    "inline int k_rem(int a, int b) { return a % k_divisor(b); }\n" else "") ++
  (if calls.contains .narrow then
    "// Values beyond the half range become infinite in the conversion too, but the\n" ++
    "// Metal compiler drops a conversion to half and back where an integer parameter\n" ++
    "// was converted to float before. The comparison keeps it.\n" ++
    "inline half k_to_half(float x) {\n" ++
    "  return fabs(x) >= 65520.0f ? half(copysign(INFINITY, x)) : half(x);\n}\n" else "") ++
  match t with
  | .i32 =>
    (if minimum then
      "template <typename T> inline T k_min(T a, T b) { return b < a ? b : a; }\n" else "") ++
    (if maximum then
      "template <typename T> inline T k_max(T a, T b) { return a < b ? b : a; }\n" else "")
  | .f32 =>
    (if minimum || maximum then
      "// Integers compare the bits, so that no order of floats is left to the Metal\n" ++
      "// compiler: -0 is less than +0, and a NaN is the result.\n" ++
      "inline float k_ordered(float a, float b, bool least) {\n" ++
      "  const int x = as_type<int>(k_flush(a)), y = as_type<int>(k_flush(b));\n" ++
      "  const int p = x ^ (x >> 31 & 0x7fffffff), q = y ^ (y >> 31 & 0x7fffffff);\n" ++
      "  const bool first = least ? p < q : q < p;\n" ++
      "  const bool nan = (x & 0x7fffffff) > 0x7f800000;\n" ++
      "  const bool other = (y & 0x7fffffff) > 0x7f800000;\n" ++
      "  return as_type<float>(nan || (first && !other) ? x : y);\n}\n" else "") ++
    (if minimum then
      "inline float k_minimum(float a, float b) { return k_ordered(a, b, true); }\n" else "") ++
    (if maximum then
      "inline float k_maximum(float a, float b) { return k_ordered(a, b, false); }\n" else "")

def Shader.calls (t : Element) (s : Shader) : List Helper := match s.body with
  | .value value => value.calls t
  | .sums out _ sums => (if out = .half then [.narrow] else []) ++ (if t = .i32 then [.convert] else []) ++ sums.flatMap fun x =>
    x.term.calls t ++ (x.element.calls t ++ (match x.inside with | none => [] | some c => c.calls t))

-- The statements of an active thread.
def Shader.statements (t : Element) (s : Shader) : String := match s.body with
  | .value value => s!"    a{s.sources.length}[global_id.x] = " ++ value.text t 0 ++ ";\n"
  | .sums out last sums =>
    let n := sums.length
    let zero := (constant t 0).text t n
    String.join ((List.range n).map fun i => s!"    {Element.metal t} v{i} = " ++ zero ++ ";\n") ++
    s!"    const uint v{n}_end = {last.toNat}u;\n" ++
    s!"    for (uint v{n} = 0u; v{n} < v{n}_end; ++v{n}) " ++ "{\n" ++
    String.join (sums.zipIdx.map fun (x, i) =>
      s!"      v{i} = " ++ Element.combine .add s!"v{i}" (x.term.text t n) t ++ ";\n") ++ "    }\n" ++
    String.join (sums.zipIdx.map fun (x, i) =>
      let total := Element.combine .add s!"v{i}" zero t
      let store := s!"a{s.sources.length}[" ++ x.element.text t n ++ "] = " ++
        (match out with | .full => total | .half => "k_to_half(" ++ total ++ ")") ++ ";\n"
      match x.inside with
      | none => "    " ++ store
      | some c => "    if (" ++ c.text t n ++ ") {\n      " ++ store ++ "    }\n")

def Shader.text (t : Element) (s : Shader) : String :=
  let n := s.sources.length
  "#include <metal_stdlib>\nusing namespace metal;\n#pragma STDC FP_CONTRACT OFF\n" ++
  helpers t (s.calls t) ++
  "kernel void compute_kernel(\n" ++
  String.join (s.sources.zipIdx.map fun (p, k) =>
    s!"    device const {Precision.metal t p} *a{k} [[buffer({k})]],\n") ++
  s!"    device {Precision.metal t s.body.type} *a{n} [[buffer({n})]],\n" ++
  s!"    constant uint *arguments [[buffer({n+1})]],\n" ++
  "    uint3 global_id [[thread_position_in_grid]],\n" ++
  "    uint3 local_id [[thread_position_in_threadgroup]],\n" ++
  "    uint3 group_id [[threadgroup_position_in_grid]],\n" ++
  "    uint3 group_count [[threadgroups_per_grid]],\n" ++
  "    uint local_index [[thread_index_in_threadgroup]]) {\n" ++
  s!"  if ((global_id.x < {s.guard.toNat}u)) " ++ "{\n" ++
  s.statements t ++ "  }\n}\n"

/-! ## The shader of a stage -/

def index : Index → Expr .uint
  | .thread => .thread
  | .term => .term
  | .number n => .number (BitVec.ofNat 32 n)
  | .plus a b => .binary .plus (index a) (index b)
  | .times a n => .binary .times (index a) (.number (BitVec.ofNat 32 n))
  | .quotient a n => .quotient (index a) (.number (BitVec.ofNat 32 n))
  | .remainder a n => .remainder (index a) (.number (BitVec.ofNat 32 n))

-- The expression of type p. No formula of a checked stage leads to the last case.
def translate (t : Element) : (p : Precision) → Formula → Expr (.data p)
  | _, .load k e => .load k (index e)
  | .full, .constant v => constant t v
  | .full, .binary op a b => .arith op (translate t .full a) (translate t .full b)
  | .full, .padded e n =>
    .choose (.less (index e) (.number (BitVec.ofNat 32 n))) (.load 0 (index e)) (constant t 0)
  | .full, .cast _ x => .widen (translate t .half x)
  | .half, .cast _ x => .narrow (translate t .full x)
  | .half, _ => .narrow (constant t 0)

def test (x : Index × Nat) : Expr .bool := .less (index x.1) (.number (BitVec.ofNat 32 x.2))

def tests : List (Index × Nat) → Option (Expr .bool)
  | [] => none
  | x :: xs => some (xs.foldl (fun c x => .both c (test x)) (test x))

def sum (t : Element) (l : Lane) : Sum := ⟨translate t .full l.formula, index l.element, tests l.inside⟩

def shader (t : Element) (s : Stage) : Shader :=
  ⟨s.types, BitVec.ofNat 32 s.step.points.thread, match s.step.terms with
    | none => .value (translate t s.out s.formula)
    | some n => .sums s.out (BitVec.ofNat 32 n) ((s.step.lanes s.formula).map (sum t))⟩

-- Host stages have no Metal source.
def source (t : Element) (s : Stage) : String := if s.step.gpu then (shader t s).text t else ""

def validateSources (t : Element) (stages : List Stage) (sources : List String) : Bool :=
  decide (sources = stages.map (source t))

/-! ## The shader computes the stage -/

omit [Device] in
private theorem toNat_small {n : Nat} (h : n < 2^32) : (BitVec.ofNat 32 n).toNat = n := by
  rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt h]

omit [Device] in
private theorem not_zero {n : Nat} (some_ : 0 < n) (h : n < 2^32) : BitVec.ofNat 32 n ≠ 0 := by
  intro e
  have := congrArg BitVec.toNat e
  rw [toNat_small h] at this
  exact absurd this (by simp; omega)

omit [Device] in
theorem eval_bind (b : Buffers α) (x : Reads α β) (f : β → Reads α γ) :
    (x >>= f).eval b = (x.eval b).bind fun v => (f v).eval b := by
  show (x.bind f).eval b = _
  induction x with
  | value x => rfl
  | undefined => rfl
  | load p k i next ih =>
    simp only [Reads.bind, Reads.eval]
    split
    · exact ih _
    · rfl

omit [Device] in
theorem eval_pure (b : Buffers α) (x : β) : (pure x : Reads α β).eval b = some x := rfl

omit [Device] in
theorem eval_value (b : Buffers α) (x : β) : (Reads.value x : Reads α β).eval b = some x := rfl

omit [Device] in
theorem eval_load (b : Buffers α) (p : Precision) (k i : Nat) (next : α → Reads α β)
    (type : b.types[k]? = some p) (inside : i < b.capacity k) :
    (Reads.load p k i next).eval b = (next (b.data k i)).eval b := if_pos ⟨type, inside⟩

omit [Device] in
theorem eval_of (b : Buffers α) (x : Option β) : (Reads.of x : Reads α β).eval b = x := by
  cases x <;> rfl

-- The registers of a thread at a point. A shader without a loop has no counter.
def Registers.At (r : Registers) (p : Point) (counts : Bool) : Prop :=
  r.thread = BitVec.ofNat 32 p.thread ∧ r.rows = 1 ∧ (counts = true → r.term = some (BitVec.ofNat 32 p.term))

omit [Device] in
private theorem at_left {r : Registers} {p : Point} {x y : Bool} (h : r.At p (x || y)) :
    r.At p x := ⟨h.1, h.2.1, fun e => h.2.2 (by simp [e])⟩

omit [Device] in
private theorem at_right {r : Registers} {p : Point} {x y : Bool} (h : r.At p (x || y)) :
    r.At p y := ⟨h.1, h.2.1, fun e => h.2.2 (by simp [e])⟩

-- Nothing wraps, since all parts of an index that fits are 32-bit words.
theorem index_sound (b : Buffers (t.Number)) (r : Registers) (limit p : Point) (active : p.Below limit)
    (e : Index) (fits : e.fits limit = true) (known : r.At p e.counts) :
    ((index e).reads r).eval b = some (BitVec.ofNat 32 (e.eval p)) := by
  induction e with
  | thread => exact congrArg some known.1
  | term => exact (eval_of b r.term).trans (known.2.2 rfl)
  | number n => rfl
  | plus x y hx hy =>
    simp only [Index.fits, Bool.and_eq_true] at fits
    simp only [index, Expr.reads, eval_bind, eval_pure, hx fits.2.1 (at_left known),
      hy fits.2.2 (at_right known), Index.eval, Option.bind_some, BitVec.ofNat_add]
    rfl
  | times x n hx =>
    simp only [Index.fits, Bool.and_eq_true] at fits
    simp only [index, Expr.reads, eval_bind, eval_pure, eval_value, hx fits.2.1 known,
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
theorem constant_sound (b : Buffers (t.Number)) (r : Registers) (one : r.rows = 1) (v : Word) :
    ((constant t v).reads r).eval b = some (hold (Arithmetic.word v)) := by
  cases t with
  | i32 => rfl
  | f32 =>
    simp only [constant, Expr.reads, eval_bind, eval_pure, one]
    exact congrArg (fun w => some (hold (Arithmetic.word w))) (BitVec.add_zero v)

-- Wrapping on the unsigned bits is the arithmetic of the source language, and
-- every load that a selected branch performs is inside of its buffer.
theorem translate_sound [Rounds t] (b : Buffers (t.Number)) (r : Registers) (limit p : Point) (f : Formula)
    (q : Precision) (typed : f.typed b.types q = true)
    (active : p.Below limit) (fits : f.fits limit = true) (known : r.At p f.counts)
    (inside : ∀ k j, f.reads p k j → j < b.capacity k) :
    ((translate t q f).reads r).eval b = some (hold (f.evalAt b.data p)) := by
  induction f generalizing q with
  | load k e =>
    have bound := inside k _ ⟨rfl, rfl⟩
    have type : b.types[k]? = some q := by simpa [Formula.typed] using typed
    have same : translate t q (.load k e) = .load k (index e) := by cases q <;> rfl
    simp only [Formula.fits] at fits
    simp only [same, Expr.reads, eval_bind, index_sound b r limit p active e fits known,
      Option.bind_some, toNat_small (e.eval_small limit p active fits), eval_load b q k _ _ type bound,
      eval_value, Formula.evalAt]
  | constant v =>
    obtain rfl : q = .full := by simpa [Formula.typed] using typed
    exact constant_sound b r known.2.1 v
  | binary op x y hx hy =>
    simp only [Formula.typed, Bool.and_eq_true, beq_iff_eq] at typed
    obtain ⟨rfl, tx, ty⟩ := typed
    simp only [Formula.fits, Bool.and_eq_true] at fits
    simp only [translate, Expr.reads, eval_bind, eval_pure,
      hx .full tx fits.1 (at_left known) (fun k j h => inside k j (.inl h)),
      hy .full ty fits.2 (at_right known) (fun k j h => inside k j (.inr h)), Formula.evalAt,
      Option.bind_some, compute_hold]
  | cast to x hx =>
    simp only [Formula.typed, Bool.and_eq_true, beq_iff_eq] at typed
    obtain ⟨rfl, tx⟩ := typed
    have hx := hx _ tx fits known inside
    cases q with
    | full =>
      simp only [Precision.other] at hx
      simp only [translate, Expr.reads, eval_bind, eval_pure, hx, Option.bind_some, widen_hold,
        Formula.evalAt, Precision.round]
    | half =>
      simp only [Precision.other] at hx
      simp only [translate, Expr.reads, eval_bind, eval_pure, hx, Option.bind_some, narrow_hold,
        Formula.evalAt, Precision.round]
  | padded e n =>
    simp only [Formula.typed, Bool.and_eq_true, beq_iff_eq] at typed
    obtain ⟨rfl, type⟩ := typed
    simp only [Formula.fits, Bool.and_eq_true, decide_eq_true_eq] at fits
    have small := e.eval_small limit p active fits.1
    have bound := fun live => inside 0 _ ⟨rfl, rfl, live⟩
    have index := index_sound b r limit p active e fits.1 known
    simp only [translate, Expr.reads, eval_bind, eval_pure, eval_value, index, toNat_small small,
      toNat_small fits.2, Formula.evalAt, Option.bind_some]
    by_cases live : e.eval p < n
    · simp only [live, decide_true, if_true, eval_bind, index, Option.bind_some, toNat_small small,
        eval_load b .full 0 _ _ type (bound live), eval_value]
    · simp only [live, decide_false, Bool.false_eq_true, if_false]
      exact constant_sound b r known.2.1 0

-- Below the limit no index wraps, and all loads are in the buffers.
def Fetches (b : Buffers α) (limit : Point) (f : Formula) : Prop :=
  f.typed b.types .full = true ∧ f.fits limit = true ∧ ∀ p, p.Below limit → ∀ k j, f.reads p k j → j < b.capacity k

-- One turn of the loop adds one term to each sum.
theorem advance_sound [Rounds t] (b : Buffers (t.Number)) (r : Registers) (limit p : Point) (active : p.Below limit)
    (known : r.At p true) (ls : List Lane) (sound : ∀ l ∈ ls, Fetches b limit l.formula)
    (total : Lane → t.Number) :
    (advance r (ls.map fun l => translate t .full l.formula) (ls.map fun l => hold (total l))).eval b =
      some (ls.map fun l => hold (Arith.add.apply (total l) (l.formula.evalAt b.data p))) := by
  induction ls with
  | nil => rfl
  | cons l ls ih =>
    obtain ⟨typed, fits, inside⟩ := sound l (by simp)
    simp only [List.map_cons, advance, eval_bind, eval_pure]
    rw [translate_sound b r limit p l.formula .full typed active fits ⟨known.1, known.2.1, fun _ => known.2.2 rfl⟩
        (inside p active), ih fun x hx => sound x (List.mem_cons_of_mem _ hx)]
    simp only [Option.bind_some, compute_hold]

-- The loop adds the terms from its counter up to the end.
theorem loop_sound [Rounds t] (b : Buffers (t.Number)) (limit : Point) (ls : List Lane)
    (sound : ∀ l ∈ ls, Fetches b limit l.formula) (n i : Nat) (small : n < 2^31)
    (points : ∀ k < n, Point.Below ⟨i, k⟩ limit) (k : Nat) (below : k ≤ n) (total : Lane → t.Number) :
    (loop ⟨BitVec.ofNat 32 i, 1, none⟩ (ls.map fun l => translate t .full l.formula) (BitVec.ofNat 32 n)
        (ls.map fun l => hold (total l)) (BitVec.ofNat 32 k)).eval b =
      some (ls.map fun l => hold ((List.range' k (n - k)).foldl
        (fun total k => Arith.add.apply total (l.formula.evalAt b.data ⟨i, k⟩)) (total l))) := by
  generalize left : n - k = m
  induction m generalizing k total with
  | zero =>
    rw [loop, toNat_small (by omega), toNat_small (by omega), if_neg (by omega)]
    rfl
  | succ m ih =>
    rw [loop, toNat_small (by omega), toNat_small (by omega), if_pos (by omega), eval_bind,
      advance_sound b _ limit ⟨i, k⟩ (points k (by omega)) ⟨rfl, rfl, fun _ => rfl⟩ ls sound total]
    have next : BitVec.ofNat 32 k + 1 = BitVec.ofNat 32 (k+1) := (BitVec.ofNat_add k 1).symm
    simp only [Option.bind_some, next]
    rw [ih (k+1) (by omega) _ (by omega)]
    simp only [List.range'_succ, List.foldl_cons]

/-! ## All threads of a stage -/

section
variable [DecidableEq α] (types : List Precision)

omit [Device] in
theorem andThen_bind (sources : Nat → Range) (x : Reads α β) (f : β → Reads α γ)
    (finish : γ → Thread (Cell α)) :
    (x >>= f).andThen types sources finish = x.andThen types sources fun v => (f v).andThen types sources finish := by
  show (x.bind f).andThen types sources finish = _
  induction x with
  | value x => rfl
  | undefined => rfl
  | load p k i next ih => simp only [Reads.bind, Reads.andThen, ih]

-- With the memory of a thread alone, the loads give the value, and all of them are
-- in the checked parts of the sources.
omit [Device] in
theorem andThen_sound {R W : Nat → Prop} (sources : Nat → Range) (finish : β → Thread (Cell α))
    (m : Flat (Cell α)) (limit : Nat → Nat) (data : Nat → Nat → α) (x : Reads α β) (v : β)
    (value : x.eval ⟨limit, types, data⟩ = some v)
    (stored : ∀ k i p, types[k]? = some p → i < limit k →
      m.element p ((sources k).start + i * p.cells) = some (data k i))
    (room : ∀ k p, types[k]? = some p → limit k * p.cells ≤ (sources k).length)
    (reads : ∀ k i p, types[k]? = some p → i < limit k → ∀ a, (sources k).start + i * p.cells ≤ a →
      a < (sources k).start + i * p.cells + p.cells → R a) (next : (finish v).Within R W m) :
    (x.andThen types sources finish).Within R W m ∧
      (x.andThen types sources finish).alone m = (finish v).alone m := by
  induction x with
  | value x =>
    obtain rfl := Option.some.inj value
    exact ⟨next, rfl⟩
  | undefined => contradiction
  | load p k i f ih =>
    simp only [Reads.eval] at value
    split at value
    · rename_i inside
      obtain ⟨within, result⟩ := ih _ value
      have fits := Nat.le_trans (Nat.mul_le_mul_right p.cells (Nat.succ_le_of_lt inside.2)) (room k p inside.1)
      rw [Reads.andThen, if_pos ⟨inside.1, fits⟩]
      obtain ⟨within', result'⟩ := load_alone p _ (fun x => (f x).andThen types sources finish) m _
        (stored k i p inside.1 inside.2) (reads k i p inside.1 inside.2) within
      exact ⟨within', result'.trans result⟩
    · contradiction

omit [Device] in
theorem of_ends (sources : Nat → Range) (finish : β → Thread (Cell α)) (n : Nat) (x : Option β)
    (h : ∀ v, (finish v).Ends n) : ((Reads.of x).andThen types sources finish).Ends n := by
  cases x with
  | none => cases n <;> trivial
  | some v => exact h v
end

variable (types : List Precision)

theorem reads_ends (sources : Nat → Range) (r : Registers) {y : Ty} (e : Expr y) (n : Nat)
    (finish : y.Value t → Thread (Cell t.Number)) (h : ∀ v, (finish v).Ends n) :
    ((e.reads r).andThen types sources finish).Ends (e.loads + n) := by
  induction e generalizing n with
  | thread | rows | number => rw [Expr.loads, Nat.zero_add]; exact h _
  | term => rw [Expr.loads, Nat.zero_add]; exact of_ends types sources finish n _ h
  | binary _ a b ha hb | arith _ a b ha hb | less a b ha hb =>
    simp only [Expr.reads, andThen_bind, Expr.loads, Nat.add_assoc]
    exact ha _ _ fun _ => hb _ _ fun _ => h _
  | quotient a b ha hb | remainder a b ha hb =>
    simp only [Expr.reads, andThen_bind, Expr.loads, Nat.add_assoc]
    exact ha _ _ fun _ => hb _ _ fun _ => of_ends types sources finish n _ h
  | bits a ha | narrow a ha | widen a ha =>
    simp only [Expr.reads, andThen_bind, Expr.loads]
    exact ha _ _ fun _ => h _
  | load k i hi =>
    simp only [Expr.reads, andThen_bind, Expr.loads, Nat.add_assoc]
    refine hi _ _ fun j => ?_
    rw [Reads.andThen]
    split
    · exact load_ends _ _ _ n fun x => h _
    · cases 2 + n <;> trivial
  | both a b ha hb =>
    simp only [Expr.reads, andThen_bind, Expr.loads, Nat.add_assoc]
    refine ha _ _ fun v => ?_
    cases v with
    | true => exact hb _ _ h
    | false => exact (h false).more (by omega)
  | choose c a b hc ha hb =>
    simp only [Expr.reads, andThen_bind, Expr.loads, Nat.add_assoc]
    refine hc _ _ fun v => ?_
    cases v with
    | true => exact (ha _ _ h).more (by omega)
    | false => exact (hb _ _ h).more (by omega)

-- An expression without loads.
omit [Device] in
theorem andThen_value [DecidableEq α] (sources : Nat → Range) (finish : β → Thread (Cell α)) (x : Reads α β) (v : β)
    (value : ∀ data, x.eval ⟨fun _ => 0, types, data⟩ = some v) (some_ : Nonempty α) :
    x.andThen types sources finish = finish v := by
  obtain ⟨a⟩ := some_
  have value := value fun _ _ => a
  cases x with
  | value x => exact congrArg finish (Option.some.inj value)
  | undefined => contradiction
  | load p k i f => simp [Reads.eval] at value

theorem advance_ends (sources : Nat → Range) (r : Registers) (terms : List (Expr (.data .full))) (n : Nat)
    (vs : List (Data t)) (finish : List (Data t) → Thread (Cell t.Number)) (h : ∀ v, (finish v).Ends n) :
    ((advance r terms vs).andThen types sources finish).Ends ((terms.map Expr.loads).sum + n) := by
  induction terms generalizing vs finish with
  | nil => simpa [advance, Reads.andThen] using h []
  | cons e es ih =>
    cases vs with
    | nil => exact (h []).more (by omega)
    | cons v vs =>
      simp only [advance, andThen_bind, List.map_cons, List.sum_cons, Nat.add_assoc]
      exact reads_ends types sources r e _ _ fun x => ih vs _ fun rest => h _

theorem loop_ends (sources : Nat → Range) (r : Registers) (terms : List (Expr (.data .full))) (last : Word)
    (n : Nat) (finish : List (Data t) → Thread (Cell t.Number)) (h : ∀ v, (finish v).Ends n) (left : Nat)
    (vs : List (Data t)) (count : Word) (enough : last.toNat - count.toNat = left) :
    ((loop r terms last vs count).andThen types sources finish).Ends (left * (terms.map Expr.loads).sum + n) := by
  induction left generalizing vs count with
  | zero =>
    rw [loop, if_neg (by omega), Nat.zero_mul, Nat.zero_add]
    exact h vs
  | succ left ih =>
    have := last.isLt
    have next : (count + 1).toNat = count.toNat + 1 := by
      rw [BitVec.toNat_add]; exact Nat.mod_eq_of_lt (by simp; omega)
    rw [loop, if_pos (by omega), andThen_bind, Nat.succ_mul, Nat.add_comm (left * _), Nat.add_assoc]
    exact advance_ends types sources _ terms _ _ _ fun vs => ih _ _ (by omega)

omit [Device] in
theorem range_ends [Arithmetic α] (output : Range) (p : Precision) (i : Nat) (x : α) (next : Thread (Cell α)) (n : Nat)
    (h : next.Ends n) : (output.store p i x next).Ends (2 + n) := by
  unfold Range.store
  split
  · exact store_ends p _ x next n h
  · cases 2 + n <;> trivial

theorem finish_ends (sources : Nat → Range) (output : Range) (p : Precision) (r : Registers) (sums : List Sum)
    (vs : List (Data t)) :
    (finish types sources output p r (sums.zip vs)).Ends (sums.map Sum.accesses).sum := by
  induction sums generalizing vs with
  | nil => trivial
  | cons s sums ih =>
    cases vs with
    | nil => cases ((s :: sums).map Sum.accesses).sum <;> trivial
    | cons v vs =>
      simp only [List.zip_cons_cons, finish, List.map_cons, List.sum_cons, Sum.accesses, Nat.add_assoc]
      have rest : ∀ inside : Bool, Thread.Ends (s.element.loads + (2 + (sums.map Sum.accesses).sum))
          (if inside then (s.element.reads r).andThen types sources fun i =>
            output.store p i.toNat (number v) (finish types sources output p r (sums.zip vs))
          else finish types sources output p r (sums.zip vs)) := by
        intro inside
        split
        · refine reads_ends types sources r s.element _ _ fun i => ?_
          exact range_ends _ _ _ _ _ _ (ih vs)
        · exact (ih vs).more (by omega)
      unfold Sum.test
      cases s.inside with
      | none => simpa [Reads.andThen] using rest true
      | some c => exact reads_ends types sources r c _ _ rest

omit [Device] in
theorem constant_loads (t : Element) (v : Word) : (constant t v).loads = 0 := by cases t <;> rfl

theorem thread_ends (s : Shader) (sources : Nat → Range) (output : Range) (rows id : Nat) :
    (s.thread sources output rows id : Thread (Cell t.Number)).Ends s.accesses := by
  unfold Shader.thread
  simp only
  split
  case isFalse => cases s.accesses <;> trivial
  unfold Shader.accesses
  cases s.body with
  | value value => exact reads_ends _ sources _ value 2 _ fun v => range_ends _ _ _ _ _ 0 trivial
  | sums out last sums =>
    let r : Registers := ⟨BitVec.ofNat 32 id, BitVec.ofNat 32 rows, none⟩
    have work (zero : Data t) := loop_ends s.sources sources r (sums.map Sum.term) last _
      (fun vs => finish s.sources sources output out r (sums.zip (vs.map fun v => convert out (compute .add v zero))))
      (fun vs => finish_ends s.sources sources output out r sums _) last.toNat (sums.map fun _ => zero) 0 rfl
    have := reads_ends s.sources sources r (constant t 0) _ _ work
    rw [constant_loads, Nat.zero_add, List.map_map] at this
    exact this

-- The addresses that the threads of a stage use: the checked parts of all
-- sources, and the elements of the output that belong to the thread.
def Loads (s : Stage) (sources : Nat → Range) (_ a : Nat) : Prop :=
  ∃ k i p, s.types[k]? = some p ∧ i < s.limit k ∧ (sources k).start + i * p.cells ≤ a ∧
    a < (sources k).start + i * p.cells + p.cells
def Stores (s : Stage) (output : Range) (id a : Nat) : Prop :=
  ∃ e, e < s.step.guard ∧ s.step.owner e = id ∧ output.start + e * s.out.cells ≤ a ∧
    a < output.start + e * s.out.cells + s.out.cells

theorem tests_sound (b : Buffers (t.Number)) (r : Registers) (limit : Point) (id : Nat)
    (active : Point.Below ⟨id, 0⟩ limit) (known : r.At ⟨id, 0⟩ false) (l : Lane)
    (fits : ∀ x ∈ l.inside, x.1.fits limit = true ∧ x.2 < 2^32) (plain : ∀ x ∈ l.inside, x.1.counts = false) :
    ((sum t l).test (t := t) r).eval b = some (decide (l.holds id)) := by
  have one : ∀ x ∈ l.inside, ((test x).reads (t := t) r).eval b =
      some (decide (x.1.eval ⟨id, 0⟩ < x.2)) := by
    intro x hx
    obtain ⟨fit, small⟩ := fits x hx
    simp only [test, Expr.reads, eval_bind, eval_pure, eval_value,
      index_sound b r limit ⟨id, 0⟩ active x.1 fit (by rw [plain x hx]; exact known), Option.bind_some,
      toNat_small small, toNat_small (x.1.eval_small limit _ active fit)]
  have all : ∀ (xs : List (Index × Nat)) (c : Expr .bool) (v : Bool),
      (∀ x ∈ xs, ((test x).reads (t := t) r).eval b = some (decide (x.1.eval ⟨id, 0⟩ < x.2))) →
      (c.reads (t := t) r).eval b = some v →
      ((xs.foldl (fun c x => .both c (test x)) c).reads (t := t) r).eval b =
        some (v && decide (∀ x ∈ xs, x.1.eval ⟨id, 0⟩ < x.2)) := by
    intro xs
    induction xs with
    | nil => intro c v _ h; simpa using h
    | cons x xs ih =>
      intro c v each h
      rw [List.foldl_cons, ih _ (v && decide (x.1.eval ⟨id, 0⟩ < x.2))
        (fun y hy => each y (List.mem_cons_of_mem _ hy))]
      · simp only [List.mem_cons, forall_eq_or_imp, Bool.decide_and, Bool.and_assoc]
      · simp only [Expr.reads, eval_bind, h, Option.bind_some]
        cases v with
        | true => simpa using each x (by simp)
        | false => rfl
  have whole : ∀ xs : List (Index × Nat),
      (∀ x ∈ xs, ((test x).reads (t := t) r).eval b = some (decide (x.1.eval ⟨id, 0⟩ < x.2))) →
      (match tests xs with
        | none => (.value true : Reads (t.Number) Bool)
        | some c => c.reads r).eval b = some (decide (∀ x ∈ xs, x.1.eval ⟨id, 0⟩ < x.2)) := by
    intro xs one
    cases xs with
    | nil => simp [tests, eval_value]
    | cons x xs =>
      simp only [tests]
      rw [all xs (test x) _ (fun y hy => one y (List.mem_cons_of_mem _ hy)) (one x (by simp))]
      simp only [List.mem_cons, forall_eq_or_imp, Bool.decide_and]
  exact whole l.inside one

-- The stores of a thread, for the final values of its lanes.
theorem finish_sound {R W : Nat → Prop} (types : List Precision) (sources : Nat → Range) (output : Range) (p : Precision) (r : Registers)
    (limit : Point) (id : Nat) (active : Point.Below ⟨id, 0⟩ limit) (known : r.At ⟨id, 0⟩ false)
    (value : Nat → t.Number) (final : Lane → t.Number) (ls : List Lane)
    (fits : ∀ l ∈ ls, l.element.fits limit = true ∧ ∀ x ∈ l.inside, x.1.fits limit = true ∧ x.2 < 2^32)
    (plain : ∀ l ∈ ls, l.element.counts = false ∧ ∀ x ∈ l.inside, x.1.counts = false)
    (own : ∀ l ∈ ls, l.holds id → (l.place id + 1) * p.cells ≤ output.length ∧
      (∀ a, output.start + l.place id * p.cells ≤ a →
        a < output.start + l.place id * p.cells + p.cells → W a) ∧
      final l = value (l.place id)) (m : Flat (Cell t.Number)) :
    let thread := finish types sources output p r (ls.map fun l => (sum t l, hold (final l)))
    thread.Within R W m ∧
      (∀ l ∈ ls, l.holds id → (thread.alone m).element p (output.start + l.place id * p.cells) =
        some (p.round (value (l.place id)))) ∧
      ∀ a, (∀ l ∈ ls, l.holds id → a < output.start + l.place id * p.cells ∨
        output.start + l.place id * p.cells + p.cells ≤ a) → thread.alone m a = m a := by
  induction ls generalizing m with
  | nil => exact ⟨trivial, fun _ h => by simp at h, fun _ _ => rfl⟩
  | cons l ls ih =>
    have fit := fits l (by simp)
    have free := plain l (by simp)
    have ih := ih (fun x hx => fits x (List.mem_cons_of_mem _ hx))
      (fun x hx => plain x (List.mem_cons_of_mem _ hx)) (fun x hx => own x (List.mem_cons_of_mem _ hx))
    simp only [List.map_cons, finish]
    rw [andThen_value types sources _ _ (decide (l.holds id))
      (fun data => tests_sound _ r limit id active known l fit.2 free.2) ⟨zero⟩]
    by_cases holds : l.holds id
    · obtain ⟨room, mine, eq⟩ := own l (by simp) holds
      simp only [holds, decide_true, if_true, show (sum t l).element = index l.element from rfl]
      rw [andThen_value types sources _ _ (BitVec.ofNat 32 (l.place id))
        (fun data => index_sound _ r limit ⟨id, 0⟩ active l.element fit.1 (by rw [free.1]; exact known)) ⟨zero⟩]
      simp only [toNat_small (show l.place id < 2^32 from l.element.eval_small limit _ active fit.1),
        Range.store, if_pos room, number_hold]
      obtain ⟨within, stored, rest⟩ :=
        ih (m.put p (output.start + l.place id * p.cells) (final l))
      obtain ⟨within, result⟩ := store_alone p _ (final l) _ m mine within
      refine ⟨within, fun x hx h => ?_, fun a other => ?_⟩
      · rw [result]
        rcases List.mem_cons.mp hx with rfl | hx
        · by_cases again : ∃ y ∈ ls, y.holds id ∧ y.place id = x.place id
          · obtain ⟨y, hy, hold, same⟩ := again
            have := stored y hy hold
            rwa [same] at this
          · rw [Flat.element_congr _ _ _ _ fun b low high => rest b fun y hy hold =>
              Precision.disjoint p _ (fun same => again ⟨y, hy, hold, same.symm⟩) low high,
              Flat.element_put, eq]
        · exact stored x hx h
      · rw [result, rest a fun y hy => other y (List.mem_cons_of_mem _ hy),
          Flat.put_rest _ _ _ _ _ (other l (by simp) holds)]
    · simp only [holds, decide_false, Bool.false_eq_true, if_false]
      obtain ⟨within, stored, rest⟩ := ih m
      refine ⟨within, fun x hx h => ?_, fun a other => rest a fun y hy => other y (List.mem_cons_of_mem _ hy)⟩
      rcases List.mem_cons.mp hx with rfl | hx
      · exact absurd h holds
      · exact stored x hx h

-- The live numbers of every source are in memory, with the type that the stage expects.
def Stored (s : Stage) (sources : Nat → Range) (m : Flat (Cell t.Number)) (data : Nat → Nat → t.Number) : Prop :=
  ∀ k i p, s.types[k]? = some p → i < s.limit k →
    m.element p ((sources k).start + i * p.cells) = some (data k i)

def Room (s : Stage) (sources : Nat → Range) : Prop :=
  ∀ k p, s.types[k]? = some p → s.limit k * p.cells ≤ (sources k).length

theorem convert_hold [Rounds t] (p : Precision) (x : t.Number) : convert p (hold x) = hold (p.round x) := by
  cases p with
  | full => rfl
  | half => exact narrow_hold x

theorem thread_sound [Rounds t] (s : Stage) (sources : Nat → Range) (output : Range) (m : Flat (Cell t.Number))
    (data : Nat → Nat → t.Number) (stored : Stored s sources m data) (bounded : s.Bounded)
    (room : Room s sources) (space : s.step.guard * s.out.cells ≤ output.length) (id : Nat)
    (launched : id < s.step.groups * width s.step.gpu) :
    ((shader t s).thread sources output 1 id).Within (Loads s sources id) (Stores s output id) m ∧
    ∀ e < s.step.guard, s.step.owner e = id →
      (((shader t s).thread sources output 1 id).alone m).element s.out (output.start + e * s.out.cells) =
        some (s.out.round (s.value data e)) := by
  have word := Nat.lt_trans launched bounded.indexed
  have guard := Nat.lt_of_le_of_lt bounded.launched bounded.indexed
  have same : (shader t s).guard = BitVec.ofNat 32 s.step.points.thread := rfl
  simp only [Shader.thread, same, show BitVec.ofNat 32 1 = 1 from rfl, toNat_small word,
    toNat_small guard]
  by_cases active : id < s.step.points.thread
  case neg =>
    rw [if_neg active]
    refine ⟨trivial, fun e inside mine => absurd (lane_covered s bounded e inside).1 ?_⟩
    rwa [mine]
  rw [if_pos active]
  let b : Buffers (t.Number) := ⟨s.limit, s.types, data⟩
  have lanes := bounded.sized.2.2.2
  simp only [shader]
  cases terms : s.step.terms with
  | none =>
    have plain : s.step.columns = 0 := by
      apply Decidable.byContradiction
      intro tiled
      have divided := bounded.divided
      simp only [Step.Divided, if_neg tiled] at divided
      simp [Step.terms, divided.2.1] at terms
    have active : id < s.step.guard := by simpa [Step.points, plain] using active
    have value := translate_sound b ⟨BitVec.ofNat 32 id, 1, none⟩ s.step.limit ⟨id, 0⟩ s.formula
      s.out (by simpa [Stage.Typed, Stage.inner, terms] using bounded.typed) ((s.step.below id active).1 terms) bounded.sized.1
      ⟨rfl, rfl, fun counts => absurd counts (by simp [bounded.sized.2.2.1 terms])⟩
      fun k j h => bounded.inside _ k j ((s.step.below id active).1 terms) h
    have fits : (id + 1) * s.out.cells ≤ output.length :=
      Nat.le_trans (Nat.mul_le_mul_right _ active) space
    simp only [Range.store, if_pos fits]
    obtain ⟨mine, stores⟩ := store_alone (R := Loads s sources id) (W := Stores s output id) s.out
      (output.start + id * s.out.cells) (number (hold (s.formula.evalAt data ⟨id, 0⟩))) .done m
      (fun a low high => ⟨id, active, by simp [Step.owner, plain], low, high⟩) trivial
    obtain ⟨within, result⟩ := andThen_sound s.types (R := Loads s sources id) (W := Stores s output id)
      sources (fun v => s.out.store (output.start + id * s.out.cells) (number v) .done) m s.limit data _ _ value
      stored room (fun k i p type inside a low high => ⟨k, i, p, type, inside, low, high⟩) mine
    refine ⟨within, fun e _ own => ?_⟩
    obtain rfl : e = id := by simpa [Step.owner, plain] using own
    rw [result, stores, Thread.alone, Flat.element_put]
    simp [number_hold, Stage.value, Stage.exact, terms]
  | some n =>
    have small : n < 2^31 := by simpa [terms] using bounded.sized.2.1
    have full : s.formula.typed s.types .full = true := by
      simpa [Stage.Typed, Stage.inner, terms] using bounded.typed
    have fetches : ∀ l ∈ s.step.lanes s.formula, Fetches b s.step.points l.formula := by
      intro l member
      have fits := lanes l member
      simp only [Lane.fits, Bool.and_eq_true] at fits
      exact ⟨(lane_typed s.step s.formula l member s.types .full).trans full,
        fits.1.1, lane_reads s bounded l member⟩
    have points : ∀ k < n, Point.Below ⟨id, k⟩ s.step.points := fun k hk =>
      ⟨active, by simpa [Step.points, terms] using hk⟩
    have start := constant_sound b ⟨BitVec.ofNat 32 id, 1, none⟩ rfl 0
    have sums := loop_sound b s.step.points (s.step.lanes s.formula) fetches n id small points 0
      (Nat.zero_le _) fun _ => zero
    -- The end of a lane is the element of the stage at its place.
    let final (l : Lane) : t.Number :=
      s.out.round (Arith.add.apply (fold n fun k => l.formula.evalAt b.data ⟨id, k⟩) zero)
    have last : ((s.step.lanes s.formula).map (sum t)).zip
        (((s.step.lanes s.formula).map fun l => hold ((List.range' 0 (n - 0)).foldl
          (fun total k => Arith.add.apply total (l.formula.evalAt b.data ⟨id, k⟩)) zero)).map
          fun v => convert s.out (compute .add v (hold (zero : t.Number)))) =
        (s.step.lanes s.formula).map fun l => (sum t l, hold (final l)) := by
      simp only [List.map_map, List.zip_map', Function.comp_def, compute_hold, convert_hold, final, fold,
        List.range_eq_range', Nat.sub_zero]
    have flat : ∀ l ∈ s.step.lanes s.formula, l.element.fits ⟨s.step.points.thread, 1⟩ = true ∧
        ∀ x ∈ l.inside, x.1.fits ⟨s.step.points.thread, 1⟩ = true ∧ x.2 < 2^32 := by
      intro l member
      have fits := lanes l member
      obtain ⟨element, tests⟩ := lane_counts _ _ l member
      simp only [Lane.fits, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at fits
      exact ⟨(l.element.fits_term _ 1 _ element).2.trans fits.1.2,
        fun x hx => ⟨(x.1.fits_term _ 1 _ (tests x hx)).2.trans (fits.2 x hx).1, (fits.2 x hx).2⟩⟩
    obtain ⟨within, result, _⟩ := finish_sound (R := Loads s sources id) (W := Stores s output id)
      s.types sources output s.out ⟨BitVec.ofNat 32 id, 1, none⟩ ⟨s.step.points.thread, 1⟩ id ⟨active, Nat.one_pos⟩
      ⟨rfl, rfl, fun h => by contradiction⟩ (s.value b.data) final (s.step.lanes s.formula)
      flat (lane_counts s.step s.formula)
      (fun l member holds => by
        obtain ⟨inside, own, value⟩ := lane_sound (α := t.Number) s bounded l member id active holds
        refine ⟨Nat.le_trans (Nat.mul_le_mul_right _ inside) space,
          fun a low high => ⟨_, inside, own, low, high⟩, ?_⟩
        simp only [final, Stage.value, Stage.exact, terms, value]) m
    dsimp only
    rw [andThen_value s.types sources _ _ (hold (zero : t.Number))
      (fun data => constant_sound _ ⟨BitVec.ofNat 32 id, 1, none⟩ rfl 0) ⟨zero⟩]
    have terms_ : ((s.step.lanes s.formula).map (sum t)).map Sum.term =
        (s.step.lanes s.formula).map fun l => translate t .full l.formula := List.map_map
    have zeros : (((s.step.lanes s.formula).map (sum t)).map fun _ => hold (zero : t.Number)) =
        (s.step.lanes s.formula).map fun _ => hold zero := List.map_map
    rw [terms_, zeros]
    obtain ⟨before, same⟩ := andThen_sound s.types (R := Loads s sources id) (W := Stores s output id)
      sources (fun vs => finish s.types sources output s.out ⟨BitVec.ofNat 32 id, 1, none⟩
        (((s.step.lanes s.formula).map (sum t)).zip (vs.map fun v =>
          convert s.out (compute .add v (hold (zero : t.Number))))))
      m s.limit data _ _ sums stored room
      (fun k i p type inside a low high => ⟨k, i, p, type, inside, low, high⟩)
      (by dsimp only; rw [last]; exact within)
    refine ⟨before, fun e inside own => ?_⟩
    refine (congrArg (Flat.element · s.out _) same).trans ?_
    dsimp only
    rw [last]
    obtain ⟨_, l, member, holds, place⟩ := lane_covered s bounded e inside
    rw [own] at holds place
    rw [← place]
    rw [result l member holds]

-- For every order of all loads and stores, no two threads race, and the output has
-- the values of the stage. All other memory stays as it is.
theorem run_sound [Rounds t] (s : Stage) (sources : Nat → Range) (output : Range) (turns : List Nat)
    (m : Flat (Cell t.Number)) (data : Nat → Nat → t.Number) (stored : Stored s sources m data)
    (bounded : s.Bounded) (room : Room s sources) (space : s.step.guard * s.out.cells ≤ output.length)
    (apart : ∀ k p i j, s.types[k]? = some p → i < s.limit k * p.cells → j < output.length →
      (sources k).start + i ≠ output.start + j)
    (enough : ∀ id < s.step.groups * width s.step.gpu, (shader t s).accesses ≤ turns.count id) :
    ∃ m', (shader t s).run sources output s.step.grid turns m = some m' ∧
      (∀ i < s.step.guard, m'.element s.out (output.start + i * s.out.cells) = some (s.out.round (s.value data i))) ∧
      ∀ a, a < output.start ∨ output.start + s.step.guard * s.out.cells ≤ a → m' a = m a := by
  have sound := thread_sound s sources output m data stored bounded room space
  obtain ⟨m', run, own, rest⟩ := race_free (R := Loads s sources) (W := Stores s output)
    ⟨m, s.step.groups * width s.step.gpu, (shader t s).thread sources output 1⟩
    (by
      rintro i j a hi hj ne ⟨e, inside, own, low, high⟩
      have part := s.out.inside inside
      constructor
      · rintro ⟨k, l, p, type, below, low', high'⟩
        have part' := p.inside below
        exact apart k p (a - (sources k).start) (a - output.start) type (by omega) (by omega) (by omega)
      · rintro ⟨e', _, own', low', high'⟩
        by_cases same : e = e'
        · exact ne (own.symm.trans (same ▸ own'))
        · have := s.out.disjoint output.start same low high
          omega)
    (fun i hi => (sound i hi).1) turns
    fun i hi => (thread_ends _ _ _ _ _).more (enough i hi)
  refine ⟨m', run, fun e inside => ?_, fun a outside => ?_⟩
  · have launched := Nat.lt_of_lt_of_le (lane_covered s bounded e inside).1 bounded.launched
    rw [Flat.element_congr _ _ _ _ fun a low high => own _ launched a ⟨e, inside, rfl, low, high⟩]
    exact (sound _ launched).2 e inside rfl
  · refine rest a fun i _ ⟨e, inside, _, low, high⟩ => ?_
    have part := s.out.inside inside
    omega

end Scone.Metal
