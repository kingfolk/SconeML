import Scone.Rounding

/- The f32 operations of the host. OCaml computes with numbers of binary64, and rounds the
result a second time, to binary32. This file has the text of the two functions that do
this, says what their few forms mean, and proves that they give the bits of Float.lean. -/
namespace Scone

-- Lean computes powers of two up to this one when it compares terms.
set_option exponentiation.threshold 3200

/-! ## Rounding to a multiple -/

theorem nearest_unique (n k q : Nat) (below : 2 * (q * 2^k) ≤ 2*n + 2^k)
    (above : 2*n ≤ 2 * (q * 2^k) + 2^k) (even : 2 * (q * 2^k) = 2*n + 2^k → q % 2 = 0)
    (even' : 2*n = 2 * (q * 2^k) + 2^k → q % 2 = 0) : nearest n k = q := by
  obtain ⟨a, b, c, d⟩ := nearest_spec n k
  have pos := Nat.two_pow_pos k
  generalize nearest n k = p at *
  generalize 2^k = K at *
  rcases Nat.lt_trichotomy p q with less | same | more
  · have := Nat.mul_le_mul_right K less
    rw [Nat.succ_mul] at this
    have : q = p + 1 := by
      apply Nat.le_antisymm _ less
      apply Nat.le_of_not_lt
      intro far
      have := Nat.mul_le_mul_right K far
      rw [Nat.succ_mul, Nat.succ_mul] at this
      omega
    omega
  · exact same
  · have := Nat.mul_le_mul_right K more
    rw [Nat.succ_mul] at this
    have : p = q + 1 := by
      apply Nat.le_antisymm _ more
      apply Nat.le_of_not_lt
      intro far
      have := Nat.mul_le_mul_right K far
      rw [Nat.succ_mul, Nat.succ_mul] at this
      omega
    omega

theorem nearest_scale (n k u : Nat) : nearest (n * 2^u) (k + u) = nearest n k := by
  have pos := Nat.two_pow_pos u
  obtain ⟨a, b, c, d⟩ := nearest_spec n k
  have scale : ∀ x, 2 * (x * 2^u) = 2*x * 2^u := fun x => (Nat.mul_assoc ..).symm
  have step : ∀ q, q * 2^(k+u) = q * 2^k * 2^u := fun q => by rw [Nat.pow_add, Nat.mul_assoc]
  apply nearest_unique <;> rw [step, scale, scale, Nat.pow_add, ← Nat.add_mul]
  · exact Nat.mul_le_mul_right _ a
  · exact Nat.mul_le_mul_right _ b
  · exact fun h => c (Nat.eq_of_mul_eq_mul_right pos h)
  · exact fun h => d (Nat.eq_of_mul_eq_mul_right pos h)

/-! ## Rounding twice -/

-- Rounding to a multiple of 2^j first changes nothing, if it does not lead to a number
-- halfway between two multiples of 2^k.
theorem nearest_twice (n j k : Nat) (finer : j + 1 ≤ k)
    (middle : ∀ c, nearest n j * 2^j = (2*c+1) * 2^(k-1) → nearest n j * 2^j = n) :
    nearest (nearest n j * 2^j) k = nearest n k := by
  obtain ⟨a, b, c, d⟩ := nearest_spec n k
  have whole : 2^k = 2 * 2^(k-1) := by rw [← Nat.pow_succ']; congr 1; omega
  have steps : 2^(k-1) = 2^(k-1-j) * 2^j := two_pow_split (by omega)
  generalize nearest n k = q at *
  have up : ∀ m, m * 2^(k-1) ≤ n → m * 2^(k-1) ≤ nearest n j * 2^j := fun m h => by
    rw [steps, ← Nat.mul_assoc] at h ⊢
    exact Nat.mul_le_mul_right _ (le_nearest _ _ _ h)
  have down : ∀ m, n ≤ m * 2^(k-1) → nearest n j * 2^j ≤ m * 2^(k-1) := fun m h => by
    rw [steps, ← Nat.mul_assoc] at h ⊢
    exact Nat.mul_le_mul_right _ (nearest_le _ _ _ h)
  have double : q * 2^k = 2*q * 2^(k-1) := by rw [whole, ← Nat.mul_assoc, Nat.mul_comm q 2]
  have next : (2*q+1) * 2^(k-1) = 2*q * 2^(k-1) + 2^(k-1) := Nat.succ_mul ..
  have high := down (2*q+1) (by rw [next]; omega)
  have low : 2*q * 2^(k-1) ≤ nearest n j * 2^j + 2^(k-1) := by
    cases q with
    | zero => omega
    | succ p =>
      have before : 2*(p+1) * 2^(k-1) = (2*p+1) * 2^(k-1) + 2^(k-1) := Nat.succ_mul (2*p+1) _
      have := up (2*p+1) (by omega)
      omega
  apply nearest_unique
  · omega
  · omega
  · intro tie
    cases q with
    | zero => rfl
    | succ p =>
      have before : 2*(p+1) * 2^(k-1) = (2*p+1) * 2^(k-1) + 2^(k-1) := Nat.succ_mul (2*p+1) _
      have := middle p (by omega)
      exact c (by omega)
  · intro tie
    have := middle q (by omega)
    exact d (by omega)

/-! ## Sums and products -/

-- A number with at most this many digits.
def Short (digits n : Nat) : Prop := ∃ m k, n = m * 2^k ∧ m < 2^digits

-- A short number that is large is a multiple of a large power of two.
theorem Short.multiple (digits l n : Nat) (short : Short digits n) (large : 2^(l+digits) ≤ n) :
    2^(l+1) ∣ n := by
  obtain ⟨m, k, rfl, small⟩ := short
  have : l + 1 ≤ k := by
    apply Nat.lt_of_not_le
    intro le
    have h1 : m * 2^k < 2^digits * 2^k := Nat.mul_lt_mul_of_pos_right small (Nat.two_pow_pos k)
    have h2 : 2^digits * 2^k ≤ 2^digits * 2^l :=
      Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by decide) le)
    rw [Nat.pow_add, Nat.mul_comm] at large
    omega
  rw [two_pow_split this, ← Nat.mul_assoc]
  exact Nat.dvd_mul_left ..

-- The exact sum or difference n of two numbers a and b with 24 digits, where a is not the
-- smaller one. If n has more than 53 digits, its first 53 are not halfway between two numbers
-- with 24 digits, unless they are all of n: b is so small then that they are those of a.
theorem sum_middle (l n a b : Nat) (low : 2^(l+53) ≤ n) (high : n < 2^(l+54))
    (order : b ≤ a) (sa : Short 24 a) (sb : Short 24 b) (sum : n = a + b ∨ a = n + b) (c : Nat)
    (middle : nearest n (l+1) * 2^(l+1) = (2*c+1) * 2^(l+29)) : nearest n (l+1) * 2^(l+1) = n := by
  have unit : ∀ k, 2^(l+k) = 2^k * 2^l := fun k => by rw [Nat.pow_add, Nat.mul_comm]
  have near := nearest_spec n (l+1)
  have least := le_nearest n (l+1) (2^52) (by rw [← Nat.pow_add, show 52 + (l+1) = l+53 by omega]; exact low)
  have least := Nat.mul_le_mul_right (2^(l+1)) least
  have coarse : 2^(l+52) ≤ a → 2^(l+29) ∣ a := Short.multiple 24 (l+28) a sa
  have coarser : 2^(l+53) ≤ a → 2^(l+30) ∣ a := Short.multiple 24 (l+29) a sa
  have fine : 2^(l+24) ≤ b → 2^(l+1) ∣ b := Short.multiple 24 l b sb
  have wide : 2^(l+52) ≤ a := by rw [unit] at low ⊢; omega
  have exact_ : 2^(l+1) ∣ b → nearest n (l+1) * 2^(l+1) = n := by
    intro hb
    have ha : 2^(l+1) ∣ a := Nat.dvd_trans (Nat.pow_dvd_pow 2 (by omega)) (coarse wide)
    have : 2^(l+1) ∣ n := by
      rcases sum with rfl | rfl
      · exact Nat.dvd_add ha hb
      · exact (Nat.dvd_add_left hb).mp ha
    obtain ⟨m, rfl⟩ := this
    rw [Nat.mul_comm _ m, nearest_multiple]
  by_cases small : 2^(l+24) ≤ b
  · exact exact_ (fine small)
  obtain ⟨d, hd⟩ := coarse wide
  generalize nearest n (l+1) * 2^(l+1) = n' at *
  rw [Nat.mul_comm] at hd
  have same : d = 2*c+1 := by
    have close : a < n' + 2^(l+29) ∧ n' < a + 2^(l+29) := by simp only [unit] at *; omega
    rw [middle, hd, ← Nat.succ_mul, ← Nat.succ_mul] at close
    have := Nat.lt_of_mul_lt_mul_right close.1
    have := Nat.lt_of_mul_lt_mul_right close.2
    omega
  subst same
  by_cases top : 2^(l+53) ≤ a
  · obtain ⟨e, he⟩ := coarser top
    rw [show 2^(l+30) = 2^(l+29) * 2 from Nat.pow_succ .., Nat.mul_assoc, Nat.mul_comm] at he
    have := Nat.eq_of_mul_eq_mul_right (Nat.two_pow_pos _) (hd.symm.trans he)
    omega
  · simp only [unit] at *; omega

-- The value of an exact result does not depend on the unit in which it is given.
theorem round_scale (f : Format) (u : Nat) (negative : Bool) (n : Nat) :
    f.round u negative (n * 2^u) = f.round 0 negative n := by
  by_cases zero_ : n = 0
  · subst zero_
    simp [Format.round, nearest]
  have : (n * 2^u).log2 = n.log2 + u := by
    apply log2_unique
    · rw [Nat.pow_add]; exact Nat.mul_le_mul_right _ (Nat.log2_self_le zero_)
    · rw [Nat.add_right_comm, Nat.pow_add]
      exact Nat.mul_lt_mul_of_pos_right Nat.lt_log2_self (Nat.two_pow_pos u)
  have widths : max (n.log2 + u - f.digits) (f.least + u) =
      max (n.log2 - f.digits) (f.least + 0) + u := by omega
  simp only [Format.round, this, widths, nearest_scale, Nat.add_sub_cancel, Nat.sub_zero]

theorem round_step (f : Format) (u : Nat) (negative : Bool) (n k : Nat)
    (step : max (n.log2 - f.digits) (f.least + u) = k) (fits : nearest n k * 2^(k-u) < 2^f.top) :
    f.round u negative n = .finite negative (nearest n k * 2^(k-u)) := by
  subst step
  exact if_pos fits

private theorem step64 (l : Nat) : max (l + 53 - binary64.digits) (binary64.least + 0) = l + 1 := by
  show max (l + 53 - 52) (0 + 0) = l + 1
  omega
private theorem step32 (l : Nat) (h : 895 ≤ l) :
    max (l + 53 - binary32.digits) (binary32.least + 0) = l + 30 := by
  show max (l + 53 - 23) (925 + 0) = l + 30
  omega

-- Two numbers that agree after rounding to 24 digits. The second one can be the next
-- power of two, which has one digit more.
private theorem round32_same (negative : Bool) (l n m : Nat) (h : 895 ≤ l) (size_ : n.log2 = l + 53)
    (least : 2^(l+53) ≤ m) (most : m ≤ 2^(l+54)) (same : nearest m (l+30) = nearest n (l+30)) :
    binary32.round 0 negative m = binary32.round 0 negative n := by
  unfold Format.round
  rw [size_, step32 l h]
  by_cases whole : m < 2^(l+54)
  · rw [log2_unique m (l+53) least whole, step32 l h]
    simp only [same]
  · have power : m = 2^(l+54) := Nat.le_antisymm most (Nat.le_of_not_lt whole)
    clear whole most least
    have next := step32 (l+1) (by omega)
    rw [show l + 1 + 53 = l + 54 by omega, show l + 1 + 30 = l + 31 by omega] at next
    have value : ∀ k ≤ l+54, nearest (2^(l+54)) k * 2^k = 2^(l+54) := fun k le => by
      rw [two_pow_split le, nearest_multiple]
    have here := value (l+31) (by omega)
    have there := value (l+30) (by omega)
    rw [← power] at here there
    rw [show m.log2 = l+54 by rw [power, Nat.log2_two_pow], next]
    simp only [Nat.sub_zero, here, ← same, there]

/-- A sum or difference that is not tiny is rounded to a number of binary64, and this
number leads to the same number of binary32. -/
theorem round_sum (negative : Bool) (n a b l : Nat) (large : 895 ≤ l) (small : l < 2000)
    (size_ : n.log2 = l + 53) (order : b ≤ a) (sa : Short 24 a) (sb : Short 24 b)
    (sum : n = a + b ∨ a = n + b) :
    ∃ m, binary64.round 0 negative n = .finite negative m ∧ 2^(l+53) ≤ m ∧
      binary32.round 0 negative m = binary32.round 0 negative n := by
  have some_ : n ≠ 0 := by rintro rfl; simp at size_
  have low : 2^(l+53) ≤ n := size_ ▸ Nat.log2_self_le some_
  have high : n < 2^(l+54) := by have := @Nat.lt_log2_self n; rwa [size_] at this
  have least : 2^(l+53) ≤ nearest n (l+1) * 2^(l+1) := by
    rw [two_pow_split (show l+1 ≤ l+53 by omega)] at low ⊢
    exact Nat.mul_le_mul_right _ (le_nearest _ _ _ low)
  have most : nearest n (l+1) * 2^(l+1) ≤ 2^(l+54) := by
    rw [two_pow_split (show l+1 ≤ l+54 by omega)] at high ⊢
    exact Nat.mul_le_mul_right _ (nearest_le _ _ _ (Nat.le_of_lt high))
  have fits : l + 54 < binary64.top := by show l + 54 < 1074 + 1024; omega
  refine ⟨nearest n (l+1) * 2^(l+1), round_step _ _ _ _ _ (size_ ▸ step64 l) ?_, least, ?_⟩
  · exact Nat.lt_of_le_of_lt most (Nat.pow_lt_pow_right (by decide) fits)
  · exact round32_same negative l n _ large size_ least most
      (nearest_twice n (l+1) (l+30) (by omega) fun c => sum_middle l n a b low high order sa sb sum c)

-- A number with few digits is not changed.
theorem round_exact (f : Format) (negative : Bool) (n w : Nat) (digits : n < 2^(f.digits+1))
    (coarse : f.least ≤ w) (small : n * 2^w < 2^f.top) :
    f.round 0 negative (n * 2^w) = .finite negative (n * 2^w) := by
  have bound : n * 2^w < 2^(f.digits+1+w) := by
    rw [Nat.pow_add]; exact Nat.mul_lt_mul_of_pos_right digits (Nat.two_pow_pos w)
  have width : max ((n * 2^w).log2 - f.digits) (f.least + 0) ≤ w := by
    by_cases some_ : n * 2^w = 0
    · rw [some_]; simp; exact coarse
    · have := (Nat.log2_lt some_).mpr bound; omega
  obtain ⟨c, multiple⟩ : ∃ c, n * 2^w = c * 2^(max ((n * 2^w).log2 - f.digits) (f.least + 0)) :=
    ⟨n * 2^(w - _), by rw [Nat.mul_assoc, ← two_pow_split width]⟩
  have value : ∀ k, n * 2^w = c * 2^k → nearest (n * 2^w) k * 2^(k-0) = n * 2^w := fun k form => by
    rw [form, nearest_multiple, Nat.sub_zero]
  rw [round_step f 0 negative _ _ rfl (by rw [value _ multiple]; exact small), value _ multiple]

theorem fits_zero : Fits 0 := ⟨0, 0, by rw [Nat.zero_mul], by decide, by decide, by decide⟩

theorem Fits.short {n : Nat} (fits : Fits n) : Short 24 n := by
  obtain ⟨m, k, value, digits, _⟩ := fits
  exact ⟨m, k + binary32.least, by rw [value, Nat.pow_add, Nat.mul_assoc], digits⟩

theorem Fits.multiple {n : Nat} (fits : Fits n) : 2^binary32.least ∣ n := by
  obtain ⟨m, k, value, _⟩ := fits
  exact ⟨m * 2^k, by rw [value, Nat.mul_comm]⟩

theorem Fits.small {n : Nat} (fits : Fits n) : n < 2^1202 := by
  obtain ⟨m, k, value, digits, range, _⟩ := fits
  have limit : 24 + (k + binary32.least) ≤ 1202 := by
    have : binary32.least = 925 := rfl
    omega
  have := Nat.mul_lt_mul_of_pos_right digits (Nat.two_pow_pos (k + binary32.least))
  rw [← Nat.pow_add, Nat.pow_add 2 k, ← Nat.mul_assoc, ← value] at this
  exact Nat.lt_of_lt_of_le this (Nat.pow_le_pow_right (by decide) limit)

theorem fits_exact (a : Bool) (n : Nat) (fits : Fits n) : binary32.round 0 a n = .finite a n := by
  obtain ⟨m, k, value, digits, range, _⟩ := fits
  have join : n = m * 2^(k + binary32.least) := by rw [value, Nat.pow_add, Nat.mul_assoc]
  have least : binary32.least = 925 := rfl
  have top : binary32.top = 1202 := rfl
  have limit : 24 + (k + binary32.least) ≤ binary32.top := by omega
  have small : m * 2^(k + binary32.least) < 2^binary32.top := by
    have := Nat.mul_lt_mul_of_pos_right digits (Nat.two_pow_pos (k + binary32.least))
    rw [← Nat.pow_add] at this
    exact Nat.lt_of_lt_of_le this (Nat.pow_le_pow_right (by decide) limit)
  rw [join]
  exact round_exact binary32 a m _ digits (Nat.le_add_left ..) small

/-! ## The forms of OCaml -/

namespace Host

-- An OCaml float is a number of binary64. These are the forms in the bodies of `flush`
-- and `apply`, where x and y are the operands, and op is the operation that `apply` gets.
inductive Calc where
  | x
  | y
  | whenTiny (a b c : Calc)     -- if Float.abs a < 0x1p-126 then b else c
  | zeroOf (a : Calc)           -- Float.copy_sign 0. a
  | flush (a : Calc)
  | operation (a b : Calc)      -- op a b

def flushBody : Calc := .whenTiny .x (.zeroOf .x) .x
def applyBody : Calc := .flush (.operation (.flush .x) (.flush .y))

def tinyDouble : Real → Bool
  | .finite _ n => n < tiny
  | _ => false

-- The sign of a NaN is not known, so it has no meaning here.
def zeroLike : Real → Option Real
  | .finite a _ => some (.finite a 0)
  | .infinite a => some (.finite a 0)
  | .nan => none

-- The bits of the closest number of binary32. This does not make tiny numbers zeros.
def bitsOfFloat : Real → Word
  | .finite a n => encode (binary32.round 0 a n)
  | x => encode x

-- `flush` is the meaning of the function with this name.
def Calc.eval (flush : Real → Option Real) (op : Real → Real → Real) (x y : Real) : Calc → Option Real
  | .x => some x
  | .y => some y
  | .whenTiny a b c => do
    if tinyDouble (← a.eval flush op x y) then b.eval flush op x y else c.eval flush op x y
  | .zeroOf a => do zeroLike (← a.eval flush op x y)
  | .flush a => do flush (← a.eval flush op x y)
  | .operation a b => do return op (← a.eval flush op x y) (← b.eval flush op x y)

-- The arguments of `apply`: +. -. *. Float.min and Float.max. The result of the first three
-- is the closest number of binary64.
def double (op : Arith) : Real → Real → Real := Real.apply binary64.round op

def flush (x : Real) : Option Real := flushBody.eval (fun _ => none) (fun _ _ => .nan) x .nan
-- From bits to bits. Every number of binary32 is one of binary64.
def apply (op : Arith) (a b : Word) : Option Word :=
  (applyBody.eval flush (double op) (decode a) (decode b)).map bitsOfFloat

-- With the texts of both operands and of the operation.
def Calc.text (op : String → String → String) (x y : String) : Calc → String
  | .x => x
  | .y => y
  | .whenTiny a b c => "if Float.abs " ++ a.text op x y ++ " < 0x1p-126 then " ++ b.text op x y ++ " else " ++ c.text op x y
  | .zeroOf a => "Float.copy_sign 0. " ++ a.text op x y
  | .flush a => "flush " ++ (match a with | .x | .y => a.text op x y | _ => "(" ++ a.text op x y ++ ")")
  | .operation a b => op (a.text op x y) (b.text op x y)

def doubleText : Arith → String → String → String
  | .add, a, b => a ++ " +. " ++ b
  | .sub, a, b => a ++ " -. " ++ b
  | .mul, a, b => a ++ " *. " ++ b
  | .minimum, a, b => "Float.min (" ++ a ++ ") (" ++ b ++ ")"
  | .maximum, a, b => "Float.max (" ++ a ++ ") (" ++ b ++ ")"

-- The text of `apply`. Its operands come from arrays of binary32 and its result goes into one,
-- which rounds it.
def operationText (op : Arith) (a b : String) : String := applyBody.text (doubleText op) a b

def calculation : String :=
  "(* An operation on f32 numbers is one on OCaml floats, which have enough digits: rounding to\n" ++
  "   them first changes no result. Exact numbers below 2^-126 become zeros, before and after it.\n" ++
  "   A conversion on a processor that does this for all f32 numbers changes nothing more. *)\n" ++
  "let[@inline] flush x = " ++ flushBody.text (doubleText .add) "x" "x" ++ "\n"

/-! ## Their result -/

theorem flush_eval (x : Real) : flush x = some x.flush := by
  cases x with
  | finite a n =>
    by_cases h : n < tiny <;>
      simp [flush, flushBody, Calc.eval, tinyDouble, zeroLike, Real.flush, h]
  | _ => rfl

theorem apply_eval (op : Arith) (a b : Word) :
    apply op a b = some (bitsOfFloat (double op (decode a).flush (decode b).flush).flush) := by
  simp [apply, applyBody, Calc.eval, flush_eval]

-- What `flush` leaves of a number of binary32.
inductive Normal : Real → Prop
  | nan : Normal .nan
  | infinite (a : Bool) : Normal (.infinite a)
  | finite (a : Bool) (n : Nat) : Fits n → (n ≠ 0 → tiny ≤ n) → Normal (.finite a n)

theorem flush_normal (x : Real) (single : x.Single) : Normal x.flush := by
  cases single with
  | nan => exact .nan
  | infinite a => exact .infinite a
  | finite a n fits =>
    unfold Real.flush
    dsimp only
    split
    · exact .finite _ _ fits_zero fun h => absurd rfl h
    · exact .finite _ _ fits fun _ => by omega

theorem Normal.single {x : Real} (h : Normal x) : x.Single := by
  cases h with
  | nan => exact .nan
  | infinite a => exact .infinite a
  | finite a n fits => exact .finite a n fits

theorem Normal.negate {x : Real} (h : Normal x) : Normal x.negate := by
  cases h with
  | nan => exact .nan
  | infinite a => exact .infinite _
  | finite a n fits large => exact .finite _ n fits large

theorem Normal.flush {x : Real} (h : Normal x) : x.flush = x := by
  cases h with
  | finite a n fits large =>
    unfold Real.flush
    dsimp only
    split
    · have : n = 0 := Classical.byContradiction fun h => by have := large h; omega
      rw [this]
    · rfl
  | _ => rfl

-- The whole sequence after `op` rounds as Float.lean says.
def Agree (result expected : Real) : Prop := bitsOfFloat result.flush = encode expected ∧ expected.Single

theorem agree_normal {x : Real} (h : Normal x) : Agree x x := by
  refine ⟨?_, h.single⟩
  rw [h.flush]
  cases h with
  | finite a n fits _ => exact congrArg encode (fits_exact a n fits)
  | _ => rfl

theorem round_zero (f : Format) (a : Bool) : f.round 0 a 0 = .finite a 0 := by
  have := round_exact f a 0 f.least (Nat.two_pow_pos _) (Nat.le_refl _)
    (by rw [Nat.zero_mul]; exact Nat.two_pow_pos _)
  rwa [Nat.zero_mul] at this

theorem bits_finite (a : Bool) (n : Nat) : bitsOfFloat (.finite a n) = encode (binary32.round 0 a n) := rfl

theorem agree_zero (a : Bool) : Agree (.finite a 0) (.finite a 0) :=
  agree_normal (.finite a 0 fits_zero fun h => absurd rfl h)

-- The first digit of a number that is not tiny.
theorem large_digits (n : Nat) (large : tiny ≤ n) (small : n < 2^1203) :
    ∃ l, n.log2 = l + 53 ∧ 895 ≤ l ∧ l < 2000 := by
  have some_ : n ≠ 0 := by have : 0 < tiny := Nat.two_pow_pos _; omega
  have low : 948 ≤ n.log2 := (Nat.le_log2 some_).mpr large
  have high : n.log2 < 1203 := (Nat.log2_lt some_).mpr small
  clear large small
  exact ⟨n.log2 - 53, by omega⟩

-- The number m is what binary64 makes of the exact result n.
theorem agree_finite (a : Bool) (u n m : Nat) (double : binary64.round u a n = .finite a m)
    (same : n < tiny * 2^u ↔ m < tiny)
    (round : ¬m < tiny → binary32.round 0 a m = binary32.round u a n) :
    Agree (binary64.round u a n) (finish32 u a n) := by
  unfold Agree finish32
  rw [double]
  simp only [Real.flush]
  by_cases small : m < tiny
  · rw [if_pos small, if_pos (same.mpr small)]
    constructor
    · rw [bits_finite, round_zero]
    · exact Real.Single.finite a 0 fits_zero
  · rw [if_neg small, if_neg fun h => small (same.mp h)]
    constructor
    · rw [bits_finite, round small]
    · exact round32_single u a n

-- The exact sum or difference of two numbers.
theorem agree_sum (a : Bool) (n x y : Nat) (order : y ≤ x) (fx : Fits x) (fy : Fits y)
    (sum : n = x + y ∨ x = n + y) : Agree (binary64.round 0 a n) (finish32 0 a n) := by
  by_cases small : n < tiny
  · -- A tiny sum has at most 23 digits, so it is exact.
    have multiple : 2^binary32.least ∣ n := by
      rcases sum with rfl | rfl
      · exact Nat.dvd_add fx.multiple fy.multiple
      · exact (Nat.dvd_add_left fy.multiple).mp fx.multiple
    obtain ⟨c, value⟩ := multiple
    rw [Nat.mul_comm] at value
    have digits : c < 2^23 := by
      apply Nat.lt_of_mul_lt_mul_right (a := 2^binary32.least)
      rw [← value, ← Nat.pow_add]
      exact small
    have double : binary64.round 0 a n = .finite a n := by
      rw [value]
      refine round_exact binary64 a c _ (Nat.lt_trans digits (Nat.pow_lt_pow_right (by decide) (by decide)))
        (Nat.zero_le _) ?_
      rw [← value]
      exact Nat.lt_trans small (Nat.pow_lt_pow_right (by decide) (by decide))
    exact agree_finite a 0 n n double (by rw [Nat.pow_zero, Nat.mul_one]) fun _ => rfl
  · have large := Nat.le_of_not_lt small
    have bound : n < 2^1203 := by
      have hx := fx.small
      have hy := fy.small
      rw [Nat.pow_succ 2 1202]
      generalize 2^1202 = t at *
      omega
    obtain ⟨l, digits, low, high⟩ := large_digits n large bound
    obtain ⟨m, double, least, same⟩ := round_sum a n x y l low high digits order fx.short fy.short sum
    have big : ¬m < tiny := Nat.not_lt.mpr (Nat.le_trans (Nat.pow_le_pow_right (by decide) (by omega)) least)
    exact agree_finite a 0 n m double (by
      rw [Nat.pow_zero, Nat.mul_one]; exact iff_of_false small big) fun _ => same

theorem agree_add (x y : Real) (hx : Normal x) (hy : Normal y) :
    Agree (x.add binary64.round y) (x.add finish32 y) := by
  cases hx with
  | nan => cases hy <;> exact agree_normal .nan
  | infinite a =>
    cases hy with
    | nan => exact agree_normal .nan
    | infinite b =>
      simp only [Real.add]
      split
      · exact agree_normal (.infinite a)
      · exact agree_normal .nan
    | finite b n => exact agree_normal (.infinite a)
  | finite a m fm =>
    cases hy with
    | nan => exact agree_normal .nan
    | infinite b => exact agree_normal (.infinite b)
    | finite b n fn =>
      simp only [Real.add]
      split
      · exact agree_zero _
      · rcases Nat.le_total n m with order | order
        · apply agree_sum _ _ m n order fm fn
          cases a <;> cases b <;> simp [signed] <;> omega
        · apply agree_sum _ _ n m order fn fm
          cases a <;> cases b <;> simp [signed] <;> omega

theorem product_form (c d j k a w u : Nat) (h : a + a = w + u) :
    c * 2^j * 2^a * (d * 2^k * 2^a) = c * d * 2^(j + k + w) * 2^u := by
  rw [Nat.mul_assoc c, Nat.mul_assoc d, ← Nat.pow_add, ← Nat.pow_add, Nat.mul_mul_mul_comm,
    ← Nat.pow_add, Nat.mul_assoc (c * d), ← Nat.pow_add, show j + a + (k + a) = j + k + w + u by omega]

theorem agree_mul (x y : Real) (hx : Normal x) (hy : Normal y) :
    Agree (x.mul binary64.round y) (x.mul finish32 y) := by
  cases hx with
  | nan => cases hy <;> exact agree_normal .nan
  | infinite a =>
    cases hy with
    | nan => exact agree_normal .nan
    | infinite b => exact agree_normal (.infinite _)
    | finite b n =>
      simp only [Real.mul]
      split
      · exact agree_normal .nan
      · exact agree_normal (.infinite _)
  | finite a m fm =>
    cases hy with
    | nan => exact agree_normal .nan
    | infinite b =>
      simp only [Real.mul]
      split
      · exact agree_normal .nan
      · exact agree_normal (.infinite _)
    | finite b n fn =>
      simp only [Real.mul]
      obtain ⟨c, j, hm, cd, cr, _⟩ := fm
      obtain ⟨d, k, hn, dd, dr, _⟩ := fn
      have least : binary32.least = 925 := rfl
      -- The exact product has 48 digits.
      have form : m * n = c * d * 2^(j + k + 776) * 2^1074 := by
        rw [hm, hn]; exact product_form c d j k binary32.least 776 1074 rfl
      have digits : c * d < 2^48 := by
        have := Nat.mul_lt_mul'' cd dd
        rwa [← Nat.pow_add] at this
      have limit : 48 + (j + k + 776) ≤ binary64.top := by
        have : binary64.top = 2098 := rfl
        omega
      have small : c * d * 2^(j + k + 776) < 2^binary64.top := by
        have := Nat.mul_lt_mul_of_pos_right digits (Nat.two_pow_pos (j + k + 776))
        rw [← Nat.pow_add] at this
        exact Nat.lt_of_lt_of_le this (Nat.pow_le_pow_right (by decide) limit)
      rw [form]
      refine agree_finite _ 1074 _ (c * d * 2^(j + k + 776)) ?_ ?_ fun _ => (round_scale ..).symm
      · rw [round_scale]
        exact round_exact binary64 _ _ _
          (Nat.lt_trans digits (Nat.pow_lt_pow_right (by decide) (by decide))) (Nat.zero_le _) small
      · exact Nat.mul_lt_mul_right (Nat.two_pow_pos 1074)

/-- For all bits of the two operands, the host computes what the definition says. -/
theorem apply_sound (op : Arith) (a b : Word) : apply op a b = some (F32.apply op (.word a) (.word b)).1 := by
  have real : ∀ a, (F32.word a).real = decode a := decode_canonical
  have hx := flush_normal (decode a) (decode_single a)
  have hy := flush_normal (decode b) (decode_single b)
  have agree : Agree (double op (decode a).flush (decode b).flush) (Real.apply finish32 op (decode a).flush (decode b).flush) := by
    generalize (decode a).flush = x at *
    generalize (decode b).flush = y at *
    cases op with
    | add => exact agree_add x y hx hy
    | sub => exact agree_add x y.negate hx hy.negate
    | mul => exact agree_mul x y hx hy
    | minimum =>
      show Agree (x.minimum y) (x.minimum y)
      unfold Real.minimum
      split
      · exact agree_normal .nan
      · split <;> exact agree_normal (by assumption)
    | maximum =>
      show Agree (x.maximum y) (x.maximum y)
      unfold Real.maximum
      split
      · exact agree_normal .nan
      · split <;> exact agree_normal (by assumption)
  rw [apply_eval, agree.1]
  show _ = some (canonical (encode (Real.apply finish32 op (F32.word a).real.flush (F32.word b).real.flush)))
  rw [real, real, canonical_encode _ agree.2]

end Host
end Scone
