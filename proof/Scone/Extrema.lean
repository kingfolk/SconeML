import Scone.Rounding

/- `min` and `max` of f32 numbers on Metal. The shaders compare bits as integers, so that no
order of floats is left to the Metal compiler. Here are the bodies of these helpers, and a
proof that they give the bits of Float.lean for every pair of operands. -/
namespace Scone.Metal

-- Lean computes powers of two up to this one when it compares terms.
set_option exponentiation.threshold 3200

/-! ## The bodies of the helpers

A float is given by its bits, and as_type keeps them. An int is the same word, and only its
order and the shift to the right depend on the sign. -/

-- k_flush, where < is the order of uint.
def kFlush (bits : Word) : Word :=
  if bits &&& 0x7fffffff < 0x00800000 then bits &&& 0x80000000 else bits

-- The statements of k_ordered after the first line. It has x = k_flush(a) and y = k_flush(b).
def kPick (x y : Word) (least : Bool) : Word :=
  let p := x ^^^ (x.sshiftRight 31 &&& 0x7fffffff)
  let q := y ^^^ (y.sshiftRight 31 &&& 0x7fffffff)
  let first := if least then p.slt q else q.slt p
  let nan := (0x7f800000#32).slt (x &&& 0x7fffffff)
  let other := (0x7f800000#32).slt (y &&& 0x7fffffff)
  if nan || (first && !other) then x else y

def kOrdered (a b : Word) (least : Bool) : Word := kPick (kFlush a) (kFlush b) least

/-! ## Signs and magnitudes -/

-- Every word is one of these.
def join (negative : Bool) (m : BitVec 31) : Word := BitVec.ofBool negative ++ m

theorem join_toNat (a : Bool) (m : BitVec 31) : (join a m).toNat = a.toNat * 2^31 + m.toNat := by
  have := m.isLt
  rw [join, BitVec.toNat_append, Nat.shiftLeft_eq, Nat.mul_comm, ← Nat.two_pow_add_eq_or_of_lt this]
  cases a <;> rfl

theorem word_join (x : Word) : ∃ a m, x = join a m := by
  have := x.isLt
  refine ⟨decide (2^31 ≤ x.toNat), BitVec.ofNat 31 (x.toNat % 2^31), ?_⟩
  apply BitVec.eq_of_toNat_eq
  rw [join_toNat, BitVec.toNat_ofNat]
  by_cases h : 2^31 ≤ x.toNat <;> simp [h] <;> omega

theorem join_low (a : Bool) (m : BitVec 31) : join a m &&& 0x7fffffff = join false m := by
  rw [show (0x7fffffff : Word) = join false (BitVec.allOnes 31) by decide, join, join, BitVec.and_append,
    BitVec.and_allOnes]
  cases a <;> rfl

theorem join_high (a : Bool) (m : BitVec 31) : join a m &&& 0x80000000 = join a 0 := by
  rw [show (0x80000000 : Word) = join true 0 by decide, join, join, BitVec.and_append]
  cases a <;> simp [join]

-- Where a number is in the order: 0, 1, 2 and so on from zero, and -1, -2 and so on from -0.
def rank (a : Bool) (m : BitVec 31) : Int := if a then -(m.toNat : Int) - 1 else m.toNat

theorem join_shift (a : Bool) (m : BitVec 31) :
    (join a m).sshiftRight 31 = if a then BitVec.allOnes 32 else 0#32 := by
  have := m.isLt
  apply BitVec.eq_of_toInt_eq
  rw [BitVec.toInt_sshiftRight, BitVec.toInt_eq_toNat_cond, join_toNat, Int.shiftRight_eq_div_pow]
  cases a <;> simp <;> omega

theorem join_rank (a : Bool) (m : BitVec 31) :
    (join a m ^^^ ((join a m).sshiftRight 31 &&& 0x7fffffff)).toInt = rank a m := by
  have := m.isLt
  rw [join_shift]
  cases a with
  | false =>
    simp only [Bool.false_eq_true, if_false, BitVec.zero_and, BitVec.xor_zero, rank]
    rw [BitVec.toInt_eq_toNat_cond, join_toNat]
    simp; omega
  | true =>
    have flip : join true m ^^^ (0x7fffffff : Word) = join true (~~~m) := by
      rw [show (0x7fffffff : Word) = join false (BitVec.allOnes 31) by decide, join, join, BitVec.xor_append,
        BitVec.xor_allOnes]
      rfl
    simp only [if_true, BitVec.allOnes_and, flip, rank]
    rw [BitVec.toInt_eq_toNat_cond, join_toNat, BitVec.toNat_not]
    simp; omega

/-! ## The numbers behind the bits -/

-- The bits of an infinity without its sign. Those of a NaN are larger.
def top : Nat := 255 * 2^23

-- What the bits of a finite number stand for, without the sign.
def units (m : Nat) : Nat :=
  if m / 2^23 = 0 then m % 2^23 * 2^binary32.least
  else (2^23 + m % 2^23) * 2^(m / 2^23 - 1) * 2^binary32.least

theorem decode_join (a : Bool) (m : BitVec 31) : decode (join a m) =
    if top < m.toNat then .nan else if m.toNat = top then .infinite a else .finite a (units m.toNat) := by
  have small := m.isLt
  have sign : (a.toNat * 2^31 + m.toNat) / 2^31 = a.toNat := by cases a <;> simp <;> omega
  have low : (a.toNat * 2^31 + m.toNat) % 2^23 = m.toNat % 2^23 := by cases a <;> simp <;> omega
  have high : (a.toNat * 2^31 + m.toNat) / 2^23 % 2^8 = m.toNat / 2^23 := by cases a <;> simp <;> omega
  have negative : decide (a.toNat = 1) = a := by cases a <;> rfl
  unfold decode
  rw [join_toNat]
  dsimp only
  rw [sign, low, high, negative]
  unfold units
  generalize m.toNat = n at *
  clear sign low high negative
  by_cases last : n / 2^23 = 255
  · rw [if_pos last]
    by_cases zero_ : n % 2^23 = 0
    · rw [if_pos zero_, if_neg (by unfold top; omega), if_pos (by unfold top; omega)]
    · rw [if_neg zero_, if_pos (by unfold top; omega)]
  · rw [if_neg last, if_neg (show ¬top < n by unfold top; omega), if_neg (show ¬n = top by unfold top; omega)]
    split <;> rfl

-- Larger bits are a larger number.
theorem units_step (m : Nat) : units m < units (m+1) := by
  have pos := Nat.two_pow_pos binary32.least
  unfold units
  by_cases carry : (m+1) % 2^23 = 0
  · have next : (m+1) / 2^23 = m / 2^23 + 1 := by omega
    have last : m % 2^23 = 2^23 - 1 := by omega
    rw [next, carry, last, if_neg (Nat.succ_ne_zero _), Nat.add_sub_cancel]
    split
    · rename_i zero_
      rw [zero_, Nat.pow_zero]
      exact Nat.mul_lt_mul_of_pos_right (by decide) pos
    · rename_i some_
      refine Nat.mul_lt_mul_of_pos_right ?_ pos
      obtain ⟨e, he⟩ : ∃ e, m / 2^23 = e + 1 := ⟨m / 2^23 - 1, by omega⟩
      rw [he, Nat.add_sub_cancel, Nat.pow_succ 2 e]
      have := Nat.two_pow_pos e
      omega
  · have next : (m+1) / 2^23 = m / 2^23 := by omega
    have last : (m+1) % 2^23 = m % 2^23 + 1 := by omega
    rw [next, last]
    split
    · exact Nat.mul_lt_mul_of_pos_right (Nat.lt_succ_self _) pos
    · exact Nat.mul_lt_mul_of_pos_right (Nat.mul_lt_mul_of_pos_right (by omega) (Nat.two_pow_pos _)) pos

theorem units_less {m n : Nat} (h : m < n) : units m < units n := by
  induction n with
  | zero => omega
  | succ n ih =>
    rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ h) with less | same
    · exact Nat.lt_trans (ih less) (units_step n)
    · exact same ▸ units_step n

theorem units_order (m n : Nat) : units m < units n ↔ m < n := by
  refine ⟨fun h => Nat.lt_of_not_le fun le => ?_, units_less⟩
  rcases Nat.lt_or_eq_of_le le with less | same
  · have := units_less less; omega
  · rw [same] at h; omega

-- For numbers, the order of the ranks is the order of the values.
theorem before_rank (a b : Bool) (m n : BitVec 31) (hm : ¬top < m.toNat) (hn : ¬top < n.toNat) :
    (decode (join a m)).before (decode (join b n)) = decide (rank a m < rank b n) := by
  rw [decode_join, decode_join, if_neg hm, if_neg hn]
  unfold rank
  by_cases im : m.toNat = top <;> by_cases jn : n.toNat = top
  · rw [if_pos im, if_pos jn]
    cases a <;> cases b <;> simp [Real.before] <;> omega
  · rw [if_pos im, if_neg jn]
    cases a <;> cases b <;> simp [Real.before] <;> omega
  · rw [if_neg im, if_pos jn]
    cases a <;> cases b <;> simp [Real.before] <;> omega
  · rw [if_neg im, if_neg jn]
    cases a <;> cases b <;> simp [Real.before, units_order] <;> omega

/-! ## The helpers compute the definition -/

theorem kFlush_sound (bits : Word) : decode (kFlush bits) = (decode bits).flush := by
  obtain ⟨a, m, rfl⟩ := word_join bits
  have edge : units (2^23) = tiny := by decide
  have small : (join false m < (0x00800000 : Word)) ↔ m.toNat < 2^23 := by
    rw [BitVec.lt_def, join_toNat]; simp
  unfold kFlush
  rw [join_low, join_high]
  by_cases h : m.toNat < 2^23
  · have less : units m.toNat < tiny := edge ▸ units_less h
    rw [if_pos (small.mpr h), decode_join a m, if_neg (show ¬top < m.toNat by unfold top; omega),
      if_neg (show ¬m.toNat = top by unfold top; omega)]
    simp only [Real.flush, if_pos less]
    cases a <;> decide
  · rw [if_neg fun less => h (small.mp less), decode_join]
    split
    · rfl
    · split
      · rfl
      · have more : ¬units m.toNat < tiny := by rw [← edge, units_order]; exact h
        simp only [Real.flush, if_neg more]

theorem nan_test (a : Bool) (m : BitVec 31) :
    (0x7f800000#32).slt (join a m &&& 0x7fffffff) = decide (decode (join a m) = .nan) := by
  have := m.isLt
  have edge : (0x7f800000#32).toInt = top := by decide
  rw [join_low, BitVec.slt_eq_decide, edge, BitVec.toInt_eq_toNat_cond, join_toNat, decode_join]
  apply decide_eq_decide.mpr
  simp only [Bool.toNat_false, Nat.zero_mul, Nat.zero_add]
  rw [if_pos (by omega)]
  constructor
  · intro h; rw [if_pos (by omega)]
  · intro h
    apply Classical.byContradiction
    intro other
    rw [if_neg (by omega)] at h
    split at h <;> contradiction

/-- Whatever bits of x and y stand for the two operands: a NaN can have any. -/
theorem kPick_sound (x y : Word) (least : Bool) :
    decode (kPick x y least) = Real.apply finish32 (if least then .minimum else .maximum) (decode x) (decode y) := by
  obtain ⟨a, m, rfl⟩ := word_join x
  obtain ⟨b, n, rfl⟩ := word_join y
  unfold kPick
  dsimp only
  rw [nan_test, nan_test]
  by_cases hx : decode (join a m) = .nan
  · cases least <;> simp [hx, Real.apply, Real.minimum, Real.maximum]
  by_cases hy : decode (join b n) = .nan
  · cases least <;> simp [hx, hy, Real.apply, Real.minimum, Real.maximum]
  have hm : ¬top < m.toNat := fun h => hx (by rw [decode_join, if_pos h])
  have hn : ¬top < n.toNat := fun h => hy (by rw [decode_join, if_pos h])
  have same : rank a m = rank b n → join a m = join b n := by
    intro h
    have := m.isLt
    have := n.isLt
    unfold rank at h
    obtain rfl : a = b := by cases a <;> cases b <;> simp at h ⊢ <;> omega
    congr 1
    apply BitVec.eq_of_toNat_eq
    cases a <;> simp at h <;> omega
  simp only [hx, hy, decide_false, Bool.false_or, Bool.not_false, Bool.and_true, BitVec.slt_eq_decide, join_rank]
  cases least
  · simp only [Bool.false_eq_true, if_false, Real.apply, Real.maximum, hx, hy, or_self, before_rank a b m n hm hn,
      decide_eq_true_eq]
    by_cases less : rank b n < rank a m
    · rw [if_pos less, if_neg (by omega)]
    · rw [if_neg less]
      split
      · rfl
      · rw [same (by omega)]
  · simp only [if_true, Real.apply, Real.minimum, hx, hy, or_self, if_false, before_rank b a n m hn hm,
      decide_eq_true_eq]
    by_cases less : rank a m < rank b n
    · rw [if_pos less, if_neg (by omega)]
    · rw [if_neg less]
      split
      · rfl
      · rw [same (by omega)]

/-- For all bits of the two operands, k_minimum and k_maximum give what the definition says. -/
theorem kOrdered_sound (a b : Word) (least : Bool) : F32.word (kOrdered a b least) =
    F32.apply (if least then .minimum else .maximum) (.word a) (.word b) := by
  have real : ∀ bits, (F32.word bits).real = decode bits := decode_canonical
  unfold F32.apply
  rw [real, real, ← kFlush_sound, ← kFlush_sound, ← kPick_sound]
  exact (F32.word_decode _).symm

end Scone.Metal
