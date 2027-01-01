import Scone.Float

/- Facts about the definition of f32 numbers in Float.lean: a number keeps its bits, and
a rounded result is a number of the format, and none is closer to the exact one. -/
namespace Scone

theorem two_pow_split {a b : Nat} (h : a ≤ b) : 2^b = 2^(b-a) * 2^a := by
  rw [← Nat.pow_add, Nat.sub_add_cancel h]

/-! ## The closest multiple -/

theorem nearest_multiple (m k : Nat) : nearest (m * 2^k) k = m := by
  have := Nat.two_pow_pos k
  simp only [nearest, Nat.mul_div_cancel _ this, Nat.mul_mod_left]
  rw [if_neg (by omega)]

-- q is the closest multiple exactly if n is less than half a step away, or half a step
-- and q is even.
theorem nearest_spec (n k : Nat) :
    2 * (nearest n k * 2^k) ≤ 2*n + 2^k ∧ 2*n ≤ 2 * (nearest n k * 2^k) + 2^k ∧
    (2 * (nearest n k * 2^k) = 2*n + 2^k → nearest n k % 2 = 0) ∧
    (2*n = 2 * (nearest n k * 2^k) + 2^k → nearest n k % 2 = 0) := by
  have pos := Nat.two_pow_pos k
  have parts := Nat.div_add_mod n (2^k)
  have small := Nat.mod_lt n pos
  unfold nearest
  generalize 2^k = K at *
  generalize n / K = q at *
  generalize n % K = r at *
  rw [Nat.mul_comm] at parts
  dsimp only
  split
  · rw [Nat.succ_mul q]; omega
  · omega

-- Rounding does not go past a multiple.
theorem le_nearest (n k c : Nat) (h : c * 2^k ≤ n) : c ≤ nearest n k := by
  have := (nearest_spec n k).2.1
  have pos := Nat.two_pow_pos k
  apply Nat.le_of_lt_succ
  apply Nat.lt_of_mul_lt_mul_right (a := 2^k)
  rw [Nat.succ_mul]; omega

theorem nearest_le (n k c : Nat) (h : n ≤ c * 2^k) : nearest n k ≤ c := by
  have := (nearest_spec n k).1
  have pos := Nat.two_pow_pos k
  apply Nat.le_of_lt_succ
  apply Nat.lt_of_mul_lt_mul_right (a := 2^k)
  rw [Nat.succ_mul]; omega

theorem log2_unique (n l : Nat) (low : 2^l ≤ n) (high : n < 2^(l+1)) : n.log2 = l :=
  (Nat.log2_eq_iff (by have := Nat.two_pow_pos l; omega)).mpr ⟨low, high⟩

theorem log2_some {n : Nat} (h : n.log2 ≠ 0) : n ≠ 0 := by rintro rfl; exact h (by decide)

/-! ## Bits -/

-- What a finite number of binary32 is: up to 24 digits, not finer than 2^-149 and not
-- too large.
def Fits (n : Nat) : Prop := ∃ m k, n = m * 2^k * 2^binary32.least ∧ m < 2^24 ∧ k < 254 ∧ (k ≠ 0 → 2^23 ≤ m)

inductive Real.Single : Real → Prop
  | nan : Single .nan
  | infinite (a : Bool) : Single (.infinite a)
  | finite (a : Bool) (n : Nat) : Fits n → Single (.finite a n)

theorem decode_single (bits : Word) : (decode bits).Single := by
  unfold decode
  have digits : bits.toNat % 2^23 < 2^23 := Nat.mod_lt _ (by decide)
  have exponent : bits.toNat / 2^23 % 2^8 < 2^8 := Nat.mod_lt _ (by decide)
  dsimp only
  generalize bits.toNat % 2^23 = d at *
  generalize bits.toNat / 2^23 % 2^8 = e at *
  split
  · split
    · exact .infinite _
    · exact .nan
  · split
    · exact .finite _ _ ⟨d, 0, by rw [Nat.pow_zero, Nat.mul_one], by omega, by omega, by omega⟩
    · exact .finite _ _ ⟨2^23 + d, e - 1, rfl, by omega, by omega, by omega⟩

theorem encode_finite (a : Bool) (m k : Nat) (digits : m < 2^24) (range : k < 254)
    (normal : k ≠ 0 → 2^23 ≤ m) :
    (encode (.finite a (m * 2^k * 2^binary32.least))).toNat = a.toNat * 2^31 + (k * 2^23 + m) := by
  have width : (m * 2^k).log2 - 23 = k := by
    by_cases zero_ : k = 0
    · subst zero_
      by_cases none_ : m = 0
      · subst none_; rfl
      · have := (Nat.log2_lt none_).mpr digits
        rw [Nat.pow_zero, Nat.mul_one]; omega
    · have low := Nat.mul_le_mul_right (2^k) (normal zero_)
      have high := Nat.mul_lt_mul_of_pos_right digits (Nat.two_pow_pos k)
      rw [← Nat.pow_add] at low high
      rw [log2_unique (m * 2^k) (23 + k) low (by rwa [show 23 + k + 1 = 24 + k by omega])]
      omega
  simp only [encode, Nat.mul_div_cancel _ (Nat.two_pow_pos _), width, BitVec.toNat_ofNat]
  apply Nat.mod_eq_of_lt
  cases a <;> simp only [Bool.toNat_true, Bool.toNat_false] <;> omega

private theorem decode_finite (a : Bool) (m k : Nat) (digits : m < 2^24) (range : k < 254)
    (normal : k ≠ 0 → 2^23 ≤ m) :
    decode (encode (.finite a (m * 2^k * 2^binary32.least))) = .finite a (m * 2^k * 2^binary32.least) := by
  have bits := encode_finite a m k digits range normal
  unfold decode
  rw [bits]
  have sign : (a.toNat * 2^31 + (k * 2^23 + m)) / 2^31 = a.toNat := by cases a <;> simp <;> omega
  have low : (a.toNat * 2^31 + (k * 2^23 + m)) % 2^23 = m % 2^23 := by cases a <;> simp <;> omega
  have high : (a.toNat * 2^31 + (k * 2^23 + m)) / 2^23 % 2^8 = k + m / 2^23 := by
    cases a <;> simp <;> omega
  dsimp only
  rw [sign, low, high]
  have negative : decide (a.toNat = 1) = a := by cases a <;> rfl
  have top : ¬k + m / 2^23 = 255 := by clear bits sign low high; omega
  clear bits sign low high
  rw [negative, if_neg top]
  by_cases small : m < 2^23
  · have : k = 0 := Classical.byContradiction fun h => by have := normal h; omega
    subst this
    have zero_ : 0 + m / 2^23 = 0 := by omega
    rw [if_pos zero_, Nat.mod_eq_of_lt small, Nat.pow_zero, Nat.mul_one]
  · have some_ : ¬k + m / 2^23 = 0 := by omega
    have first : 2^23 + m % 2^23 = m := by omega
    have power : k + m / 2^23 - 1 = k := by omega
    rw [if_neg some_, first, power]

-- The bits of a number stand for this number...
theorem decode_encode (x : Real) (single : x.Single) : decode (encode x) = x := by
  cases single with
  | nan => decide
  | infinite a => cases a <;> decide
  | finite a n fits =>
    obtain ⟨m, k, value, digits, range, normal⟩ := fits
    rw [value]
    exact decode_finite a m k digits range normal

-- ...and a number of a tensor has the bits that it came with.
theorem encode_decode (bits : Word) (number : decode bits ≠ .nan) : encode (decode bits) = bits := by
  apply BitVec.eq_of_toNat_eq
  have range := bits.isLt
  unfold decode at number ⊢
  dsimp only at number ⊢
  split
  · rename_i top
    rw [if_pos top] at number
    split
    · rename_i zero_
      simp only [encode, BitVec.toNat_ofNat]
      by_cases sign : bits.toNat / 2^31 = 1 <;> simp [sign] <;> omega
    · rename_i other; rw [if_neg other] at number; exact absurd rfl number
  · rename_i below
    split
    · rename_i zero_
      have := encode_finite (decide (bits.toNat / 2^31 = 1)) (bits.toNat % 2^23) 0 (by omega) (by decide) (by omega)
      rw [Nat.pow_zero, Nat.mul_one] at this
      rw [this]
      by_cases sign : bits.toNat / 2^31 = 1 <;> simp [sign] <;> omega
    · rename_i normal
      rw [encode_finite _ _ _ (by omega) (by omega) (by omega)]
      by_cases sign : bits.toNat / 2^31 = 1 <;> simp [sign] <;> omega

theorem decode_canonical (bits : Word) : decode (canonical bits) = decode bits := by
  unfold canonical
  split
  · rename_i nan; rw [nan]; rfl
  · rfl

-- Bits that stand for the same number are the same element of a tensor.
theorem canonical_encode (x : Real) (single : x.Single) : canonical (encode x) = encode x := by
  rw [canonical, decode_encode x single]
  split
  · rename_i nan; rw [nan]; rfl
  · rfl

theorem F32.word_decode (bits : Word) : F32.word (encode (decode bits)) = F32.word bits := by
  by_cases h : decode bits = .nan
  · apply Subtype.ext
    show canonical (encode (decode bits)) = canonical bits
    rw [h, canonical, canonical, if_pos h, if_pos (by decide)]
  · rw [encode_decode bits h]

theorem F32.encode_real (x : F32) : encode x.real = x.1 := by
  unfold F32.real
  by_cases h : decode x.1 = .nan
  · have := x.2
    rw [canonical, if_pos h] at this
    rw [h, ← this]; rfl
  · exact encode_decode x.1 h

theorem F32.word_encode (x : F32) : F32.word (encode x.real) = x := by
  rw [encode_real]; exact Subtype.ext x.2

-- What a finite number of a format is: a few digits, not finer than the least one and not
-- too large.
def Format.Fits (f : Format) (n : Nat) : Prop :=
  ∃ m k, n = m * 2^k * 2^f.least ∧ m < 2^(f.digits+1) ∧ k + f.least + f.digits < f.top ∧
    (k ≠ 0 → 2^f.digits ≤ m)

theorem fits32 {n : Nat} : binary32.Fits n ↔ Fits n := by
  constructor
  · rintro ⟨m, k, value, digits, range, normal⟩
    have : k + 925 + 23 < 1202 := range
    exact ⟨m, k, value, digits, by omega, normal⟩
  · rintro ⟨m, k, value, digits, range, normal⟩
    exact ⟨m, k, value, digits, by show k + 925 + 23 < 1202; omega, normal⟩

-- The result of the rounding of an exact number is a number of the format.
theorem Format.round_fits (f : Format) (room : f.least + f.digits < f.top) (u : Nat)
    (negative : Bool) (n : Nat) :
    f.round u negative n = .infinite negative ∨ ∃ r, f.round u negative n = .finite negative r ∧ f.Fits r := by
  unfold Format.round
  have finer : f.least + u ≤ max (n.log2 - f.digits) (f.least + u) := Nat.le_max_right ..
  have width : max (n.log2 - f.digits) (f.least + u) = n.log2 - f.digits ∨
      max (n.log2 - f.digits) (f.least + u) = f.least + u := by omega
  have small : n.log2 - f.digits ≤ max (n.log2 - f.digits) (f.least + u) := Nat.le_max_left ..
  generalize max (n.log2 - f.digits) (f.least + u) = k at *
  dsimp only
  split
  · rename_i below
    refine .inr ⟨_, rfl, ?_⟩
    have most : nearest n k ≤ 2^(f.digits+1) := by
      apply nearest_le
      apply Nat.le_of_lt
      rw [← Nat.pow_add]
      exact Nat.lt_of_lt_of_le Nat.lt_log2_self (Nat.pow_le_pow_right (by decide) (by omega))
    have least : k ≠ f.least + u → 2^f.digits ≤ nearest n k := by
      intro other
      apply le_nearest
      have : k = n.log2 - f.digits := by omega
      by_cases none_ : n.log2 < f.digits
      · omega
      · rw [← Nat.pow_add, show f.digits + k = n.log2 by omega]
        exact Nat.log2_self_le (log2_some (by omega))
    have top : ∀ d, 2^d ≤ nearest n k → d + (k - u) < f.top := by
      intro d large
      have := Nat.lt_of_le_of_lt (Nat.mul_le_mul_right (2^(k-u)) large) below
      rw [← Nat.pow_add] at this
      exact (Nat.pow_lt_pow_iff_right (by decide)).mp this
    obtain ⟨j, hj⟩ : ∃ j, k - u = j + f.least := ⟨k - u - f.least, by omega⟩
    rw [hj, Nat.pow_add, ← Nat.mul_assoc]
    by_cases whole : nearest n k = 2^(f.digits+1)
    · refine ⟨2^f.digits, j + 1, ?_, Nat.pow_lt_pow_right (by decide) (by omega), ?_, fun _ => Nat.le_refl _⟩
      · rw [whole, Nat.pow_succ 2 j, Nat.mul_comm (2^j) 2, ← Nat.mul_assoc, Nat.pow_succ]
      · have := top (f.digits+1) (Nat.le_of_eq whole.symm); omega
    · refine ⟨nearest n k, j, rfl, Nat.lt_of_le_of_ne most whole, ?_, fun other => least (by omega)⟩
      by_cases same : k = f.least + u
      · omega
      · have := top f.digits (least same); omega
  · exact .inl rfl

theorem round32_single (u : Nat) (negative : Bool) (n : Nat) : (binary32.round u negative n).Single := by
  rcases binary32.round_fits (by decide) u negative n with h | ⟨r, h, fits⟩ <;> rw [h]
  · exact .infinite _
  · exact .finite _ _ (fits32.mp fits)

/-! ## The closest number -/

def distance (a b : Nat) : Nat := (a - b) + (b - a)

theorem nearest_closest (n k c : Nat) : distance n (nearest n k * 2^k) ≤ distance n (c * 2^k) := by
  obtain ⟨a, b, _, _⟩ := nearest_spec n k
  unfold distance
  rcases Nat.lt_trichotomy c (nearest n k) with less | same | more
  · have := Nat.mul_le_mul_right (2^k) less
    rw [Nat.succ_mul] at this
    omega
  · rw [same]; exact Nat.le_refl _
  · have := Nat.mul_le_mul_right (2^k) more
    rw [Nat.succ_mul] at this
    omega

/-- Of all finite numbers of a format, none is closer to the exact result n * 2^-(1074+u)
than the one that it is rounded to. If two are equally close, `nearest_spec` says that the
result is an even multiple of the last digit. -/
theorem Format.round_closest (f : Format) (u : Nat) (negative a : Bool) (n r m : Nat)
    (result : f.round u negative n = .finite a r) (number : f.Fits m) :
    distance n (r * 2^u) ≤ distance n (m * 2^u) := by
  unfold Format.round at result
  have finer : f.least + u ≤ max (n.log2 - f.digits) (f.least + u) := Nat.le_max_right ..
  have width : max (n.log2 - f.digits) (f.least + u) = n.log2 - f.digits ∨
      max (n.log2 - f.digits) (f.least + u) = f.least + u := by omega
  generalize max (n.log2 - f.digits) (f.least + u) = k at *
  dsimp only at result
  split at result
  case isFalse => contradiction
  have value := (Real.finite.inj result).2
  have same : r * 2^u = nearest n k * 2^k := by
    rw [← value, Nat.mul_assoc, ← Nat.pow_add, Nat.sub_add_cancel (by omega)]
  obtain ⟨c, j, form, digits, _, _⟩ := number
  have whole : m * 2^u = c * 2^(j + f.least + u) := by
    rw [form, Nat.pow_add, Nat.pow_add, Nat.mul_assoc, Nat.mul_assoc, Nat.mul_assoc]
  rw [same, whole]
  by_cases multiple : k ≤ j + f.least + u
  · rw [two_pow_split multiple, ← Nat.mul_assoc]
    exact nearest_closest ..
  -- Numbers with finer digits are smaller than the power of two at or below n.
  · have power : k = n.log2 - f.digits := by omega
    have some_ : n ≠ 0 := log2_some (by omega)
    have low : 2^f.digits * 2^k ≤ n := by
      rw [← Nat.pow_add, show f.digits + k = n.log2 by omega]; exact Nat.log2_self_le some_
    have less : c * 2^(j + f.least + u) < 2^f.digits * 2^k := by
      have := Nat.mul_lt_mul_of_pos_right digits (Nat.two_pow_pos (j + f.least + u))
      rw [← Nat.pow_add] at this ⊢
      exact Nat.lt_of_lt_of_le this (Nat.pow_le_pow_right (by decide) (by omega))
    have := nearest_closest n k (2^f.digits)
    unfold distance at *
    omega

theorem round32_closest (u : Nat) (negative a : Bool) (n r m : Nat)
    (result : binary32.round u negative n = .finite a r) (number : Fits m) :
    distance n (r * 2^u) ≤ distance n (m * 2^u) :=
  binary32.round_closest u negative a n r m result (fits32.mpr number)

end Scone
