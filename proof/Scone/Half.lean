import Scone.Double

/- Facts about the conversions between f32 and f16 in Float.lean: every f16 number keeps
its bits on the way to f32 and back, and no f16 number is closer to an f32 number than the
one that it is rounded to. -/
namespace Scone

set_option exponentiation.threshold 3200

/-! ## Bits -/

inductive Real.Half : Real → Prop
  | nan : Half .nan
  | infinite (a : Bool) : Half (.infinite a)
  | finite (a : Bool) (n : Nat) : binary16.Fits n → Half (.finite a n)

theorem decode16_half (bits : BitVec 16) : (decode16 bits).Half := by
  unfold decode16
  have digits : bits.toNat % 2^10 < 2^10 := Nat.mod_lt _ (by decide)
  have exponent : bits.toNat / 2^10 % 2^5 < 2^5 := Nat.mod_lt _ (by decide)
  dsimp only
  generalize bits.toNat % 2^10 = d at *
  generalize bits.toNat / 2^10 % 2^5 = e at *
  split
  · split
    · exact .infinite _
    · exact .nan
  · split
    · refine .finite _ _ ⟨d, 0, by rw [Nat.pow_zero, Nat.mul_one], ?_, by decide, by omega⟩
      show d < 2^11
      omega
    · refine .finite _ _ ⟨2^10 + d, e - 1, rfl, ?_, ?_, ?_⟩
      · show 2^10 + d < 2^11
        omega
      · show e - 1 + 1050 + 10 < 1090
        omega
      · show _ → 2^10 ≤ 2^10 + d
        omega

theorem encode16_finite (a : Bool) (m k : Nat) (digits : m < 2^11) (range : k < 30)
    (normal : k ≠ 0 → 2^10 ≤ m) :
    (encode16 (.finite a (m * 2^k * 2^binary16.least))).toNat = a.toNat * 2^15 + (k * 2^10 + m) := by
  have width : (m * 2^k).log2 - 10 = k := by
    by_cases zero_ : k = 0
    · subst zero_
      by_cases none_ : m = 0
      · subst none_; rfl
      · have := (Nat.log2_lt none_).mpr digits
        rw [Nat.pow_zero, Nat.mul_one]; omega
    · have low := Nat.mul_le_mul_right (2^k) (normal zero_)
      have high := Nat.mul_lt_mul_of_pos_right digits (Nat.two_pow_pos k)
      rw [← Nat.pow_add] at low high
      rw [log2_unique (m * 2^k) (10 + k) low (by rwa [show 10 + k + 1 = 11 + k by omega])]
      omega
  simp only [encode16, Nat.mul_div_cancel _ (Nat.two_pow_pos _), width, BitVec.toNat_ofNat]
  apply Nat.mod_eq_of_lt
  cases a <;> simp only [Bool.toNat_true, Bool.toNat_false] <;> omega

private theorem decode16_finite (a : Bool) (m k : Nat) (digits : m < 2^11) (range : k < 30)
    (normal : k ≠ 0 → 2^10 ≤ m) :
    decode16 (encode16 (.finite a (m * 2^k * 2^binary16.least))) =
      .finite a (m * 2^k * 2^binary16.least) := by
  have bits := encode16_finite a m k digits range normal
  unfold decode16
  rw [bits]
  have sign : (a.toNat * 2^15 + (k * 2^10 + m)) / 2^15 = a.toNat := by cases a <;> simp <;> omega
  have low : (a.toNat * 2^15 + (k * 2^10 + m)) % 2^10 = m % 2^10 := by cases a <;> simp <;> omega
  have high : (a.toNat * 2^15 + (k * 2^10 + m)) / 2^10 % 2^5 = k + m / 2^10 := by
    cases a <;> simp <;> omega
  dsimp only
  rw [sign, low, high]
  have negative : decide (a.toNat = 1) = a := by cases a <;> rfl
  have top : ¬k + m / 2^10 = 31 := by clear bits sign low high; omega
  clear bits sign low high
  rw [negative, if_neg top]
  by_cases small : m < 2^10
  · have : k = 0 := Classical.byContradiction fun h => by have := normal h; omega
    subst this
    have zero_ : 0 + m / 2^10 = 0 := by omega
    rw [if_pos zero_, Nat.mod_eq_of_lt small, Nat.pow_zero, Nat.mul_one]
  · have some_ : ¬k + m / 2^10 = 0 := by omega
    have first : 2^10 + m % 2^10 = m := by omega
    have power : k + m / 2^10 - 1 = k := by omega
    rw [if_neg some_, first, power]

-- The bits of a number stand for this number...
theorem decode16_encode16 (x : Real) (half : x.Half) : decode16 (encode16 x) = x := by
  cases half with
  | nan => decide
  | infinite a => cases a <;> decide
  | finite a n fits =>
    obtain ⟨m, k, value, digits, range, normal⟩ := fits
    have : k + 1050 + 10 < 1090 := range
    rw [value]
    exact decode16_finite a m k digits (by omega) normal

-- ...and only these bits do.
theorem encode16_decode16 (bits : BitVec 16) (number : decode16 bits ≠ .nan) :
    encode16 (decode16 bits) = bits := by
  apply BitVec.eq_of_toNat_eq
  have range := bits.isLt
  unfold decode16 at number ⊢
  dsimp only at number ⊢
  split
  · rename_i top
    rw [if_pos top] at number
    split
    · rename_i zero_
      simp only [encode16, BitVec.toNat_ofNat]
      by_cases sign : bits.toNat / 2^15 = 1 <;> simp [sign] <;> omega
    · rename_i other; rw [if_neg other] at number; exact absurd rfl number
  · rename_i below
    split
    · rename_i zero_
      have := encode16_finite (decide (bits.toNat / 2^15 = 1)) (bits.toNat % 2^10) 0 (by omega) (by decide) (by omega)
      rw [Nat.pow_zero, Nat.mul_one] at this
      rw [this]
      by_cases sign : bits.toNat / 2^15 = 1 <;> simp [sign] <;> omega
    · rename_i normal
      rw [encode16_finite _ _ _ (by omega) (by omega) (by omega)]
      by_cases sign : bits.toNat / 2^15 = 1 <;> simp [sign] <;> omega

/-! ## From f16 to f32 -/

-- A number of binary16 is one of binary32, and zero or far from the tiny ones.
theorem fits16 {n : Nat} (fits : binary16.Fits n) : Fits n ∧ (n ≠ 0 → tiny ≤ n) := by
  obtain ⟨m, k, value, digits, range, _⟩ := fits
  have range : k + 1050 + 10 < 1090 := range
  have digits : m < 2^11 := digits
  by_cases none_ : m = 0
  · subst none_
    rw [Nat.zero_mul, Nat.zero_mul] at value
    exact ⟨value ▸ fits_zero, fun some_ => absurd value some_⟩
  have low := Nat.log2_self_le none_
  have high := @Nat.lt_log2_self m
  have few : m.log2 < 11 := (Nat.log2_lt none_).mpr digits
  constructor
  · refine ⟨m * 2^(23 - m.log2), k + 102 + m.log2, ?_, ?_, by omega, fun _ => ?_⟩
    · show n = m * 2^(23 - m.log2) * 2^(k + 102 + m.log2) * 2^925
      rw [value, Nat.mul_assoc, Nat.mul_assoc, Nat.mul_assoc, ← Nat.pow_add, ← Nat.pow_add, ← Nat.pow_add]
      show m * 2^(k + 1050) = _
      rw [show 23 - m.log2 + (k + 102 + m.log2 + 925) = k + 1050 by omega]
    · have := Nat.mul_lt_mul_of_pos_right high (Nat.two_pow_pos (23 - m.log2))
      rwa [← Nat.pow_add, show m.log2 + 1 + (23 - m.log2) = 24 by omega] at this
    · have := Nat.mul_le_mul_right (2^(23 - m.log2)) low
      rwa [← Nat.pow_add, show m.log2 + (23 - m.log2) = 23 by omega] at this
  · intro _
    have one : 1 ≤ m * 2^k := Nat.mul_pos (Nat.pos_of_ne_zero none_) (Nat.two_pow_pos k)
    have := Nat.mul_le_mul_right (2^binary16.least) one
    rw [← value, Nat.one_mul] at this
    exact Nat.le_trans (Nat.pow_le_pow_right (by decide) (by decide)) this

theorem Real.Half.single {x : Real} (half : x.Half) : x.Single := by
  cases half with
  | nan => exact .nan
  | infinite a => exact .infinite a
  | finite a n fits => exact .finite a n (fits16 fits).1

/-- The way from f16 to f32 is exact. -/
theorem F32.ofF16_real (bits : BitVec 16) : (F32.ofF16 bits).real = decode16 bits := by
  show decode (canonical (encode (decode16 bits))) = _
  rw [decode_canonical, decode_encode _ (decode16_half bits).single]

-- No f16 number is a tiny one of f32.
theorem F32.ofF16_flush (bits : BitVec 16) : (F32.ofF16 bits).real.flush = (F32.ofF16 bits).real := by
  rw [ofF16_real]
  have half := decode16_half bits
  generalize decode16 bits = x at *
  cases half with
  | nan => rfl
  | infinite a => rfl
  | finite a n fits =>
    have large := (fits16 fits).2
    show Real.finite a (if n < tiny then 0 else n) = _
    split
    · have : n = 0 := Classical.byContradiction fun some_ => by have := large some_; omega
      rw [this]
    · rfl

/-! ## From f32 to f16 -/

theorem Real.Single.half {x : Real} (_ : x.Single) : x.half.Half := by
  cases x with
  | nan => exact .nan
  | infinite a => exact .infinite a
  | finite a n =>
    show (binary16.round 0 a n).Half
    rcases binary16.round_fits (by decide) 0 a n with h | ⟨r, h, fits⟩ <;> rw [h]
    · exact .infinite _
    · exact .finite _ _ fits

theorem F32.toF16_real (x : F32) : decode16 x.toF16 = x.real.half :=
  decode16_encode16 _ (decode_single x.1).half

-- A number of binary16 is not rounded...
theorem Real.Half.same {x : Real} (half : x.Half) : x.half = x := by
  cases half with
  | nan => rfl
  | infinite a => rfl
  | finite a n fits =>
    obtain ⟨m, k, value, digits, range, _⟩ := fits
    have range : k + 1050 + 10 < 1090 := range
    have join : n = m * 2^(k + binary16.least) := by rw [value, Nat.pow_add, Nat.mul_assoc]
    have small : m * 2^(k + binary16.least) < 2^binary16.top := by
      have := Nat.mul_lt_mul_of_pos_right digits (Nat.two_pow_pos (k + binary16.least))
      rw [← Nat.pow_add] at this
      have limit : binary16.digits + 1 + (k + binary16.least) ≤ binary16.top := by
        show 10 + 1 + (k + 1050) ≤ 1090
        omega
      exact Nat.lt_of_lt_of_le this (Nat.pow_le_pow_right (by decide) limit)
    have exact_ := round_exact binary16 a m _ digits (Nat.le_add_left ..) small
    rw [← join] at exact_
    exact exact_

/-- ...so it has the same bits after the way to f32 and back. -/
theorem F32.toF16_ofF16 (bits : BitVec 16) (number : decode16 bits ≠ .nan) :
    (F32.ofF16 bits).toF16 = bits := by
  rw [F32.toF16, ofF16_real, (decode16_half bits).same, encode16_decode16 bits number]

-- A number of f16 stays as it is when it is converted again.
theorem F32.half_half (x : F32) : Arithmetic.half (Arithmetic.half x) = Arithmetic.half x := by
  have same : x.real.half.half = x.real.half := by
    rw [← F32.toF16_real]
    exact (decode16_half _).same
  show F32.ofF16 (encode16 (F32.ofF16 x.toF16).real.half) = F32.ofF16 x.toF16
  rw [F32.ofF16_real, F32.toF16_real, same]
  rfl

/-- Of all finite f16 numbers, none is closer to an f32 number than the one that it is
rounded to. If two are equally close, `nearest_spec` says that the result is even. -/
theorem F32.toF16_closest (x : F32) (y : BitVec 16) (a b c : Bool) (n r m : Nat) (from_ : x.real = .finite a n)
    (result : decode16 x.toF16 = .finite b r) (number : decode16 y = .finite c m) :
    distance n r ≤ distance n m := by
  have fits : binary16.Fits m := by
    have := decode16_half y
    rw [number] at this
    cases this
    assumption
  rw [toF16_real, from_] at result
  simpa using binary16.round_closest 0 a b n r m result fits

/-- The result is infinite exactly from 65520 on, which is halfway between the largest
number, 65504, and the next power of two. -/
theorem half_infinite (a : Bool) (n : Nat) :
    binary16.round 0 a n = .infinite a ↔ 65520 * 2^1074 ≤ n := by
  have limit : 65520 * 2^1074 = 4095 * 2^1078 := by decide
  have top : 2^binary16.top = 4096 * 2^1078 := by decide
  rw [limit]
  have pos := Nat.two_pow_pos 1078
  have step : max (n.log2 - binary16.digits) (binary16.least + 0) = max (n.log2 - 10) 1050 := rfl
  have large : binary16.round 0 a n = .infinite a ↔
      4096 * 2^1078 ≤ nearest n (max (n.log2 - 10) 1050) * 2^(max (n.log2 - 10) 1050) := by
    unfold Format.round
    rw [step, top]
    dsimp only
    rw [Nat.sub_zero]
    split <;> simp <;> omega
  rw [large]
  have double : 2^1079 = 2 * 2^1078 := Nat.pow_succ'
  have half_ : 2^1089 = 2048 * 2^1078 := by decide
  rcases Nat.lt_trichotomy n.log2 1089 with less | same | more
  · have small : n < 2^1089 := Nat.lt_of_lt_of_le Nat.lt_log2_self (Nat.pow_le_pow_right (by decide) less)
    have width : max (n.log2 - 10) 1050 ≤ 1089 := by omega
    have below := Nat.mul_le_mul_right (2^(max (n.log2 - 10) 1050))
      (nearest_le n (max (n.log2 - 10) 1050) (2^(1089 - max (n.log2 - 10) 1050))
        (by rw [← two_pow_split width]; omega))
    rw [← two_pow_split width] at below
    rw [half_] at small below
    generalize 2^1078 = H at *
    omega
  · have width : max (n.log2 - 10) 1050 = 1079 := by omega
    rw [width, double]
    obtain ⟨below, above, _, even⟩ := nearest_spec n 1079
    rw [double] at below above even
    generalize nearest n 1079 = q at *
    generalize 2^1078 = H at *
    constructor
    · intro h
      have : 2048 ≤ q := by
        apply Nat.le_of_mul_le_mul_right (c := 2*H) _ (by omega)
        omega
      have := Nat.mul_le_mul_right (2*H) this
      omega
    · intro h
      have least : 2047 ≤ q := by
        apply Nat.le_of_lt_succ
        apply Nat.lt_of_mul_lt_mul_right (a := 2*H)
        rw [Nat.succ_mul q]
        omega
      have : q ≠ 2047 := by
        rintro rfl
        have := even (by omega)
        omega
      have := Nat.mul_le_mul_right (2*H) (show 2048 ≤ q by omega)
      omega
  · have some_ : n ≠ 0 := log2_some (by omega)
    have low := Nat.log2_self_le some_
    have width : max (n.log2 - 10) 1050 = n.log2 - 10 := by omega
    have value : 2^n.log2 = 2^10 * 2^(n.log2 - 10) := by rw [← Nat.pow_add, show 10 + (n.log2 - 10) = n.log2 by omega]
    have least := Nat.mul_le_mul_right (2^(n.log2 - 10)) (le_nearest n (n.log2 - 10) (2^10) (value ▸ low))
    rw [← value] at least
    have next : 2^1090 ≤ 2^n.log2 := Nat.pow_le_pow_right (by decide) more
    have : 2^1090 = 4096 * 2^1078 := top
    rw [width]
    generalize 2^1078 = H at *
    omega

-- A tiny f32 number becomes a zero, so it does not matter that other operations do this
-- to it first.
theorem half_zero (a : Bool) (n : Nat) (small : n < tiny) : binary16.round 0 a n = .finite a 0 := by
  have log : n.log2 - 10 ≤ 1050 := by
    by_cases none_ : n = 0
    · subst none_; decide
    · have := (Nat.log2_lt none_).mpr (show n < 2^948 from small)
      omega
  have zero_ : nearest n 1050 = 0 := by
    have below : n < 2^1049 := Nat.lt_of_lt_of_le small (Nat.pow_le_pow_right (by decide) (by decide))
    have := nearest_unique n 1050 0 (by omega) (by rw [Nat.pow_succ 2 1049]; omega) (fun _ => rfl) (fun _ => rfl)
    exact this
  have := round_step binary16 0 a n 1050 (Nat.max_eq_right log) (by rw [zero_, Nat.zero_mul]; exact Nat.two_pow_pos _)
  rw [this, zero_, Nat.zero_mul]

theorem Real.half_flush (x : Real) : x.flush.half = x.half := by
  cases x with
  | nan => rfl
  | infinite a => rfl
  | finite a n =>
    show (Real.finite a (if n < tiny then 0 else n)).half = _
    split
    · rename_i small
      show binary16.round 0 a 0 = binary16.round 0 a n
      rw [half_zero a n small, half_zero a 0 (by decide)]
    · rfl

end Scone
