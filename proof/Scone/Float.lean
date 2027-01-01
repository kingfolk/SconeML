import Scone.Semantics

/- What a single operation on f32 numbers gives, bit by bit. This is a part of the
definition of the language, like Semantics.lean. It computes with exact integers and
rounds once, by the rules in docs/f32-execution.md. The conversions between f32 and f16 are here
too, by the rules in docs/element-types.md. -/
namespace Scone

/-! ## Exact numbers -/

-- What the bits of a floating point number stand for. A finite one is n * 2^-1074 with
-- a sign, also if n is zero. The least positive number of binary64 is 2^-1074, so all
-- numbers of binary16, binary32 and binary64 have this form.
inductive Real where
  | nan
  | infinite (negative : Bool)
  | finite (negative : Bool) (n : Nat)
  deriving DecidableEq, Repr

-- The multiple of 2^k that is closest to n, divided by 2^k. If two are equally close, it
-- is the even one.
def nearest (n k : Nat) : Nat :=
  let q := n / 2^k
  let r := n % 2^k
  if 2^k < 2*r ∨ 2*r = 2^k ∧ q % 2 = 1 then q+1 else q

-- The numbers of a format have the form m * 2^k with k ≥ least and m < 2^(digits+1), and
-- are less than 2^top. All of this is in units of 2^-1074.
structure Format where
  digits : Nat              -- after the first one
  least : Nat
  top : Nat

def binary16 : Format := ⟨10, 1074-24, 1074+16⟩
def binary32 : Format := ⟨23, 1074-149, 1074+128⟩
def binary64 : Format := ⟨52, 0, 1074+1024⟩

-- The number of the format that is closest to n * 2^-(1074+u).
def Format.round (f : Format) (u : Nat) (negative : Bool) (n : Nat) : Real :=
  let k := max (n.log2 - f.digits) (f.least + u)
  let m := nearest n k * 2^(k-u)
  if m < 2^f.top then .finite negative m else .infinite negative

/-! ## Operations

The rules for NaNs, infinities and the signs of zeros are the same in all formats. The
function `finish` gets the exact result n * 2^-(1074+u) with its sign. -/

abbrev Finish := Nat → Bool → Nat → Real

def signed (negative : Bool) (n : Nat) : Int := if negative then -n else n

def Real.negate : Real → Real
  | .nan => .nan
  | .infinite a => .infinite (!a)
  | .finite a n => .finite (!a) n

-- A sum that is zero is -0 only if both terms are.
def Real.add (finish : Finish) : Real → Real → Real
  | .nan, _ | _, .nan => .nan
  | .infinite a, .infinite b => if a = b then .infinite a else .nan
  | .infinite a, .finite .. | .finite .., .infinite a => .infinite a
  | .finite a m, .finite b n =>
    let sum := signed a m + signed b n
    if sum = 0 then .finite (a && b) 0 else finish 0 (sum < 0) sum.natAbs

def Real.sub (finish : Finish) (x y : Real) : Real := x.add finish y.negate

def Real.mul (finish : Finish) : Real → Real → Real
  | .nan, _ | _, .nan => .nan
  | .infinite a, .infinite b => .infinite (a != b)
  | .infinite a, .finite b n | .finite b n, .infinite a => if n = 0 then .nan else .infinite (a != b)
  | .finite a m, .finite b n => finish 1074 (a != b) (m * n)

-- The order of all numbers but NaN. -0 comes before 0.
def Real.before : Real → Real → Bool
  | .nan, _ | _, .nan => false
  | .infinite a, .infinite b => a && !b
  | .infinite a, .finite .. => a
  | .finite .., .infinite b => !b
  | .finite true m, .finite true n => n < m
  | .finite a m, .finite b n => a && !b || (!a && !b && m < n)

def Real.minimum (x y : Real) : Real :=
  if x = .nan ∨ y = .nan then .nan else if y.before x then y else x
def Real.maximum (x y : Real) : Real :=
  if x = .nan ∨ y = .nan then .nan else if x.before y then y else x

def Real.apply (finish : Finish) : Arith → Real → Real → Real
  | .add => Real.add finish
  | .sub => Real.sub finish
  | .mul => Real.mul finish
  | .minimum => Real.minimum
  | .maximum => Real.maximum

/-! ## The rules of f32 -/

-- Numbers below 2^-126 become zeros and keep their sign, before an operation...
def tiny : Nat := 2^(1074-126)

def Real.flush : Real → Real
  | .finite a n => .finite a (if n < tiny then 0 else n)
  | x => x

-- ...and after it. The exact result decides, not the rounded one.
def finish32 : Finish := fun u negative n =>
  if n < tiny * 2^u then .finite negative 0 else binary32.round u negative n

-- The highest bit is the sign, 8 bits are the exponent, and 23 the digits after the
-- first one, which is a one unless the exponent is zero.
def decode (bits : Word) : Real :=
  let negative := bits.toNat / 2^31 = 1
  let exponent := bits.toNat / 2^23 % 2^8
  let digits := bits.toNat % 2^23
  if exponent = 255 then if digits = 0 then .infinite negative else .nan
  else if exponent = 0 then .finite negative (digits * 2^binary32.least)
  else .finite negative ((2^23 + digits) * 2^(exponent-1) * 2^binary32.least)

def quiet : Word := 0x7fc00000

-- The bits of a number of binary32. A NaN has many, and this is one of them.
def encode : Real → Word
  | .nan => quiet
  | .infinite a => BitVec.ofNat 32 (a.toNat * 2^31 + 255 * 2^23)
  | .finite a n =>
    let m := n / 2^binary32.least
    let k := m.log2 - 23
    BitVec.ofNat 32 (a.toNat * 2^31 + (k * 2^23 + m / 2^k))

/-! ## The numbers of a tensor -/

-- All NaNs are one number, with the bits `quiet`. All other bits count.
def canonical (bits : Word) : Word := if decode bits = .nan then quiet else bits

theorem canonical_idem (bits : Word) : canonical (canonical bits) = canonical bits := by
  unfold canonical
  by_cases h : decode bits = .nan
  · rw [if_pos h, if_pos (by decide)]
  · rw [if_neg h, if_neg h]

def F32 := { bits : Word // canonical bits = bits }
  deriving DecidableEq, Repr

def F32.word (bits : Word) : F32 := ⟨canonical bits, canonical_idem bits⟩
def F32.real (x : F32) : Real := decode x.1

def F32.apply (op : Arith) (x y : F32) : F32 :=
  .word (encode (Real.apply finish32 op x.real.flush y.real.flush))

/-! ## The conversions between f32 and f16

Every number of binary16 is one of binary32, so the way to f32 is exact, and the way to
f16 rounds once. The subnormal numbers of binary16 are kept. Those of binary32 are far
below them and become zeros with their sign. -/

-- As in binary32, with 5 bits for the exponent and 10 for the digits after the first one.
def decode16 (bits : BitVec 16) : Real :=
  let negative := bits.toNat / 2^15 = 1
  let exponent := bits.toNat / 2^10 % 2^5
  let digits := bits.toNat % 2^10
  if exponent = 31 then if digits = 0 then .infinite negative else .nan
  else if exponent = 0 then .finite negative (digits * 2^binary16.least)
  else .finite negative ((2^10 + digits) * 2^(exponent-1) * 2^binary16.least)

def quiet16 : BitVec 16 := 0x7e00

def encode16 : Real → BitVec 16
  | .nan => quiet16
  | .infinite a => BitVec.ofNat 16 (a.toNat * 2^15 + 31 * 2^10)
  | .finite a n =>
    let m := n / 2^binary16.least
    let k := m.log2 - 10
    BitVec.ofNat 16 (a.toNat * 2^15 + (k * 2^10 + m / 2^k))

-- The closest number of binary16. From 65520 on it is infinite.
def Real.half : Real → Real
  | .finite a n => binary16.round 0 a n
  | x => x

def F32.toF16 (x : F32) : BitVec 16 := encode16 x.real.half
def F32.ofF16 (bits : BitVec 16) : F32 := .word (encode (decode16 bits))

/-! ## The numbers of a program -/

instance : Arithmetic F32 := ⟨.f32, F32.word, F32.apply, fun x => .ofF16 x.toF16, nofun, nofun⟩

def Element.Number : Element → Type
  | .i32 => Word
  | .f32 => F32

instance : (e : Element) → Arithmetic e.Number
  | .i32 => inferInstanceAs (Arithmetic Word)
  | .f32 => inferInstanceAs (Arithmetic F32)

instance : (e : Element) → DecidableEq e.Number
  | .i32 => inferInstanceAs (DecidableEq Word)
  | .f32 => inferInstanceAs (DecidableEq F32)

theorem element_of (t : Element) : Element.of t.Number = t := by cases t <;> rfl

end Scone
