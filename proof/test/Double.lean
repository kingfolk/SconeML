import Scone
open Scone Scone.Host

/-! The meaning of the operations of the host, against the arithmetic of this machine. -/

-- The bits of a number of binary64, as `encode` has them for binary32.
private def bits64 : Real → UInt64
  | .nan => 0x7ff8000000000000
  | .infinite a => .ofNat (a.toNat * 2^63 + 2047 * 2^52)
  | .finite a n => .ofNat (a.toNat * 2^63 + ((n.log2 - 52) * 2^52 + n / 2^(n.log2 - 52)))
private def number64 (bits : UInt64) : Real :=
  let e := bits.toNat / 2^52 % 2^11
  let digits := bits.toNat % 2^52
  let negative := bits.toNat / 2^63 = 1
  if e = 2047 then if digits = 0 then .infinite negative else .nan
  else if e = 0 then .finite negative digits else .finite negative ((2^52 + digits) * 2^(e-1))
private def machine (x : Float) : UInt64 := if x.isNaN then 0x7ff8000000000000 else x.toBits

private def edges : List UInt64 :=
  let positive := [0, 1, 0x000fffffffffffff, 0x0010000000000000, 0x1ff0000000000000, 0x36a0000000000000,
    0x36a0000000000001, 0x380fffffe0000000, 0x380fffffffffffff, 0x3810000000000000, 0x3810000010000000,
    0x3810000010000001, 0x3810000030000000, 0x3c90000000000000, 0x3ca0000000000000, 0x3ca0000000000001,
    0x3fe0000000000000, 0x3fefffffffffffff, 0x3ff0000000000000, 0x3ff0000000000001, 0x3ff0000010000000,
    0x3ff0000010000001, 0x3ff0000030000000, 0x3ff5555555555555, 0x4340000000000000, 0x47efffffe0000000,
    0x47efffffefffffff, 0x47effffff0000000, 0x47f0000000000000, 0x5ff0000000000001, 0x7fefffffffffffff,
    0x7ff0000000000000, 0x7ff8000000000000]
  positive ++ positive.map (· ||| 0x8000000000000000)
private def pairs := edges.flatMap fun x => edges.map fun y => (x, y)
#guard edges.all fun x => bits64 (number64 x) == machine (.ofBits x)

-- +. -. *. round once, to the closest number of binary64.
private def agrees (op : Arith) (f : Float → Float → Float) : Bool :=
  pairs.all fun (x, y) => bits64 (double op (number64 x) (number64 y)) == machine (f (.ofBits x) (.ofBits y))
#guard agrees .add (· + ·)
#guard agrees .sub (· - ·)
#guard agrees .mul (· * ·)

-- Int32.bits_of_float rounds to binary32, also to numbers below 2^-126.
#guard edges.all fun x =>
  let single := (Float.ofBits x).toFloat32
  bitsOfFloat (number64 x) == if single.isNaN then quiet else single.toBits.toBitVec
#guard bitsOfFloat (number64 0x36a0000000000000) == 1
-- `flush` makes them zeros before.
#guard flush (number64 0x380fffffffffffff) == some (.finite false 0)
#guard flush (number64 0xb80fffffffffffff) == some (.finite true 0)
#guard flush (number64 0x3810000000000000) == some (number64 0x3810000000000000)
#guard flush .nan == some .nan
#guard (Calc.zeroOf .x).eval flush (double .add) .nan .nan == none

-- Rounding twice can change a result: 1 + 2^-24 + 2^-60 is above the middle of two numbers of
-- binary32, but binary64 has only the middle, and then the even one counts. A sum of two f32
-- numbers never has such digits.
private def exact : Nat := 2^1074 + 2^(1074-24) + 2^(1074-60)
#guard encode (binary32.round 0 false exact) == 0x3f800001
#guard bitsOfFloat (binary64.round 0 false exact) == 0x3f800000

-- For f32 numbers the host and the definition agree.
private def singles : List Word := [0, 1, 0x007fffff, 0x00800000, 0x00800001, 0x00ffffff, 0x20000000, 0x33800000,
  0x33800001, 0x3f7fffff, 0x3f800000, 0x3f800001, 0x7f7fffff, 0x7f800000, 0x7fc00001].flatMap
  fun x => [x, x ||| 0x80000000]
#guard [Arith.add, .sub, .mul, .minimum, .maximum].all fun op => singles.all fun x => singles.all fun y =>
  apply op x y == some (F32.apply op (.word x) (.word y)).1

#guard flushBody.text (doubleText .add) "x" "x" == "if Float.abs x < 0x1p-126 then Float.copy_sign 0. x else x"
#guard applyBody.text (doubleText .add) "a" "b" == "flush (flush a +. flush b)"
#guard applyBody.text (doubleText .maximum) "a" "b" == "flush (Float.max (flush a) (flush b))"

/-- info: 'Scone.Host.apply_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Host.apply_sound
