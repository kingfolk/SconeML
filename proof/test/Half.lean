import Scone
open Scone

/-! The conversions between f32 and f16 at the edges of their rules. `check.py` compares all
f16 numbers, and the f32 numbers around each place where the result changes, with numbers
that do not come from Lean. -/

private def up (bits : BitVec 16) : Word := (F32.ofF16 bits).1
private def down (bits : Word) : BitVec 16 := (F32.word bits).toF16
private def minus (x : Word) : Word := x ||| 0x80000000

-- One, the largest number, the least normal one and the least one of all, zeros.
#guard [0x3c00, 0x7bff, 0x0400, 0x0001, 0, 0x8000].map up ==
  [0x3f800000, 0x477fe000, 0x38800000, 0x33800000, 0, minus 0]
#guard [0x7c00, 0xfc00, 0x7c01, 0x7e00, 0xffff].map up == [0x7f800000, 0xff800000, quiet, quiet, quiet]

-- Halfway between two numbers, the even one counts: near 1, and for subnormal numbers.
#guard [0x3f801000, 0x3f801001, 0x3f802fff, 0x3f803000, 0x3f803001].map down ==
  [0x3c00, 0x3c01, 0x3c01, 0x3c02, 0x3c02]
#guard [0x33000000, 0x33000001, 0x33bfffff, 0x33c00000, 0x387fc000, 0x387fdfff, 0x387fe000].map down ==
  [0, 1, 1, 2, 0x03ff, 0x03ff, 0x0400]
-- Infinity begins at 65520.
#guard [0x477fe000, 0x477fefff, 0x477ff000, 0x7f7fffff, 0x7f800000].map down == [0x7bff, 0x7bff, 0x7c00, 0x7c00, 0x7c00]
-- Signs stay, also those of zeros. Tiny f32 numbers are zeros.
#guard [minus 0, minus 1, minus 0x007fffff, minus 0x33000000, minus 0x477ff000].map down ==
  [0x8000, 0x8000, 0x8000, 0x8000, 0xfc00]
#guard [0x7fc00000, 0xffc00001, 0x7f800001].map down == [quiet16, quiet16, quiet16]
-- The sum 1 + 2^-11 + 2^-24 is above the middle, but it becomes the middle in f32, and then
-- the even number counts. So two roundings are not one.
#guard down (F32.apply .add (.word 0x3f801000) (.word 0x33800000)).1 == 0x3c00

#guard castText ["f32", "3c008001"] == some "3f800000b3800000"
#guard castText ["f16", "3f800000b3800000"] == some "3c008001"
#guard [["f32", "3c0"], ["f16", "3c00"], ["f32", "3C00"], ["i32", ""], ["f32"], []].all (castText · == none)

/-- info: 'Scone.F32.toF16_closest' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms F32.toF16_closest
/-- info: 'Scone.F32.toF16_ofF16' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms F32.toF16_ofF16
/-- info: 'Scone.half_infinite' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms half_infinite
