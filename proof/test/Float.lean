import Scone
open Scone

/-! The numbers of f32 at the edges of their rules. `check.py` compares many more with a
second definition, which does not come from Lean. -/

private def on (op : Arith) (x y : Word) : Word := (F32.apply op (.word x) (.word y)).1
private def one : Word := 0x3f800000
private def infinity : Word := 0x7f800000
private def minus (x : Word) : Word := x ||| 0x80000000

-- A view keeps a number that an operation makes zero.
#guard (F32.word 1).1 == 1
#guard on .mul 1 one == 0
#guard on .add (minus 1) (minus 0) == minus 0
#guard on .mul 0x007fffff 0x7f7fffff == 0
#guard on .maximum 1 (minus 0) == 0

-- Halfway between two numbers, the even one counts.
#guard on .add one 0x33800000 == one
#guard on .add 0x3f800001 0x33800000 == 0x3f800002
#guard on .add one 0x33800001 == 0x3f800001
#guard on .sub one 0x33000000 == one
#guard on .sub one 0x33000001 == 0x3f7fffff
#guard on .sub 0x3f800001 one == 0x34000000

-- The exact result decides what is tiny. This one would round to 2^-126.
#guard on .mul 0x00800000 0x3f7fffff == 0
#guard on .mul (minus 0x00800000) 0x3f7fffff == minus 0
#guard on .mul 0x00800000 one == 0x00800000
#guard on .sub 0x00800001 0x00800000 == 0

-- The largest number, and the first sum that is too large.
#guard on .add 0x7f7fffff 0x73000000 == infinity
#guard on .add 0x7f7fffff 0x72ffffff == 0x7f7fffff
#guard on .mul (minus 0x7f7fffff) 0x40000000 == minus infinity
#guard on .sub infinity infinity == quiet
#guard on .mul infinity 1 == quiet
#guard on .add infinity (minus one) == infinity

-- Zeros and NaNs.
#guard on .add (minus 0) (minus 0) == minus 0
#guard on .add (minus 0) 0 == 0
#guard on .sub one one == 0
#guard on .mul (minus 0) one == minus 0
#guard [on .minimum 0 (minus 0), on .minimum (minus 0) 0] == [minus 0, minus 0]
#guard [on .maximum 0 (minus 0), on .maximum (minus 0) 0] == [0, 0]
#guard [on .minimum 0xffc00001 one, on .maximum one 0x7f800001, on .add 0x7fc00001 one] == [quiet, quiet, quiet]
#guard on .minimum (minus infinity) (minus one) == minus infinity
#guard (F32.word 0xffffffff).1 == quiet

-- The value of a graph for inputs with these bits: (x + 0) of a matrix, its sum, and x x.
#guard valueText ["f32;2,s;2;0:0,0:1,4:0:1", "0000000180000000", "3f800000"] == some "0000000080000000"
#guard valueText ["f32;2;1;0:0,14:0:2:1", "0000000180000000"] == some "0000000180000000"
#guard valueText ["f32;1x2;2;0:0,13:0:1:0,5:0:1", "3f80000040000000"] == some "40a00000"
#guard valueText ["i32;2;1;0:0,6:0", "ffffffff00000003"] == some "00000002"
#guard valueText ["i32;0;0;0:0", ""] == some ""
#guard valueText ["i32;2;0;0:0", "ffffffff0000000"] == none
#guard valueText ["i32;2;0;0:0", "ffffffff"] == none
#guard valueText ["i32;2;0;0:0"] == none
#guard valueText ["i32;02;0;0:0", "ffffffff00000003"] == none
#guard valueText ["i32;1;0;2:1:1,0:0", "ffffffff"] == none

/-- info: 'Scone.round32_closest' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms round32_closest
/-- info: 'Scone.F32.word_encode' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms F32.word_encode
