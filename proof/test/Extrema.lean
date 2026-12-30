import Scone
open Scone Scone.Metal

-- The bodies of k_flush and k_ordered for numbers at the edges.
#guard [kFlush 0x007fffff, kFlush 0x807fffff, kFlush 0x00800000, kFlush 0x80800000] ==
  [0, 0x80000000, 0x00800000, 0x80800000]
#guard kFlush 0x7f800001 == 0x7f800001

-- -0 is less than 0, on either side.
#guard [kOrdered 0 0x80000000 true, kOrdered 0x80000000 0 true] == [0x80000000, 0x80000000]
#guard [kOrdered 0 0x80000000 false, kOrdered 0x80000000 0 false] == [0, 0]
#guard [kOrdered 1 0x80000001 true, kOrdered 0x80000001 1 false] == [0x80000000, 0]
#guard [kOrdered 0xbf800000 0xc0000000 true, kOrdered 0xbf800000 0xc0000000 false] == [0xc0000000, 0xbf800000]
#guard [kOrdered 0xff800000 0x7f800000 true, kOrdered 0xff800000 0x7f800000 false] == [0xff800000, 0x7f800000]
-- A NaN is the result, whatever its bits and its sign are.
#guard [kOrdered 0xffc00001 0x7f800000 true, kOrdered 0x3f800000 0x7f800001 true,
  kOrdered 0x7fc00000 0xff800001 false].map canonical == [quiet, quiet, quiet]

private def edges : List Word := [0, 1, 0x007fffff, 0x00800000, 0x00800001, 0x3f7fffff, 0x3f800000, 0x3f800001,
  0x7f7fffff, 0x7f800000, 0x7f800001, 0x7fc00000, 0x7fffffff].flatMap fun x => [x, x ||| 0x80000000]
#guard edges.all fun x => edges.all fun y => [true, false].all fun least =>
  canonical (kOrdered x y least) == (F32.apply (if least then .minimum else .maximum) (.word x) (.word y)).1

/-- info: 'Scone.Metal.kOrdered_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms kOrdered_sound
