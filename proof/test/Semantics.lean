import Scone
open Scone

private def tensor (s : Shape) (xs : List Word) : Datum := tabulate s fun cs => xs.getD (position s cs) 0
private def vector (xs : List Word) : Datum := tensor [xs.length] xs
private def show_ (d : Option Datum) : Option (Shape × List Word) := d.map fun d => (d.shape, d.elements)

-- sum (x * y - 3) + sum x, with x and y of three elements.
private def g : Graph := ⟨[[3], [3]], 7, [.input 0, .input 1, .binary .mul 0 1,
  .constant 3, .binary .sub 2 3, .unary .sum 4, .unary .sum 0, .binary .add 5 6]⟩
private def x : Datum := vector [1, 2, 3]
private def y : Datum := vector [4, 5, 6]
#guard show_ (g.eval [x, y]) == some ([], [29])
#guard g.shapes == [some [3], some [3], some [3], some [], some [3], some [], some [], some []]
#guard show_ ({ g with root := 4 }.eval [x, y]) == some ([3], [1, 7, 15])

-- Arithmetic wraps. The empty sum is zero.
#guard show_ ((scalar 0x80000000).binary .sub (scalar 1)) == some ([], [0x7fffffff])
#guard show_ ((scalar 0x10001).binary .mul (vector [0x10001])) == some ([1], [0x20001])
#guard show_ ((vector []).unary .sum) == some ([], [0])

-- A vector of length one is repeated, but it is no scalar.
#guard show_ ((vector [1]).binary .add (vector [1, 2])) == some ([2], [2, 3])
#guard show_ ((vector [1, 2, 3]).binary .add (vector [1, 2])) == none
#guard show_ ((vector [5]).unary .sum) == some ([], [5])
#guard show_ ((scalar 5).unary .sum) == none

-- Shapes meet at the last axis.
#guard broadcast [2, 1, 3] [4, 1] == some [2, 4, 3]
#guard broadcast [2, 3] [2] == none
#guard broadcast [0, 3] [1, 1] == some [0, 3]
#guard broadcast [0] [2] == none
private def m := tensor [2, 3] [1, 2, 3, 4, 5, 6]
#guard show_ (m.binary .sub (vector [1, 2, 3])) == some ([2, 3], [0, 0, 0, 3, 3, 3])
#guard show_ (m.binary .sub (tensor [2, 1] [1, 2])) == some ([2, 3], [0, 1, 2, 2, 3, 4])
#guard show_ ((vector [1, 2]).binary .sub (tensor [2, 1] [0, 1])) == some ([2, 2], [1, 2, 0, 1])

#guard show_ (m.unary .sum) == some ([], [21])
#guard show_ (m.unary (.sumAxis 0)) == some ([3], [5, 7, 9])
#guard show_ (m.unary (.sumAxis 1)) == some ([2], [6, 15])
#guard show_ (m.unary (.sumAxis 2)) == none
#guard show_ ((vector [1, 2]).unary (.sumAxis 0)) == some ([], [3])
#guard show_ ((scalar 1).unary (.sumAxis 0)) == none
#guard show_ ((tensor [2, 0, 3] []).unary (.sumAxis 1)) == some ([2, 3], [0, 0, 0, 0, 0, 0])
#guard show_ ((tensor [2, 0, 3] []).unary (.sumAxis 2)) == some ([2, 0], [])
#guard show_ (m.unary (.transpose [1, 0])) == some ([3, 2], [1, 4, 2, 5, 3, 6])
#guard show_ (m.unary (.transpose [0, 1])) == some ([2, 3], m.elements)
#guard show_ (m.unary (.transpose [0])) == none
#guard show_ (m.unary (.transpose [1, 1])) == none
#guard show_ (m.unary (.transpose [1, 2])) == none
#guard show_ (m.unary (.reshape [3, 1, 2])) == some ([3, 1, 2], m.elements)
#guard show_ (m.unary (.reshape [3, 3])) == none
#guard show_ ((scalar 7).unary (.reshape [1, 1])) == some ([1, 1], [7])
#guard show_ ((vector [1, 2]).unary (.broadcast [2, 2])) == some ([2, 2], [1, 2, 1, 2])
#guard show_ ((tensor [2, 1] [1, 2]).unary (.broadcast [2, 2])) == some ([2, 2], [1, 1, 2, 2])
#guard show_ ((vector [1, 2]).unary (.broadcast [2, 1])) == none
#guard show_ ((vector [1, 2]).unary (.broadcast [])) == none
-- Axis i of the result is axis (axes i) of the operand.
private def cube := tabulate [2, 3, 4] fun cs => BitVec.ofNat 32 (cs.foldl (10 * · + ·) 0)
#guard (cube.unary (.transpose [2, 0, 1])).map (fun d => (d.shape, d.at [3, 1, 2])) ==
  some ([4, 2, 3], 123)

-- A use before the definition has no value.
#guard show_ ((⟨[], 0, [.binary .add 1 1, .constant 1]⟩ : Graph).eval []) == none
#guard !(⟨[], 0, [.binary .add 1 1, .constant 1]⟩ : Graph).ordered

-- The theorems use nothing but the standard axioms of Lean. In particular
-- there is no `sorry`, and no proof trusts compiled code.
/-- info: 'Scone.parallel_translation_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms parallel_translation_sound
/-- info: 'Scone.plans_agree' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms plans_agree
/-- info: 'Scone.sum_order' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms sum_order
/-- info: 'Scone.Safe.accounted' depends on axioms: [propext] -/
#guard_msgs in #print axioms Safe.accounted
