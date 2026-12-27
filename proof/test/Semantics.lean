import Scone
open Scone

-- sum (x * y - 3) + sum x, with x and y of three elements.
private def g : Graph := ⟨[.vector 3, .vector 3], 7, [.input 0, .input 1, .binary .mul 0 1,
  .constant 3, .binary .sub 2 3, .sum 4, .sum 0, .binary .add 5 6]⟩
private def x : Datum := .vector [1, 2, 3]
private def y : Datum := .vector [4, 5, 6]
#guard g.eval [x, y] == some (.scalar 29)
#guard g.shapes == [some (.vector 3), some (.vector 3), some (.vector 3), some .scalar,
  some (.vector 3), some .scalar, some .scalar, some .scalar]
#guard { g with root := 4 }.eval [x, y] == some (.vector [1, 7, 15])

-- Arithmetic wraps. The empty sum is zero.
#guard (Datum.scalar 0x80000000).binary .sub (.scalar 1) == some (.scalar 0x7fffffff)
#guard (Datum.scalar 0x10001).binary .mul (.vector [0x10001]) == some (.vector [0x20001])
#guard (⟨[.vector 0], 1, [.input 0, .sum 0]⟩ : Graph).eval [.vector []] == some (.scalar 0)

-- A vector of length one is no scalar: it neither broadcasts nor sums to itself.
#guard (Datum.vector [1]).binary .add (.vector [1, 2]) == none
#guard (⟨[.vector 1], 1, [.input 0, .sum 0]⟩ : Graph).eval [.vector [5]] == some (.scalar 5)
#guard (⟨[.scalar], 1, [.input 0, .sum 0]⟩ : Graph).eval [.scalar 5] == none
-- A use before the definition has no value.
#guard (⟨[], 0, [.binary .add 1 1, .constant 1]⟩ : Graph).eval [] == none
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
