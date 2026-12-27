import Scone
open Scone

private def x : Term := .var "x"
private def y : Term := .var "y"
private def add := Term.binary .add
private def mul := Term.binary .mul
private def one : List Datum := [.scalar 5, .scalar 7]
private def run (body : Term) (args : List Datum := one) : Option Datum :=
  (Program.mk ["x", "y"] body).eval 16 args

#guard run (add x y) == some (.scalar 12)
#guard run (.var "z") == none
#guard run (.sum x) == none
#guard run (.sum x) [.vector [1, 2, 3], .scalar 0] == some (.scalar 6)
#guard run (add x y) [.vector [1, 2], .vector [3]] == none
#guard run x [.scalar 5] == none

-- An inner name hides an outer one, and names bound together do not see each other.
#guard run (.bind [("x", add x x)] (.bind [("x", add x x)] x)) == some (.scalar 20)
#guard run (.bind [("x", y), ("y", x)] (.binary .sub x y)) == some (.scalar 2)
#guard run (.bind [("x", y), ("z", x)] (.var "z")) == some (.scalar 5)
#guard run (.bind [("z", x), ("z", y)] (.var "z")) == none
#guard run (.bind [("_", x), ("_", y)] x) == some (.scalar 5)

-- What is bound must have a value, used or not.
#guard run (.bind [("_", .sum x)] x) == none

-- A function sees the names at its definition. It cannot call itself.
#guard run (.define "f" ["a"] (mul (.var "a") y) (.bind [("y", .int 1)] (.call "f" [x])))
  == some (.scalar 35)
#guard run (.define "f" ["a"] (.call "f" [.var "a"]) (.call "f" [x])) == none
#guard run (.define "f" ["a"] (.var "a") (.define "f" ["b"] (.call "f" [mul (.var "b") y])
  (.call "f" [x]))) == some (.scalar 35)
#guard run (.define "f" ["a", "b"] (.var "a") (.call "f" [x])) == none
#guard run (.define "f" ["a", "a"] (.var "a") (.call "f" [x, y])) == none
#guard run (.define "f" ["a"] (.var "a") (add (.var "f") x)) == none
#guard run (.call "x" [y]) == none
#guard (Program.mk ["x", "x"] x).eval 16 one == none

-- (x + y) * (x + y), with the sum shared or built twice.
private def shared : Graph := ⟨[.scalar, .scalar], 3,
  [.input 0, .input 1, .binary .add 0 1, .binary .mul 2 2]⟩
private def twice : Graph := ⟨[.scalar, .scalar], 4,
  [.input 0, .input 1, .binary .add 0 1, .binary .add 0 1, .binary .mul 2 3]⟩
private def square : Program := ⟨["x", "y"], .bind [("s", add x y)] (mul (.var "s") (.var "s"))⟩
private def expanded : Program := ⟨["x", "y"], mul (add x y) (add x y)⟩
#guard checkSource shared square && checkSource twice square
#guard checkSource shared expanded && checkSource twice expanded

-- The check compares the text, and does not know that a + b = b + a.
#guard !checkSource shared ⟨["x", "y"], mul (add x y) (add y x)⟩
#guard !checkSource shared ⟨["y", "x"], expanded.body⟩
#guard !checkSource shared ⟨["x"], expanded.body⟩
#guard !checkSource shared ⟨["x", "y", "z"], expanded.body⟩
#guard !checkSource { shared with root := 2 } square
#guard !checkSource { shared with inputs := [.vector 2, .vector 3] } square

/-- info: 'Scone.source_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms source_sound
/-- info: 'Scone.Program.means_unique' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms Program.means_unique
/-- info: 'Scone.program_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms program_sound
