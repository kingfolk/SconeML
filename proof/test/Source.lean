import Scone
open Scone

private def x : Term := .var "x"
private def y : Term := .var "y"
private def add := Term.binary .add
private def mul := Term.binary .mul
private def one : List Datum := [Scone.scalar 5, Scone.scalar 7]
private def vector (xs : List Word) : Datum := tabulate [xs.length] fun cs => xs.getD (cs.getD 0 0) 0
private def tensor (s : Shape) : Datum := tabulate s fun cs => BitVec.ofNat 32 (position s cs)
private def run (body : Term) (args : List Datum := one) : Option (Shape × List Word) :=
  ((Program.mk ["x", "y"] body).eval 16 args).map fun d => (d.shape, d.elements)

#guard run (add x y) == some ([], [12])
#guard run (.var "z") == none
#guard run (.unary .sum x) == none
#guard run (.unary .sum x) [vector [1, 2, 3], Scone.scalar 0] == some ([], [6])
#guard run (add x y) [vector [1, 2], vector [3]] == some ([2], [4, 5])
#guard run (add x y) [vector [1, 2], vector [3, 4, 5]] == none
#guard run x [Scone.scalar 5] == none

-- Axes can count from the end, and one extent of a new shape can be left open.
private def shape (f : Form) (s : Shape) : Option Shape :=
  (run (.unary f x) [tensor s, Scone.scalar 0]).map Prod.fst
#guard shape (.transpose none) [2, 3, 4] == some [4, 3, 2]
#guard shape (.transpose (some [-1, 0, 1])) [2, 3, 4] == some [4, 2, 3]
#guard shape (.transpose (some [-4, 0, 1])) [2, 3, 4] == none
#guard shape (.transpose (some [-1, 2, 0])) [2, 3, 4] == none
#guard shape (.transpose none) [] == some []
#guard shape (.reshape [6, -1]) [2, 3, 4] == some [6, 4]
#guard shape (.reshape [5, -1]) [2, 3, 4] == none
#guard shape (.reshape [-1, -1]) [1] == none
#guard shape (.reshape [0, -1]) [0] == none
#guard shape (.reshape [3, -1]) [0] == some [3, 0]
#guard shape (.reshape [-2, -12]) [2, 3, 4] == none
#guard shape (.reshape []) [1, 1] == some []
#guard shape (.broadcast [5, 2, 3]) [2, 1] == some [5, 2, 3]
#guard shape (.broadcast [-1, 3]) [1, 3] == none

-- An inner name hides an outer one, and names bound together do not see each other.
#guard run (.bind [("x", add x x)] (.bind [("x", add x x)] x)) == some ([], [20])
#guard run (.bind [("x", y), ("y", x)] (.binary .sub x y)) == some ([], [2])
#guard run (.bind [("x", y), ("z", x)] (.var "z")) == some ([], [5])
#guard run (.bind [("z", x), ("z", y)] (.var "z")) == none
#guard run (.bind [("_", x), ("_", y)] x) == some ([], [5])

-- What is bound must have a value, used or not.
#guard run (.bind [("_", .unary .sum x)] x) == none

-- A function sees the names at its definition. It cannot call itself.
#guard run (.define "f" ["a"] (mul (.var "a") y) (.bind [("y", .int 1)] (.call "f" [x])))
  == some ([], [35])
#guard run (.define "f" ["a"] (.call "f" [.var "a"]) (.call "f" [x])) == none
#guard run (.define "f" ["a"] (.var "a") (.define "f" ["b"] (.call "f" [mul (.var "b") y])
  (.call "f" [x]))) == some ([], [35])
#guard run (.define "f" ["a", "b"] (.var "a") (.call "f" [x])) == none
#guard run (.define "f" ["a", "a"] (.var "a") (.call "f" [x, y])) == none
#guard run (.define "f" ["a"] (.var "a") (add (.var "f") x)) == none
#guard run (.call "x" [y]) == none
#guard ((Program.mk ["x", "x"] x).eval 16 one).isNone

-- (x + y) * (x + y), with the sum shared or built twice.
private def shared : Graph := ⟨[[], []], 3,
  [.input 0, .input 1, .binary .add 0 1, .binary .mul 2 2]⟩
private def twice : Graph := ⟨[[], []], 4,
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
#guard !checkSource { shared with inputs := [[2], [3]] } square

-- A sum, a transpose and its reverse are different nodes.
private def view (op : Unary) : Graph := ⟨[[2, 2]], 1, [.input 0, .unary op 0]⟩
private def written (f : Form) : Program := ⟨["x"], .unary f x⟩
#guard checkSource (view (.transpose [1, 0])) (written (.transpose none))
#guard checkSource (view (.transpose [1, 0])) (written (.transpose (some [-1, 0])))
#guard !checkSource (view (.transpose [1, 0])) (written (.transpose (some [0, 1])))
#guard !checkSource (view (.transpose [0, 1])) (written (.reshape [2, 2]))
#guard !checkSource (view (.reshape [2, 2])) (written (.broadcast [2, 2]))
#guard checkSource (view (.reshape [4])) (written (.reshape [-1]))
#guard !checkSource (view (.reshape [5])) (written (.reshape [5]))

/-- info: 'Scone.source_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms source_sound
/-- info: 'Scone.Program.means_unique' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Program.means_unique
