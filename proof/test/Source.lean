import Scone
open Scone

private def x : Term := .var "x"
private def y : Term := .var "y"
private def add := Term.binary (.each .add)
private def mul := Term.binary (.each .mul)
private def one : List (Datum Word) := [Scone.scalar 5, Scone.scalar 7]
private def vector (xs : List Word) : Datum Word := tabulate [xs.length] fun cs => xs.getD (cs.getD 0 0) 0
private def tensor (s : Shape) : Datum Word := tabulate s fun cs => BitVec.ofNat 32 (position s cs)
private def run (body : Term) (args : List (Datum Word) := one) : Option (Shape × List Word) :=
  (single ((Program.mk ["x", "y"] body).eval 16 args)).map fun d => (d.shape, d.elements)

#guard run (add x y) == some ([], [12])
#guard run (.var "z") == none
#guard run (.unary (.sum none false) x) == none
#guard run (.unary (.sum none false) x) [vector [1, 2, 3], Scone.scalar 0] == some ([], [6])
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

-- A sum along an axis can keep it with one element.
#guard shape (.sum (some 1) false) [2, 3, 4] == some [2, 4]
#guard shape (.sum (some (-1)) true) [2, 3, 4] == some [2, 3, 1]
#guard shape (.sum (some 3) false) [2, 3, 4] == none
#guard shape (.sum (some (-4)) true) [2, 3, 4] == none
#guard shape (.sum none true) [2, 3] == some [1, 1]
#guard shape (.sum (some 0) false) [3] == some []
#guard shape (.sum (some 0) true) [3] == some [1]
#guard shape (.sum (some 0) false) [] == none

-- An inner name hides an outer one, and names bound together do not see each other.
#guard run (.bind [("x", add x x)] (.bind [("x", add x x)] x)) == some ([], [20])
#guard run (.bind [("x", y), ("y", x)] (.binary (.each .sub) x y)) == some ([], [2])
#guard run (.bind [("x", y), ("z", x)] (.var "z")) == some ([], [5])
#guard run (.bind [("z", x), ("z", y)] (.var "z")) == none
#guard run (.bind [("_", x), ("_", y)] x) == some ([], [5])

-- What is bound must have a value, used or not.
#guard run (.bind [("_", .unary (.sum none false) x)] x) == none

-- A function sees the names at its definition. It cannot call itself.
#guard run (.define "f" ["a"] (mul (.var "a") y) (.bind [("y", .number .i32 1)] (.call "f" [x])))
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
private def shared : Graph := ⟨.i32, [[], []], [3],
  [.input 0, .input 1, .binary (.each .add) 0 1, .binary (.each .mul) 2 2]⟩
private def twice : Graph := ⟨.i32, [[], []], [4],
  [.input 0, .input 1, .binary (.each .add) 0 1, .binary (.each .add) 0 1, .binary (.each .mul) 2 3]⟩
private def square : Program := ⟨["x", "y"], .bind [("s", add x y)] (mul (.var "s") (.var "s"))⟩
private def expanded : Program := ⟨["x", "y"], mul (add x y) (add x y)⟩
#guard checkSource shared square && checkSource twice square
#guard checkSource shared expanded && checkSource twice expanded

-- The check compares the text, and does not know that a + b = b + a.
#guard !checkSource shared ⟨["x", "y"], mul (add x y) (add y x)⟩
#guard !checkSource shared ⟨["y", "x"], expanded.body⟩
#guard !checkSource shared ⟨["x"], expanded.body⟩
#guard !checkSource shared ⟨["x", "y", "z"], expanded.body⟩
#guard !checkSource { shared with roots := [2] } square
#guard !checkSource { shared with inputs := [[2], [3]] } square

-- Several results. They are the nodes of the text in its order, and nothing else has the
-- same value and another place.
private def all (body : Term) : Option (List (List Word)) :=
  ((Program.mk ["x", "y"] body).eval 16 one).map fun ds => ds.map Datum.elements
private def s := Term.var "s"
#guard all (.tuple [x, add x y, x]) == some [[5], [12], [5]]
#guard all (.tuple []) == some []
#guard all (.tuple [x]) == all x
#guard all (.split ["a", "b"] (.tuple [y, x]) (add (.var "a") (mul (.var "b") (.var "b")))) == some [[32]]
-- The names are bound together: the second part still sees the outer x.
#guard all (.split ["x", "y"] (.tuple [y, x]) (.tuple [x, y])) == some [[7], [5]]
#guard all (.define "f" ["a"] (.tuple [.var "a", mul (.var "a") (.var "a")]) (.call "f" [y])) == some [[7], [49]]
#guard all (.define "f" ["a"] (.tuple [.var "a", y]) (.split ["p", "q"] (.call "f" [x]) (add (.var "p") (.var "q")))) ==
  some [[12]]
-- The number of names has to fit, and the names have to differ.
#guard all (.split ["a", "b", "c"] (.tuple [y, x]) x) == none
#guard all (.split ["a"] (.tuple [y, x]) x) == none
#guard all (.split ["a", "a"] (.tuple [y, x]) x) == none
-- A tuple is not an operand, an argument, a part of a tuple or the value of one name.
private def pair := Term.tuple [x, y]
#guard all (add pair x) == none
#guard all (.unary (.sum none false) pair) == none
#guard all (.tuple [pair, x]) == none
#guard all (.bind [("s", pair)] x) == none
#guard all (.define "f" ["a"] x (.call "f" [pair])) == none
private def results (roots : List Nat) := { shared with roots }
#guard checkSource (results [3, 2, 0]) ⟨["x", "y"], .bind [("s", add x y)] (.tuple [mul s s, s, x])⟩
#guard !checkSource (results [2, 3, 0]) ⟨["x", "y"], .bind [("s", add x y)] (.tuple [mul s s, s, x])⟩
#guard !checkSource (results [3, 2, 1]) ⟨["x", "y"], .bind [("s", add x y)] (.tuple [mul s s, s, x])⟩
#guard !checkSource (results [3, 2]) ⟨["x", "y"], .bind [("s", add x y)] (.tuple [mul s s, s, x])⟩
#guard !checkSource (results [3, 2, 0, 0]) ⟨["x", "y"], .bind [("s", add x y)] (.tuple [mul s s, s, x])⟩
-- A result that is shared in the graph can be written twice in the text.
#guard checkSource (results [3, 2, 2]) ⟨["x", "y"], .tuple [mul (add x y) (add x y), add x y, add x y]⟩
#guard checkSource { twice with roots := [4, 2, 3] } ⟨["x", "y"], .bind [("s", add x y)] (.tuple [mul s s, s, s])⟩

-- A sum, a transpose and its reverse are different nodes.
private def view (op : Unary) : Graph := ⟨.i32, [[2, 2]], [1], [.input 0, .unary op 0]⟩
private def written (f : Form) : Program := ⟨["x"], .unary f x⟩
#guard checkSource (view (.transpose [1, 0])) (written (.transpose none))
#guard checkSource (view (.transpose [1, 0])) (written (.transpose (some [-1, 0])))
#guard !checkSource (view (.transpose [1, 0])) (written (.transpose (some [0, 1])))
#guard !checkSource (view (.transpose [0, 1])) (written (.reshape [2, 2]))
#guard !checkSource (view (.reshape [2, 2])) (written (.broadcast [2, 2]))
#guard checkSource (view .sum) (written (.sum none false))
#guard checkSource (view (.sumAxis 1)) (written (.sum (some (-1)) false))
#guard !checkSource (view (.sumAxis 1)) (written (.sum (some 0) false))
#guard !checkSource (view (.sumAxis 1)) (written (.sum (some 1) true))
#guard !checkSource (view .sum) (written (.sum (some 0) false))
private def kept (s : Shape) (op : Unary) (t : Shape) : Graph :=
  ⟨.i32, [s], [2], [.input 0, .unary op 0, .unary (.reshape t) 1]⟩
#guard checkSource (kept [2, 2] (.sumAxis 1) [2, 1]) (written (.sum (some 1) true))
#guard !checkSource (kept [2, 2] (.sumAxis 1) [1, 2]) (written (.sum (some 1) true))
#guard checkSource (kept [2, 2] .sum [1, 1]) (written (.sum none true))
-- The only axis of a vector gives the sum of all elements.
#guard checkSource (kept [4] .sum [1]) (written (.sum (some 0) true))
#guard !checkSource (kept [4] (.sumAxis 0) [1]) (written (.sum (some 0) true))
#guard checkSource (view (.reshape [4])) (written (.reshape [-1]))
#guard !checkSource (view (.reshape [5])) (written (.reshape [5]))

-- A literal has the type of the tensors.
private def plus (t : Element) (k : Word) : Graph :=
  ⟨t, [[2]], [2], [.input 0, .constant k, .binary (.each .add) 0 1]⟩
private def literal (t : Element) (k : Word) : Program := ⟨["x"], add x (.number t k)⟩
#guard run (add x (.number .i32 2)) == some ([], [7])
#guard run (add x (.number .f32 2)) == none
#guard checkSource (plus .i32 2) (literal .i32 2) && checkSource (plus .f32 2) (literal .f32 2)
#guard !checkSource (plus .i32 2) (literal .f32 2) && !checkSource (plus .f32 2) (literal .i32 2)
-- The zeros of f32 are different numbers.
#guard !checkSource (plus .f32 0) (literal .f32 0x80000000)
-- The operands of a matrix product have an order.
private def product (a b : Nat) (p : Precision := .full) : Graph :=
  ⟨.f32, [[2, 2], [2, 2]], [2], [.input 0, .input 1, .binary (.matmul p) a b]⟩
#guard checkSource (product 0 1) ⟨["x", "y"], .binary .matmul (.var "x") (.var "y")⟩
#guard !checkSource (product 1 0) ⟨["x", "y"], .binary .matmul (.var "x") (.var "y")⟩
#guard !checkSource (product 0 1) ⟨["x", "y"], .binary (.each .mul) (.var "x") (.var "y")⟩
#guard !checkSource { product 0 1 with element := .i32 }
  ⟨["x", "y"], .binary .matmul (.var "x") (.var "y")⟩
-- The type of the operands decides which product it is.
private def halves (p : Precision) (op : Binary) : Graph :=
  ⟨.f32, [[2, 2]], [3], [.input 0, .unary (.cast .half) 0, .binary op 1 1, .unary (.cast p) 2]⟩
private def converted : Program := ⟨["x"], .unary (.cast .full)
  (.binary .matmul (.unary (.cast .half) (.var "x")) (.unary (.cast .half) (.var "x")))⟩
#guard !checkSource (halves .full (.matmul .full)) converted && !checkSource (halves .half (.matmul .half)) converted
#guard !checkSource (product 0 1 .half) ⟨["x", "y"], .binary .matmul (.var "x") (.var "y")⟩
#guard checkSource { view .sum with element := .f32 } (written (.sum none false))
#guard checkSource { view (.sumAxis 1) with element := .f32 } (written (.sum (some 1) false))
#guard !checkSource { view (.sumAxis 1) with element := .f32 } (written (.sum (some 0) false))

-- Without a gradient, the meaning is the value of the text.
example (ds : List (Datum Word)) : square.Means one ds ↔ ∃ depth, square.eval depth one = some ds :=
  square.means_eval rfl one ds

/-- info: 'Scone.Program.means_eval' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Program.means_eval
/-- info: 'Scone.source_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms source_sound
/-- info: 'Scone.Program.means_unique' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Program.means_unique
