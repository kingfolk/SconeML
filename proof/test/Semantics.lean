import Scone
open Scone

private def tensor (s : Shape) (xs : List Word) : Datum Word := tabulate s fun cs => xs.getD (position s cs) 0
private def vector (xs : List Word) : Datum Word := tensor [xs.length] xs
private def show_ (d : Option (Datum α)) : Option (Shape × List α) := d.map fun d => (d.shape, d.elements)
private def value [Arithmetic α] (g : Graph) (args : List (Datum α)) := show_ (single (g.eval args))

-- sum (x * y - 3) + sum x, with x and y of three elements.
private def g : Graph := ⟨.i32, [[3], [3]], [7], [.input 0, .input 1, .binary (.each .mul) 0 1,
  .constant 3, .binary (.each .sub) 2 3, .unary .sum 4, .unary .sum 0, .binary (.each .add) 5 6]⟩
private def x : Datum Word := vector [1, 2, 3]
private def y : Datum Word := vector [4, 5, 6]
#guard value g [x, y] == some ([], [29])
#guard g.shapes == [some [3], some [3], some [3], some [], some [3], some [], some [], some []]
#guard value { g with roots := [4] } [x, y] == some ([3], [1, 7, 15])
-- The results have the order of the roots, and one node can be several of them.
#guard ({ g with roots := [7, 0, 4, 0] }.eval [x, y]).map (fun ds : List (Datum Word) => ds.map Datum.elements) ==
  some [[29], [1, 2, 3], [1, 7, 15], [1, 2, 3]]
#guard ({ g with roots := [7, 8] }.eval [x, y]).isNone

-- Arithmetic wraps. The empty sum is zero.
#guard show_ ((scalar (0x80000000 : Word)).binary (.each .sub) (scalar 1)) == some ([], [0x7fffffff])
#guard show_ ((scalar (0x10001 : Word)).binary (.each .mul) (vector [0x10001])) == some ([1], [0x20001])
#guard show_ ((vector []).unary .sum) == some ([], [0])
-- The order is that of signed numbers.
#guard show_ ((scalar (0xffffffff : Word)).binary (.each .minimum) (vector [1, 0x80000000])) ==
  some ([2], [0xffffffff, 0x80000000])
#guard show_ ((scalar (0xffffffff : Word)).binary (.each .maximum) (vector [1, 0x80000000])) ==
  some ([2], [1, 0xffffffff])

-- A vector of length one is repeated, but it is no scalar.
#guard show_ ((vector [1]).binary (.each .add) (vector [1, 2])) == some ([2], [2, 3])
#guard show_ ((vector [1, 2, 3]).binary (.each .add) (vector [1, 2])) == none
#guard show_ ((vector [5]).unary .sum) == some ([], [5])
#guard show_ ((scalar (5 : Word)).unary .sum) == none

-- Shapes meet at the last axis.
#guard broadcast [2, 1, 3] [4, 1] == some [2, 4, 3]
#guard broadcast [2, 3] [2] == none
#guard broadcast [0, 3] [1, 1] == some [0, 3]
#guard broadcast [0] [2] == none
private def m := tensor [2, 3] [1, 2, 3, 4, 5, 6]
#guard show_ (m.binary (.each .sub) (vector [1, 2, 3])) == some ([2, 3], [0, 0, 0, 3, 3, 3])
#guard show_ (m.binary (.each .sub) (tensor [2, 1] [1, 2])) == some ([2, 3], [0, 1, 2, 2, 3, 4])
#guard show_ ((vector [1, 2]).binary (.each .sub) (tensor [2, 1] [0, 1])) == some ([2, 2], [1, 2, 0, 1])

#guard show_ (m.unary .sum) == some ([], [21])
#guard show_ (m.unary (.sumAxis 0)) == some ([3], [5, 7, 9])
#guard show_ (m.unary (.sumAxis 1)) == some ([2], [6, 15])
#guard show_ (m.unary (.sumAxis 2)) == none
#guard show_ ((vector [1, 2]).unary (.sumAxis 0)) == some ([], [3])
#guard show_ ((scalar (1 : Word)).unary (.sumAxis 0)) == none
#guard show_ ((tensor [2, 0, 3] []).unary (.sumAxis 1)) == some ([2, 3], [0, 0, 0, 0, 0, 0])
#guard show_ ((tensor [2, 0, 3] []).unary (.sumAxis 2)) == some ([2, 0], [])
#guard show_ (m.unary (.transpose [1, 0])) == some ([3, 2], [1, 4, 2, 5, 3, 6])
#guard show_ (m.unary (.transpose [0, 1])) == some ([2, 3], m.elements)
#guard show_ (m.unary (.transpose [0])) == none
#guard show_ (m.unary (.transpose [1, 1])) == none
#guard show_ (m.unary (.transpose [1, 2])) == none
#guard show_ (m.unary (.reshape [3, 1, 2])) == some ([3, 1, 2], m.elements)
#guard show_ (m.unary (.reshape [3, 3])) == none
#guard show_ ((scalar (7 : Word)).unary (.reshape [1, 1])) == some ([1, 1], [7])
#guard show_ ((vector [1, 2]).unary (.broadcast [2, 2])) == some ([2, 2], [1, 2, 1, 2])
#guard show_ ((tensor [2, 1] [1, 2]).unary (.broadcast [2, 2])) == some ([2, 2], [1, 1, 2, 2])
#guard show_ ((vector [1, 2]).unary (.broadcast [2, 1])) == none
#guard show_ ((vector [1, 2]).unary (.broadcast [])) == none
-- Axis i of the result is axis (axes i) of the operand.
private def cube := tabulate [2, 3, 4] fun cs => BitVec.ofNat 32 (cs.foldl (10 * · + ·) 0)
#guard (cube.unary (.transpose [2, 0, 1])).map (fun d => (d.shape, d.at [3, 1, 2])) ==
  some ([4, 2, 3], 123)

-- A use before the definition has no value.
#guard value ⟨.i32, [], [0], [.binary (.each .add) 1 1, .constant 1]⟩ ([] : List (Datum Word)) == none
#guard !(⟨.i32, [], [0], [.binary (.each .add) 1 1, .constant 1]⟩ : Graph).ordered

-- Numbers that are the text of their computation show the order of operations.
private def Symbol := String
private instance : ToString Symbol := inferInstanceAs (ToString String)
private instance : Arithmetic Symbol := ⟨.f32, hex, fun op a b => s!"({a} {op.name} {b})", fun a => s!"(half {a})", nofun, nofun⟩
private instance : BEq Symbol := inferInstanceAs (BEq String)
private def names (s : Shape) (xs : List String) : Datum Symbol := tabulate s fun cs => xs.getD (position s cs) ""
private def f : Graph := ⟨.f32, [[2], []], [4], [.input 0, .input 1, .constant 0x3f800000,
  .binary (.each .mul) 0 1, .binary (.each .sub) 3 2]⟩
#guard value f [names [2] ["a", "b"], names [] ["c"]] ==
  some ([2], ["((a mul c) sub 3f800000)", "((b mul c) sub 3f800000)"])
-- An element of a matrix product adds the products along a row and a column.
private def left := names [2, 2] ["a", "b", "c", "d"]
#guard show_ (left.binary (.matmul .full) (names [2, 1] ["x", "y"])) == some ([2, 1],
  ["(((00000000 add (a mul x)) add (b mul y)) add 00000000)",
   "(((00000000 add (c mul x)) add (d mul y)) add 00000000)"])
#guard show_ ((names [2, 1] ["a", "b"]).binary (.matmul .full) (names [1, 2] ["x", "y"])) == some ([2, 2],
  ["((00000000 add (a mul x)) add 00000000)", "((00000000 add (a mul y)) add 00000000)",
   "((00000000 add (b mul x)) add 00000000)", "((00000000 add (b mul y)) add 00000000)"])
#guard show_ ((names [1, 0] []).binary (.matmul .full) (names [0, 2] [])) ==
  some ([1, 2], ["(00000000 add 00000000)", "(00000000 add 00000000)"])
-- The products of f16 numbers are added as f32 numbers, and only their sum is rounded.
#guard show_ (left.binary (.matmul .half) (names [2, 1] ["x", "y"])) == some ([2, 1],
  ["(half (((00000000 add (a mul x)) add (b mul y)) add 00000000))",
   "(half (((00000000 add (c mul x)) add (d mul y)) add 00000000))"])
#guard show_ (left.binary (.matmul .full) (names [1, 2] ["x", "y"])) == none
#guard show_ (left.binary (.matmul .full) (names [2] ["x", "y"])) == none
#guard show_ (left.binary (.matmul .full) (names [1, 2, 1] ["x", "y"])) == none
#guard show_ ((tensor [1, 1] [2]).binary (.matmul .full) (tensor [1, 1] [3])) == none  -- i32 has none
#guard Graph.shapes ⟨.f32, [[2, 3], [3, 4]], [2], [.input 0, .input 1, .binary (.matmul .full) 0 1,
  .binary (.matmul .full) 1 0]⟩ == [some [2, 3], some [3, 4], some [2, 4], none]
-- Both operands and the result have the type of the product. The other operations are those of f32.
private def typed (nodes : List Node) : List (Option Precision) :=
  (Graph.precisions ⟨.f32, [[2, 2]], [0], [.input 0, .unary (.cast .half) 0] ++ nodes⟩).drop 2
#guard typed [.binary (.matmul .half) 1 1, .unary (.transpose [1, 0]) 2, .unary (.cast .full) 3, .binary (.matmul .full) 4 0] ==
  [some .half, some .half, some .full, some .full]
#guard typed [.binary (.matmul .full) 1 1, .binary (.matmul .half) 0 1, .binary (.matmul .half) 1 0, .binary (.matmul .half) 0 0,
  .binary (.matmul .full) 0 1, .binary (.each .mul) 1 1, .unary .sum 1] == List.replicate 7 none
-- A sum adds neighbours until one number is left, and then zero.
private def summed (xs : List String) : Option (Shape × List String) :=
  show_ (Datum.unary (α := Symbol) .sum (names [xs.length] xs))
#guard summed [] == some ([], ["((00000000 add 00000000) add 00000000)"])
#guard summed ["a"] == some ([], ["((a add 00000000) add 00000000)"])
#guard summed ["a", "b"] == some ([], ["((a add b) add 00000000)"])
#guard summed ["a", "b", "c"] == some ([], ["(((a add b) add (c add 00000000)) add 00000000)"])
#guard summed ["a", "b", "c", "d", "e"] == some ([],
  ["((((a add b) add (c add d)) add ((e add 00000000) add 00000000)) add 00000000)"])
#guard show_ (left.unary .sum) == some ([], ["(((a add b) add (c add d)) add 00000000)"])
#guard show_ (left.unary (.sumAxis 0)) == some ([2], ["((a add c) add 00000000)", "((b add d) add 00000000)"])
#guard show_ (left.unary (.sumAxis 1)) == some ([2], ["((a add b) add 00000000)", "((c add d) add 00000000)"])
#guard show_ ((names [2, 1] ["a", "b"]).unary (.transpose [1, 0])) == some ([1, 2], ["a", "b"])
#guard Graph.shapes ⟨.f32, [[2]], [1], [.input 0, .unary .sum 0]⟩ == [some [2], some []]
#guard Graph.shapes ⟨.f32, [[2, 3]], [1], [.input 0, .unary (.sumAxis 1) 0]⟩ == [some [2, 3], some [2]]

-- The theorems use nothing but the standard axioms of Lean. In particular
-- there is no `sorry`, and no proof trusts compiled code.
/-- info: 'Scone.plans_agree' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms plans_agree
/-- info: 'Scone.total_fold' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms total_fold
/-- info: 'Scone.total_tree' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms total_tree
/-- info: 'Scone.Safe.accounted' depends on axioms: [propext] -/
#guard_msgs in #print axioms Safe.accounted
