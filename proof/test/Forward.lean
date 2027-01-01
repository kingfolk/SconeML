import Scone
open Scone

private def v (x : String) := Term.var x
private def add := Term.binary (.each .add)
private def mul := Term.binary (.each .mul)
private def four : List Shape := [[], [], [], []]
private def nodes (p : Program) (inputs : List Shape) (e : Element := .f32) : Option (Nat × List Node) :=
  (p.graph 16 e inputs).map fun g => (g.roots.headD 0, g.nodes.drop inputs.length)

-- a * s + a * t for a = w * c, and the same with w * c written twice. A name adds no
-- node, and each operation in the text adds one.
private def shared : Program := ⟨["w", "c", "s", "t"],
  .bind [("a", mul (v "w") (v "c"))] (add (mul (v "a") (v "s")) (mul (v "a") (v "t")))⟩
private def repeated : Program := ⟨["w", "c", "s", "t"],
  add (mul (mul (v "w") (v "c")) (v "s")) (mul (mul (v "w") (v "c")) (v "t"))⟩
#guard nodes shared four == some (7, [.binary (.each .mul) 0 1,
  .binary (.each .mul) 4 2, .binary (.each .mul) 4 3, .binary (.each .add) 5 6])
#guard nodes repeated four == some (8, [.binary (.each .mul) 0 1, .binary (.each .mul) 4 2,
  .binary (.each .mul) 0 1, .binary (.each .mul) 6 3, .binary (.each .add) 5 7])
-- Both have the same value, so the value does not tell which one was written.
private def numbers : List (Datum F32) :=
  [0x3f800000, 0x3fc00000, 0x3f800000, 0x33800000].map fun k => Scone.scalar (.word k)
private def same : Bool :=
  (shared.eval 16 numbers).isSome && shared.eval 16 numbers == repeated.eval 16 numbers
#guard same

-- A function adds its nodes with each call, and its operands come first. What is bound
-- and not used has nodes too, in the order of the text.
#guard nodes ⟨["x", "y"], .define "f" ["a"] (mul (v "a") (v "a")) (add (.call "f" [v "x"]) (.call "f" [v "x"]))⟩
  [[], []] == some (4, [.binary (.each .mul) 0 0, .binary (.each .mul) 0 0, .binary (.each .add) 2 3])
#guard nodes ⟨["x", "y"], .bind [("_", .number .i32 7), ("a", add (v "x") (v "y"))] (v "a")⟩ [[], []] .i32 ==
  some (3, [.constant 7, .binary (.each .add) 0 1])
#guard nodes ⟨["x"], v "x"⟩ [[2]] == some (0, [])
#guard nodes ⟨["x"], .unary (.sum (some (-1)) true) (v "x")⟩ [[2, 3]] ==
  some (2, [.unary (.sumAxis 1) 0, .unary (.reshape [2, 1]) 1])

-- There is no graph without a value.
#guard nodes ⟨["x"], .bind [("_", .unary (.sum none false) (v "x"))] (v "x")⟩ [[]] == none
#guard nodes ⟨["x"], .number .i32 1⟩ [[]] == none
#guard nodes ⟨["x", "x"], v "x"⟩ [[], []] == none
#guard nodes ⟨["x"], v "x"⟩ [[], []] == none
#guard nodes ⟨["x"], .binary .matmul (v "x") (v "x")⟩ [[2, 3]] == none

/-- info: 'Scone.Program.graph_eval' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Program.graph_eval
