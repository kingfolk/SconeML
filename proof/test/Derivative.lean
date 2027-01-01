import Scone
open Scone

/-! The theorem about gradients, and what both of its sides are for some programs. -/

private def v (x : String) := Term.var x
private def sub := Term.binary (.each .sub)
private def mul := Term.binary (.each .mul)
private def add := Term.binary (.each .add)
private def sum := Term.unary (.sum none false)
private def datum (s : Shape) (xs : List Rat) : Datum Rat := tabulate s fun cs => xs.getD (position s cs) 0
private def value (p : Program) (args : List (Datum Rat)) : Option (List Rat) := do
  return (← single ((← p.graph 32 .f32 (args.map Datum.shape)).eval args)).elements
private def rate (p : Program) (args : List (Datum Rat)) (w : Nat) (r : Datum Rat) : Option Rat := do
  return (readZero (← single (p.eval 32 (towards args [w] fun _ => r))).elements 0).rate

-- With e = x w - y, the loss sum (e * e) has the gradient 2 (transpose x) e. Here e is
-- (-7/6, 1/6, 3/2).
private def error := sub (.binary .matmul (v "x") (v "w")) (v "y")
private def loss : Program := ⟨["x", "y", "w"], .bind [("e", error)] (sum (mul (v "e") (v "e")))⟩
private def slope : Program := ⟨["x", "y", "w"], .bind [("e", error)] (.grad (sum (mul (v "e") (v "e"))) ["w"])⟩
private def args := [datum [3, 2] [1, 2, 3, 4, 5, 6], datum [3, 1] [1, 0, -1], datum [2, 1] [1/2, -1/3]]
#guard value slope args == some [41/3, 44/3]
#guard rate loss args 2 (alone [2, 1] 0) == some (41/3)
#guard rate loss args 2 (alone [2, 1] 1) == some (44/3)
#guard rate loss args 2 (datum [2, 1] [3, -6]) == some (3 * (41/3) - 6 * (44/3))
-- A step of 1/1000 changes the loss by this rate and a term of second order.
#guard (do return ((← value loss (args.set 2 (datum [2, 1] [1/2 + 1/1000, -1/3]))).getD 0 0 -
  (← value loss args).getD 0 0) * 1000 - 41/3) == some (35/1000)

-- A conversion to f16 changes no exact number. So the derivatives with conversions are the same.
private def halved (x : Term) := Term.unary (.cast .half) x
private def whole (x : Term) := Term.unary (.cast .full) x
private def converted := sub (whole (.binary .matmul (halved (v "x")) (halved (v "w")))) (v "y")
private def loss16 : Program := ⟨["x", "y", "w"], .bind [("e", converted)] (sum (mul (v "e") (v "e")))⟩
private def slope16 : Program := ⟨["x", "y", "w"], .bind [("e", converted)] (.grad (sum (mul (v "e") (v "e"))) ["w"])⟩
#guard value slope16 args == value slope args && value loss16 args == value loss args
#guard (slope16.graph 32 .f32 (args.map Datum.shape)).map (·.nodes.length) != (slope.graph 32 .f32 (args.map Datum.shape)).map (·.nodes.length)
#guard [alone [2, 1] 0, alone [2, 1] 1, datum [2, 1] [3, -6]].all fun r => (rate loss16 args 2 r).isSome && rate loss16 args 2 r == rate loss args 2 r

-- A bias for all rows: each of its elements gets the sum of a column of 2 e.
private def biased := sub (add (.binary .matmul (v "x") (v "w")) (v "b")) (v "y")
private def lossOf (body : Term → Term) : Program := ⟨["x", "y", "w", "b"], .bind [("e", biased)] (body (sum (mul (v "e") (v "e"))))⟩
private def batch := [datum [3, 2] [1, 2, 3, 4, 5, 6], datum [3, 2] [1, 0, -1, 2, 0, 1], datum [2, 2] [1/2, -1/3, 1, 2], datum [2] [1/4, -1]]
#guard value (lossOf (.grad · ["b"])) batch == some ((List.range 2).map fun k =>
  (rate (lossOf id) batch 3 (alone [2] k)).getD 0)
#guard rate (lossOf id) batch 3 (datum [2] [3, -6]) == (value (lossOf (.grad · ["b"])) batch).map fun g => 3 * g.getD 0 0 - 6 * g.getD 1 0
-- The errors of the first column are 7/4, 27/4 and 35/4.
#guard (value (lossOf (.grad · ["b"])) batch).map (·.getD 0 0) == some (69/2)

-- Both gradients of one pass are those of two passes. If w and b move together, each element
-- at a rate of its own, the loss changes at the sum of what both gradients say.
private def both (result : Term) := lossOf fun l => .split ["dw", "db"] (.grad l ["w", "b"]) result
#guard value (both (v "dw")) batch == value (lossOf (.grad · ["w"])) batch
#guard value (both (v "db")) batch == value (lossOf (.grad · ["b"])) batch
private def rates : Nat → Datum Rat := fun i => if i = 2 then datum [2, 2] [1, -2, 1/3, 4] else datum [2] [3, -6]
private def together (ws : List Nat) : Option Rat := do
  return (readZero (← single ((lossOf id).eval 32 (towards batch ws rates))).elements 0).rate
#guard together [2, 3] == (do
  let dw ← value (both (v "dw")) batch
  let db ← value (both (v "db")) batch
  return dw.getD 0 0 - 2 * dw.getD 1 0 + dw.getD 2 0 / 3 + 4 * dw.getD 3 0 + 3 * db.getD 0 0 - 6 * db.getD 1 0)
#guard together [2, 3] == (do return (← together [2]) + (← together [3])) && together [2, 3] != together [2]

-- Without rounding it does not matter whether w * c is shared or written twice.
private def shared : Program := ⟨["w", "c", "s", "t"], .bind [("a", mul (v "w") (v "c"))]
  (.grad (add (mul (v "a") (v "s")) (mul (v "a") (v "t"))) ["w"])⟩
private def repeated : Program := ⟨["w", "c", "s", "t"],
  .grad (add (mul (mul (v "w") (v "c")) (v "s")) (mul (mul (v "w") (v "c")) (v "t"))) ["w"]⟩
private def four : List (Datum Rat) := ([1, 3/2, 1, ((1/2 : Rat))^24] : List Rat).map Scone.scalar
#guard value shared four == some [3/2 * (1 + (1/2 : Rat)^24)]
#guard value repeated four == value shared four

-- An input that the loss does not use has no influence on it.
#guard value ⟨["w", "x"], .grad (sum (v "x")) ["w"]⟩ [datum [2] [1, 2], datum [2] [3, 4]] == some [0, 0]
#guard rate ⟨["w", "x"], sum (v "x")⟩ [datum [2] [1, 2], datum [2] [3, 4]] 0 (datum [2] [5, 6]) == some 0

-- The numbers of f32 as fractions.
#guard (decode 0x3fc00000).exact == 3/2 && (decode 0x80000001).exact == -(1/2 : Rat)^149 && (decode 0x80000000).exact == 0

/-- info: 'Scone.gradient_exact' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms gradient_exact
/-- info: 'Scone.gradient_element' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms gradient_element
/-- info: 'Scone.gradient_value' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms gradient_value
