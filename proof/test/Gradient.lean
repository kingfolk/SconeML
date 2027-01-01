import Scone
open Scone

private def v (x : String) := Term.var x
private def add := Term.binary (.each .add)
private def sub := Term.binary (.each .sub)
private def mul := Term.binary (.each .mul)
private def sum := Term.unary (.sum none false)
private def nodes (p : Program) (inputs : List Shape) (e : Element := .f32) : Option (Nat × List Node) :=
  (p.graph 32 e inputs).map fun g => (g.roots.headD 0, g.nodes.drop inputs.length)
private def accepted (body : Term) (inputs : List Shape) (e : Element := .f32) : Bool :=
  (nodes ⟨["w", "x", "y"].take inputs.length, body⟩ inputs e).isSome

-- The gradients of a * s + a * t for a = w * c, and of the same with w * c written twice.
-- The last node that uses a adds its contribution first: g * t + g * s, and then times c.
private def shared : Program := ⟨["w", "c", "s", "t"], .bind [("a", mul (v "w") (v "c"))]
  (.grad (add (mul (v "a") (v "s")) (mul (v "a") (v "t"))) ["w"])⟩
private def repeated : Program := ⟨["w", "c", "s", "t"],
  .grad (add (mul (mul (v "w") (v "c")) (v "s")) (mul (mul (v "w") (v "c")) (v "t"))) ["w"]⟩
private def four : List Shape := [[], [], [], []]
#guard (nodes shared four).map (fun (root, ns) => (root, ns.drop 4)) == some (12, [.constant one,
  .binary (.each .mul) 8 3, .binary (.each .mul) 8 2, .binary (.each .add) 9 10, .binary (.each .mul) 11 1])
#guard (nodes repeated four).map (fun (root, ns) => (root, ns.drop 5)) == some (14, [.constant one,
  .binary (.each .mul) 9 3, .binary (.each .mul) 10 1, .binary (.each .mul) 9 2, .binary (.each .mul) 12 1,
  .binary (.each .add) 11 13])

-- With w = 1, c = 1.5, s = 1 and t = 2^-24 both are 1.5 * (1 + 2^-24), but rounded at other places.
private def bits (p : Program) : Option (List Word) := do
  let g ← p.graph 32 .f32 four
  return (← single (g.eval ([0x3f800000, 0x3fc00000, 0x3f800000, 0x33800000].map fun k =>
    Scone.scalar (F32.word k)))).elements.map (·.1)
#guard bits shared == some [0x3fc00000]
#guard bits repeated == some [0x3fc00001]

-- The step of the linear model: w - 0.05 * grad (sum (e * e)) w with e = matmul x w - y.
#guard nodes ⟨["x", "y", "w"], .bind [("e", sub (.binary .matmul (v "x") (v "w")) (v "y"))]
    (sub (v "w") (mul (.number .f32 0x3d4ccccd) (.grad (sum (mul (v "e") (v "e"))) ["w"])))⟩
    [[4, 3], [4, 1], [3, 1]] == some (16, [
  .binary (.matmul .full) 0 2, .binary (.each .sub) 3 1, .constant 0x3d4ccccd, .binary (.each .mul) 4 4, .unary .sum 6,
  .constant one, .unary (.broadcast [4, 1]) 8, .binary (.each .mul) 9 4, .binary (.each .mul) 9 4,
  .binary (.each .add) 10 11, .unary (.transpose [1, 0]) 0, .binary (.matmul .full) 13 12,
  .binary (.each .mul) 5 14, .binary (.each .sub) 2 15])

-- The same step with a product of f16 numbers. Each conversion gives its gradient back through the
-- opposite one: node 16 rounds the gradient of the product, and the product of node 18 rounds that of
-- the f16 weights. The sums of the other nodes are those of f32 numbers.
private def halved (x : Term) := Term.unary (.cast .half) x
private def whole (x : Term) := Term.unary (.cast .full) x
private def mixed : Program := ⟨["x", "y", "w"],
  .bind [("e", sub (whole (.binary .matmul (halved (v "x")) (halved (v "w")))) (v "y"))]
    (sub (v "w") (mul (.number .f32 0x3d4ccccd) (.grad (sum (mul (v "e") (v "e"))) ["w"])))⟩
private def batch : List Shape := [[4, 3], [4, 1], [3, 1]]
#guard nodes mixed batch == some (21, [
  .unary (.cast .half) 0, .unary (.cast .half) 2, .binary (.matmul .half) 3 4, .unary (.cast .full) 5,
  .binary (.each .sub) 6 1, .constant 0x3d4ccccd, .binary (.each .mul) 7 7, .unary .sum 9,
  .constant one, .unary (.broadcast [4, 1]) 11, .binary (.each .mul) 12 7, .binary (.each .mul) 12 7,
  .binary (.each .add) 13 14, .unary (.cast .half) 15, .unary (.transpose [1, 0]) 3, .binary (.matmul .half) 17 16,
  .unary (.cast .full) 18, .binary (.each .mul) 8 19, .binary (.each .sub) 2 20])
-- The gradient of y * to_f32 (to_f16 w) is y, rounded to f16: 2048 for 2049.
#guard (do
  let g ← (⟨["w", "y"], .grad (sum (mul (v "y") (whole (halved (v "w"))))) ["w"]⟩ : Program).graph 32 .f32 [[1], [1]]
  return (← single (g.eval ([0x3f800000, 0x45001000].map fun k => tabulate [1] fun _ => F32.word k))).elements.map (·.1)) ==
  some [0x45000000]
-- f16 numbers that are used twice would need a sum of f16 numbers, and no loss is one of them.
private def reused (h h' : Term) := Term.bind [("h", halved (v "w"))]
  (.grad (sum (add (whole (.binary .matmul h (halved (v "x")))) (whole (.binary .matmul h' (halved (v "x")))))) ["w"])
#guard accepted (reused (halved (v "w")) (halved (v "w"))) [[2, 2], [2, 2]]
#guard accepted (reused (v "h") (halved (v "w"))) [[2, 2], [2, 2]] && !accepted (reused (v "h") (v "h")) [[2, 2], [2, 2]]
#guard accepted (.grad (whole (halved (v "w"))) ["w"]) [[]] && !accepted (.grad (halved (v "w")) ["w"]) [[]]

-- The left operand of a product is multiplied by the transpose of the right one, and what
-- is subtracted gets the gradient times -1.
#guard (nodes ⟨["w", "x"], .grad (sum (.binary .matmul (v "w") (v "x"))) ["w"]⟩ [[2, 3], [3, 4]]).map
  (fun (root, ns) => (root, ns.drop 2)) == some (7, [.constant one, .unary (.broadcast [2, 4]) 4,
    .unary (.transpose [1, 0]) 1, .binary (.matmul .full) 5 6])
#guard nodes ⟨["w", "x"], .grad (sub (v "x") (v "w")) ["w"]⟩ [[], []] ==
  some (5, [.binary (.each .sub) 1 0, .constant one, .constant minusOne, .binary (.each .mul) 3 4])

-- An input that the loss does not use, and a loss that is the input.
#guard nodes ⟨["w", "x"], .grad (sum (v "x")) ["w"]⟩ [[2, 3], [5]] ==
  some (5, [.unary .sum 1, .constant one, .constant 0, .unary (.broadcast [2, 3]) 4])
#guard nodes ⟨["w", "x"], .grad (v "x") ["w"]⟩ [[], []] == some (3, [.constant one, .constant 0])
#guard nodes ⟨["w", "x"], .grad (v "w") ["w"]⟩ [[], []] == some (2, [.constant one])

-- A bias that all rows share gets the sums of the columns. One row is only reshaped, and
-- without rows the sums are zeros.
private def bias : Program := ⟨["b", "x"], .grad (sum (mul (v "x") (add (v "x") (v "b")))) ["b"]⟩
private def turned (s t : Shape) (ops : List Unary) : Bool := reduced s t == some ops
#guard (nodes bias [[3], [4, 3]]).map (fun (root, ns) => (root, ns.drop 3)) == some (8, [.constant one,
  .unary (.broadcast [4, 3]) 5, .binary (.each .mul) 6 1, .unary (.sumAxis 0) 7])
#guard (nodes bias [[3], [1, 3]]).map (fun (root, ns) => (root, ns.drop 6)) == some (8, [.unary (.reshape [3]) 7])
#guard (nodes bias [[3], [0, 3]]).map (fun (root, ns) => (root, ns.drop 6)) == some (8, [.unary (.sumAxis 0) 7])
#guard turned [4, 3] [4, 3] [] && turned [4, 3] [3] [.sumAxis 0] && turned [4, 3] [1, 3] [.sumAxis 0, .reshape [1, 3]]
#guard turned [4, 3] [] [.reshape [12], .sum] && turned [4] [] [.sum] && turned [4] [1] [.sum, .reshape [1]]
#guard turned [4, 1] [1] [.reshape [4], .sum, .reshape [1]] && turned [1, 1] [] [.reshape []]
#guard turned [5, 4, 3, 2] [3, 2] [.reshape [20, 6], .sumAxis 0, .reshape [3, 2]]
#guard turned [0, 3] [3] [.sumAxis 0] && turned [4, 0] [0] [.sumAxis 0] && turned [1, 3] [3] [.reshape [3]]
-- One element for each row, or for other axes than the first, has no rule.
#guard reduced [4, 3] [4, 1] == none && reduced [5, 4, 3] [5, 1, 3] == none && reduced [4, 3] [1, 4] == none
-- The sum of a column adds neighbours first, and then zero. With three rows of 2^24, 1 and 1 this is
-- (2^24 + 1) + (1 + 0), which rounds twice, and not 2^24 + 2.
#guard (do
  let g ← (⟨["b", "x"], .grad (sum (mul (v "x") (v "b"))) ["b"]⟩ : Program).graph 32 .f32 [[1], [3, 1]]
  return (← single (g.eval [tabulate [1] fun _ => F32.word one, tabulate [3, 1] fun cs =>
    F32.word (if cs.getD 0 0 = 0 then 0x4b800000 else one)])).elements.map (·.1)) == some [0x4b800000]

-- Two gradients of one pass. Each node that uses w or b passes its gradient on once, and what
-- they share is there once: here the two contributions of e * e and their sum.
private def line (result : Term) : Program := ⟨["x", "w", "b"],
  .bind [("e", add (mul (v "x") (v "w")) (v "b"))] (.split ["dw", "db"] (.grad (sum (mul (v "e") (v "e"))) ["w", "b"]) result)⟩
#guard (nodes (line (sub (v "dw") (v "db"))) [[3], [3], [3]]).map (fun (root, ns) => (root, ns.drop 4)) ==
  some (13, [.constant one, .unary (.broadcast [3]) 7, .binary (.each .mul) 8 4, .binary (.each .mul) 8 4,
    .binary (.each .add) 9 10, .binary (.each .mul) 11 0, .binary (.each .sub) 12 11])
-- The order of the names is that of the results, and not that of the pass.
#guard nodes ⟨["x", "w", "b"], .bind [("e", add (mul (v "x") (v "w")) (v "b"))]
    (.split ["db", "dw"] (.grad (sum (mul (v "e") (v "e"))) ["b", "w"]) (sub (v "dw") (v "db")))⟩ [[3], [3], [3]] ==
  nodes (line (sub (v "dw") (v "db"))) [[3], [3], [3]]
-- An input without influence gets zeros, in the order of the names.
#guard nodes ⟨["w", "b"], .split ["dw", "db"] (.grad (sum (v "b")) ["w", "b"]) (v "dw")⟩ [[2], [2]] ==
  some (6, [.unary .sum 1, .constant one, .unary (.broadcast [2]) 3, .constant 0, .unary (.broadcast [2]) 5])
-- The same input twice is possible. A name for each gradient is needed, and no name twice.
private def named (ys xs : List String) := accepted (.split ys (.grad (sum (mul (v "x") (v "w"))) xs) (v "w")) [[2], [2]]
#guard named ["a", "b"] ["w", "x"] && named ["a", "b"] ["w", "w"] && named ["_", "_"] ["w", "x"] && named ["w", "x"] ["x", "w"]
#guard !named ["a"] ["w", "x"] && !named ["a", "b"] ["w"] && !named ["a", "a"] ["w", "x"] && !named ["a", "b"] ["w", "z"]
-- Each of them has to be an input.
#guard !accepted (.bind [("y", mul (v "x") (v "w"))] (.split ["a", "b"] (.grad (sum (v "y")) ["w", "y"]) (v "a"))) [[2], [2]]

-- The other operand can have any shape that is repeated.
private def squares (a : Term) := Term.bind [("a", a)] (.grad (sum (mul (v "a") (v "a"))) ["w"])
#guard accepted (squares (add (.binary .matmul (v "x") (v "w")) (v "y"))) [[3, 1], [2, 3], [1]]
#guard accepted (squares (add (v "x") (v "w"))) [[3], [2, 3]]
#guard !accepted (squares (add (v "x") (v "w"))) [[2, 1], [2, 3]]
#guard !accepted (squares (mul (v "w") (.number .f32 one))) [[2, 3], [2, 3]] .i32
#guard accepted (squares (mul (v "w") (.number .f32 one))) [[2, 3], [2, 3]]
-- Operations without a rule are allowed where the input does not go through.
private def limit := Term.binary (.each .maximum)
#guard accepted (squares (mul (v "w") (limit (v "x") (.number .f32 0)))) [[2], [2]]
#guard !accepted (squares (limit (v "w") (v "x"))) [[2], [2]]
#guard !accepted (squares (.unary (.transpose none) (v "w"))) [[2, 3]]
#guard !accepted (squares (.unary (.sum (some 0) false) (v "w"))) [[2, 3]]
-- The sum along the only axis of a vector is that of all its elements.
#guard accepted (.grad (.unary (.sum (some 0) false) (v "w")) ["w"]) [[2]]

-- The loss is a scalar, and the name is that of an input, also through another name.
#guard !accepted (.grad (v "w") ["w"]) [[1]]
#guard !accepted (.grad (v "w") ["z"]) [[]]
#guard !accepted (.bind [("a", mul (v "w") (v "w"))] (.grad (v "a") ["a"])) [[]]
#guard !accepted (.define "f" [] (v "w") (.grad (v "w") ["f"])) [[]]
#guard nodes ⟨["w"], .bind [("a", v "w")] (.grad (mul (v "a") (v "a")) ["a"])⟩ [[]] ==
  nodes ⟨["w"], .grad (mul (v "w") (v "w")) ["w"]⟩ [[]]
#guard !accepted (.bind [("w", mul (v "w") (v "w"))] (.grad (v "w") ["w"])) [[]]

-- The check finds each node of the definition in a given graph. A graph with one more node
-- is fine. One contribution, both in another order or those of the other program are not.
private def drawn (p : Program) (inputs : List Shape) (change : List Node → List Node := id) : Graph :=
  match p.graph 32 .f32 inputs with
  | some g => { g with nodes := change g.nodes }
  | none => ⟨.f32, inputs, [0], []⟩
private def replaced (i : Nat) (n : Node) (ns : List Node) := ns.set i n
#guard checkSource (drawn shared four) shared && checkSource (drawn repeated four) repeated
#guard checkSource (drawn shared four (· ++ [.constant 7])) shared
#guard !checkSource (drawn shared four) repeated && !checkSource (drawn repeated four) shared
#guard (drawn shared four).nodes[11]? == some (.binary (.each .add) 9 10)
#guard !checkSource (drawn shared four (replaced 11 (.binary (.each .add) 10 9))) shared
#guard !checkSource (drawn shared four (replaced 12 (.binary (.each .mul) 9 1))) shared
#guard !checkSource (drawn shared four (replaced 8 (.constant 0x40000000))) shared
-- A product written twice can be one node, in the loss and in its gradient.
#guard checkSource ⟨.f32, four, [13], [.input 0, .input 1, .input 2, .input 3, .binary (.each .mul) 0 1,
  .binary (.each .mul) 4 2, .binary (.each .mul) 4 3, .binary (.each .add) 5 6, .constant one,
  .binary (.each .mul) 8 3, .binary (.each .mul) 9 1, .binary (.each .mul) 8 2, .binary (.each .mul) 11 1,
  .binary (.each .add) 10 12]⟩ repeated
-- A transpose of a square matrix has to be there.
private def product : Program := ⟨["x", "w"], .grad (sum (.binary .matmul (v "x") (v "w"))) ["w"]⟩
private def matrices : List Shape := [[2, 2], [2, 2]]
#guard (drawn product matrices).nodes.drop 6 == [.unary (.transpose [1, 0]) 0, .binary (.matmul .full) 6 5]
#guard checkSource (drawn product matrices) product
#guard !checkSource (drawn product matrices (replaced 7 (.binary (.matmul .full) 0 5))) product
#guard !checkSource (drawn product matrices (replaced 6 (.unary (.transpose [0, 1]) 0))) product
#guard !checkSource (drawn product matrices (replaced 7 (.binary (.matmul .full) 5 6))) product

-- A graph without one of the roundings of the backward pass is another program. Here are the gradient
-- of the product, that of the f16 weights, or both, as f32 numbers.
#guard checkSource (drawn mixed batch) mixed
private def skipped : List Graph := [
    (16, [.unary (.transpose [1, 0]) 0, .binary (.matmul .full) 16 15, .binary (.each .mul) 8 17, .binary (.each .sub) 2 18]),
    (16, [.unary (.cast .full) 3, .unary (.transpose [1, 0]) 16, .binary (.matmul .full) 17 15, .binary (.each .mul) 8 18,
      .binary (.each .sub) 2 19]),
    (17, [.unary (.transpose [1, 0]) 3, .unary (.cast .full) 17, .unary (.cast .full) 16, .binary (.matmul .full) 18 19,
      .binary (.each .mul) 8 20, .binary (.each .sub) 2 21]),
    (16, [.unary (.cast .full) 3, .unary (.transpose [1, 0]) 16, .binary (.matmul .full) 17 15, .unary (.cast .half) 18,
      .unary (.cast .full) 19, .binary (.each .mul) 8 20, .binary (.each .sub) 2 21])].map fun (count, rest) =>
  let nodes := (drawn mixed batch).nodes.take count ++ rest
  ⟨.f32, batch, [nodes.length - 1], nodes⟩
#guard skipped.all fun g => g.ordered && g.shapes.all Option.isSome && g.precisions.all Option.isSome && !checkSource g mixed

-- The text has the loss and the name.
#guard Program.text shared == "(program (w c s t) (let ((a (mul (var w) (var c)))) " ++
  "(grad (add (mul (var a) (var s)) (mul (var a) (var t))) w)))"
#guard graphText [Program.text shared, "f32;s,s,s,s"] == (shared.graph 32 .f32 four).map Graph.text
