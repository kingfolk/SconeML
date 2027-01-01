import Scone.Tape

/- What `grad loss (w, b)` means: the nodes that are added to the graph to compute the
derivatives of one number with respect to each element of some inputs. This is a part of the
definition of the language. Derivative.lean proves that these nodes compute the derivatives
if nothing is rounded. With f32 numbers each of them rounds, so their bits depend on which
nodes there are and on the order of the additions, and both are fixed here.

The pass goes over the nodes of the loss from the last to the first. The loss begins
with the gradient 1. When it is the turn of a node, all of its users have added their
contributions to its gradient, and it gives one to each of its operands. -/
namespace Scone

def one : Word := 0x3f800000       -- 1.
def minusOne : Word := 0xbf800000  -- -1.

-- Which nodes use one of the inputs ws, directly or not. No others get a gradient.
def depends (ws : List Nat) (nodes : List Node) : List Bool :=
  scan (fun before n => ws.any (n == .input ·) || n.operands.any fun a => before.getD a false) [] nodes

section
variable (e : Element) (inputs : List Shape)

-- The contributions of a node with the gradient g to its operands, the left one first. A
-- sum gives its gradient to each of its terms. A gradient has the type of its node. So the
-- gradients of a product of f16 numbers are such products too, and a conversion gives its
-- gradient through the opposite one. Other operations have no rule.
def contributions (shapes : List (Option Shape)) (g : Nat) : Node → Option (List (Nat × Build Nat))
  | .constant _ => some []
  | .binary (.each .add) a b => some [(a, pure g), (b, pure g)]
  | .binary (.each .sub) a b => some [(a, pure g), (b, do
      push e inputs (.binary (.each .mul) g (← push e inputs (.constant minusOne))))]
  | .binary (.each .mul) a b => some [(a, push e inputs (.binary (.each .mul) g b)),
      (b, push e inputs (.binary (.each .mul) g a))]
  | .binary (.matmul type) a b => some [
      (a, do push e inputs (.binary (.matmul type) g (← push e inputs (.unary (.transpose [1, 0]) b)))),
      (b, do push e inputs (.binary (.matmul type) (← push e inputs (.unary (.transpose [1, 0]) a)) g))]
  | .unary (.cast type) a => some [(a, push e inputs (.unary (.cast type.other) g))]
  | .unary .sum a => shapes[a]?.join.map fun s => [(a, push e inputs (.unary (.broadcast s) g))]
  | _ => none

-- An operand of shape t was repeated to fit an operation of shape s, like a bias that all
-- rows share. Then the contributions to one of its elements stand in a column, and these
-- operations add each column. The extents of t behind leading ones have to be the last ones
-- of s. With one row there is nothing to add.
def reduced (s t : Shape) : Option (List Unary) :=
  let row := t.dropWhile (· == 1)
  let rows := size (s.take (s.length - row.length))
  let matrix := if row = [] then [rows] else [rows, size row]
  if s = t then some []
  else if s.drop (s.length - row.length) ≠ row then none
  else if rows = 1 then some [.reshape t]
  else some ((if s = matrix then [] else [.reshape matrix]) ++
    (if row = [] then .sum else .sumAxis 0) :: (if matrix.tail = t then [] else [.reshape t]))

-- The gradients that are known so far, as nodes.
abbrev Gradients := Nat → Option Nat

-- Adds a contribution to the gradient of the operand a, in the shape of a. There is no sum of
-- f16 numbers, so if a is one of them, only one contribution has a graph.
def contribute (active : List Bool) (known : Gradients) (a : Nat) (part : Build Nat) : Build Gradients :=
  if active.getD a false then do
    let whole ← part
    let shapes := (← get).shapes
    match shapes[whole]?.join, shapes[a]?.join with
    | some s, some t =>
      match reduced s t with
      | some ops => do
        let c ← ops.foldlM (fun c op => push e inputs (.unary op c)) whole
        let sum ← match known a with
          | none => pure c
          | some g => push e inputs (.binary (.each .add) g c)
        pure fun i => if i = a then some sum else known i
      | none => failure
    | _, _ => failure
  else pure known

-- The turn of node i. Without a gradient the loss does not use it.
def visit (active : List Bool) (known : Gradients) (i : Nat) : Build Gradients := do
  match known i, active.getD i false, (← get).nodes[i]? with
  | some g, true, some n =>
    match contributions e inputs (← get).shapes g n with
    | some parts => parts.foldlM (fun known (a, part) => contribute e inputs active known a part) known
    | none => failure
  | _, _, _ => pure known

-- The gradient of input w after the pass. If the loss does not use w, all of its elements
-- are the node z, a zero.
def answer (known : Gradients) (z w : Nat) : Build Nat := do
  let shapes := (← get).shapes
  match known w, shapes[w]?.join with
  | some g, _ => pure g
  | none, none => failure
  | none, some s => if s = [] then pure z else push e inputs (.unary (.broadcast s) z)

-- The zero that all inputs without influence share, if there is such an input.
def zeroFor (known : Gradients) (ws : List Nat) : Build Nat :=
  if ws.all fun w => (known w).isSome then pure 0 else push e inputs (.constant 0)

-- The gradients of a scalar with respect to the inputs ws, as nodes of their shapes. One pass
-- gives all of them. The inputs are the first nodes, and give nothing to others.
def gradient (loss : Nat) (ws : List Nat) : Build (List Nat) := do
  let shapes := (← get).shapes
  if e = .f32 ∧ (∀ w ∈ ws, w < inputs.length) ∧ shapes[loss]?.join = some [] then do
    let active := depends ws ((← get).nodes.take (loss+1))
    let first ← push e inputs (.constant one)
    let turns := ((List.range (loss+1)).drop inputs.length).reverse
    let known ← turns.foldlM (visit e inputs active) fun i => if i = loss then some first else none
    let z ← zeroFor e inputs known ws
    ws.mapM (answer e inputs known z)
  else failure
end

end Scone
