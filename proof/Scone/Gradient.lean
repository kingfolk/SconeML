import Scone.Tape

/- What `grad loss w` means: the nodes that are added to the graph to compute the
derivatives of one number with respect to each element of an input. This is a part of the
definition of the language. Derivative.lean proves that these nodes compute the derivatives
if nothing is rounded. With f32 numbers each of them rounds, so their bits depend on which
nodes there are and on the order of the additions, and both are fixed here.

The pass goes over the nodes of the loss from the last to the first. The loss begins
with the gradient 1. When it is the turn of a node, all of its users have added their
contributions to its gradient, and it gives one to each of its operands. -/
namespace Scone

def one : Word := 0x3f800000       -- 1.
def minusOne : Word := 0xbf800000  -- -1.

-- Which nodes use the input w, directly or not. No others get a gradient.
def depends (w : Nat) (nodes : List Node) : List Bool :=
  scan (fun before n => n == .input w || n.operands.any fun a => before.getD a false) [] nodes

section
variable (e : Element) (inputs : List Shape)

-- The contributions of a node with the gradient g to its operands, the left one first. A
-- sum gives its gradient to each of its terms. Other operations have no rule.
def contributions (shapes : List (Option Shape)) (g : Nat) : Node → Option (List (Nat × Build Nat))
  | .constant _ => some []
  | .binary (.each .add) a b => some [(a, pure g), (b, pure g)]
  | .binary (.each .sub) a b => some [(a, pure g), (b, do
      push e inputs (.binary (.each .mul) g (← push e inputs (.constant minusOne))))]
  | .binary (.each .mul) a b => some [(a, push e inputs (.binary (.each .mul) g b)),
      (b, push e inputs (.binary (.each .mul) g a))]
  | .binary .matmul a b => some [
      (a, do push e inputs (.binary .matmul g (← push e inputs (.unary (.transpose [1, 0]) b)))),
      (b, do push e inputs (.binary .matmul (← push e inputs (.unary (.transpose [1, 0]) a)) g))]
  | .unary .sum a => shapes[a]?.join.map fun s => [(a, push e inputs (.unary (.broadcast s) g))]
  | _ => none

-- The gradients that are known so far, as nodes.
abbrev Gradients := Nat → Option Nat

-- Adds a contribution to the gradient of the operand a. It needs the shape of a, so an
-- operand that was repeated to fit another one has no gradient.
def contribute (active : List Bool) (known : Gradients) (a : Nat) (part : Build Nat) : Build Gradients :=
  if active.getD a false then do
    let c ← part
    let shapes := (← get).shapes
    if shapes[c]?.join = shapes[a]?.join then do
      let sum ← match known a with
        | none => pure c
        | some g => push e inputs (.binary (.each .add) g c)
      pure fun i => if i = a then some sum else known i
    else failure
  else pure known

-- The turn of node i. Without a gradient the loss does not use it.
def visit (active : List Bool) (known : Gradients) (i : Nat) : Build Gradients := do
  match known i, active.getD i false, (← get).nodes[i]? with
  | some g, true, some n =>
    match contributions e inputs (← get).shapes g n with
    | some parts => parts.foldlM (fun known (a, part) => contribute e inputs active known a part) known
    | none => failure
  | _, _, _ => pure known

-- The gradient of a scalar with respect to input w, as a node of the shape of w. If the
-- loss does not use w, all of its elements are zero. The inputs are the first nodes, and
-- give nothing to others.
def gradient (loss w : Nat) : Build Nat := do
  let shapes := (← get).shapes
  match shapes[w]?.join with
  | none => failure
  | some s =>
    if e = .f32 ∧ w < inputs.length ∧ shapes[loss]?.join = some [] then do
      let active := depends w ((← get).nodes.take (loss+1))
      let first ← push e inputs (.constant one)
      let turns := ((List.range (loss+1)).drop inputs.length).reverse
      let known ← turns.foldlM (visit e inputs active) fun i => if i = loss then some first else none
      match known w with
      | some g => pure g
      | none =>
        let zeros ← push e inputs (.constant 0)
        if s = [] then pure zeros else push e inputs (.unary (.broadcast s) zeros)
    else failure
end

end Scone
