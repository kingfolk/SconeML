import Std

/- The source language: graphs over i32 scalars and vectors. This file is the
definition that all other statements refer to. It has no notion of a device,
a buffer or a plan. All arithmetic on data wraps. -/
namespace Scone
abbrev Word := BitVec 32
abbrev Vec := List Word

-- A vector of length one is not a scalar.
inductive Shape where
  | scalar
  | vector (n : Nat)
  deriving DecidableEq, Repr

def Shape.extent : Shape → Nat
  | .scalar => 1
  | .vector n => n

inductive Datum where
  | scalar (x : Word)
  | vector (xs : Vec)
  deriving DecidableEq, Repr

def Datum.shape : Datum → Shape
  | .scalar _ => .scalar
  | .vector xs => .vector xs.length

def Datum.elements : Datum → Vec
  | .scalar x => [x]
  | .vector xs => xs

inductive Arith where
  | add
  | sub
  | mul
  deriving DecidableEq, Repr

def Arith.apply : Arith → Word → Word → Word
  | .add, x, y => x + y
  | .sub, x, y => x - y
  | .mul, x, y => x * y

def sum : Vec → Word
  | [] => 0
  | x :: xs => x + sum xs

-- A scalar combines with every element. Two vectors need equal lengths, so
-- a vector of length one does not broadcast.
def Datum.binary (op : Arith) : Datum → Datum → Option Datum
  | .scalar x, .scalar y => some (.scalar (op.apply x y))
  | .scalar x, .vector ys => some (.vector (ys.map (fun y => op.apply x y)))
  | .vector xs, .scalar y => some (.vector (xs.map (fun x => op.apply x y)))
  | .vector xs, .vector ys =>
    if xs.length = ys.length then some (.vector (List.zipWith op.apply xs ys)) else none

def Shape.binary : Shape → Shape → Option Shape
  | .scalar, .scalar => some .scalar
  | .scalar, .vector n => some (.vector n)
  | .vector n, .scalar => some (.vector n)
  | .vector n, .vector m => if n = m then some (.vector n) else none

-- Operands are positions in the list of nodes.
inductive Node where
  | input (index : Nat)
  | constant (bits : Word)
  | binary (op : Arith) (left right : Nat)
  | sum (operand : Nat)
  deriving DecidableEq, Repr

def Node.operands : Node → List Nat
  | .binary _ a b => [a, b]
  | .sum a => [a]
  | _ => []

structure Graph where
  inputs : List Shape
  root : Nat
  nodes : List Node

-- The value of a node, from the values of the nodes before it. A missing edge
-- or operands of the wrong shape give no value.
def Node.value (args : List Datum) (env : List (Option Datum)) : Node → Option Datum
  | .input i => args[i]?
  | .constant k => some (.scalar k)
  | .binary op a b =>
    match env[a]?.join, env[b]?.join with
    | some x, some y => x.binary op y
    | _, _ => none
  | .sum a =>
    match env[a]?.join with
    | some (.vector xs) => some (.scalar (Scone.sum xs))
    | _ => none

def Node.shape (inputs : List Shape) (env : List (Option Shape)) : Node → Option Shape
  | .input i => inputs[i]?
  | .constant _ => some .scalar
  | .binary _ a b =>
    match env[a]?.join, env[b]?.join with
    | some x, some y => x.binary y
    | _, _ => none
  | .sum a =>
    match env[a]?.join with
    | some (.vector _) => some .scalar
    | _ => none

-- One pass over the nodes, in order.
def scan (f : List α → Node → α) : List α → List Node → List α
  | env, [] => env
  | env, n :: ns => scan f (env ++ [f env n]) ns

def Graph.values (g : Graph) (args : List Datum) : List (Option Datum) :=
  scan (Node.value args) [] g.nodes

def Graph.shapes (g : Graph) : List (Option Shape) :=
  scan (Node.shape g.inputs) [] g.nodes

-- The meaning of a program.
def Graph.eval (g : Graph) (args : List Datum) : Option Datum :=
  (g.values args)[g.root]?.join

def Graph.Accepts (g : Graph) (args : List Datum) : Prop :=
  args.map Datum.shape = g.inputs

-- Operands precede their users, so one pass computes every node.
def orderedFrom : Nat → List Node → Bool
  | _, [] => true
  | i, n :: ns => n.operands.all (· < i) && orderedFrom (i+1) ns

def Graph.ordered (g : Graph) : Bool := orderedFrom 0 g.nodes

theorem scan_prefix (f : List α → Node → α) (env : List α) (ns : List Node)
    (j : Nat) (h : j < env.length) : (scan f env ns)[j]? = env[j]? := by
  induction ns generalizing env with
  | nil => rfl
  | cons n ns ih =>
    rw [scan, ih _ (by simp; omega), List.getElem?_append_left h]

-- The environment matters only at the operands.
def Local (f : List α → Node → α) : Prop :=
  ∀ n env env', (∀ a ∈ n.operands, env[a]? = env'[a]?) → f env n = f env' n

theorem value_local (args : List Datum) : Local (Node.value args) := by
  intro n env env' h
  cases n <;> simp_all [Node.value, Node.operands]

theorem shape_local (inputs : List Shape) : Local (Node.shape inputs) := by
  intro n env env' h
  cases n <;> simp_all [Node.shape, Node.operands]

theorem scan_step (f : List α → Node → α) (loc : Local f) (env : List α) (ns : List Node)
    (ordered : orderedFrom env.length ns = true) (k : Nat) (n : Node) (h : ns[k]? = some n) :
    (scan f env ns)[env.length + k]? = some (f (scan f env ns) n) := by
  induction ns generalizing env k with
  | nil => simp at h
  | cons m ns ih =>
    simp only [orderedFrom, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at ordered
    cases k with
    | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq] at h
      subst h
      rw [scan, Nat.add_zero, scan_prefix _ _ _ _ (by simp)]
      simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self,
        List.getElem?_cons_zero, Option.some.injEq]
      apply loc
      intro a ha
      have before := ordered.1 a ha
      rw [scan_prefix _ _ _ _ (by simp; omega), List.getElem?_append_left before]
    | succ k =>
      have := ih (env ++ [f env m]) (by simpa using ordered.2) k (by simpa using h)
      rw [scan]
      simpa [Nat.add_assoc, Nat.add_comm 1 k] using this

theorem Graph.value_step (g : Graph) (args : List Datum) (h : g.ordered = true)
    (n : Node) (r : Nat) (at_ : g.nodes[r]? = some n) :
    (g.values args)[r]?.join = n.value args (g.values args) := by
  have := scan_step (Node.value args) (value_local args) [] g.nodes h r n at_
  simp only [List.length_nil, Nat.zero_add] at this
  rw [Graph.values, this]
  rfl

theorem binary_shape (op : Arith) (x y : Datum) :
    (x.binary op y).map Datum.shape = x.shape.binary y.shape := by
  cases x <;> cases y <;> simp [Datum.binary, Datum.shape, Shape.binary]
  split <;> simp_all

theorem scan_map (f : List α → Node → α) (f' : List β → Node → β) (h : α → β)
    (agree : ∀ env n, h (f env n) = f' (env.map h) n) (env : List α) (ns : List Node) :
    (scan f env ns).map h = scan f' (env.map h) ns := by
  induction ns generalizing env with
  | nil => rfl
  | cons n ns ih => rw [scan, scan, ih]; simp [agree]

private theorem join_map (env : List (Option Datum)) (a : Nat) :
    (env.map (Option.map Datum.shape))[a]?.join = env[a]?.join.map Datum.shape := by
  rw [List.getElem?_map]
  cases env[a]? <;> rfl

theorem shape_agrees (args : List Datum) (env : List (Option Datum)) (n : Node) :
    (n.value args env).map Datum.shape =
    n.shape (args.map Datum.shape) (env.map (Option.map Datum.shape)) := by
  cases n with
  | input i => simp [Node.value, Node.shape]
  | constant k => rfl
  | binary op a b =>
    simp only [Node.value, Node.shape, join_map]
    cases env[a]?.join <;> cases env[b]?.join <;> simp [binary_shape]
  | sum a =>
    simp only [Node.value, Node.shape, join_map]
    cases env[a]?.join with
    | none => rfl
    | some d => cases d <;> rfl

-- Shapes are known without running the program, and accepted inputs give each
-- node that has a shape a value of this shape.
theorem Graph.shapes_sound (g : Graph) (args : List Datum) (h : g.Accepts args) (r : Nat) :
    g.shapes[r]?.join = (g.values args)[r]?.join.map Datum.shape := by
  have := scan_map (Node.value args) (Node.shape g.inputs) (Option.map Datum.shape)
    (by intro env n; rw [shape_agrees, h]) [] g.nodes
  rw [Graph.shapes, ← List.map_nil (f := Option.map Datum.shape), ← this, join_map]
  rfl

theorem Datum.elements_length (d : Datum) : d.elements.length = d.shape.extent := by
  cases d <;> rfl

-- Out of range is zero. Only accesses inside the range occur in proofs about
-- plans, and the padded leaf of a reduction, which is zero by definition.
def readZero (xs : Vec) (i : Nat) : Word := xs[i]?.getD 0

end Scone
