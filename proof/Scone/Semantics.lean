import Std

/- The source language: graphs over i32 tensors. This file is the definition
that all other statements refer to. It has no notion of a device, a buffer or a
plan. All arithmetic on data wraps. -/
namespace Scone
abbrev Word := BitVec 32
abbrev Vec := List Word

/-! ## Tensors -/

-- The extent of each axis, the outermost first. A scalar has no axes.
abbrev Shape := List Nat

def size : Shape → Nat
  | [] => 1
  | n :: s => n * size s

-- Elements are in row-major order: the last coordinate changes first.
def position : Shape → List Nat → Nat
  | _ :: s, c :: cs => c * size s + position s cs
  | _, _ => 0

def coordinates : Shape → Nat → List Nat
  | [], _ => []
  | _ :: s, i => i / size s :: coordinates s (i % size s)

structure Datum where
  shape : Shape
  elements : Vec
  sized : elements.length = size shape
  deriving DecidableEq, Repr

-- Out of range is zero. Only accesses inside the range occur in proofs about
-- plans, and the padded leaf of a reduction, which is zero by definition.
def readZero (xs : Vec) (i : Nat) : Word := xs[i]?.getD 0

def Datum.at (x : Datum) (cs : List Nat) : Word := readZero x.elements (position x.shape cs)

-- The tensor with the element f cs at the coordinates cs.
def tabulate (s : Shape) (f : List Nat → Word) : Datum :=
  ⟨s, List.ofFn fun i : Fin (size s) => f (coordinates s i), by simp⟩

def scalar (x : Word) : Datum := ⟨[], [x], rfl⟩

/-! ## Operations -/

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

-- Shapes meet at the last axis, so here the innermost extent comes first. An
-- axis that only one of them has is repeated for the other, and so is an
-- extent of one.
def meet : List Nat → List Nat → Option (List Nat)
  | [], t => some t
  | s, [] => some s
  | m :: s, n :: t =>
    if m = n ∨ n = 1 then (meet s t).map (m :: ·)
    else if m = 1 then (meet s t).map (n :: ·) else none

def broadcast (s t : Shape) : Option Shape := (meet s.reverse t.reverse).map List.reverse

-- Which element of a tensor of shape s is at cs after it was repeated.
def align (s : Shape) (cs : List Nat) : List Nat :=
  List.zipWith (fun n c => if n = 1 then 0 else c) s (cs.drop (cs.length - s.length))

def Datum.binary (op : Arith) (x y : Datum) : Option Datum :=
  (broadcast x.shape y.shape).map fun s =>
    tabulate s fun cs => op.apply (x.at (align x.shape cs)) (y.at (align y.shape cs))

-- The sum of n terms from left to right, starting with zero.
def fold (n : Nat) (term : Nat → Word) : Word :=
  (List.range n).foldl (fun total k => total + term k) 0

inductive Unary where
  | sum                         -- of all elements
  | sumAxis (axis : Nat)        -- one axis less
  | transpose (axes : List Nat) -- axis i of the result is this axis of the operand
  | reshape (shape : Shape)     -- the same elements in the same order
  | broadcast (shape : Shape)
  deriving DecidableEq, Repr

def Unary.shape : Unary → Shape → Option Shape
  | .sum, s => if s = [] then none else some []
  | .sumAxis axis, s => if axis < s.length then some (s.eraseIdx axis) else none
  | .transpose axes, s =>
    if axes.Perm (List.range s.length) then some (axes.map fun a => s.getD a 0) else none
  | .reshape t, s => if size t = size s then some t else none
  | .broadcast t, s => if Scone.broadcast s t = some t then some t else none

-- The element at cs of the result, which has shape s.
def Unary.element (x : Datum) (s : Shape) (cs : List Nat) : Unary → Word
  | .sum => Scone.sum x.elements
  | .sumAxis axis => fold (x.shape.getD axis 0) fun k => x.at (cs.insertIdx axis k)
  | .transpose axes => x.at ((List.range axes.length).map fun a => cs.getD (axes.idxOf a) 0)
  | .reshape _ => readZero x.elements (position s cs)
  | .broadcast _ => x.at (align x.shape cs)

def Datum.unary (op : Unary) (x : Datum) : Option Datum :=
  (op.shape x.shape).map fun s => tabulate s fun cs => op.element x s cs

/-! ## Graphs -/

-- Operands are positions in the list of nodes.
inductive Node where
  | input (index : Nat)
  | constant (bits : Word)
  | binary (op : Arith) (left right : Nat)
  | unary (op : Unary) (operand : Nat)
  deriving DecidableEq, Repr

def Node.operands : Node → List Nat
  | .binary _ a b => [a, b]
  | .unary _ a => [a]
  | _ => []

structure Graph where
  inputs : List Shape
  root : Nat
  nodes : List Node

-- The value of a node, from the values of the nodes before it. A missing edge
-- or operands of the wrong shape give no value.
def Node.value (args : List Datum) (env : List (Option Datum)) : Node → Option Datum
  | .input i => args[i]?
  | .constant k => some (scalar k)
  | .binary op a b =>
    match env[a]?.join, env[b]?.join with
    | some x, some y => x.binary op y
    | _, _ => none
  | .unary op a => env[a]?.join.bind (Datum.unary op)

def Node.shape (inputs : List Shape) (env : List (Option Shape)) : Node → Option Shape
  | .input i => inputs[i]?
  | .constant _ => some []
  | .binary _ a b =>
    match env[a]?.join, env[b]?.join with
    | some x, some y => broadcast x y
    | _, _ => none
  | .unary op a => env[a]?.join.bind op.shape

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
    (x.binary op y).map Datum.shape = broadcast x.shape y.shape := by
  simp [Datum.binary, tabulate, Function.comp_def]

theorem unary_shape (op : Unary) (x : Datum) :
    (x.unary op).map Datum.shape = op.shape x.shape := by
  simp [Datum.unary, tabulate, Function.comp_def]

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
  | unary op a =>
    simp only [Node.value, Node.shape, join_map]
    cases env[a]?.join <;> simp [unary_shape]

-- Shapes are known without running the program, and accepted inputs give each
-- node that has a shape a value of this shape.
theorem Graph.shapes_sound (g : Graph) (args : List Datum) (h : g.Accepts args) (r : Nat) :
    g.shapes[r]?.join = (g.values args)[r]?.join.map Datum.shape := by
  have := scan_map (Node.value args) (Node.shape g.inputs) (Option.map Datum.shape)
    (by intro env n; rw [shape_agrees, h]) [] g.nodes
  rw [Graph.shapes, ← List.map_nil (f := Option.map Datum.shape), ← this, join_map]
  rfl

/-! ## Elements by position -/

theorem position_coordinates (s : Shape) (i : Nat) (h : i < size s) :
    position s (coordinates s i) = i := by
  induction s generalizing i with
  | nil => simp [size] at h; simp [position, h]
  | cons n s ih =>
    have some_ : 0 < size s := Nat.pos_of_mul_pos_left (Nat.zero_lt_of_lt h)
    rw [coordinates, position, ih _ (Nat.mod_lt _ some_), Nat.mul_comm, Nat.div_add_mod]

theorem coordinates_length (s : Shape) (i : Nat) : (coordinates s i).length = s.length := by
  induction s generalizing i with
  | nil => rfl
  | cons n s ih => simp [coordinates, ih]

theorem tabulate_read (s : Shape) (f : List Nat → Word) (i : Nat) (h : i < size s) :
    readZero (tabulate s f).elements i = f (coordinates s i) := by
  simp [tabulate, readZero, h]

end Scone
