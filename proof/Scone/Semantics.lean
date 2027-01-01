import Std

/- The source language: graphs over tensors of i32 or f32 numbers. The values between the
inputs and the results of an f32 graph can also be f16. This file is the definition that
all other statements refer to, together with that of f32 and f16 numbers in Float.lean. It
has no notion of a device, a buffer or a plan. -/
namespace Scone
abbrev Word := BitVec 32

/-! ## Numbers -/

inductive Element where
  | i32
  | f32
  deriving DecidableEq, Repr

inductive Arith where
  | add
  | sub
  | mul
  | minimum
  | maximum
  deriving DecidableEq, Repr

-- The numbers of a tensor, and what the operations compute. The order of the
-- terms of a sum does not matter for i32. Nothing of this kind is known of f32.
class Arithmetic (α : Type) where
  element : Element
  word : Word → α                    -- the number with these bits
  apply : Arith → α → α → α
  half : α → α                       -- the closest f16 number, see `Precision`
  assoc : element = .i32 → ∀ x y z,
    apply .add (apply .add x y) z = apply .add x (apply .add y z)
  zeros : element = .i32 → ∀ x, apply .add x (word 0) = x ∧ apply .add (word 0) x = x

abbrev Element.of (α : Type) [Arithmetic α] : Element := Arithmetic.element α

def zero [Arithmetic α] : α := Arithmetic.word 0

def Arith.apply [Arithmetic α] (op : Arith) (x y : α) : α := Arithmetic.apply op x y

-- All arithmetic on i32 numbers wraps, and their order is that of signed numbers.
instance : Arithmetic Word where
  element := .i32
  word bits := bits
  apply
    | .add, x, y => x + y
    | .sub, x, y => x - y
    | .mul, x, y => x * y
    | .minimum, x, y => if y.toInt < x.toInt then y else x
    | .maximum, x, y => if x.toInt < y.toInt then y else x
  half x := x                        -- no i32 graph uses it
  assoc _ := BitVec.add_assoc
  zeros _ x := ⟨BitVec.add_zero x, BitVec.zero_add x⟩

-- A tensor has numbers of the type of the graph, or f16 numbers. Each f16 number is also
-- one of f32, and stands here for this number. So all values of a graph are numbers of one
-- type, and a tensor of f16 is one whose elements were rounded to f16.
inductive Precision where
  | full
  | half
  deriving DecidableEq, Repr

-- A conversion leads from one type to the other.
def Precision.other : Precision → Precision
  | .full => .half
  | .half => .full

def Precision.round [Arithmetic α] : Precision → α → α
  | .full, x => x
  | .half, x => Arithmetic.half x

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

structure Datum (α : Type) where
  shape : Shape
  elements : List α
  sized : elements.length = size shape
  deriving DecidableEq, Repr

-- Out of range is zero. Only accesses inside the range occur in proofs about
-- plans.
def readZero [Arithmetic α] (xs : List α) (i : Nat) : α := xs[i]?.getD zero

def Datum.at [Arithmetic α] (x : Datum α) (cs : List Nat) : α := readZero x.elements (position x.shape cs)

-- The tensor with the element f cs at the coordinates cs.
def tabulate (s : Shape) (f : List Nat → α) : Datum α :=
  ⟨s, List.ofFn fun i : Fin (size s) => f (coordinates s i), by simp⟩

def scalar (x : α) : Datum α := ⟨[], [x], rfl⟩

/-! ## Operations -/

/-! ## Two lists, element by element -/

inductive All (R : α → β → Prop) : List α → List β → Prop where
  | nil : All R [] []
  | cons : R a b → All R as bs → All R (a :: as) (b :: bs)

theorem All.length {R : α → β → Prop} (h : All R as bs) : as.length = bs.length := by
  induction h <;> simp_all

theorem All.mono {R S : β → γ → Prop} (h : ∀ b c, R b c → S b c) : All R bs cs → All S bs cs := by
  intro all
  induction all with
  | nil => exact .nil
  | cons r _ ih => exact .cons (h _ _ r) ih

-- A computation for each element that gives what the relation says.
theorem All.mapM {R : α → β → Prop} {f : α → Option γ} {g : β → γ} (h : All R as bs)
    (same : ∀ a b, R a b → f a = some (g b)) : as.mapM f = some (bs.map g) := by
  induction h with
  | nil => rfl
  | cons r _ ih => rw [List.mapM_cons, same _ _ r, ih]; rfl

theorem All.mapM_unique {R : α → β → Prop} {f : α → Option γ} {g : β → γ} {cs : List γ} (h : All R as bs)
    (same : ∀ a b c, R a b → f a = some c → c = g b) (run : as.mapM f = some cs) : cs = bs.map g := by
  induction h generalizing cs with
  | nil => exact (Option.some.inj run).symm
  | cons r _ ih =>
    simp only [List.mapM_cons, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def,
      Option.some.injEq] at run
    obtain ⟨c, first, rest, later, rfl⟩ := run
    rw [same _ _ _ r first, ih later, List.map_cons]

theorem mapM_all {f : α → Option β} {as : List α} {bs : List β} (h : as.mapM f = some bs) :
    All (fun a b => f a = some b) as bs := by
  induction as generalizing bs with
  | nil => obtain rfl := Option.some.inj h; exact .nil
  | cons a as ih =>
    simp only [List.mapM_cons, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def,
      Option.some.injEq] at h
    obtain ⟨b, first, rest, later, rfl⟩ := h
    exact .cons first (ih later)

variable {α : Type} [Arithmetic α]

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

-- The sum of n terms from left to right, starting with zero.
def fold (n : Nat) (term : Nat → α) : α :=
  (List.range n).foldl (fun total k => Arith.add.apply total (term k)) zero

-- One pass of a sum of n terms adds neighbours. A term without a neighbour gets
-- zero, and no terms give one zero.
def half (n : Nat) : Nat := max 1 ((n+1)/2)

def neighbours (n : Nat) (term : Nat → α) (k : Nat) : α :=
  let read (j : Nat) := if j < n then term j else zero
  Arith.add.apply (read (2*k)) (read (2*k+1))

-- The sum of n terms: passes until one number is left, which gets zero. For i32
-- this is the same as `fold`, see `total_fold`. For f32 the order matters, and the
-- zero at the end changes only -0.
def total (n : Nat) (term : Nat → α) : α :=
  if n ≤ 2 then Arith.add.apply (neighbours n term 0) zero
  else total (half n) (neighbours n term)
termination_by n
decreasing_by unfold half; omega

inductive Binary where
  | each (op : Arith)           -- of the elements in the same place
  | matmul (type : Precision)   -- of two matrices of this type
  deriving DecidableEq, Repr

-- Scone has no matrix product of integers.
def Binary.shape (e : Element) : Binary → Shape → Shape → Option Shape
  | .each _, s, t => Scone.broadcast s t
  | .matmul _, [m, k], [k', n] => if e = .f32 ∧ k = k' then some [m, n] else none
  | .matmul _, _, _ => none

-- The element at cs of the result. That of a matrix product is the sum of the
-- products along a row and a column. A sum of f32 numbers can be -0, and
-- adding +0 to it gives +0, which is what Scone defines. The product of f16 matrices adds
-- f32 numbers too, and rounds only the result.
def Binary.at (x y : Datum α) (cs : List Nat) : Binary → α
  | .each op => op.apply (x.at (align x.shape cs)) (y.at (align y.shape cs))
  | .matmul type => type.round (Arith.add.apply (fold (y.shape.getD 0 0) fun k =>
      Arith.mul.apply (x.at [cs.getD 0 0, k]) (y.at [k, cs.getD 1 0])) zero)

def Datum.binary (op : Binary) (x y : Datum α) : Option (Datum α) :=
  (op.shape (Element.of α) x.shape y.shape).map fun s => tabulate s fun cs => op.at x y cs

inductive Unary where
  | sum                         -- of all elements
  | sumAxis (axis : Nat)        -- one axis less
  | transpose (axes : List Nat) -- axis i of the result is this axis of the operand
  | reshape (shape : Shape)     -- the same elements in the same order
  | broadcast (shape : Shape)
  | cast (to : Precision)       -- a conversion between f32 and f16
  deriving DecidableEq, Repr

def Unary.shape : Unary → Shape → Option Shape
  | .sum, s => if s ≠ [] then some [] else none
  | .sumAxis axis, s => if axis < s.length then some (s.eraseIdx axis) else none
  | .transpose axes, s =>
    if axes.Perm (List.range s.length) then some (axes.map fun a => s.getD a 0) else none
  | .reshape t, s => if size t = size s then some t else none
  | .broadcast t, s => if Scone.broadcast s t = some t then some t else none
  | .cast _, s => some s

-- The element at cs of the result, which has shape s. A conversion rounds each element once,
-- and that to f32 changes none.
def Unary.at (x : Datum α) (s : Shape) (cs : List Nat) : Unary → α
  | .sum => total (size x.shape) (readZero x.elements)
  | .sumAxis axis => total (x.shape.getD axis 0) fun k => x.at (cs.insertIdx axis k)
  | .transpose axes => x.at ((List.range axes.length).map fun a => cs.getD (axes.idxOf a) 0)
  | .reshape _ => readZero x.elements (position s cs)
  | .broadcast _ => x.at (align x.shape cs)
  | .cast to => to.round (readZero x.elements (position s cs))

def Datum.unary (op : Unary) (x : Datum α) : Option (Datum α) :=
  (op.shape x.shape).map fun s => tabulate s fun cs => op.at x s cs

/-! ## Graphs -/

-- Operands are positions in the list of nodes.
inductive Node where
  | input (index : Nat)
  | constant (bits : Word)
  | binary (op : Binary) (left right : Nat)
  | unary (op : Unary) (operand : Nat)
  deriving DecidableEq, Repr

def Node.operands : Node → List Nat
  | .binary _ a b => [a, b]
  | .unary _ a => [a]
  | _ => []

structure Graph where
  element : Element
  inputs : List Shape
  roots : List Nat          -- the results, in order
  nodes : List Node

-- The value of a node, from the values of the nodes before it. A missing edge
-- or operands of the wrong shape give no value.
def Node.value (args : List (Datum α)) (env : List (Option (Datum α))) : Node → Option (Datum α)
  | .input i => args[i]?
  | .constant k => some (scalar (Arithmetic.word k))
  | .binary op a b =>
    match env[a]?.join, env[b]?.join with
    | some x, some y => x.binary op y
    | _, _ => none
  | .unary op a => env[a]?.join.bind (Datum.unary op)

def Node.shape (e : Element) (inputs : List Shape) (env : List (Option Shape)) : Node → Option Shape
  | .input i => inputs[i]?
  | .constant _ => some []
  | .binary op a b =>
    match env[a]?.join, env[b]?.join with
    | some x, some y => op.shape e x y
    | _, _ => none
  | .unary op a => env[a]?.join.bind op.shape

-- The type of a result, from those of the operands. Nothing is converted without a
-- conversion. Of all arithmetic, only a matrix product can have f16 numbers.
def Binary.precision : Binary → Precision → Precision → Option Precision
  | .each _, p, q => if p = .full ∧ q = .full then some .full else none
  | .matmul type, p, q => if p = type ∧ q = type then some type else none

def Unary.precision (e : Element) : Unary → Precision → Option Precision
  | .cast to, p => if e = .f32 ∧ p ≠ to then some to else none
  | .transpose _, p | .reshape _, p | .broadcast _, p => some p
  | .sum, p | .sumAxis _, p => if p = .full then some .full else none

def Node.precision (e : Element) (env : List (Option Precision)) : Node → Option Precision
  | .input _ | .constant _ => some .full
  | .binary op a b =>
    match env[a]?.join, env[b]?.join with
    | some p, some q => op.precision p q
    | _, _ => none
  | .unary op a => env[a]?.join.bind (op.precision e)

-- One pass over the nodes, in order.
def scan {α : Type} (f : List α → Node → α) : List α → List Node → List α
  | env, [] => env
  | env, n :: ns => scan f (env ++ [f env n]) ns

def Graph.values (g : Graph) (args : List (Datum α)) : List (Option (Datum α)) :=
  scan (Node.value args) [] g.nodes

def Graph.shapes (g : Graph) : List (Option Shape) :=
  scan (Node.shape g.element g.inputs) [] g.nodes

-- A graph has values also where the types of its nodes do not fit together. No plan of such a
-- graph is accepted.
def Graph.precisions (g : Graph) : List (Option Precision) :=
  scan (Node.precision g.element) [] g.nodes

-- The meaning of a program: the values of all results.
def Graph.eval (g : Graph) (args : List (Datum α)) : Option (List (Datum α)) :=
  g.roots.mapM fun r => (g.values args)[r]?.join

def Graph.Accepts (g : Graph) (args : List (Datum α)) : Prop :=
  args.map Datum.shape = g.inputs ∧ Element.of α = g.element

-- Operands precede their users, so one pass computes every node.
def orderedFrom : Nat → List Node → Bool
  | _, [] => true
  | i, n :: ns => n.operands.all (· < i) && orderedFrom (i+1) ns

def Graph.ordered (g : Graph) : Bool := orderedFrom 0 g.nodes

section
variable {α : Type}
theorem scan_prefix (f : List α → Node → α) (env : List α) (ns : List Node)
    (j : Nat) (h : j < env.length) : (scan f env ns)[j]? = env[j]? := by
  induction ns generalizing env with
  | nil => rfl
  | cons n ns ih =>
    rw [scan, ih _ (by simp; omega), List.getElem?_append_left h]

theorem scan_length (f : List α → Node → α) (env : List α) (ns : List Node) :
    (scan f env ns).length = env.length + ns.length := by
  induction ns generalizing env with
  | nil => rfl
  | cons n ns ih => rw [scan, ih]; simp; omega

-- The environment matters only at the operands.
def Local (f : List α → Node → α) : Prop :=
  ∀ n env env', (∀ a ∈ n.operands, env[a]? = env'[a]?) → f env n = f env' n

end

theorem value_local (args : List (Datum α)) : Local (Node.value args) := by
  intro n env env' h
  cases n <;> simp_all [Node.value, Node.operands]

theorem shape_local (e : Element) (inputs : List Shape) : Local (Node.shape e inputs) := by
  intro n env env' h
  cases n <;> simp_all [Node.shape, Node.operands]

theorem precision_local (e : Element) : Local (Node.precision e) := by
  intro n env env' h
  cases n <;> simp_all [Node.precision, Node.operands]

theorem scan_step {α : Type} (f : List α → Node → α) (loc : Local f) (env : List α) (ns : List Node)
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

theorem Graph.value_step (g : Graph) (args : List (Datum α)) (h : g.ordered = true)
    (n : Node) (r : Nat) (at_ : g.nodes[r]? = some n) :
    (g.values args)[r]?.join = n.value args (g.values args) := by
  have := scan_step (Node.value args) (value_local args) [] g.nodes h r n at_
  simp only [List.length_nil, Nat.zero_add] at this
  rw [Graph.values, this]
  rfl

theorem Graph.precision_step (g : Graph) (h : g.ordered = true) (n : Node) (r : Nat)
    (at_ : g.nodes[r]? = some n) : g.precisions[r]?.join = n.precision g.element g.precisions := by
  have := scan_step (Node.precision g.element) (precision_local g.element) [] g.nodes h r n at_
  simp only [List.length_nil, Nat.zero_add] at this
  rw [Graph.precisions, this]
  rfl

theorem binary_shape (op : Binary) (x y : Datum α) :
    (x.binary op y).map Datum.shape = op.shape (Element.of α) x.shape y.shape := by
  simp [Datum.binary, tabulate, Function.comp_def]

theorem unary_shape (op : Unary) (x : Datum α) :
    (x.unary op).map Datum.shape = op.shape x.shape := by
  simp [Datum.unary, tabulate, Function.comp_def]

theorem scan_map {α : Type} (f : List α → Node → α) (f' : List β → Node → β) (h : α → β)
    (agree : ∀ env n, h (f env n) = f' (env.map h) n) (env : List α) (ns : List Node) :
    (scan f env ns).map h = scan f' (env.map h) ns := by
  induction ns generalizing env with
  | nil => rfl
  | cons n ns ih => rw [scan, scan, ih]; simp [agree]

private theorem join_map {α : Type} (env : List (Option (Datum α))) (a : Nat) :
    (env.map (Option.map Datum.shape))[a]?.join = env[a]?.join.map Datum.shape := by
  rw [List.getElem?_map]
  cases env[a]? <;> rfl

theorem shape_agrees (args : List (Datum α)) (env : List (Option (Datum α))) (n : Node) :
    (n.value args env).map Datum.shape =
    n.shape (Element.of α) (args.map Datum.shape) (env.map (Option.map Datum.shape)) := by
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
theorem Graph.shapes_sound (g : Graph) (args : List (Datum α)) (h : g.Accepts args) (r : Nat) :
    g.shapes[r]?.join = (g.values args)[r]?.join.map Datum.shape := by
  have := scan_map (Node.value args) (Node.shape g.element g.inputs) (Option.map Datum.shape)
    (by intro env n; rw [shape_agrees, h.1, h.2]) [] g.nodes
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

theorem tabulate_read (s : Shape) (f : List Nat → α) (i : Nat) (h : i < size s) :
    readZero (tabulate s f).elements i = f (coordinates s i) := by
  simp [tabulate, readZero, h]

end Scone
