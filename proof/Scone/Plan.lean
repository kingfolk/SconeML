import Scone.Tiles

/- Plans. A slot holds the live prefix of a value, whatever the capacity of
its buffer. The checker follows which node of the graph each slot holds.
Fusion, splitting, sharing, slot reuse and placement need no rules of their
own: a plan is right if after the last stage the slot of each result holds its node. So a
slot with a result is not written again, and no two results are swapped. -/
namespace Scone
variable {α : Type} [Arithmetic α]

/-! ## Sums -/

theorem fold_congr (n : Nat) (f g : Nat → α) (h : ∀ k < n, f k = g k) : fold n f = fold n g := by
  have : ∀ (ks : List Nat) (acc : α), (∀ k ∈ ks, k < n) →
      ks.foldl (fun acc k => Arith.add.apply acc (f k)) acc =
        ks.foldl (fun acc k => Arith.add.apply acc (g k)) acc := by
    intro ks
    induction ks with
    | nil => intros; rfl
    | cons k ks ih =>
      intro acc inside
      rw [List.foldl_cons, List.foldl_cons, h k (inside k (by simp))]
      exact ih _ fun k hk => inside k (by simp [hk])
  exact this _ _ fun k hk => List.mem_range.mp hk

theorem fold_next (n : Nat) (f : Nat → α) : fold (n+1) f = Arith.add.apply (fold n f) (f n) := by
  simp [fold, List.range_succ]

-- Only the n terms matter.
theorem total_congr (n : Nat) (f g : Nat → α) (h : ∀ k < n, f k = g k) : total n f = total n g := by
  have same : neighbours n f = neighbours n g := by
    funext k
    have read : ∀ j, (if j < n then f j else zero) = if j < n then g j else zero := by
      intro j
      split
      · rename_i below; exact h j below
      · rfl
    simp only [neighbours, read]
  rw [total.eq_1 n f, total.eq_1 n g, same]

-- The order of the terms does not matter for i32.
theorem total_fold (i32 : Element.of α = .i32) (n : Nat) (term : Nat → α) :
    total n term = fold n term := by
  have add_zero : ∀ x : α, Arith.add.apply x zero = x := fun x => (Arithmetic.zeros i32 x).1
  have two : ∀ (f : Nat → α) (k : Nat),
      fold (2*k) f = fold k fun k => Arith.add.apply (f (2*k)) (f (2*k+1)) := by
    intro f k
    induction k with
    | zero => rfl
    | succ k ih =>
      rw [show 2*(k+1) = 2*k+1+1 from by omega, fold_next, fold_next, fold_next, ih]
      exact Arithmetic.assoc i32 _ _ _
  have pass : ∀ (n : Nat) (term : Nat → α), fold (half n) (neighbours n term) = fold n term := by
    intro n term
    have padded : ∀ d, fold (n+d) (fun j => if j < n then term j else zero) = fold n term := by
      intro d
      induction d with
      | zero => exact fold_congr _ _ _ fun k hk => if_pos hk
      | succ d ih => rw [← Nat.add_assoc, fold_next, ih, if_neg (by omega), add_zero]
    have := two (fun j => if j < n then term j else zero) (half n)
    rw [show 2 * half n = n + (2 * half n - n) from by unfold half; omega, padded] at this
    exact this.symm
  induction n using Nat.strongRecOn generalizing term with
  | ind n ih =>
    rw [total]
    split
    · rename_i small
      have one : half n = 1 := by unfold half; omega
      have := pass n term
      rw [one, fold_next] at this
      rw [add_zero, ← this]
      exact (Arithmetic.zeros i32 _).2.symm
    · rw [ih (half n) (by unfold half; omega), pass]

/-! ## Lowered expressions -/

-- The value of one output element. A load names a source of its stage. A
-- padded load reads the first source, and tests its index against the live
-- prefix, never against the capacity of a reused buffer. A conversion stays one when its
-- node has no slot, also that to f32, which changes no number.
inductive Formula where
  | load (source : Nat) (at_ : Index)
  | constant (bits : Word)
  | binary (op : Arith) (x y : Formula)
  | padded (at_ : Index) (limit : Nat)
  | cast (to : Precision) (x : Formula)

def Formula.evalAt (fetch : Nat → Nat → α) (p : Point) : Formula → α
  | .load k e => fetch k (e.eval p)
  | .constant v => Arithmetic.word v
  | .binary op x y => op.apply (evalAt fetch p x) (evalAt fetch p y)
  | .padded e n => if e.eval p < n then fetch 0 (e.eval p) else zero
  | .cast to x => to.round (evalAt fetch p x)

def fetchFrom (vs : List (List α)) (k j : Nat) : α := readZero (vs[k]?.getD []) j

def Formula.eval (vs : List (List α)) : Point → Formula → α := Formula.evalAt (fetchFrom vs)

-- One pass over the n terms of each of `width` sums. The source has term 0 of
-- each of them, then term 1 of each, and so on.
def Formula.pair (n width : Nat) : Formula :=
  let left := if width ≤ 1 then .times .thread 2 else .plus .thread (.times (.quotient .thread width) width)
  .binary .add (.padded left (n*width)) (.padded (.plus left (.number width)) (n*width))

-- How many blocks of numbers the host keeps while it computes one, see Blocks.lean.
def Formula.depth : Formula → Nat
  | .load .. | .constant _ | .padded .. => 1
  | .binary _ x y => max x.depth (y.depth + 1)
  | .cast _ x => x.depth

-- All indices are 32-bit words, for the points below the limit.
def Formula.fits (limit : Point) : Formula → Bool
  | .load _ e => e.fits limit
  | .constant _ => true
  | .binary _ x y => x.fits limit && y.fits limit
  | .padded e n => e.fits limit && decide (n < 2^32)
  | .cast _ x => x.fits limit

-- The type of the value is p, if the sources have these types. All arithmetic is that of full
-- numbers, and only a conversion leads from one type to the other.
def Formula.typed (sources : List Precision) : Formula → Precision → Bool
  | .load k _, p => sources[k]? == some p
  | .constant _, p => p == .full
  | .binary _ x y, p => p == .full && (x.typed sources .full && y.typed sources .full)
  | .padded _ _, p => p == .full && sources[0]? == some .full
  | .cast to x, p => p == to && x.typed sources to.other

-- The number as an operand of arithmetic.
def Precision.widen : Precision → Formula → Formula
  | .full, x => x
  | .half, x => .cast .full x

-- See Index.place.
def Formula.place (f : Formula) (row column : Index) (n : Nat) : Formula := match f with
  | .load k e => .load k (e.place row column n)
  | .constant v => .constant v
  | .binary op x y => .binary op (x.place row column n) (y.place row column n)
  | .padded e k => .padded (e.place row column n) k
  | .cast to x => .cast to (x.place row column n)

theorem Formula.place_eval (fetch : Nat → Nat → α) (f : Formula) (row column : Index) (n : Nat)
    (p : Point) (inside : column.eval p < n) : (f.place row column n).evalAt fetch p =
      f.evalAt fetch ⟨row.eval p * n + column.eval p, p.term⟩ := by
  induction f with
  | load k e => simp only [place, evalAt, e.place_eval row column n p inside]
  | constant v => rfl
  | binary op x y hx hy => simp only [place, evalAt, hx, hy]
  | padded e k => simp only [place, evalAt, e.place_eval row column n p inside]
  | cast to x hx => simp only [place, evalAt, hx]

theorem Formula.place_typed (sources : List Precision) (f : Formula) (row column : Index) (n : Nat)
    (p : Precision) : (f.place row column n).typed sources p = f.typed sources p := by
  induction f generalizing p with
  | binary op x y hx hy => simp only [place, typed, hx, hy]
  | cast to x hx => simp only [place, typed, hx]
  | _ => rfl

-- Only the terms of a sum have a position.
def Formula.counts : Formula → Bool
  | .load _ e | .padded e _ => e.counts
  | .constant _ => false
  | .binary _ x y => x.counts || y.counts
  | .cast _ x => x.counts

/-! ## Stages and what the slots hold -/

inductive Kind where
  | map
  | reduce                  -- a pass, which adds neighbours
  | fold                    -- each thread adds the terms of its element, one by one
  | arrange                 -- the terms of sums along an axis, in the order of a pass
  deriving DecidableEq, Repr

-- One stage as the runtime executes it. Its version is its position in the
-- plan, counted from 1. Inputs have version 0.
structure Step where
  kind : Kind
  node : Nat                -- the node computed, or the sum this pass is for
  gpu : Bool
  dst : Nat
  count : Nat               -- number of terms of each sum
  guard : Nat               -- length of the output
  columns : Nat             -- of a result in tiles, or 0 if the thread i has the element i
  groups : Nat
  srcs : List (Nat × Nat)   -- slot, and the version that it must hold
  deriving Repr

def Step.terms (t : Step) : Option Nat := if t.kind = .fold then some t.count else none

def Step.limit (t : Step) : Point := ⟨t.guard, t.terms.getD 1⟩

def Step.rows (t : Step) : Nat := t.guard / t.columns

-- An element that a thread computes. It has its own formula, over the index of
-- the thread. A thread at the edge of a result has fewer elements: only those with
-- all of these indices below their bounds.
structure Lane where
  formula : Formula
  element : Index
  inside : List (Index × Nat)

-- A lane past the edge computes the number of another element and does not store it.
def Step.lanes (t : Step) (f : Formula) : List Lane :=
  if t.columns = 0 then [⟨f, .thread, []⟩] else (List.range 8).map fun i =>
    let row := tileRow t.columns (i / 2)
    let column := tileColumn t.columns (i % 2)
    ⟨f.place (.remainder row t.rows) (.remainder column t.columns) t.columns,
      .plus (.times row t.columns) column, [(row, t.rows), (column, t.columns)]⟩

inductive Content where
  | node (id : Nat)
  | pass (node terms : Nat) -- so many terms for each element, with the same sums
  deriving DecidableEq, Repr

structure Entry where
  content : Content
  version : Nat

abbrev Slots := Nat → Option Entry

def maxSlots : Nat := 65
def maxSources : Nat := 8

-- Threads have flat indices below groups * width.
def width (gpu : Bool) : Nat := if gpu then 32 else 1

-- Rebuild the expression of element e of a node from the graph, down to the
-- nodes that the sources of the stage hold.
def lower (g : Graph) (shapes : List (Option Shape)) (held : List (Option Content))
    (limit : Point) : Nat → Nat → Index → Option Formula
  | 0, _, _ => none
  | fuel+1, r, e =>
    match shapes[r]?.join with
    | none => none
    | some s =>
      if e.within limit (size s) then
        match held.findIdx? (· == some (.node r)) with
        | some k => some (.load k e)
        | none =>
          match g.nodes[r]? with
          | some (.constant k) => some (.constant k)
          | some (.binary (.each op) a b) =>
            match shapes[a]?.join, shapes[b]?.join with
            | some sa, some sb =>
              match lower g shapes held limit fuel a (repeated sa s e),
                  lower g shapes held limit fuel b (repeated sb s e) with
              | some x, some y => some (.binary op x y)
              | _, _ => none
            | _, _ => none
          | some (.unary (.cast to) a) =>
            match lower g shapes held limit fuel a e with
            | some x => some (.cast to x)
            | none => none
          | some (.unary op a) =>
            match shapes[a]?.join.bind fun sa => op.index sa s e with
            | some e => lower g shapes held limit fuel a e
            | none => none
          | _ => none
      else none

def live (shapes : List (Option Shape)) : Option Content → Option Nat
  | some (.node r) => shapes[r]?.join.map size
  | some (.pass r n) => shapes[r]?.join.map (n * size ·)
  | none => none

-- The type of the numbers in a slot. The terms of a sum are those of the graph.
def Content.precision (types : List (Option Precision)) : Option Content → Precision
  | some (.node r) => types[r]?.join.getD .full
  | _ => .full

-- A checked step with everything that was derived for it.
structure Stage where
  step : Step
  formula : Formula
  limits : List Nat         -- live length of each source
  types : List Precision    -- of each source
  out : Precision           -- of the result

-- The threads that compute something, with the terms of each element.
def Step.points (t : Step) : Point :=
  ⟨if t.columns = 0 then t.guard else t.groups * width t.gpu, t.terms.getD 1⟩

def Lane.fits (limit : Point) (l : Lane) : Bool :=
  l.formula.fits limit && l.element.fits limit &&
    l.inside.all fun (e, n) => e.fits limit && decide (n < 2^32)

-- What makes every number of a stage a 32-bit word. A loop also counts up to
-- the number of terms, which it compares as a signed number. The memory of the host for blocks has
-- a native integer as its length.
def Step.Sized (t : Step) (f : Formula) : Prop :=
  f.fits t.limit = true ∧ t.terms.getD 0 < 2^31 ∧ (t.terms = none → f.counts = false) ∧
  (∀ l ∈ t.lanes f, l.fits t.points = true) ∧ f.depth < 2^32

instance (t : Step) (f : Formula) : Decidable (t.Sized f) := by
  unfold Step.Sized; infer_instance

-- The type of the formula. A loop adds full numbers, also if it rounds their sum at the end.
def Stage.inner (s : Stage) : Precision := match s.step.terms with
  | none => s.out
  | some _ => .full

def Stage.Typed (s : Stage) : Prop := s.formula.typed s.types s.inner = true

instance (s : Stage) : Decidable s.Typed := by unfold Stage.Typed; infer_instance

def heldBy (env : Slots) (t : Step) : List (Option Content) :=
  t.srcs.map (fun s => (env s.1).map Entry.content)

-- A sum on the device can have its result in tiles.
def Step.Divided (t : Step) : Prop :=
  if t.columns = 0 then t.groups = (t.guard + width t.gpu - 1) / width t.gpu
  else t.gpu = true ∧ t.kind = .fold ∧ t.guard = t.rows * t.columns ∧
    t.groups = tiles t.rows * tiles t.columns

instance (t : Step) : Decidable t.Divided := by
  unfold Step.Divided; infer_instance

def Step.Placed (t : Step) (inputs : Nat) (env : Slots) : Prop :=
  inputs ≤ t.dst ∧ t.dst < maxSlots ∧ t.srcs.length ≤ maxSources ∧
  (∀ s ∈ t.srcs, s.1 ≠ t.dst) ∧
  (∀ s ∈ t.srcs, (env s.1).map Entry.version = some s.2) ∧
  t.Divided ∧ t.groups * width t.gpu < 2^32

instance (t : Step) (inputs : Nat) (env : Slots) : Decidable (t.Placed inputs env) := by
  unfold Step.Placed; infer_instance

def checkMap (g : Graph) (shapes : List (Option Shape)) (held : List (Option Content))
    (t : Step) : Option (Formula × Content) :=
  match shapes[t.node]?.join, lower g shapes held t.limit (g.nodes.length + 1) t.node .thread with
  | some shape, some f =>
    if t.guard = size shape ∧ t.count = t.guard then some (f, .node t.node) else none
  | _, _ => none

-- How many terms a slot has for each element of the sum r. The first axis of a
-- tensor has the order of a pass, and so do all elements.
def termsFor (g : Graph) (shapes : List (Option Shape)) (r : Nat) : Content → Option Nat
  | .pass r' n => if r' = r then some n else none
  | .node a =>
    match g.nodes[r]?, shapes[a]?.join with
    | some (.unary .sum a'), some s => if a' = a then some (size s) else none
    | some (.unary (.sumAxis 0) a'), some (n :: _) => if a' = a then some n else none
    | _, _ => none

-- The last pass also adds the zero at the end of a sum.
def checkReduce (g : Graph) (shapes : List (Option Shape)) (held : List (Option Content))
    (t : Step) : Option (Formula × Content) :=
  match shapes[t.node]?.join, held with
  | some shape, [some c] =>
    let width := size shape
    if termsFor g shapes t.node c = some t.count ∧ live shapes (some c) = some (t.count * width) ∧
        t.guard = half t.count * width then
      if t.count ≤ 2 then some (.binary .add (.pair t.count width) (.constant 0), .node t.node)
      else some (.pair t.count width, .pass t.node (half t.count))
    else none
  | _, _ => none

def checkArrange (g : Graph) (shapes : List (Option Shape)) (held : List (Option Content))
    (t : Step) : Option (Formula × Content) :=
  match g.nodes[t.node]? with
  | some (.unary (.sumAxis axis) a) =>
    match shapes[a]?.join with
    | some s =>
      match lower g shapes held t.limit (g.nodes.length + 1) a (arranged s axis) with
      | some f =>
        if axis < s.length ∧ t.count = s.getD axis 0 ∧ t.guard = t.count * size (s.eraseIdx axis) then
          some (f, .pass t.node t.count) else none
      | none => none
    | none => none
  | _ => none

def checkFold (g : Graph) (shapes : List (Option Shape)) (held : List (Option Content))
    (t : Step) : Option (Formula × Content) :=
  match g.nodes[t.node]? with
  | some (.unary (.sumAxis axis) a) =>
    match shapes[a]?.join with
    | some s =>
      match lower g shapes held t.limit (g.nodes.length + 1) a (along s axis .thread .term) with
      | some f =>
        if g.element = .i32 ∧ axis < s.length ∧ t.guard = size (s.eraseIdx axis) ∧ t.count = s.getD axis 0 then
          some (f, .node t.node) else none
      | none => none
    | none => none
  | some (.binary (.matmul type) a b) =>
    match shapes[a]?.join, shapes[b]?.join with
    | some [m, k], some [k', n] =>
      let fuel := g.nodes.length + 1
      match lower g shapes held t.limit fuel a (leftIndex m k n .thread),
          lower g shapes held t.limit fuel b (rightIndex m k n .thread) with
      | some x, some y =>
        if g.element = .f32 ∧ k = k' ∧ t.guard = size [m, n] ∧ t.count = k then
          some (.binary .mul (type.widen x) (type.widen y), .node t.node) else none
      | _, _ => none
    | _, _ => none
  | _ => none

def checkKind (g : Graph) (shapes : List (Option Shape)) (held : List (Option Content))
    (t : Step) : Option (Formula × Content) :=
  match t.kind with
  | .map => checkMap g shapes held t
  | .reduce => checkReduce g shapes held t
  | .fold => checkFold g shapes held t
  | .arrange => checkArrange g shapes held t

def checkStep (g : Graph) (shapes : List (Option Shape)) (types : List (Option Precision)) (env : Slots) (t : Step) :
    Option (Stage × Content) :=
  if t.Placed g.inputs.length env then
    match checkKind g shapes (heldBy env t) t with
    | some (f, c) =>
      let s : Stage := ⟨t, f, (heldBy env t).map (fun c => (live shapes c).getD 0),
        (heldBy env t).map (Content.precision types), Content.precision types (some c)⟩
      if t.Sized f ∧ s.Typed then some (s, c) else none
    | none => none
  else none

theorem checkStep_parts (g : Graph) (shapes : List (Option Shape)) (types : List (Option Precision)) (env : Slots)
    (t : Step) (s : Stage) (c : Content) (h : checkStep g shapes types env t = some (s, c)) :
    t.Placed g.inputs.length env ∧ checkKind g shapes (heldBy env t) t = some (s.formula, c) ∧
      t.Sized s.formula ∧ s.step = t ∧
      s.limits = (heldBy env t).map (fun c => (live shapes c).getD 0) ∧ s.Typed ∧
      s.types = (heldBy env t).map (Content.precision types) ∧ s.out = Content.precision types (some c) := by
  unfold checkStep at h
  split at h
  · rename_i placed
    split at h
    · rename_i f c' result
      dsimp only at h
      split at h
      · rename_i fits
        simp only [Option.some.injEq, Prod.mk.injEq] at h
        obtain ⟨rfl, rfl⟩ := h
        exact ⟨placed, result, fits.1, rfl, rfl, fits.2, rfl, rfl⟩
      · contradiction
    · contradiction
  · contradiction

def Slots.set (env : Slots) (slot : Nat) (e : Entry) : Slots :=
  fun i => if i = slot then some e else env i

def checkSteps (g : Graph) (shapes : List (Option Shape)) (types : List (Option Precision)) :
    Slots → Nat → List Step → Option (Slots × List Stage)
  | env, _, [] => some (env, [])
  | env, version, t :: ts =>
    match checkStep g shapes types env t with
    | some (stage, c) =>
      (checkSteps g shapes types (env.set t.dst ⟨c, version⟩) (version+1) ts).map
        (fun (env, stages) => (env, stage :: stages))
    | none => none

-- Input i starts in slot i.
def initial (g : Graph) : Slots := fun i =>
  if i < g.inputs.length then
    (g.nodes.findIdx? (· == .input i)).map (fun r => ⟨.node r, 0⟩)
  else none

structure Plan where
  steps : List Step
  results : List (Nat × Shape) -- the slots that are read after all steps, and the shapes for the caller

-- Every node has a type. The caller gets numbers of the type of the graph.
def compile (g : Graph) (p : Plan) : Option (List Stage) :=
  let types := g.precisions
  if g.ordered ∧ types.all Option.isSome ∧ (∀ r ∈ g.roots, types[r]?.join = some .full) then
    match checkSteps g g.shapes types (initial g) 1 p.steps with
    | some (env, stages) =>
      if p.results.map (fun (slot, shape) => ((env slot).map Entry.content, some shape)) =
          g.roots.map (fun r => (some (.node r), g.shapes[r]?.join)) then some stages else none
    | none => none
  else none

/-! ## Execution -/

-- A slot is invalid if the work that produces it failed.
abbrev Memory (α : Type) := Nat → Option (List α)

def collect {β : Type} : List (Option β) → Option (List β)
  | [] => some []
  | none :: _ => none
  | some x :: xs => (collect xs).map (x :: ·)

theorem collect_get {β : Type} (xs : List (Option β)) (ys : List β) (h : collect xs = some ys) :
    xs = ys.map some := by
  induction xs generalizing ys with
  | nil => simp only [collect, Option.some.injEq] at h; subst h; rfl
  | cons x xs ih =>
    cases x with
    | none => contradiction
    | some x =>
      simp only [collect, Option.map_eq_some_iff] at h
      obtain ⟨zs, hz, rfl⟩ := h
      rw [ih zs hz]
      rfl

theorem collect_total {β : Type} (xs : List (Option β)) (h : ∀ x ∈ xs, x.isSome = true) :
    (collect xs).isSome = true := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    obtain ⟨_, rfl⟩ := Option.isSome_iff_exists.mp (h x (by simp))
    simpa [collect] using ih (fun y hy => h y (by simp [hy]))

def Stage.sources (s : Stage) (mem : Memory α) : Option (List (List α)) :=
  collect (s.step.srcs.map (fun s => mem s.1))

-- Each element is the value of the lowered expression, or the sum of
-- its values. Adding zero to a sum changes only -0.
def Stage.exact (s : Stage) (fetch : Nat → Nat → α) (i : Nat) : α :=
  match s.step.terms with
  | none => s.formula.evalAt fetch ⟨i, 0⟩
  | some n => Arith.add.apply (fold n fun k => s.formula.evalAt fetch ⟨i, k⟩) zero

-- A sum of full numbers is rounded once if the result has f16 numbers.
def Stage.value (s : Stage) (fetch : Nat → Nat → α) (i : Nat) : α :=
  match s.step.terms with
  | none => s.exact fetch i
  | some _ => s.out.round (s.exact fetch i)

def Stage.output (s : Stage) (vs : List (List α)) : List α :=
  List.ofFn (fun i : Fin s.step.guard => s.value (fetchFrom vs) i.val)

-- The same before a sum is rounded.
def Stage.exacts (s : Stage) (vs : List (List α)) : List α :=
  List.ofFn (fun i : Fin s.step.guard => s.exact (fetchFrom vs) i.val)

def Memory.set (mem : Memory α) (slot : Nat) (v : Option (List α)) : Memory α :=
  fun i => if i = slot then v else mem i

-- An asynchronous stage may fail after its submission. Its result and all
-- values that depend on it are then invalid. Reusing a slot replaces the
-- old value, including its status.
def execute (success : Nat → Bool) : List Stage → Nat → Memory α → Memory α
  | [], _, mem => mem
  | s :: ss, version, mem =>
    let value := if success version then (s.sources mem).map s.output else none
    execute success ss (version+1) (mem.set s.step.dst value)

def succeeds (success : Nat → Bool) : List Stage → Nat → Bool
  | [], _ => true
  | _ :: ss, version => success version && succeeds success ss (version+1)

/-! ## Soundness -/

section Soundness
variable (g : Graph) (vals : List (Option (Datum α)))

def Represents (c : Content) (v : List α) : Prop :=
  match c with
  | .node r => ∃ d, vals[r]?.join = some d ∧ v = d.elements
  | .pass r n => ∃ d, vals[r]?.join = some d ∧ v.length = n * size d.shape ∧
      ∀ e < size d.shape,
        total n (fun k => readZero v (k * size d.shape + e)) = readZero d.elements e

-- The central lemma. Whatever is fused, the rebuilt expression computes the
-- element of its node that the index names.
theorem lower_sound (args : List (Datum α)) (shapes : List (Option Shape))
    (step : ∀ (r : Nat) (n : Node), g.nodes[r]? = some n → vals[r]?.join = n.value args vals)
    (typed : ∀ r : Nat, shapes[r]?.join = vals[r]?.join.map Datum.shape)
    (held : List (Option Content)) (vs : List (List α))
    (sources : ∀ (k : Nat) (c : Content), held[k]? = some (some c) → ∃ v, vs[k]? = some v ∧ Represents vals c v)
    (limit p : Point) (active : p.Below limit) (fuel r : Nat) (e : Index) (f : Formula)
    (h : lower g shapes held limit fuel r e = some f) (d : Datum α)
    (value : vals[r]?.join = some d) : f.eval vs p = readZero d.elements (e.eval p) := by
  induction fuel generalizing r e f d with
  | zero => simp [lower] at h
  | succ fuel ih =>
    rw [lower, typed, value] at h
    simp only [Option.map_some] at h
    split at h
    · rename_i within
      have inside := e.within_sound limit p _ active within
      split at h
      · rename_i k found
        simp only [Option.some.injEq] at h
        subst h
        obtain ⟨hk, eq, _⟩ := List.findIdx?_eq_some_iff_getElem.mp found
        have at_ : held[k]? = some (some (.node r)) := by
          rw [List.getElem?_eq_getElem hk]
          simpa using eq
        obtain ⟨v, hv, d', hd, rfl⟩ := sources k _ at_
        rw [value] at hd
        cases hd
        simp only [Formula.eval, Formula.evalAt, fetchFrom, hv, Option.getD_some]
      · split at h
        · rename_i node
          simp only [Option.some.injEq] at h
          subst h
          have := step r _ node
          rw [value] at this
          simp only [Node.value, Option.some.injEq] at this
          subst this
          have : e.eval p = 0 := Nat.lt_one_iff.mp inside
          rw [this]
          rfl
        · rename_i op a b node
          have eq := step r _ node
          rw [value] at eq
          simp only [Node.value] at eq
          split at eq
          · rename_i x y hx hy
            simp only [typed, hx, hy, Option.map_some] at h
            split at h
            · rename_i fx fy lx ly
              simp only [Option.some.injEq] at h
              subst h
              have ex := ih a _ fx lx x hx
              have ey := ih b _ fy ly y hy
              simp only [Datum.binary, Binary.shape, Binary.at] at eq
              obtain ⟨s, _, rfl⟩ := Option.map_eq_some_iff.mp eq.symm
              have low : e.eval p < size s := inside
              simp only [Formula.eval, Formula.evalAt] at ex ey ⊢
              rw [ex, ey, tabulate_read _ _ _ low]
              exact congr (congrArg op.apply (repeated_sound x s e p low))
                (repeated_sound y s e p low)
            · contradiction
          · contradiction
        · rename_i to a node
          have eq := step r _ node
          rw [value] at eq
          obtain ⟨x, hx, eq⟩ := Option.bind_eq_some_iff.mp eq.symm
          split at h
          · rename_i fx lx
            simp only [Option.some.injEq] at h
            subst h
            rw [cast_elements to x d eq _ inside, ← ih a _ fx lx x hx]
            rfl
          · contradiction
        · rename_i op a _ node
          have eq := step r _ node
          rw [value] at eq
          obtain ⟨x, hx, eq⟩ := Option.bind_eq_some_iff.mp eq.symm
          simp only [typed, hx, Option.map_some, Option.bind_some] at h
          split at h
          · rename_i e' index
            rw [ih a e' f h x hx]
            exact unary_index op x d eq e e' index p inside
          · contradiction
        · contradiction
    · contradiction

-- Element e of the row k of a matrix is inside if the row is.
theorem row_below (n width k e : Nat) (low : e < width) :
    k * width + e < n * width ↔ k < n := by
  constructor
  · intro h
    apply Nat.lt_of_not_le
    intro le
    have := Nat.mul_le_mul_right width le
    omega
  · intro h
    have := Nat.mul_le_mul_right width (Nat.succ_le_of_lt h)
    rw [Nat.succ_mul] at this
    omega

private theorem pair_formula (n width k e : Nat) (low : e < width) (v : List α) :
    (Formula.pair n width).eval [v] ⟨k * width + e, 0⟩ =
      neighbours n (fun k => readZero v (k * width + e)) k := by
  have left : (if width ≤ 1 then Index.times .thread 2
      else .plus .thread (.times (.quotient .thread width) width)).eval ⟨k * width + e, 0⟩ =
        2 * k * width + e := by
    split
    · have one : width = 1 := by omega
      have none_ : e = 0 := by omega
      subst one none_
      simp only [Index.eval]
      omega
    · have : (k * width + e) / width = k := by
        rw [Nat.mul_comm, Nat.mul_add_div (by omega), Nat.div_eq_of_lt low, Nat.add_zero]
      simp only [Index.eval, this, Nat.mul_assoc]
      omega
  have right : 2 * k * width + e + width = (2 * k + 1) * width + e := by
    rw [Nat.add_mul, Nat.one_mul]; omega
  simp only [Formula.eval, Formula.pair, Formula.evalAt, Index.eval, left, right,
    row_below _ _ _ _ low, neighbours]
  rfl

private theorem ofFn_elements (n : Nat) (f : Nat → α) (v : List α) (len : v.length = n)
    (h : ∀ i, i < n → f i = readZero v i) : List.ofFn (fun i : Fin n => f i.val) = v := by
  apply List.ext_getElem
  · simp [len]
  · intro i _ hi
    simp only [List.getElem_ofFn]
    rw [h i (by omega)]
    simp [readZero, hi]

theorem represents_length (shapes : List (Option Shape))
    (typed : ∀ r : Nat, shapes[r]?.join = vals[r]?.join.map Datum.shape)
    (c : Content) (v : List α) (h : Represents vals c v) : live shapes (some c) = some v.length := by
  cases c with
  | node r =>
    obtain ⟨d, hd, rfl⟩ := h
    simp [live, typed, hd, d.sized]
  | pass r n =>
    obtain ⟨d, hd, len, _⟩ := h
    simp [live, typed, hd, len]

-- The terms in a slot give the elements of the sum.
private theorem terms_sound (args : List (Datum α)) (shapes : List (Option Shape))
    (step : ∀ (r : Nat) (n : Node), g.nodes[r]? = some n → vals[r]?.join = n.value args vals)
    (typed : ∀ r : Nat, shapes[r]?.join = vals[r]?.join.map Datum.shape)
    (r : Nat) (d : Datum α) (value : vals[r]?.join = some d) (c : Content) (n : Nat)
    (h : termsFor g shapes r c = some n) (v : List α) (rep : Represents vals c v) :
    ∀ e < size d.shape,
      total n (fun k => readZero v (k * size d.shape + e)) = readZero d.elements e := by
  intro e low
  cases c with
  | pass r' n' =>
    simp only [termsFor] at h
    split at h
    · rename_i same
      subst same
      cases h
      obtain ⟨d', hd, _, sums⟩ := rep
      rw [value] at hd
      cases hd
      exact sums e low
    · contradiction
  | node a =>
    obtain ⟨x, hx, rfl⟩ := rep
    simp only [termsFor] at h
    split at h
    · rename_i a' s node hs
      split at h
      · rename_i same
        subst same
        cases h
        have := step r _ node
        rw [value, Node.value, hx] at this
        rw [typed, hx] at hs
        cases hs
        simp only [Option.bind_some, Datum.unary, Unary.shape] at this
        split at this
        · cases this
          have low : e < size [] := low
          have : e = 0 := Nat.lt_one_iff.mp low
          subst this
          rw [tabulate_read _ _ _ low]
          simp [tabulate, size, Unary.at]
        · contradiction
      · contradiction
    · rename_i a' n' rest node hs
      split at h
      · rename_i same
        subst same
        cases h
        have := step r _ node
        rw [value, Node.value, hx] at this
        rw [typed, hx] at hs
        have shape : x.shape = n :: rest := Option.some.inj hs
        simp only [Option.bind_some, Datum.unary, Unary.shape, shape] at this
        simp only [List.length_cons, Nat.zero_lt_succ, if_true, Option.map_some,
          Option.some.injEq, List.eraseIdx_cons_zero] at this
        subst this
        have low : e < size rest := low
        rw [tabulate_read _ _ _ low]
        simp [tabulate, Unary.at, shape, Datum.at, position, position_coordinates _ _ low]
      · contradiction
    · contradiction

-- Every node has the type that follows from those of its operands.
def Precise (types : List (Option Precision)) : Prop :=
  ∀ (r : Nat) (n : Node), g.nodes[r]? = some n →
    ∃ p, types[r]?.join = some p ∧ n.precision g.element types = some p

theorem Graph.precise (ordered : g.ordered = true) (all : g.precisions.all Option.isSome = true) :
    Precise g g.precisions := by
  intro r n at_
  have inside : r < g.precisions.length := by
    have := (List.getElem?_eq_some_iff.mp at_).1
    simpa [Graph.precisions, scan_length] using this
  obtain ⟨p, hp⟩ := Option.isSome_iff_exists.mp (List.all_eq_true.mp all _ (List.getElem_mem inside))
  have type : g.precisions[r]?.join = some p := by rw [List.getElem?_eq_getElem inside, hp]; rfl
  exact ⟨p, type, by rw [← g.precision_step ordered n r at_, type]⟩

theorem widen_eval (fetch : Nat → Nat → α) (p : Point) (type : Precision) (f : Formula) :
    (type.widen f).evalAt fetch p = f.evalAt fetch p := by cases type <;> rfl

-- What a checked stage writes is what the checker says that its slot holds.
theorem stage_sound (typeof : Element.of α = g.element) (args : List (Datum α))
    (shapes : List (Option Shape)) (types : List (Option Precision))
    (step : ∀ (r : Nat) (n : Node), g.nodes[r]? = some n → vals[r]?.join = n.value args vals)
    (typed : ∀ r : Nat, shapes[r]?.join = vals[r]?.join.map Datum.shape)
    (precise : Precise g types) (env : Slots) (t : Step) (stage : Stage) (c : Content)
    (h : checkStep g shapes types env t = some (stage, c)) (vs : List (List α))
    (sources : ∀ (k : Nat) (c : Content), (heldBy env t)[k]? = some (some c) →
      ∃ v, vs[k]? = some v ∧ Represents vals c v)
    (count : vs.length = t.srcs.length) :
    Represents vals c (stage.output vs) := by
  obtain ⟨_, result, _, same, _, _, _, out_⟩ := checkStep_parts g shapes types env t stage c h
  obtain ⟨t, f, limits, _, out⟩ := stage
  subst same
  replace out_ : out = Content.precision types (some c) := out_
  unfold checkKind at result
  split at result
  · rename_i map
    have terms : t.terms = none := by
      have map : t.kind = .map := map
      simp [Step.terms, map]
    simp only [Stage.output, Stage.value, Stage.exact, terms]
    simp only [checkMap] at result
    split at result
    · rename_i shape f' hs hf
      split at result
      · rename_i ok
        simp only [Option.some.injEq, Prod.mk.injEq] at result
        obtain ⟨rfl, rfl⟩ := result
        rw [typed] at hs
        obtain ⟨d, hd, rfl⟩ := Option.map_eq_some_iff.mp hs
        refine ⟨d, hd, ?_⟩
        apply ofFn_elements _ (fun i => Formula.eval vs ⟨i, 0⟩ _)
        · rw [d.sized, ok.1]
        · intro i hi
          exact lower_sound g vals args shapes step typed _ vs sources _ ⟨i, 0⟩
            ⟨hi, by simp [Step.limit, terms]⟩ _ _ _ _ hf d hd
      · contradiction
    · contradiction
  · rename_i pass
    have terms : t.terms = none := by
      have pass : t.kind = .reduce := pass
      simp [Step.terms, pass]
    simp only [Stage.output, Stage.value, Stage.exact, terms]
    simp only [checkReduce] at result
    split at result
    · rename_i shape c'' hs held
      split at result
      · rename_i ok
        obtain ⟨len, _, guard⟩ := ok
        rw [typed] at hs
        obtain ⟨d, hd, rfl⟩ := Option.map_eq_some_iff.mp hs
        obtain ⟨v, hv, rep⟩ := sources 0 c'' (by rw [held]; rfl)
        have single : vs = [v] := by
          have one : t.srcs.length = 1 := by
            have := congrArg List.length held
            simpa [heldBy] using this
          obtain ⟨w, rfl⟩ := List.length_eq_one_iff.mp (count.trans one)
          simpa using hv
        have source := terms_sound g vals args shapes step typed t.node d hd c'' _ len v rep
        have value : ∀ k e, e < size d.shape →
            (Formula.pair t.count (size d.shape)).evalAt (fetchFrom vs) ⟨k * size d.shape + e, 0⟩ =
              neighbours t.count (fun k => readZero v (k * size d.shape + e)) k := by
          intro k e low
          rw [single]
          exact pair_formula _ _ _ _ low v
        split at result
        · rename_i small
          simp only [Option.some.injEq, Prod.mk.injEq] at result
          obtain ⟨rfl, rfl⟩ := result
          have one : t.guard = size d.shape := by
            rw [guard, show half t.count = 1 from by unfold half; omega, Nat.one_mul]
          refine ⟨d, hd, ?_⟩
          apply ofFn_elements _ (fun i => ((Formula.pair t.count (size d.shape)).binary .add
            (.constant 0)).evalAt (fetchFrom vs) ⟨i, 0⟩)
          · rw [d.sized, one]
          · intro i hi
            have low : i < size d.shape := one ▸ hi
            have := value 0 i low
            rw [Nat.zero_mul, Nat.zero_add] at this
            rw [← source i low, total, if_pos small, Formula.evalAt, this]
            rfl
        · rename_i large
          simp only [Option.some.injEq, Prod.mk.injEq] at result
          obtain ⟨rfl, rfl⟩ := result
          refine ⟨d, hd, by rw [List.length_ofFn, guard], fun e low => ?_⟩
          rw [← source e low, total.eq_1 t.count, if_neg large]
          apply total_congr
          intro k hk
          have inside : k * size d.shape + e < t.guard := by
            rw [guard]; exact (row_below _ _ _ _ low).mpr hk
          simp only [readZero, List.getElem?_ofFn, dif_pos inside, Option.getD_some]
          exact value k e low
      · contradiction
    · contradiction
  · rename_i folds
    have terms : t.terms = some t.count := by
      have folds : t.kind = .fold := folds
      simp [Step.terms, folds]
    simp only [Stage.output, Stage.value, Stage.exact, terms]
    simp only [checkFold] at result
    split at result
    · rename_i axis a node
      split at result
      · rename_i s hs
        split at result
        · rename_i f' hf
          split at result
          · rename_i ok
            simp only [Option.some.injEq, Prod.mk.injEq] at result
            obtain ⟨rfl, rfl⟩ := result
            rw [typed] at hs
            obtain ⟨x, hx, rfl⟩ := Option.map_eq_some_iff.mp hs
            have value : vals[t.node]?.join = some (tabulate (x.shape.eraseIdx axis) fun cs =>
                fold (x.shape.getD axis 0) fun k => x.at (cs.insertIdx axis k)) := by
              rw [step _ _ node, Node.value, hx]
              simp [Datum.unary, Unary.shape, ok.2.1, Unary.at, total_fold (typeof.trans ok.1)]
            refine ⟨_, value, ?_⟩
            have same : ∀ y : α, Arith.add.apply y zero = y := fun y =>
              (Arithmetic.zeros (typeof.trans ok.1) y).1
            have full : out = .full := by
              obtain ⟨p, type, sum⟩ := precise _ _ node
              obtain ⟨q, _, sum⟩ := Option.bind_eq_some_iff.mp sum
              simp only [Unary.precision] at sum
              split at sum
              · rw [out_, Content.precision, type]; exact (Option.some.inj sum).symm
              · cases sum
            simp only [same, full, Precision.round]
            apply ofFn_elements _ (fun i => fold t.count fun k => Formula.eval vs ⟨i, k⟩ _)
            · rw [Datum.sized, ok.2.2.1]; rfl
            · intro i hi
              have low : i < size (x.shape.eraseIdx axis) := ok.2.2.1 ▸ hi
              rw [tabulate_read _ _ _ low, ok.2.2.2]
              apply fold_congr
              intro k hk
              rw [lower_sound g vals args shapes step typed _ vs sources _ ⟨i, k⟩
                ⟨hi, by simpa [Step.limit, terms, ok.2.2.2] using hk⟩ _ _ _ _ hf x hx]
              exact along_sound x axis ok.2.1 .thread .term ⟨i, k⟩ low
          · contradiction
        · contradiction
      · contradiction
    · rename_i type a b node
      split at result
      · rename_i m k k' n ha hb
        split at result
        · rename_i fx fy lx ly
          split at result
          · rename_i ok
            simp only [Option.some.injEq, Prod.mk.injEq] at result
            obtain ⟨rfl, rfl⟩ := result
            obtain ⟨f32, rfl, guard, terms_⟩ := ok
            rw [typed] at ha hb
            obtain ⟨x, hx, sx⟩ := Option.map_eq_some_iff.mp ha
            obtain ⟨y, hy, sy⟩ := Option.map_eq_some_iff.mp hb
            have value : vals[t.node]?.join =
                some (tabulate [m, n] fun cs => (Binary.matmul type).at x y cs) := by
              rw [step _ _ node, Node.value, hx, hy]
              simp [Datum.binary, Binary.shape, sx, sy, typeof, f32]
            have rounds : out = type := by
              obtain ⟨p, sort, product⟩ := precise _ _ node
              simp only [Node.precision] at product
              split at product
              · simp only [Binary.precision] at product
                split at product
                · rw [out_, Content.precision, sort]; exact (Option.some.inj product).symm
                · cases product
              · cases product
            refine ⟨_, value, ?_⟩
            rw [rounds]
            apply ofFn_elements _ (fun i => type.round (Arith.add.apply (fold t.count fun k =>
              (Formula.binary .mul (type.widen fx) (type.widen fy)).evalAt (fetchFrom vs) ⟨i, k⟩) zero))
            · rw [Datum.sized, guard]; rfl
            · intro i hi
              have low : i < size [m, n] := guard ▸ hi
              rw [tabulate_read _ _ _ low, Binary.at, sy, terms_]
              refine congrArg (fun total => type.round (Arith.add.apply total zero)) (fold_congr _ _ _ fun k' hk => ?_)
              have active : Point.Below ⟨i, k'⟩ t.limit :=
                ⟨hi, by simpa [Step.limit, terms, terms_] using hk⟩
              have ex := lower_sound g vals args shapes step typed _ vs sources _ _ active _ _ _ _ lx x hx
              have ey := lower_sound g vals args shapes step typed _ vs sources _ _ active _ _ _ _ ly y hy
              rw [left_sound x m k n sx .thread ⟨i, k'⟩ low] at ex
              rw [right_sound y m k n sy .thread ⟨i, k'⟩ low] at ey
              simp only [Formula.evalAt, widen_eval]
              exact congr (congrArg Arith.mul.apply ex) ey
          · contradiction
        · contradiction
      · contradiction
    · contradiction

  · rename_i arranges
    have terms : t.terms = none := by
      have arranges : t.kind = .arrange := arranges
      simp [Step.terms, arranges]
    simp only [Stage.output, Stage.value, Stage.exact, terms]
    simp only [checkArrange] at result
    split at result
    · rename_i axis a node
      split at result
      · rename_i s hs
        split at result
        · rename_i f' hf
          split at result
          · rename_i ok
            simp only [Option.some.injEq, Prod.mk.injEq] at result
            obtain ⟨rfl, rfl⟩ := result
            obtain ⟨inside, count_, guard⟩ := ok
            rw [typed] at hs
            obtain ⟨x, hx, rfl⟩ := Option.map_eq_some_iff.mp hs
            have value : vals[t.node]?.join = some (tabulate (x.shape.eraseIdx axis) fun cs =>
                total (x.shape.getD axis 0) fun k => x.at (cs.insertIdx axis k)) := by
              rw [step _ _ node, Node.value, hx]
              simp [Datum.unary, Unary.shape, inside, Unary.at]
            refine ⟨_, value, by rw [List.length_ofFn, guard]; rfl, fun e low => ?_⟩
            have low : e < size (x.shape.eraseIdx axis) := low
            rw [tabulate_read _ _ _ low, ← count_]
            apply total_congr
            intro k hk
            have active : k * size (x.shape.eraseIdx axis) + e < t.guard := by
              rw [guard]; exact (row_below _ _ _ _ low).mpr hk
            have := lower_sound g vals args shapes step typed _ vs sources _ ⟨_, 0⟩
              ⟨active, by simp [Step.limit, terms]⟩ _ _ _ _ hf x hx
            rw [arranged_sound x axis inside k e 0 low] at this
            simp only [readZero, tabulate, List.getElem?_ofFn, dif_pos active, Option.getD_some]
            exact this
          · contradiction
        · contradiction
      · contradiction
    · contradiction

-- Every valid slot holds what the checker recorded, and no slot is invalid
-- unless a stage failed.
def Agrees (env : Slots) (mem : Memory α) (ok : Bool) : Prop :=
  ∀ slot e, env slot = some e →
    (∀ v, mem slot = some v → Represents vals e.content v) ∧
    (ok = true → (mem slot).isSome = true)

theorem steps_sound (typeof : Element.of α = g.element) (args : List (Datum α)) (shapes : List (Option Shape))
    (types : List (Option Precision))
    (step : ∀ (r : Nat) (n : Node), g.nodes[r]? = some n → vals[r]?.join = n.value args vals)
    (typed : ∀ r : Nat, shapes[r]?.join = vals[r]?.join.map Datum.shape) (precise : Precise g types)
    (success : Nat → Bool) (ts : List Step) (env env' : Slots) (stages : List Stage)
    (version : Nat) (mem : Memory α) (ok : Bool)
    (h : checkSteps g shapes types env version ts = some (env', stages))
    (inv : Agrees vals env mem ok) :
    Agrees vals env' (execute success stages version mem)
      (ok && succeeds success stages version) := by
  induction ts generalizing env stages version mem ok with
  | nil =>
    simp only [checkSteps, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    simpa [execute, succeeds] using inv
  | cons t ts ih =>
    simp only [checkSteps] at h
    split at h
    · rename_i stage c checked
      simp only [Option.map_eq_some_iff, Prod.mk.injEq, Prod.exists] at h
      obtain ⟨env'', rest, tail, rfl, rfl⟩ := h
      rw [execute, succeeds, ← Bool.and_assoc]
      apply ih _ _ _ _ _ tail
      obtain ⟨placed, _, _, same, _⟩ := checkStep_parts g shapes types env t stage c checked
      intro slot e he
      simp only [Slots.set] at he
      simp only [Memory.set, same]
      split at he
      · rename_i eq
        subst eq
        simp only [Option.some.injEq] at he
        subst he
        simp only [if_true]
        constructor
        · intro v hv
          split at hv
          · obtain ⟨vs, hvs, rfl⟩ := Option.map_eq_some_iff.mp hv
            have got := collect_get _ _ hvs
            rw [same] at got
            have lengths : vs.length = t.srcs.length := by
              simpa using (congrArg List.length got).symm
            apply stage_sound g vals typeof args shapes types step typed precise env t stage c checked vs _ lengths
            intro k c' hk
            simp only [heldBy, List.getElem?_map, Option.map_eq_some_iff] at hk
            obtain ⟨s, hs, e', he', rfl⟩ := hk
            have value : mem s.1 = vs[k]? := by
              have := congrArg (·[k]?) got
              simp only [List.getElem?_map, hs, Option.map_some] at this
              cases e : vs[k]? <;> simp_all
            have hk : k < vs.length := by
              rw [lengths]; exact (List.getElem?_eq_some_iff.mp hs).1
            refine ⟨vs[k], List.getElem?_eq_getElem hk, ?_⟩
            exact (inv s.1 e' he').1 _ (by rw [value, List.getElem?_eq_getElem hk])
          · contradiction
        · intro good
          simp only [Bool.and_eq_true] at good
          rw [if_pos good.2, Option.isSome_map]
          apply collect_total
          intro x hx
          rw [same] at hx
          obtain ⟨s, hs, rfl⟩ := List.mem_map.mp hx
          have version := placed.2.2.2.2.1 s hs
          obtain ⟨e', he', _⟩ := Option.map_eq_some_iff.mp version
          exact (inv s.1 e' he').2 good.1
      · rename_i ne
        rw [if_neg ne]
        exact ⟨(inv slot e he).1, fun good => (inv slot e he).2 (Bool.and_eq_true_iff.mp good).1⟩
    · contradiction

end Soundness

-- Initially only the slots of the inputs matter.
def Loaded (g : Graph) (args : List (Datum α)) (mem : Memory α) : Prop :=
  ∀ i, i < g.inputs.length → mem i = args[i]?.map Datum.elements

private theorem initial_agrees (g : Graph) (args : List (Datum α)) (mem : Memory α)
    (ordered : g.ordered = true) (accepts : g.Accepts args) (loaded : Loaded g args mem) :
    Agrees (g.values args) (initial g) mem true := by
  intro slot e he
  unfold initial at he
  split at he
  · rename_i inside
    obtain ⟨r, hr, rfl⟩ := Option.map_eq_some_iff.mp he
    obtain ⟨hk, eq, _⟩ := List.findIdx?_eq_some_iff_getElem.mp hr
    have node : g.nodes[r]? = some (.input slot) := by
      rw [List.getElem?_eq_getElem hk]; simpa using eq
    have count : slot < args.length := by
      have := congrArg List.length accepts.1
      simp only [List.length_map] at this
      omega
    have value : (g.values args)[r]?.join = some args[slot] := by
      rw [g.value_step args ordered _ r node, Node.value, List.getElem?_eq_getElem count]
    rw [loaded slot inside, List.getElem?_eq_getElem count]
    refine ⟨fun v hv => ⟨args[slot], value, ?_⟩, fun _ => rfl⟩
    simpa using hv.symm
  · contradiction

-- After the last stage each slot of a result holds its value, which has the right shape.
theorem results_hold (g : Graph) (args : List (Datum α)) (accepts : g.Accepts args) (env : Slots)
    (results : List (Nat × Shape))
    (final : results.map (fun (slot, shape) => ((env slot).map Entry.content, some shape)) =
      g.roots.map fun r => (some (.node r), g.shapes[r]?.join)) :
    ∃ ds, g.eval args = some ds ∧ ds.map Datum.shape = results.map Prod.snd ∧
      All (fun (x : Nat × Shape) (d : Datum α) => d.shape = x.2 ∧ ∃ e r, r ∈ g.roots ∧ env x.1 = some e ∧
        e.content = .node r ∧ (g.values args)[r]?.join = some d) results ds := by
  unfold Graph.eval
  generalize g.roots = roots at final
  induction results generalizing roots with
  | nil =>
    obtain rfl : roots = [] := by simpa using final.symm
    exact ⟨[], rfl, rfl, .nil⟩
  | cons x results ih =>
    cases roots with
    | nil => simp at final
    | cons r roots =>
      simp only [List.map_cons, List.cons.injEq, Prod.mk.injEq] at final
      obtain ⟨⟨held, shape⟩, rest⟩ := final
      obtain ⟨ds, value, shapes, all⟩ := ih roots rest
      obtain ⟨e, he, content⟩ := Option.map_eq_some_iff.mp held
      rw [g.shapes_sound args accepts] at shape
      obtain ⟨d, hd, hs⟩ := Option.map_eq_some_iff.mp shape.symm
      exact ⟨d :: ds, by rw [List.mapM_cons, hd, value]; rfl, by rw [List.map_cons, hs, shapes]; rfl,
        .cons ⟨hs, e, r, List.mem_cons_self, he, content, hd⟩ (all.mono fun _ _ ⟨hs, e, r, mem, rest⟩ =>
          ⟨hs, e, r, List.mem_cons_of_mem _ mem, rest⟩)⟩

-- For any contents of the other slots and any failures: results that can be
-- read are the meaning of the graph, and without failures there are some. The
-- caller also gets the right shapes.
theorem plan_sound (g : Graph) (p : Plan) (stages : List Stage) (h : compile g p = some stages)
    (args : List (Datum α)) (accepts : g.Accepts args) (mem : Memory α) (loaded : Loaded g args mem)
    (success : Nat → Bool) :
    let results := p.results.mapM fun x => execute success stages 1 mem x.1
    ∃ ds, g.eval args = some ds ∧ ds.map Datum.shape = p.results.map Prod.snd ∧
      (∀ vs, results = some vs → vs = ds.map Datum.elements) ∧
      (succeeds success stages 1 = true → results = some (ds.map Datum.elements)) := by
  unfold compile at h
  dsimp only at h
  split at h
  · rename_i well
    have ordered := well.1
    split at h
    · rename_i env' stages' steps
      split at h
      · rename_i final
        simp only [Option.some.injEq] at h
        subst h
        have inv := steps_sound g (g.values args) accepts.2 args g.shapes g.precisions
          (fun r n hn => g.value_step args ordered n r hn) (g.shapes_sound args accepts)
          (g.precise ordered well.2.1) success p.steps _ _ _ 1 mem true steps
          (initial_agrees g args mem ordered accepts loaded)
        obtain ⟨ds, value, shapes, all⟩ := results_hold g args accepts env' p.results final
        have rep : ∀ (x : Nat × Shape) (d : Datum α) (v : List α), (d.shape = x.2 ∧ ∃ e r, r ∈ g.roots ∧ env' x.1 = some e ∧
            e.content = .node r ∧ (g.values args)[r]?.join = some d) →
            execute success stages' 1 mem x.1 = some v → v = d.elements := by
          intro x d v holds hv
          obtain ⟨_, e, r, _, he, content, hd⟩ := holds
          have := (inv x.1 e he).1 v hv
          rw [content] at this
          obtain ⟨d', hd', rfl⟩ := this
          rw [hd] at hd'
          cases hd'
          rfl
        refine ⟨ds, value, shapes, fun vs run => all.mapM_unique rep run, fun good => all.mapM fun x d holds => ?_⟩
        have he := holds
        obtain ⟨_, e, r, _, he, _⟩ := he
        have some_ := (inv x.1 e he).2 (by simpa using good)
        obtain ⟨v, hv⟩ := Option.isSome_iff_exists.mp some_
        rw [hv, rep x d v holds hv]
      · contradiction
    · contradiction
  · contradiction

-- Any two accepted plans of a graph agree, whatever they fuse or share,
-- wherever their stages run and whichever slots they use.
theorem plans_agree (g : Graph) (p q : Plan) (ps qs : List Stage)
    (hp : compile g p = some ps) (hq : compile g q = some qs)
    (args : List (Datum α)) (accepts : g.Accepts args) (mem mem' : Memory α)
    (loaded : Loaded g args mem) (loaded' : Loaded g args mem') :
    p.results.mapM (fun x => execute (fun _ => true) ps 1 mem x.1) =
      q.results.mapM (fun x => execute (fun _ => true) qs 1 mem' x.1) := by
  have all : ∀ (ss : List Stage) v, succeeds (fun _ => true) ss v = true := by
    intro ss
    induction ss with
    | nil => intro; rfl
    | cons s ss ih => intro v; simp [succeeds, ih]
  obtain ⟨d, hd, _, _, a⟩ := plan_sound g p ps hp args accepts mem loaded (fun _ => true)
  obtain ⟨d', hd', _, _, b⟩ := plan_sound g q qs hq args accepts mem' loaded' (fun _ => true)
  rw [hd] at hd'
  cases hd'
  rw [a (all _ _), b (all _ _)]

end Scone
