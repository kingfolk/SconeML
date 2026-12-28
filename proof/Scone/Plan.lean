import Scone.Index

/- Plans. A slot holds the live prefix of a value, whatever the capacity of
its buffer. The checker follows which node of the graph each slot holds.
Fusion, splitting, sharing, slot reuse and placement need no rules of their
own: a plan is right if the last slot holds the root. -/
namespace Scone
variable {α : Type} [Arithmetic α]

/-! ## Adjacent-pair reduction -/

def pairs : List α → List α
  | [] => []
  | [x] => [x]
  | x :: y :: xs => Arith.add.apply x y :: pairs xs

theorem pairs_sum (i32 : Element.of α = .i32) (xs : List α) : sum (pairs xs) = sum xs := by
  induction xs using pairs.induct with
  | case1 => rfl
  | case2 => rfl
  | case3 x y xs ih => simp only [pairs, sum, ih, Arith.apply, Arithmetic.assoc i32]

theorem pairs_length (xs : List α) : (pairs xs).length = (xs.length + 1) / 2 := by
  induction xs using pairs.induct with
  | case1 => simp [pairs]
  | case2 => simp [pairs]
  | case3 x y xs ih => simp [pairs, ih]; omega

-- The pass over an empty input emits a single identity.
def halve (xs : List α) : List α := if xs.isEmpty then [zero] else pairs xs
def half (n : Nat) : Nat := max 1 ((n+1)/2)

theorem halve_sum (i32 : Element.of α = .i32) (xs : List α) : sum (halve xs) = sum xs := by
  cases xs with
  | nil => exact (Arithmetic.zeros i32 zero).1
  | cons x xs => simpa [halve] using pairs_sum i32 (x :: xs)

theorem halve_length (xs : List α) : (halve xs).length = half xs.length := by
  cases xs with
  | nil => simp [halve, half]
  | cons x xs => simp [halve, pairs_length, half]; omega

theorem pair_read (i32 : Element.of α = .i32) (xs : List α) (i : Nat) :
    readZero (pairs xs) i = Arith.add.apply (readZero xs (2*i)) (readZero xs (2*i+1)) := by
  have add_zero : ∀ x : α, x = Arith.add.apply x zero := fun x => (Arithmetic.zeros i32 x).1.symm
  induction xs using pairs.induct generalizing i with
  | case1 => simpa [pairs, readZero] using add_zero zero
  | case2 x =>
    cases i with
    | zero => simpa [readZero, pairs] using add_zero x
    | succ i =>
      have h : 2 * (i+1) = i * 2 + 2 := by omega
      simpa [readZero, pairs, h, Nat.add_assoc] using add_zero zero
  | case3 x y xs ih =>
    cases i with
    | zero => simp [pairs, readZero]
    | succ i =>
      have h : 2 * (i+1) = 2*i + 2 := by omega
      have k : 2 * (i+1)+1 = (2*i+1)+2 := by omega
      rw [k, h, pairs]
      simpa [readZero] using ih i

theorem halve_read (i32 : Element.of α = .i32) (xs : List α) (i : Nat) :
    readZero (halve xs) i = Arith.add.apply (readZero xs (2*i)) (readZero xs (2*i+1)) := by
  cases xs with
  | nil =>
    have none_ : Arith.add.apply (zero : α) zero = zero := (Arithmetic.zeros i32 zero).1
    cases i <;> simp [readZero, halve, none_]
  | cons x xs => simpa [halve] using pair_read i32 (x::xs) i

def halves : Nat → List α → List α
  | 0, xs => xs
  | k+1, xs => halve (halves k xs)

theorem halves_sum (i32 : Element.of α = .i32) (k : Nat) (xs : List α) :
    sum (halves k xs) = sum xs := by
  induction k with
  | zero => rfl
  | succ k ih => rw [halves, halve_sum i32, ih]

theorem halves_single (i32 : Element.of α = .i32) (k : Nat) (xs : List α)
    (h : (halves k xs).length = 1) : halves k xs = [sum xs] := by
  obtain ⟨x, e⟩ := List.length_eq_one_iff.mp h
  rw [← halves_sum i32 k xs, e]
  exact congrArg (· :: []) (Arithmetic.zeros i32 x).1.symm

/-! ## Lowered expressions -/

-- The value of one output element. A load names a source of its stage. A
-- padded load reads the first source, and tests its index against the live
-- prefix, never against the capacity of a reused buffer.
inductive Formula where
  | load (source : Nat) (at_ : Index)
  | constant (bits : Word)
  | binary (op : Arith) (x y : Formula)
  | padded (at_ : Index) (limit : Nat)

def Formula.evalAt (fetch : Nat → Nat → α) (p : Point) : Formula → α
  | .load k e => fetch k (e.eval p)
  | .constant v => Arithmetic.word v
  | .binary op x y => op.apply (evalAt fetch p x) (evalAt fetch p y)
  | .padded e n => if e.eval p < n then fetch 0 (e.eval p) else zero

def fetchFrom (vs : List (List α)) (k j : Nat) : α := readZero (vs[k]?.getD []) j

def Formula.eval (vs : List (List α)) : Point → Formula → α := Formula.evalAt (fetchFrom vs)

def Formula.pair (n : Nat) : Formula :=
  let left := .times .thread 2
  .binary .add (.padded left n) (.padded (.plus left (.number 1)) n)

-- All indices are 32-bit words, for the points below the limit.
def Formula.fits (limit : Point) : Formula → Bool
  | .load _ e => e.fits limit
  | .constant _ => true
  | .binary _ x y => x.fits limit && y.fits limit
  | .padded e n => e.fits limit && decide (n < 2^32)

-- Only the terms of a sum have a position.
def Formula.counts : Formula → Bool
  | .load _ e | .padded e _ => e.counts
  | .constant _ => false
  | .binary _ x y => x.counts || y.counts

/-! ## Stages and what the slots hold -/

inductive Kind where
  | map
  | reduce                  -- a pass, which adds pairs of neighbours
  | fold                    -- each thread adds the terms of its element, one by one
  deriving DecidableEq, Repr

-- One stage as the runtime executes it. Its version is its position in the
-- plan, counted from 1. Inputs have version 0.
structure Step where
  kind : Kind
  node : Nat                -- the node computed, or the sum this pass is for
  gpu : Bool
  dst : Nat
  count : Nat               -- length of the source of a pass, or number of terms
  guard : Nat               -- length of the output
  groups : Nat
  srcs : List (Nat × Nat)   -- slot, and the version that it must hold
  deriving Repr

def Step.terms (t : Step) : Option Nat := if t.kind = .fold then some t.count else none

def Step.limit (t : Step) : Point := ⟨t.guard, t.terms.getD 1⟩

inductive Content where
  | node (id : Nat)
  | pass (sum length : Nat) -- a prefix with the same sum as the operand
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
          | some (.unary op a) =>
            match shapes[a]?.join.bind fun sa => op.index sa s e with
            | some e => lower g shapes held limit fuel a e
            | none => none
          | _ => none
      else none

def live (shapes : List (Option Shape)) : Option Content → Option Nat
  | some (.node r) => shapes[r]?.join.map size
  | some (.pass _ n) => some n
  | none => none

-- A checked step with everything that was derived for it.
structure Stage where
  step : Step
  formula : Formula
  limits : List Nat         -- live length of each source

-- What makes every number of a stage a 32-bit word. A loop also counts up to
-- the number of terms, which it compares as a signed number.
def Step.Sized (t : Step) (f : Formula) : Prop :=
  f.fits t.limit = true ∧ t.terms.getD 0 < 2^31 ∧ (t.terms = none → f.counts = false)

instance (t : Step) (f : Formula) : Decidable (t.Sized f) := by
  unfold Step.Sized; infer_instance

def heldBy (env : Slots) (t : Step) : List (Option Content) :=
  t.srcs.map (fun s => (env s.1).map Entry.content)

def Step.Placed (t : Step) (inputs : Nat) (env : Slots) : Prop :=
  inputs ≤ t.dst ∧ t.dst < maxSlots ∧ t.srcs.length ≤ maxSources ∧
  (∀ s ∈ t.srcs, s.1 ≠ t.dst) ∧
  (∀ s ∈ t.srcs, (env s.1).map Entry.version = some s.2) ∧
  t.groups = (t.guard + width t.gpu - 1) / width t.gpu ∧
  t.groups * width t.gpu < 2^32

instance (t : Step) (inputs : Nat) (env : Slots) : Decidable (t.Placed inputs env) := by
  unfold Step.Placed; infer_instance

def checkMap (g : Graph) (shapes : List (Option Shape)) (held : List (Option Content))
    (t : Step) : Option (Formula × Content) :=
  match shapes[t.node]?.join, lower g shapes held t.limit (g.nodes.length + 1) t.node .thread with
  | some shape, some f =>
    if t.guard = size shape ∧ t.count = t.guard then some (f, .node t.node) else none
  | _, _ => none

-- The live length of the source of a pass for the sum s of node a.
def passLength (shapes : List (Option Shape)) (a s : Nat) : Content → Option Nat
  | .node r => if r = a then
      match shapes[r]?.join with
      | some shape => if shape = [] then none else some (size shape)
      | none => none
    else none
  | .pass s' n => if s' = s then some n else none

def checkReduce (g : Graph) (shapes : List (Option Shape)) (held : List (Option Content))
    (t : Step) : Option (Formula × Content) :=
  match g.nodes[t.node]?, held with
  | some (.unary .sum a), [some c] =>
    match passLength shapes a t.node c with
    | some n =>
      if g.element = .i32 ∧ t.count = n ∧ t.guard = half n then
        some (.pair n, if t.guard = 1 then .node t.node else .pass t.node t.guard)
      else none
    | none => none
  | _, _ => none

def checkFold (g : Graph) (shapes : List (Option Shape)) (held : List (Option Content))
    (t : Step) : Option (Formula × Content) :=
  match g.nodes[t.node]? with
  | some (.unary (.sumAxis axis) a) =>
    match shapes[a]?.join with
    | some s =>
      match lower g shapes held t.limit (g.nodes.length + 1) a (along s axis .thread) with
      | some f =>
        if g.element = .i32 ∧ axis < s.length ∧ t.guard = size (s.eraseIdx axis) ∧ t.count = s.getD axis 0 then
          some (f, .node t.node) else none
      | none => none
    | none => none
  | some (.binary .matmul a b) =>
    match shapes[a]?.join, shapes[b]?.join with
    | some [m, k], some [k', n] =>
      let fuel := g.nodes.length + 1
      match lower g shapes held t.limit fuel a (leftIndex m k n .thread),
          lower g shapes held t.limit fuel b (rightIndex m k n .thread) with
      | some x, some y =>
        if g.element = .f32 ∧ k = k' ∧ t.guard = size [m, n] ∧ t.count = k then
          some (.binary .mul x y, .node t.node) else none
      | _, _ => none
    | _, _ => none
  | _ => none

def checkKind (g : Graph) (shapes : List (Option Shape)) (held : List (Option Content))
    (t : Step) : Option (Formula × Content) :=
  match t.kind with
  | .map => checkMap g shapes held t
  | .reduce => checkReduce g shapes held t
  | .fold => checkFold g shapes held t

def checkStep (g : Graph) (shapes : List (Option Shape)) (env : Slots) (t : Step) :
    Option (Stage × Content) :=
  if t.Placed g.inputs.length env then
    match checkKind g shapes (heldBy env t) t with
    | some (f, c) =>
      if t.Sized f then
        some (⟨t, f, (heldBy env t).map (fun c => (live shapes c).getD 0)⟩, c)
      else none
    | none => none
  else none

theorem checkStep_parts (g : Graph) (shapes : List (Option Shape)) (env : Slots) (t : Step)
    (s : Stage) (c : Content) (h : checkStep g shapes env t = some (s, c)) :
    t.Placed g.inputs.length env ∧ checkKind g shapes (heldBy env t) t = some (s.formula, c) ∧
      t.Sized s.formula ∧ s.step = t ∧
      s.limits = (heldBy env t).map (fun c => (live shapes c).getD 0) := by
  unfold checkStep at h
  split at h
  · rename_i placed
    split at h
    · rename_i f c' result
      split at h
      · rename_i fits
        simp only [Option.some.injEq, Prod.mk.injEq] at h
        obtain ⟨rfl, rfl⟩ := h
        exact ⟨placed, result, fits, rfl, rfl⟩
      · contradiction
    · contradiction
  · contradiction

def Slots.set (env : Slots) (slot : Nat) (e : Entry) : Slots :=
  fun i => if i = slot then some e else env i

def checkSteps (g : Graph) (shapes : List (Option Shape)) :
    Slots → Nat → List Step → Option (Slots × List Stage)
  | env, _, [] => some (env, [])
  | env, version, t :: ts =>
    match checkStep g shapes env t with
    | some (stage, c) =>
      (checkSteps g shapes (env.set t.dst ⟨c, version⟩) (version+1) ts).map
        (fun (env, stages) => (env, stage :: stages))
    | none => none

-- Input i starts in slot i.
def initial (g : Graph) : Slots := fun i =>
  if i < g.inputs.length then
    (g.nodes.findIdx? (· == .input i)).map (fun r => ⟨.node r, 0⟩)
  else none

structure Plan where
  steps : List Step
  slot : Nat                -- where the result is read
  shape : Shape             -- and the shape that the caller gets

def compile (g : Graph) (p : Plan) : Option (List Stage) :=
  if g.ordered then
    match checkSteps g g.shapes (initial g) 1 p.steps with
    | some (env, stages) =>
      if (env p.slot).map Entry.content = some (.node g.root) ∧
          g.shapes[g.root]?.join = some p.shape then some stages else none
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

-- Every active thread stores the value of the lowered expression, or the sum of
-- its values. Adding zero to a sum changes only -0.
def Stage.value (s : Stage) (fetch : Nat → Nat → α) (i : Nat) : α :=
  match s.step.terms with
  | none => s.formula.evalAt fetch ⟨i, 0⟩
  | some n => Arith.add.apply (fold n fun k => s.formula.evalAt fetch ⟨i, k⟩) zero

def Stage.output (s : Stage) (vs : List (List α)) : List α :=
  List.ofFn (fun i : Fin s.step.guard => s.value (fetchFrom vs) i.val)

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
  | .pass s n => ∃ a x k, g.nodes[s]? = some (.unary .sum a) ∧ vals[a]?.join = some x ∧
      x.shape ≠ [] ∧ v = halves k x.elements ∧ v.length = n

-- The central lemma. Whatever is fused, the rebuilt expression computes the
-- element of its node that the index names.
theorem lower_sound (args : List (Datum α)) (shapes : List (Option Shape))
    (step : ∀ (r : Nat) (n : Node), g.nodes[r]? = some n → vals[r]?.join = n.value args vals)
    (typed : ∀ r : Nat, shapes[r]?.join = vals[r]?.join.map Datum.shape)
    (held : List (Option Content)) (vs : List (List α))
    (sources : ∀ (k : Nat) (c : Content), held[k]? = some (some c) → ∃ v, vs[k]? = some v ∧ Represents g vals c v)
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
        · rename_i op a node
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

private theorem pair_formula (i32 : Element.of α = .i32) (xs : List α) (i : Nat) :
    (Formula.pair xs.length).eval [xs] ⟨i, 0⟩ = readZero (halve xs) i := by
  have padded : ∀ j, (if j < xs.length then readZero xs j else zero) = readZero xs j := by
    intro j
    split
    · rfl
    · rename_i h
      simp [readZero, List.getElem?_eq_none (Nat.le_of_not_lt h)]
  rw [halve_read i32, ← padded (2*i), ← padded (2*i+1), Nat.mul_comm 2 i]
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
    (c : Content) (v : List α) (h : Represents g vals c v) : live shapes (some c) = some v.length := by
  cases c with
  | node r =>
    obtain ⟨d, hd, rfl⟩ := h
    simp [live, typed, hd, d.sized]
  | pass s n =>
    obtain ⟨_, _, _, _, _, _, _, len⟩ := h
    simp [live, len]

theorem fold_congr (n : Nat) (f g : Nat → α) (h : ∀ k < n, f k = g k) : fold n f = fold n g := by
  have : ∀ (ks : List Nat) (total : α), (∀ k ∈ ks, k < n) →
      ks.foldl (fun total k => Arith.add.apply total (f k)) total =
        ks.foldl (fun total k => Arith.add.apply total (g k)) total := by
    intro ks
    induction ks with
    | nil => intros; rfl
    | cons k ks ih =>
      intro total inside
      rw [List.foldl_cons, List.foldl_cons, h k (inside k (by simp))]
      exact ih _ fun k hk => inside k (by simp [hk])
  exact this _ _ fun k hk => List.mem_range.mp hk

-- What a checked stage writes is what the checker says that its slot holds.
theorem stage_sound (typeof : Element.of α = g.element) (args : List (Datum α))
    (shapes : List (Option Shape))
    (step : ∀ (r : Nat) (n : Node), g.nodes[r]? = some n → vals[r]?.join = n.value args vals)
    (typed : ∀ r : Nat, shapes[r]?.join = vals[r]?.join.map Datum.shape)
    (env : Slots) (t : Step) (stage : Stage) (c : Content)
    (h : checkStep g shapes env t = some (stage, c)) (vs : List (List α))
    (sources : ∀ (k : Nat) (c : Content), (heldBy env t)[k]? = some (some c) →
      ∃ v, vs[k]? = some v ∧ Represents g vals c v)
    (count : vs.length = t.srcs.length) :
    Represents g vals c (stage.output vs) := by
  obtain ⟨_, result, _, same, _⟩ := checkStep_parts g shapes env t stage c h
  obtain ⟨t, f, limits⟩ := stage
  subst same
  unfold checkKind at result
  split at result
  · rename_i map
    have terms : t.terms = none := by
      have map : t.kind = .map := map
      simp [Step.terms, map]
    simp only [Stage.output, Stage.value, terms]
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
    simp only [Stage.output, Stage.value, terms]
    simp only [checkReduce] at result
    split at result
    · rename_i a c'' node held
      split at result
      · rename_i n len
        split at result
        · rename_i ok
          simp only [Option.some.injEq, Prod.mk.injEq] at result
          obtain ⟨rfl, rfl⟩ := result
          obtain ⟨v, hv, rep⟩ := sources 0 c'' (by rw [held]; rfl)
          have one : t.srcs.length = 1 := by
            have := congrArg List.length held
            simpa [heldBy] using this
          have single : vs = [v] := by
            obtain ⟨w, rfl⟩ := List.length_eq_one_iff.mp (count.trans one)
            simpa using hv
          have i32 : Element.of α = .i32 := typeof.trans ok.1
          -- The source is the operand after some passes.
          have source : ∃ x k, vals[a]?.join = some x ∧ x.shape ≠ [] ∧
              v = halves k x.elements ∧ v.length = n := by
            cases c'' with
            | node r =>
              simp only [passLength] at len
              split at len
              · rename_i same
                subst same
                obtain ⟨d, hd, rfl⟩ := rep
                rw [typed, hd] at len
                simp only [Option.map_some] at len
                split at len
                · contradiction
                · rename_i axes
                  exact ⟨d, 0, hd, axes, rfl, d.sized.trans (Option.some.inj len)⟩
              · contradiction
            | pass s n' =>
              simp only [passLength] at len
              split at len
              · rename_i same
                subst same
                obtain ⟨a', x, k, node', hx, axes, hv', hn⟩ := rep
                rw [node] at node'
                cases node'
                simp only [Option.some.injEq] at len
                exact ⟨x, k, hx, axes, hv', hn.trans len⟩
              · contradiction
          obtain ⟨x, k, hx, axes, rfl, hn⟩ := source
          have out : List.ofFn (fun i : Fin t.guard =>
              (Formula.pair n).evalAt (fetchFrom vs) ⟨i.val, 0⟩) = halves (k+1) x.elements := by
            apply ofFn_elements _ (fun i => Formula.eval vs ⟨i, 0⟩ _)
            · rw [halves, halve_length, hn, ok.2.2]
            · intro i _
              rw [single, ← hn, pair_formula i32, halves]
          rw [out]
          have length : (halves (k+1) x.elements).length = t.guard := by
            rw [halves, halve_length, hn, ok.2.2]
          split
          · rename_i last
            refine ⟨tabulate [] fun _ => sum x.elements, ?_, ?_⟩
            · rw [step _ _ node, Node.value, hx]
              simp [Datum.unary, Unary.shape, i32, axes, Unary.at]
            · rw [halves_single i32 _ _ (length.trans last)]
              rfl
          · exact ⟨a, x, k+1, node, hx, axes, rfl, length⟩
        · contradiction
      · contradiction
    · contradiction
  · rename_i folds
    have terms : t.terms = some t.count := by
      have folds : t.kind = .fold := folds
      simp [Step.terms, folds]
    simp only [Stage.output, Stage.value, terms]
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
              simp [Datum.unary, Unary.shape, typeof, ok.1, ok.2.1, Unary.at]
            refine ⟨_, value, ?_⟩
            have same : ∀ y : α, Arith.add.apply y zero = y := fun y =>
              (Arithmetic.zeros (typeof.trans ok.1) y).1
            simp only [same]
            apply ofFn_elements _ (fun i => fold t.count fun k => Formula.eval vs ⟨i, k⟩ _)
            · rw [Datum.sized, ok.2.2.1]; rfl
            · intro i hi
              have low : i < size (x.shape.eraseIdx axis) := ok.2.2.1 ▸ hi
              rw [tabulate_read _ _ _ low, ok.2.2.2]
              apply fold_congr
              intro k hk
              rw [lower_sound g vals args shapes step typed _ vs sources _ ⟨i, k⟩
                ⟨hi, by simpa [Step.limit, terms, ok.2.2.2] using hk⟩ _ _ _ _ hf x hx]
              exact along_sound x axis ok.2.1 .thread ⟨i, k⟩ low
          · contradiction
        · contradiction
      · contradiction
    · rename_i a b node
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
                some (tabulate [m, n] fun cs => Binary.matmul.at x y cs) := by
              rw [step _ _ node, Node.value, hx, hy]
              simp [Datum.binary, Binary.shape, sx, sy, typeof, f32]
            refine ⟨_, value, ?_⟩
            apply ofFn_elements _ (fun i => Arith.add.apply (fold t.count fun k =>
              (Formula.binary .mul fx fy).evalAt (fetchFrom vs) ⟨i, k⟩) zero)
            · rw [Datum.sized, guard]; rfl
            · intro i hi
              have low : i < size [m, n] := guard ▸ hi
              rw [tabulate_read _ _ _ low, Binary.at, sy, terms_]
              refine congrArg (Arith.add.apply · zero) (fold_congr _ _ _ fun k' hk => ?_)
              have active : Point.Below ⟨i, k'⟩ t.limit :=
                ⟨hi, by simpa [Step.limit, terms, terms_] using hk⟩
              have ex := lower_sound g vals args shapes step typed _ vs sources _ _ active _ _ _ _ lx x hx
              have ey := lower_sound g vals args shapes step typed _ vs sources _ _ active _ _ _ _ ly y hy
              rw [left_sound x m k n sx .thread ⟨i, k'⟩ low] at ex
              rw [right_sound y m k n sy .thread ⟨i, k'⟩ low] at ey
              exact congr (congrArg Arith.mul.apply ex) ey
          · contradiction
        · contradiction
      · contradiction
    · contradiction

-- Every valid slot holds what the checker recorded, and no slot is invalid
-- unless a stage failed.
def Agrees (env : Slots) (mem : Memory α) (ok : Bool) : Prop :=
  ∀ slot e, env slot = some e →
    (∀ v, mem slot = some v → Represents g vals e.content v) ∧
    (ok = true → (mem slot).isSome = true)

theorem steps_sound (typeof : Element.of α = g.element) (args : List (Datum α)) (shapes : List (Option Shape))
    (step : ∀ (r : Nat) (n : Node), g.nodes[r]? = some n → vals[r]?.join = n.value args vals)
    (typed : ∀ r : Nat, shapes[r]?.join = vals[r]?.join.map Datum.shape)
    (success : Nat → Bool) (ts : List Step) (env env' : Slots) (stages : List Stage)
    (version : Nat) (mem : Memory α) (ok : Bool)
    (h : checkSteps g shapes env version ts = some (env', stages))
    (inv : Agrees g vals env mem ok) :
    Agrees g vals env' (execute success stages version mem)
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
      obtain ⟨placed, _, _, same, _⟩ := checkStep_parts g shapes env t stage c checked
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
            apply stage_sound g vals typeof args shapes step typed env t stage c checked vs _ lengths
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
    Agrees g (g.values args) (initial g) mem true := by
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

-- For any contents of the other slots and any failures: a result that can be
-- read is the meaning of the graph, and without failures there is one. The
-- caller also gets the right shape.
theorem plan_sound (g : Graph) (p : Plan) (stages : List Stage) (h : compile g p = some stages)
    (args : List (Datum α)) (accepts : g.Accepts args) (mem : Memory α) (loaded : Loaded g args mem)
    (success : Nat → Bool) :
    ∃ d, g.eval args = some d ∧ d.shape = p.shape ∧
      (∀ v, execute success stages 1 mem p.slot = some v → v = d.elements) ∧
      (succeeds success stages 1 = true →
        execute success stages 1 mem p.slot = some d.elements) := by
  unfold compile at h
  split at h
  · rename_i ordered
    split at h
    · rename_i env' stages' steps
      split at h
      · rename_i final
        simp only [Option.some.injEq] at h
        subst h
        have inv := steps_sound g (g.values args) accepts.2 args g.shapes
          (fun r n hn => g.value_step args ordered n r hn) (g.shapes_sound args accepts)
          success p.steps _ _ _ 1 mem true steps
          (initial_agrees g args mem ordered accepts loaded)
        obtain ⟨⟨content, _⟩, he, rfl⟩ := Option.map_eq_some_iff.mp final.1
        have shape := final.2
        rw [g.shapes_sound args accepts] at shape
        obtain ⟨d, hd, hs⟩ := Option.map_eq_some_iff.mp shape
        have rep : ∀ v, execute success stages' 1 mem p.slot = some v → v = d.elements := by
          intro v hv
          obtain ⟨d', hd', rfl⟩ := (inv p.slot _ he).1 v hv
          rw [hd] at hd'
          cases hd'
          rfl
        refine ⟨d, hd, hs, rep, fun good => ?_⟩
        have some_ := (inv p.slot _ he).2 (by simpa using good)
        obtain ⟨v, hv⟩ := Option.isSome_iff_exists.mp some_
        rw [hv, rep v hv]
      · contradiction
    · contradiction
  · contradiction

-- Any two accepted plans of a graph agree, whatever they fuse or share,
-- wherever their stages run and whichever slots they use.
theorem plans_agree (g : Graph) (p q : Plan) (ps qs : List Stage)
    (hp : compile g p = some ps) (hq : compile g q = some qs)
    (args : List (Datum α)) (accepts : g.Accepts args) (mem mem' : Memory α)
    (loaded : Loaded g args mem) (loaded' : Loaded g args mem') :
    execute (fun _ => true) ps 1 mem p.slot = execute (fun _ => true) qs 1 mem' q.slot := by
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
