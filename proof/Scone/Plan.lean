import Scone.Semantics

/- Plans. A slot holds the live prefix of a value, whatever the capacity of
its buffer. The checker follows which node of the graph each slot holds.
Fusion, splitting, sharing, slot reuse and placement need no rules of their
own: a plan is right if the last slot holds the root. -/
namespace Scone

/-! ## Adjacent-pair reduction -/

def pairs : Vec → Vec
  | [] => []
  | [x] => [x]
  | x :: y :: xs => (x + y) :: pairs xs

theorem pairs_sum (xs : Vec) : sum (pairs xs) = sum xs := by
  induction xs using pairs.induct with
  | case1 => rfl
  | case2 => rfl
  | case3 x y xs ih => simp [pairs, sum, ih, BitVec.add_assoc]

theorem pairs_length (xs : Vec) : (pairs xs).length = (xs.length + 1) / 2 := by
  induction xs using pairs.induct with
  | case1 => rfl
  | case2 => simp [pairs]
  | case3 x y xs ih => simp [pairs, ih]; omega

-- The pass over an empty input emits a single identity.
def halve (xs : Vec) : Vec := if xs.isEmpty then [0] else pairs xs
def half (n : Nat) : Nat := max 1 ((n+1)/2)

theorem halve_sum (xs : Vec) : sum (halve xs) = sum xs := by
  cases xs with
  | nil => simp [halve, sum]
  | cons x xs => simpa [halve] using pairs_sum (x :: xs)

theorem halve_length (xs : Vec) : (halve xs).length = half xs.length := by
  cases xs with
  | nil => rfl
  | cons x xs => simp [halve, pairs_length, half]; omega

theorem pair_read (xs : Vec) (i : Nat) :
    readZero (pairs xs) i = readZero xs (2*i) + readZero xs (2*i+1) := by
  induction xs using pairs.induct generalizing i with
  | case1 => simp [pairs, readZero]
  | case2 x =>
    cases i with
    | zero => simp [readZero, pairs]
    | succ i =>
      have h : 2 * (i+1) = i * 2 + 2 := by omega
      simp [readZero, pairs, h, Nat.add_assoc]
  | case3 x y xs ih =>
    cases i with
    | zero => simp [pairs, readZero]
    | succ i =>
      have h : 2 * (i+1) = 2*i + 2 := by omega
      have k : 2 * (i+1)+1 = (2*i+1)+2 := by omega
      rw [k, h, pairs]
      simpa [readZero] using ih i

theorem halve_read (xs : Vec) (i : Nat) :
    readZero (halve xs) i = readZero xs (2*i) + readZero xs (2*i+1) := by
  cases xs with
  | nil => cases i <;> simp [readZero, halve]
  | cons x xs => simpa [halve] using pair_read (x::xs) i

def halves : Nat → Vec → Vec
  | 0, xs => xs
  | k+1, xs => halve (halves k xs)

theorem halves_sum (k : Nat) (xs : Vec) : sum (halves k xs) = sum xs := by
  induction k with
  | zero => rfl
  | succ k ih => rw [halves, halve_sum, ih]

theorem halves_single (k : Nat) (xs : Vec) (h : (halves k xs).length = 1) :
    halves k xs = [sum xs] := by
  obtain ⟨x, e⟩ := List.length_eq_one_iff.mp h
  rw [← halves_sum k xs, e]
  simp [sum]

/-! ## Lowered expressions -/

-- The value of one output element. A load names a source of its stage and
-- reads element i, or element 0 of a scalar. A padded load tests its index
-- against the live prefix, never against the capacity of a reused buffer.
inductive Formula where
  | load (source : Nat) (scalar : Bool)
  | constant (bits : Word)
  | binary (op : Arith) (x y : Formula)
  | padded (right : Bool) (limit : Nat)

def Formula.evalAt (fetch : Nat → Nat → Word) (i : Nat) : Formula → Word
  | .load k scalar => fetch k (if scalar then 0 else i)
  | .constant v => v
  | .binary op x y => op.apply (evalAt fetch i x) (evalAt fetch i y)
  | .padded right n =>
    let j := if right then 2*i+1 else 2*i
    if j < n then fetch 0 j else 0

def fetchFrom (vs : List Vec) (k j : Nat) : Word := readZero (vs[k]?.getD []) j

def Formula.eval (vs : List Vec) : Nat → Formula → Word := Formula.evalAt (fetchFrom vs)

def Formula.pair (n : Nat) : Formula := .binary .add (.padded false n) (.padded true n)

/-! ## Stages and what the slots hold -/

inductive Kind where
  | map
  | reduce
  deriving DecidableEq, Repr

-- One stage as the runtime executes it. Its version is its position in the
-- plan, counted from 1. Inputs have version 0.
structure Step where
  kind : Kind
  node : Nat                -- the node computed, or the sum this pass is for
  gpu : Bool
  dst : Nat
  count : Nat               -- length of the source of a pass
  guard : Nat               -- length of the output
  groups : Nat
  srcs : List (Nat × Nat)   -- slot, and the version that it must hold
  deriving Repr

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

def isScalar (shapes : List (Option Shape)) (r : Nat) : Bool :=
  shapes[r]?.join == some .scalar

-- Rebuild the expression of a node from the graph, down to the nodes that the
-- sources of the stage hold.
def lower (g : Graph) (shapes : List (Option Shape)) (held : List (Option Content)) :
    Nat → Nat → Option Formula
  | 0, _ => none
  | fuel+1, r =>
    match held.findIdx? (· == some (.node r)) with
    | some k => some (.load k (isScalar shapes r))
    | none =>
      match g.nodes[r]? with
      | some (.constant k) => some (.constant k)
      | some (.binary op a b) =>
        match lower g shapes held fuel a, lower g shapes held fuel b with
        | some x, some y => some (.binary op x y)
        | _, _ => none
      | _ => none

def live (shapes : List (Option Shape)) : Option Content → Option Nat
  | some (.node r) => shapes[r]?.join.map Shape.extent
  | some (.pass _ n) => some n
  | none => none

-- A checked step with everything that was derived for it.
structure Stage where
  step : Step
  formula : Formula
  limits : List Nat         -- live length of each source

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

-- Vectors that a map reads have the length of its output.
def fits (shapes : List (Option Shape)) (n : Nat) : Option Content → Bool
  | some (.node r) =>
    shapes[r]?.join == some .scalar || shapes[r]?.join == some (.vector n)
  | _ => false

def checkMap (g : Graph) (shapes : List (Option Shape)) (held : List (Option Content))
    (t : Step) : Option (Formula × Content) :=
  match shapes[t.node]?.join, lower g shapes held (g.nodes.length + 1) t.node with
  | some shape, some f =>
    if t.guard = shape.extent ∧ t.count = t.guard ∧ held.all (fits shapes t.guard) = true then
      some (f, .node t.node)
    else none
  | _, _ => none

-- The live length of the source of a pass for the sum s of node a.
def passLength (shapes : List (Option Shape)) (a s : Nat) : Content → Option Nat
  | .node r => if r = a then
      match shapes[r]?.join with
      | some (.vector n) => some n
      | _ => none
    else none
  | .pass s' n => if s' = s then some n else none

def checkReduce (g : Graph) (shapes : List (Option Shape)) (held : List (Option Content))
    (t : Step) : Option (Formula × Content) :=
  match g.nodes[t.node]?, held with
  | some (.sum a), [some c] =>
    match passLength shapes a t.node c with
    | some n =>
      if t.count = n ∧ t.guard = half n then
        some (.pair n, if t.guard = 1 then .node t.node else .pass t.node t.guard)
      else none
    | none => none
  | _, _ => none

def checkStep (g : Graph) (shapes : List (Option Shape)) (env : Slots) (t : Step) :
    Option (Stage × Content) :=
  if t.Placed g.inputs.length env then
    let held := heldBy env t
    let result := match t.kind with
      | .map => checkMap g shapes held t
      | .reduce => checkReduce g shapes held t
    result.map (fun (f, c) => (⟨t, f, held.map (fun c => (live shapes c).getD 0)⟩, c))
  else none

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
abbrev Memory := Nat → Option Vec

def collect : List (Option α) → Option (List α)
  | [] => some []
  | none :: _ => none
  | some x :: xs => (collect xs).map (x :: ·)

theorem collect_get (xs : List (Option α)) (ys : List α) (h : collect xs = some ys) :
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

theorem collect_total (xs : List (Option α)) (h : ∀ x ∈ xs, x.isSome = true) :
    (collect xs).isSome = true := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    obtain ⟨_, rfl⟩ := Option.isSome_iff_exists.mp (h x (by simp))
    simpa [collect] using ih (fun y hy => h y (by simp [hy]))

def Stage.sources (s : Stage) (mem : Memory) : Option (List Vec) :=
  collect (s.step.srcs.map (fun s => mem s.1))

-- Every active thread stores the value of the lowered expression.
def Stage.output (s : Stage) (vs : List Vec) : Vec :=
  List.ofFn (fun i : Fin s.step.guard => s.formula.eval vs i.val)

def Memory.set (mem : Memory) (slot : Nat) (v : Option Vec) : Memory :=
  fun i => if i = slot then v else mem i

-- An asynchronous stage may fail after its submission. Its result and all
-- values that depend on it are then invalid. Reusing a slot replaces the
-- old value, including its status.
def execute (success : Nat → Bool) : List Stage → Nat → Memory → Memory
  | [], _, mem => mem
  | s :: ss, version, mem =>
    let value := if success version then (s.sources mem).map s.output else none
    execute success ss (version+1) (mem.set s.step.dst value)

def succeeds (success : Nat → Bool) : List Stage → Nat → Bool
  | [], _ => true
  | _ :: ss, version => success version && succeeds success ss (version+1)

/-! ## Soundness -/

-- The value of a node at the output index i.
def Datum.at (i : Nat) : Datum → Word
  | .scalar x => x
  | .vector xs => readZero xs i

def Datum.covers (i : Nat) : Datum → Prop
  | .scalar _ => True
  | .vector xs => i < xs.length

section Soundness
variable (g : Graph) (vals : List (Option Datum))

def Represents (c : Content) (v : Vec) : Prop :=
  match c with
  | .node r => ∃ d, vals[r]?.join = some d ∧ v = d.elements
  | .pass s n => ∃ a xs k, g.nodes[s]? = some (.sum a) ∧
      vals[a]?.join = some (.vector xs) ∧ v = halves k xs ∧ v.length = n

private theorem binary_at (op : Arith) (x y d : Datum) (h : x.binary op y = some d)
    (i : Nat) (covers : d.covers i) :
    x.covers i ∧ y.covers i ∧ op.apply (x.at i) (y.at i) = d.at i := by
  cases x with
  | scalar x =>
    cases y with
    | scalar y => simp_all [Datum.binary, Datum.covers]; subst h; rfl
    | vector ys =>
      simp only [Datum.binary, Option.some.injEq] at h
      subst h
      simp only [Datum.covers, List.length_map] at covers
      simp [Datum.covers, Datum.at, readZero, covers]
  | vector xs =>
    cases y with
    | scalar y =>
      simp only [Datum.binary, Option.some.injEq] at h
      subst h
      simp only [Datum.covers, List.length_map] at covers
      simp [Datum.covers, Datum.at, readZero, covers]
    | vector ys =>
      simp only [Datum.binary] at h
      split at h
      · rename_i eq
        simp only [Option.some.injEq] at h
        subst h
        simp only [Datum.covers, List.length_zipWith] at covers
        have hx : i < xs.length := by omega
        have hy : i < ys.length := by omega
        simp [Datum.covers, Datum.at, readZero, hx, hy, List.getElem?_zipWith]
      · contradiction

private theorem elements_at (d : Datum) (i : Nat) (covers : d.covers i) (scalar : Bool)
    (h : scalar = (d.shape == .scalar)) :
    readZero d.elements (if scalar then 0 else i) = d.at i := by
  cases d <;> subst h <;> simp [Datum.shape, Datum.elements, Datum.at, readZero]

-- The central lemma. Whatever is fused, the rebuilt expression computes each
-- element of its node.
theorem lower_sound (args : List Datum) (shapes : List (Option Shape))
    (step : ∀ (r : Nat) (n : Node), g.nodes[r]? = some n → vals[r]?.join = n.value args vals)
    (typed : ∀ r : Nat, shapes[r]?.join = vals[r]?.join.map Datum.shape)
    (held : List (Option Content)) (vs : List Vec)
    (sources : ∀ (k : Nat) (c : Content), held[k]? = some (some c) → ∃ v, vs[k]? = some v ∧ Represents g vals c v)
    (fuel r : Nat) (f : Formula) (h : lower g shapes held fuel r = some f)
    (d : Datum) (value : vals[r]?.join = some d) (i : Nat) (covers : d.covers i) :
    f.eval vs i = d.at i := by
  induction fuel generalizing r f d with
  | zero => simp [lower] at h
  | succ fuel ih =>
    rw [lower] at h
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
      apply elements_at _ _ covers
      simp [isScalar, typed, value]
    · split at h
      · rename_i node
        simp only [Option.some.injEq] at h
        subst h
        have := step r _ node
        rw [value] at this
        simp only [Node.value, Option.some.injEq] at this
        subst this
        rfl
      · rename_i op a b node
        have eq := step r _ node
        rw [value] at eq
        simp only [Node.value] at eq
        split at h
        · rename_i x y hx hy
          simp only [Option.some.injEq] at h
          subst h
          split at eq
          · rename_i da db ha hb
            obtain ⟨ca, cb, result⟩ := binary_at op da db d eq.symm i covers
            have ea := ih a x hx da ha ca
            have eb := ih b y hy db hb cb
            simp only [Formula.eval] at ea eb ⊢
            rw [Formula.evalAt, ea, eb, result]
          · contradiction
        · contradiction
      · contradiction

private theorem pair_formula (xs : Vec) (i : Nat) :
    (Formula.pair xs.length).eval [xs] i = readZero (halve xs) i := by
  have padded : ∀ j, (if j < xs.length then readZero xs j else 0) = readZero xs j := by
    intro j
    split
    · rfl
    · rename_i h
      simp [readZero, List.getElem?_eq_none (Nat.le_of_not_lt h)]
  rw [halve_read, ← padded (2*i), ← padded (2*i+1)]
  rfl

private theorem ofFn_elements (n : Nat) (f : Nat → Word) (v : Vec) (len : v.length = n)
    (h : ∀ i, i < n → f i = readZero v i) : List.ofFn (fun i : Fin n => f i.val) = v := by
  apply List.ext_getElem
  · simp [len]
  · intro i _ hi
    simp only [List.getElem_ofFn]
    rw [h i (by omega)]
    simp [readZero, hi]

theorem represents_length (shapes : List (Option Shape))
    (typed : ∀ r : Nat, shapes[r]?.join = vals[r]?.join.map Datum.shape)
    (c : Content) (v : Vec) (h : Represents g vals c v) : live shapes (some c) = some v.length := by
  cases c with
  | node r =>
    obtain ⟨d, hd, rfl⟩ := h
    simp [live, typed, hd, Datum.elements_length]
  | pass s n =>
    obtain ⟨_, _, _, _, _, _, len⟩ := h
    simp [live, len]

-- What a checked stage writes is what the checker says that its slot holds.
theorem stage_sound (args : List Datum) (shapes : List (Option Shape))
    (step : ∀ (r : Nat) (n : Node), g.nodes[r]? = some n → vals[r]?.join = n.value args vals)
    (typed : ∀ r : Nat, shapes[r]?.join = vals[r]?.join.map Datum.shape)
    (env : Slots) (t : Step) (stage : Stage) (c : Content)
    (h : checkStep g shapes env t = some (stage, c)) (vs : List Vec)
    (sources : ∀ (k : Nat) (c : Content), (heldBy env t)[k]? = some (some c) →
      ∃ v, vs[k]? = some v ∧ Represents g vals c v)
    (count : vs.length = t.srcs.length) :
    Represents g vals c (stage.output vs) := by
  unfold checkStep at h
  split at h
  · simp only [Option.map_eq_some_iff, Prod.mk.injEq, Prod.exists] at h
    obtain ⟨f, c', result, rfl, rfl⟩ := h
    simp only [Stage.output]
    cases kind : t.kind with
    | map =>
      rw [kind] at result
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
          apply ofFn_elements _ (fun i => Formula.eval vs i _)
          · rw [Datum.elements_length, ok.1]
          · intro i hi
            have covers : d.covers i := by
              cases d with
              | scalar => trivial
              | vector xs => simpa [Datum.covers, ok.1, Datum.shape, Shape.extent] using hi
            rw [lower_sound g vals args shapes step typed _ vs sources _ _ _ hf d hd i covers]
            cases d with
            | scalar x =>
              have : i = 0 := by simp [ok.1, Datum.shape, Shape.extent] at hi; exact hi
              subst this
              rfl
            | vector xs => rfl
        · contradiction
      · contradiction
    | reduce =>
      rw [kind] at result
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
            -- The source is the operand after some passes.
            have source : ∃ xs k, vals[a]?.join = some (.vector xs) ∧
                v = halves k xs ∧ v.length = n := by
              cases c'' with
              | node r =>
                simp only [passLength] at len
                split at len
                · rename_i same
                  subst same
                  obtain ⟨d, hd, rfl⟩ := rep
                  rw [typed, hd] at len
                  cases d with
                  | scalar => simp [Datum.shape] at len
                  | vector xs =>
                    simp only [Datum.shape, Option.map_some, Option.some.injEq] at len
                    exact ⟨xs, 0, hd, rfl, len⟩
                · contradiction
              | pass s n' =>
                simp only [passLength] at len
                split at len
                · rename_i same
                  subst same
                  obtain ⟨a', xs, k, node', hx, hv', hn⟩ := rep
                  rw [node] at node'
                  cases node'
                  simp only [Option.some.injEq] at len
                  exact ⟨xs, k, hx, hv', hn.trans len⟩
                · contradiction
            obtain ⟨xs, k, hx, rfl, hn⟩ := source
            have out : List.ofFn (fun i : Fin t.guard => (Formula.pair n).eval vs i.val) =
                halves (k+1) xs := by
              apply ofFn_elements _ (fun i => Formula.eval vs i _)
              · rw [halves, halve_length, hn, ok.2]
              · intro i _
                rw [single, ← hn, pair_formula, halves]
            rw [out]
            have length : (halves (k+1) xs).length = t.guard := by
              rw [halves, halve_length, hn, ok.2]
            split
            · rename_i last
              refine ⟨.scalar (sum xs), ?_, ?_⟩
              · rw [step _ _ node, Node.value, hx]
              · rw [halves_single _ _ (length.trans last)]
                rfl
            · exact ⟨a, xs, k+1, node, hx, rfl, length⟩
          · contradiction
        · contradiction
      · contradiction
  · contradiction

-- Every valid slot holds what the checker recorded, and no slot is invalid
-- unless a stage failed.
def Agrees (env : Slots) (mem : Memory) (ok : Bool) : Prop :=
  ∀ slot e, env slot = some e →
    (∀ v, mem slot = some v → Represents g vals e.content v) ∧
    (ok = true → (mem slot).isSome = true)

theorem steps_sound (args : List Datum) (shapes : List (Option Shape))
    (step : ∀ (r : Nat) (n : Node), g.nodes[r]? = some n → vals[r]?.join = n.value args vals)
    (typed : ∀ r : Nat, shapes[r]?.join = vals[r]?.join.map Datum.shape)
    (success : Nat → Bool) (ts : List Step) (env env' : Slots) (stages : List Stage)
    (version : Nat) (mem : Memory) (ok : Bool)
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
      have same : stage.step = t := by
        unfold checkStep at checked
        split at checked
        · simp only [Option.map_eq_some_iff, Prod.mk.injEq, Prod.exists] at checked
          obtain ⟨_, _, _, rfl, _⟩ := checked
          rfl
        · contradiction
      have placed : t.Placed g.inputs.length env := by
        unfold checkStep at checked
        split at checked
        · assumption
        · contradiction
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
            apply stage_sound g vals args shapes step typed env t stage c checked vs _ lengths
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
def Loaded (g : Graph) (args : List Datum) (mem : Memory) : Prop :=
  ∀ i, i < g.inputs.length → mem i = args[i]?.map Datum.elements

private theorem initial_agrees (g : Graph) (args : List Datum) (mem : Memory)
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
      have := congrArg List.length accepts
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
    (args : List Datum) (accepts : g.Accepts args) (mem : Memory) (loaded : Loaded g args mem)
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
        have inv := steps_sound g (g.values args) args g.shapes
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
    (args : List Datum) (accepts : g.Accepts args) (mem mem' : Memory)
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
