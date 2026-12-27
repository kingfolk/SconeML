import Scone.Parallel
import Scone.Queue

namespace Scone

-- The checked grids have unit y and z dimensions. A host iteration has
-- one lane. Metal enumerates (threadgroup x, thread x within the group).
abbrev Lane := Nat × Nat

def Grid.lanes (g : Grid) : List Lane :=
  (List.range (g.gx * g.tx)).map fun i => (i / g.tx, i % g.tx)

def Grid.globalId (g : Grid) (lane : Lane) : Nat := g.tx * lane.1 + lane.2

theorem lane_coordinates (t : Step) (order : List Lane)
    (perm : order.Perm t.grid.lanes) (lane : Lane) (member : lane ∈ order) :
    lane.1 < t.grid.gx ∧ lane.2 < t.grid.tx := by
  have positive : 0 < t.grid.tx := by simp [Step.grid, width]; split <;> decide
  obtain ⟨i, hi, rfl⟩ := List.mem_map.mp (perm.mem_iff.mp member)
  exact ⟨(Nat.div_lt_iff_lt_mul positive).mpr (List.mem_range.mp hi),
    Nat.mod_lt i positive⟩

theorem global_ids (t : Step) (order : List Lane) (perm : order.Perm t.grid.lanes) :
    (order.map t.grid.globalId).Perm (List.range (t.groups * width t.gpu)) := by
  have mapped := perm.map t.grid.globalId
  simpa [Grid.lanes, Grid.globalId, Step.grid, List.map_map, Function.comp_def,
    Nat.div_add_mod] using mapped

/-! ## Accesses of a checked stage -/

-- The accesses (source k, element j) of thread i. Those of a branch that is
-- not selected do not occur.
def Formula.reads (i k j : Nat) : Formula → Prop
  | .load s scalar => s = k ∧ (if scalar then 0 else i) = j
  | .padded right n => k = 0 ∧ (if right then 2*i+1 else 2*i) = j ∧ j < n
  | .constant _ => False
  | .binary _ a b => reads i k j a ∨ reads i k j b

def Stage.limit (s : Stage) (k : Nat) : Nat := s.limits[k]?.getD 0

-- What the execution of a stage relies on. All of it follows from the check.
structure Stage.Bounded (s : Stage) : Prop where
  covered : s.step.guard ≤ s.step.groups * width s.step.gpu
  indexed : s.step.groups * width s.step.gpu < 2^32
  apart : ∀ x ∈ s.step.srcs, x.1 ≠ s.step.dst
  inside : ∀ i k j, i < s.step.guard → s.formula.reads i k j → j < s.limit k

private theorem lower_reads (g : Graph) (shapes : List (Option Shape))
    (held : List (Option Content)) (fuel r : Nat) (f : Formula)
    (h : lower g shapes held fuel r = some f) (i k j : Nat) (reads : f.reads i k j) :
    ∃ q, held[k]? = some (some (.node q)) ∧ (if isScalar shapes q then 0 else i) = j := by
  induction fuel generalizing r f with
  | zero => simp [lower] at h
  | succ fuel ih =>
    rw [lower] at h
    split at h
    · rename_i s found
      simp only [Option.some.injEq] at h
      subst h
      obtain ⟨hk, eq, _⟩ := List.findIdx?_eq_some_iff_getElem.mp found
      obtain ⟨rfl, index⟩ := reads
      refine ⟨r, ?_, index⟩
      rw [List.getElem?_eq_getElem hk]
      simpa using eq
    · split at h
      · simp only [Option.some.injEq] at h
        subst h
        exact reads.elim
      · split at h
        · rename_i x y hx hy
          simp only [Option.some.injEq] at h
          subst h
          exact reads.elim (ih _ x hx) (ih _ y hy)
        · contradiction
      · contradiction

private theorem limit_get (held : List (Option Content)) (shapes : List (Option Shape))
    (k : Nat) (c : Option Content) (h : held[k]? = some c) :
    (held.map (fun c => (live shapes c).getD 0))[k]?.getD 0 = (live shapes c).getD 0 := by
  simp [h]

theorem step_bounded (g : Graph) (shapes : List (Option Shape)) (env : Slots) (t : Step)
    (s : Stage) (c : Content) (h : checkStep g shapes env t = some (s, c)) : s.Bounded := by
  unfold checkStep at h
  split at h
  · rename_i placed
    simp only [Option.map_eq_some_iff, Prod.mk.injEq, Prod.exists] at h
    obtain ⟨f, c', result, rfl, rfl⟩ := h
    obtain ⟨_, _, _, apart, _, groups, indexed⟩ := placed
    refine ⟨?_, indexed, apart, ?_⟩
    · simp only [groups]
      have positive : 0 < width t.gpu := by unfold width; split <;> decide
      have := Nat.div_add_mod (t.guard + width t.gpu - 1) (width t.gpu)
      have := Nat.mod_lt (t.guard + width t.gpu - 1) positive
      rw [Nat.mul_comm]
      omega
    · intro i k j active reads
      simp only at active reads
      cases kind : t.kind with
      | map =>
        rw [kind] at result
        simp only [checkMap] at result
        split at result
        · split at result
          · rename_i ok
            simp only [Option.some.injEq, Prod.mk.injEq] at result
            obtain ⟨rfl, rfl⟩ := result
            obtain ⟨q, held, index⟩ := lower_reads _ _ _ _ _ _ (by assumption) i k j reads
            have fit := List.all_eq_true.mp ok.2.2 _ (List.mem_of_getElem? held)
            simp only [Stage.limit]
            rw [limit_get _ _ _ _ held]
            simp only [fits, Bool.or_eq_true, beq_iff_eq] at fit
            rcases fit with fit | fit
            · simp [isScalar, fit] at index
              subst index
              simp [live, fit, Shape.extent]
            · simp [isScalar, fit] at index
              subst index
              simpa [live, fit, Shape.extent] using active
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
            · simp only [Option.some.injEq, Prod.mk.injEq] at result
              obtain ⟨rfl, rfl⟩ := result
              have length : live shapes (some c'') = some n := by
                cases c'' with
                | node r =>
                  simp only [passLength] at len
                  split at len
                  · split at len
                    · rename_i shape
                      simp_all [live, Shape.extent]
                    · contradiction
                  · contradiction
                | pass s' n' =>
                  simp only [passLength] at len
                  split at len
                  · simpa [live] using len
                  · contradiction
              have at_ : (heldBy env t)[0]? = some (some c'') := by rw [held]; rfl
              have : k = 0 ∧ j < n := by
                rcases reads with ⟨rfl, _, h⟩ | ⟨rfl, _, h⟩ <;> exact ⟨rfl, h⟩
              obtain ⟨rfl, inside⟩ := this
              simp only [Stage.limit]
              rw [limit_get _ _ _ _ at_, length]
              exact inside
            · contradiction
          · contradiction
        · contradiction
  · contradiction

theorem steps_bounded (g : Graph) (shapes : List (Option Shape)) (ts : List Step)
    (env env' : Slots) (version : Nat) (stages : List Stage)
    (h : checkSteps g shapes env version ts = some (env', stages)) :
    ∀ s ∈ stages, s.Bounded := by
  induction ts generalizing env version stages with
  | nil =>
    simp only [checkSteps, Option.some.injEq, Prod.mk.injEq] at h
    simp [← h.2]
  | cons t ts ih =>
    simp only [checkSteps] at h
    split at h
    · rename_i s c checked
      simp only [Option.map_eq_some_iff, Prod.mk.injEq, Prod.exists] at h
      obtain ⟨_, rest, tail, rfl, rfl⟩ := h
      intro x hx
      rcases List.mem_cons.mp hx with rfl | hx
      · exact step_bounded g shapes env t _ c checked
      · exact ih _ _ _ tail x hx
    · contradiction

theorem plan_bounded (g : Graph) (p : Plan) (stages : List Stage)
    (h : compile g p = some stages) : ∀ s ∈ stages, s.Bounded := by
  unfold compile at h
  split at h
  · split at h
    · rename_i steps
      split at h
      · simp only [Option.some.injEq] at h
        subst h
        exact steps_bounded _ _ _ _ _ _ _ steps
      · contradiction
    · contradiction
  · contradiction

/-! ## Stores in any order -/

-- A lane reads the original immutable sources. The output is a physical
-- slot, including stale values past the new live prefix.
abbrev Storage := Nat → Word

def storeLane (s : Stage) (src : Nat → Storage) (old : Storage) (thread : Nat) : Storage :=
  fun i => if thread < s.step.guard ∧ i = thread then
    s.formula.evalAt src thread else old i

def stores (s : Stage) (src : Nat → Storage) (order : List Lane) (old : Storage) : Storage :=
  (order.map s.step.grid.globalId).foldl (storeLane s src) old

private theorem fold_stores (s : Stage) (src : Nat → Storage) (ids : List Nat) (old : Storage)
    (i : Nat) :
    ids.foldl (storeLane s src) old i =
      if i ∈ ids ∧ i < s.step.guard then s.formula.evalAt src i else old i := by
  induction ids generalizing old with
  | nil => simp
  | cons j ids ih =>
    rw [List.foldl_cons, ih]
    by_cases same : i = j
    · subst j
      by_cases active : i < s.step.guard <;> simp [storeLane, active]
    · simp [storeLane, same]

-- Every global ID occurs once. All active writes are present, and no
-- inactive lane or previous version can change a live result.
theorem stores_sound (s : Stage) (src : Nat → Storage) (order : List Lane) (old : Storage)
    (bounded : s.Bounded) (perm : order.Perm s.step.grid.lanes) :
    (order.map s.step.grid.globalId).Nodup ∧
    ∀ i, stores s src order old i =
      if i < s.step.guard then s.formula.evalAt src i else old i := by
  have all := global_ids s.step order perm
  refine ⟨all.symm.nodup List.nodup_range, fun i => ?_⟩
  rw [stores, fold_stores]
  simp only [all.mem_iff, List.mem_range]
  by_cases active : i < s.step.guard
  · have inside := Nat.lt_of_lt_of_le active bounded.covered
    simp [inside]
  · simp [active]

-- Selected loads stay inside the live prefix of a source, and no thread of the
-- stage writes to a source.
theorem read_addresses (s : Stage) (i k j : Nat) (bounded : s.Bounded)
    (active : i < s.step.guard) (reads : s.formula.reads i k j) :
    j < s.limit k ∧ ∀ x ∈ s.step.srcs, ∀ m, (x.1, j) ≠ (s.step.dst, m) :=
  ⟨bounded.inside i k j active reads,
   fun x hx _ eq => bounded.apart x hx (congrArg Prod.fst eq)⟩

private theorem fetch_congr (a b : Nat → Storage) (i : Nat) (f : Formula)
    (agree : ∀ k j, Formula.reads i k j f → a k j = b k j) :
    Formula.evalAt a i f = Formula.evalAt b i f := by
  induction f with
  | load => exact agree _ _ ⟨rfl, rfl⟩
  | constant => rfl
  | padded right n =>
    by_cases inside : (if right then 2*i+1 else 2*i) < n
    · simp only [Formula.evalAt, if_pos inside]
      exact agree _ _ ⟨rfl, rfl, inside⟩
    · simp only [Formula.evalAt, if_neg inside]
  | binary _ _ _ l r =>
    simp only [Formula.evalAt, l (fun k j h => agree k j (.inl h)),
      r (fun k j h => agree k j (.inr h))]

-- A reused source may contain arbitrary data after its live prefix.
def backing (s : Stage) (vs : List Vec) (stale : Nat → Storage) : Nat → Storage :=
  fun k j => if j < s.limit k then fetchFrom vs k j else stale k j

theorem prefix_reads (s : Stage) (vs : List Vec) (stale : Nat → Storage) (i : Nat)
    (bounded : s.Bounded) (active : i < s.step.guard) :
    s.formula.evalAt (backing s vs stale) i = s.formula.eval vs i := by
  apply fetch_congr
  intro k j reads
  exact if_pos (bounded.inside i k j active reads)

def Stage.interleaved (s : Stage) (order : List Lane) (stale : Nat → Storage) (old : Storage)
    (vs : List Vec) : Vec :=
  List.ofFn fun i : Fin s.step.guard => stores s (backing s vs stale) order old i.val

theorem grid_independent (s : Stage) (order : List Lane) (stale : Nat → Storage) (old : Storage)
    (bounded : s.Bounded) (perm : order.Perm s.step.grid.lanes) :
    s.interleaved order stale old = s.output := by
  funext vs
  unfold Stage.interleaved Stage.output
  congr 1
  funext i
  rw [(stores_sound s _ order old bounded perm).2 i.val, if_pos i.isLt]
  exact prefix_reads s vs stale i.val bounded i.isLt

/-! ## Plans -/

-- Everything that a device may choose, for each version: the order of the
-- lanes, the data after the live prefixes and the old contents of the output.
structure Schedule where
  order : Nat → List Lane
  stale : Nat → Nat → Storage
  old : Nat → Storage

def Schedule.Complete (d : Schedule) : List Stage → Nat → Prop
  | [], _ => True
  | s :: ss, version =>
    (d.order version).Perm s.step.grid.lanes ∧ d.Complete ss (version+1)

def interleave (d : Schedule) (success : Nat → Bool) : List Stage → Nat → Memory → Memory
  | [], _, mem => mem
  | s :: ss, version, mem =>
    let value := if success version then
      (s.sources mem).map (s.interleaved (d.order version) (d.stale version) (d.old version))
      else none
    interleave d success ss (version+1) (mem.set s.step.dst value)

theorem interleave_refines (d : Schedule) (success : Nat → Bool) (ss : List Stage)
    (version : Nat) (mem : Memory) (bounded : ∀ s ∈ ss, s.Bounded)
    (complete : d.Complete ss version) :
    interleave d success ss version mem = execute success ss version mem := by
  induction ss generalizing version mem with
  | nil => rfl
  | cons s ss ih =>
    rw [interleave, execute, grid_independent s _ _ _ (bounded s (by simp)) complete.1]
    exact ih _ _ (fun u hu => bounded u (List.mem_cons_of_mem _ hu)) complete.2

-- Compact passes, the fixed tree with zero as the missing right leaf, and
-- the strided rounds with barriers of M59 agree without reassociation.
theorem reduction_order (d : Nat) (xs : Vec) (i : Nat) :
    readZero (halves d xs) i = Parallel.tree (· + ·) (readZero xs) d (i * 2^d) ∧
    readZero (halves d xs) i = Parallel.scratch (· + ·) (readZero xs) d (i * 2^d) := by
  rw [Parallel.fixed_tree, and_self]
  induction d generalizing i with
  | zero => simp [halves, Parallel.tree]
  | succ d ih =>
    rw [halves, halve_read, ih, ih, Parallel.tree, Nat.pow_succ']
    congr 2
    · rw [Nat.mul_comm 2 i, Nat.mul_assoc]
    · rw [Nat.add_mul, Nat.mul_comm 2 i, Nat.mul_assoc, Nat.one_mul]

theorem sum_order (d : Nat) (xs : Vec) (h : (halves d xs).length = 1) :
    sum xs = Parallel.tree (· + ·) (readZero xs) d 0 := by
  have := (reduction_order d xs 0).1
  rw [halves_single d xs h] at this
  simpa [readZero] using this

-- An accepted run computes the graph, for every order of the lanes, all data
-- left in reused buffers and all failures.
theorem parallel_translation_sound (g : Graph) (p : Plan) (code : List String)
    (events : List Event) (h : validateRun g p code events = true)
    (args : List Datum) (accepts : g.Accepts args)
    (mem : Memory) (loaded : Loaded g args mem) (success : Nat → Bool) :
    ∃ stages d, compile g p = some stages ∧ code = stages.map emit ∧
      Safe (slotCount g stages) 0 (fun _ => 0) [] events ∧
      events.filterMap Event.grid = stages.filterMap Stage.dispatchGrid ∧
      g.eval args = some d ∧ d.shape = p.shape ∧
      ∀ device : Schedule, device.Complete stages 1 →
        (∀ v, interleave device success stages 1 mem p.slot = some v → v = d.elements) ∧
        (succeeds success stages 1 = true →
          interleave device success stages 1 mem p.slot = some d.elements) := by
  obtain ⟨stages, compiled, text, trace⟩ := validated_run g p code events h
  obtain ⟨safe, grids⟩ := audit_sound trace
  obtain ⟨d, value, shape, sound⟩ := plan_sound g p stages compiled args accepts mem loaded success
  refine ⟨stages, d, compiled, text, safe, grids, value, shape, fun device complete => ?_⟩
  rw [interleave_refines device success stages 1 mem (plan_bounded g p stages compiled) complete]
  exact sound

end Scone
