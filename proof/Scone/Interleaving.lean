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

-- The accesses (source k, element j) for one term of one thread. Those of a
-- branch that is not selected do not occur.
def Formula.reads (p : Point) (k j : Nat) : Formula → Prop
  | .load s e => s = k ∧ e.eval p = j
  | .padded e n => k = 0 ∧ e.eval p = j ∧ j < n
  | .constant _ => False
  | .binary _ a b => reads p k j a ∨ reads p k j b

def Stage.limit (s : Stage) (k : Nat) : Nat := s.limits[k]?.getD 0

-- What the execution of a stage relies on. All of it follows from the check.
structure Stage.Bounded (s : Stage) : Prop where
  covered : s.step.guard ≤ s.step.groups * width s.step.gpu
  indexed : s.step.groups * width s.step.gpu < 2^32
  apart : ∀ x ∈ s.step.srcs, x.1 ≠ s.step.dst
  inside : ∀ p k j, p.Below s.step.limit → s.formula.reads p k j → j < s.limit k
  sized : s.step.Sized s.formula

private theorem lower_reads (g : Graph) (shapes : List (Option Shape))
    (held : List (Option Content)) (limit : Point) (fuel r : Nat) (e : Index) (f : Formula)
    (h : lower g shapes held limit fuel r e = some f) (p : Point) (k j : Nat)
    (active : p.Below limit) (reads : f.reads p k j) :
    ∃ q s, held[k]? = some (some (.node q)) ∧ shapes[q]?.join = some s ∧ j < size s := by
  induction fuel generalizing r e f with
  | zero => simp [lower] at h
  | succ fuel ih =>
    rw [lower] at h
    split at h
    · contradiction
    · rename_i shape typed
      split at h
      · rename_i within
        split at h
        · rename_i found
          simp only [Option.some.injEq] at h
          subst h
          obtain ⟨hk, eq, _⟩ := List.findIdx?_eq_some_iff_getElem.mp found
          obtain ⟨rfl, rfl⟩ := reads
          refine ⟨r, shape, ?_, typed, e.within_sound limit p _ active within⟩
          rw [List.getElem?_eq_getElem hk]
          simpa using eq
        · split at h
          · simp only [Option.some.injEq] at h
            subst h
            exact reads.elim
          · split at h
            · split at h
              · rename_i x y hx hy
                simp only [Option.some.injEq] at h
                subst h
                exact reads.elim (ih _ _ x hx) (ih _ _ y hy)
              · contradiction
            · contradiction
          · split at h
            · exact ih _ _ f h reads
            · contradiction
          · contradiction
      · contradiction

private theorem limit_get (held : List (Option Content)) (shapes : List (Option Shape))
    (k : Nat) (c : Option Content) (h : held[k]? = some c) :
    (held.map (fun c => (live shapes c).getD 0))[k]?.getD 0 = (live shapes c).getD 0 := by
  simp [h]

theorem step_bounded (g : Graph) (shapes : List (Option Shape)) (env : Slots) (t : Step)
    (s : Stage) (c : Content) (h : checkStep g shapes env t = some (s, c)) : s.Bounded := by
  obtain ⟨placed, result, sized, same, limits⟩ := checkStep_parts g shapes env t s c h
  obtain ⟨_, _, _, apart, _, groups, indexed⟩ := placed
  refine ⟨?_, by rw [same]; exact indexed, by rw [same]; exact apart, ?_, by rw [same]; exact sized⟩
  · simp only [same, groups]
    have positive : 0 < width t.gpu := by unfold width; split <;> decide
    have := Nat.div_add_mod (t.guard + width t.gpu - 1) (width t.gpu)
    have := Nat.mod_lt (t.guard + width t.gpu - 1) positive
    rw [Nat.mul_comm]
    omega
  · intro p k j active reads
    rw [same] at active
    simp only [Stage.limit, limits]
    unfold checkKind at result
    split at result
    · simp only [checkMap] at result
      split at result
      · rename_i lowered
        split at result
        · simp only [Option.some.injEq, Prod.mk.injEq] at result
          obtain ⟨rfl, rfl⟩ := result
          obtain ⟨q, shape, held, typed, inside⟩ := lower_reads _ _ _ _ _ _ _ _ lowered p k j
            active reads
          rw [limit_get _ _ _ _ held]
          simpa [live, typed] using inside
        · contradiction
      · contradiction
    · simp only [checkReduce] at result
      split at result
      · rename_i shape c'' _ held
        split at result
        · rename_i ok
          obtain ⟨_, length, _⟩ := ok
          have at_ : (heldBy env t)[0]? = some (some c'') := by rw [held]; rfl
          have : k = 0 ∧ j < t.count * size shape := by
            split at result <;> simp only [Option.some.injEq, Prod.mk.injEq] at result <;>
              rw [← result.1] at reads
            · rcases reads with (⟨rfl, _, h⟩ | ⟨rfl, _, h⟩) | h
              · exact ⟨rfl, h⟩
              · exact ⟨rfl, h⟩
              · exact h.elim
            · rcases reads with ⟨rfl, _, h⟩ | ⟨rfl, _, h⟩ <;> exact ⟨rfl, h⟩
          obtain ⟨rfl, inside⟩ := this
          rw [limit_get _ _ _ _ at_, length]
          exact inside
        · contradiction
      · contradiction
    · simp only [checkFold] at result
      split at result
      · split at result
        · split at result
          · rename_i lowered
            split at result
            · simp only [Option.some.injEq, Prod.mk.injEq] at result
              obtain ⟨rfl, rfl⟩ := result
              obtain ⟨q, shape, held, typed, inside⟩ := lower_reads _ _ _ _ _ _ _ _ lowered p k j
                active reads
              rw [limit_get _ _ _ _ held]
              simpa [live, typed] using inside
            · contradiction
          · contradiction
        · contradiction
      · split at result
        · split at result
          · rename_i left right
            split at result
            · simp only [Option.some.injEq, Prod.mk.injEq] at result
              rw [← result.1] at reads
              obtain ⟨_, rfl⟩ := result
              rcases reads with reads | reads
              · obtain ⟨q, shape, held, typed, inside⟩ := lower_reads _ _ _ _ _ _ _ _ left p k j
                  active reads
                rw [limit_get _ _ _ _ held]
                simpa [live, typed] using inside
              · obtain ⟨q, shape, held, typed, inside⟩ := lower_reads _ _ _ _ _ _ _ _ right p k j
                  active reads
                rw [limit_get _ _ _ _ held]
                simpa [live, typed] using inside
            · contradiction
          · contradiction
        · contradiction
      · contradiction
    · simp only [checkArrange] at result
      split at result
      · split at result
        · split at result
          · rename_i lowered
            split at result
            · simp only [Option.some.injEq, Prod.mk.injEq] at result
              obtain ⟨rfl, rfl⟩ := result
              obtain ⟨q, shape, held, typed, inside⟩ := lower_reads _ _ _ _ _ _ _ _ lowered p k j
                active reads
              rw [limit_get _ _ _ _ held]
              simpa [live, typed] using inside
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
abbrev Storage (α : Type) := Nat → α

variable {α : Type} [Arithmetic α]

def storeLane (s : Stage) (src : Nat → Storage α) (old : Storage α) (thread : Nat) : Storage α :=
  fun i => if thread < s.step.guard ∧ i = thread then s.value src thread else old i

def stores (s : Stage) (src : Nat → Storage α) (order : List Lane) (old : Storage α) : Storage α :=
  (order.map s.step.grid.globalId).foldl (storeLane s src) old

private theorem fold_stores (s : Stage) (src : Nat → Storage α) (ids : List Nat) (old : Storage α)
    (i : Nat) :
    ids.foldl (storeLane s src) old i =
      if i ∈ ids ∧ i < s.step.guard then s.value src i else old i := by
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
theorem stores_sound (s : Stage) (src : Nat → Storage α) (order : List Lane) (old : Storage α)
    (bounded : s.Bounded) (perm : order.Perm s.step.grid.lanes) :
    (order.map s.step.grid.globalId).Nodup ∧
    ∀ i, stores s src order old i =
      if i < s.step.guard then s.value src i else old i := by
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
theorem read_addresses (s : Stage) (p : Point) (k j : Nat) (bounded : s.Bounded)
    (active : p.Below s.step.limit) (reads : s.formula.reads p k j) :
    j < s.limit k ∧ ∀ x ∈ s.step.srcs, ∀ m, (x.1, j) ≠ (s.step.dst, m) :=
  ⟨bounded.inside p k j active reads,
   fun x hx _ eq => bounded.apart x hx (congrArg Prod.fst eq)⟩

theorem fetch_congr (a b : Nat → Storage α) (p : Point) (f : Formula)
    (agree : ∀ k j, Formula.reads p k j f → a k j = b k j) :
    Formula.evalAt a p f = Formula.evalAt b p f := by
  induction f with
  | load => exact agree _ _ ⟨rfl, rfl⟩
  | constant => rfl
  | padded e n =>
    by_cases inside : e.eval p < n
    · simp only [Formula.evalAt, if_pos inside]
      exact agree _ _ ⟨rfl, rfl, inside⟩
    · simp only [Formula.evalAt, if_neg inside]
  | binary _ _ _ l r =>
    simp only [Formula.evalAt, l (fun k j h => agree k j (.inl h)),
      r (fun k j h => agree k j (.inr h))]

-- The points for which a thread evaluates its formula.
theorem Step.below (t : Step) (i : Nat) (active : i < t.guard) :
    (t.terms = none → Point.Below ⟨i, 0⟩ t.limit) ∧
      ∀ n, t.terms = some n → ∀ k < n, Point.Below ⟨i, k⟩ t.limit :=
  ⟨fun none_ => ⟨active, by simp [Step.limit, none_]⟩,
   fun n some_ k hk => ⟨active, by simpa [Step.limit, some_] using hk⟩⟩

theorem value_congr (s : Stage) (a b : Nat → Storage α) (i : Nat) (active : i < s.step.guard)
    (agree : ∀ p k j, p.Below s.step.limit → p.thread = i → s.formula.reads p k j →
      a k j = b k j) : s.value a i = s.value b i := by
  have below := s.step.below i active
  unfold Stage.value
  split
  · rename_i none_
    exact fetch_congr _ _ _ _ fun k j => agree _ k j (below.1 none_) rfl
  · rename_i n some_
    exact congrArg (Arith.add.apply · zero) (fold_congr _ _ _ fun k hk =>
      fetch_congr _ _ _ _ fun k' j => agree _ k' j (below.2 n some_ k hk) rfl)

-- A reused source may contain arbitrary data after its live prefix.
def backing (s : Stage) (vs : List (List α)) (stale : Nat → Storage α) : Nat → Storage α :=
  fun k j => if j < s.limit k then fetchFrom vs k j else stale k j

theorem prefix_reads (s : Stage) (vs : List (List α)) (stale : Nat → Storage α) (i : Nat)
    (bounded : s.Bounded) (active : i < s.step.guard) :
    s.value (backing s vs stale) i = s.value (fetchFrom vs) i :=
  value_congr s _ _ i active fun p k j below _ reads => if_pos (bounded.inside p k j below reads)

def Stage.interleaved (s : Stage) (order : List Lane) (stale : Nat → Storage α) (old : Storage α)
    (vs : List (List α)) : List α :=
  List.ofFn fun i : Fin s.step.guard => stores s (backing s vs stale) order old i.val

theorem grid_independent (s : Stage) (order : List Lane) (stale : Nat → Storage α) (old : Storage α)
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
structure Schedule (α : Type) where
  order : Nat → List Lane
  stale : Nat → Nat → Storage α
  old : Nat → Storage α

def Schedule.Complete (d : Schedule α) : List Stage → Nat → Prop
  | [], _ => True
  | s :: ss, version =>
    (d.order version).Perm s.step.grid.lanes ∧ d.Complete ss (version+1)

def interleave (d : Schedule α) (success : Nat → Bool) : List Stage → Nat → Memory α → Memory α
  | [], _, mem => mem
  | s :: ss, version, mem =>
    let value := if success version then
      (s.sources mem).map (s.interleaved (d.order version) (d.stale version) (d.old version))
      else none
    interleave d success ss (version+1) (mem.set s.step.dst value)

theorem interleave_refines (d : Schedule α) (success : Nat → Bool) (ss : List Stage)
    (version : Nat) (mem : Memory α) (bounded : ∀ s ∈ ss, s.Bounded)
    (complete : d.Complete ss version) :
    interleave d success ss version mem = execute success ss version mem := by
  induction ss generalizing version mem with
  | nil => rfl
  | cons s ss ih =>
    rw [interleave, execute, grid_independent s _ _ _ (bounded s (by simp)) complete.1]
    exact ih _ _ (fun u hu => bounded u (List.mem_cons_of_mem _ hu)) complete.2

omit [Arithmetic α] in
private theorem tree_pass (combine : α → α → α) (leaf : Nat → α) (d i : Nat) :
    Parallel.tree combine (fun k => combine (leaf (2*k)) (leaf (2*k+1))) d i =
      Parallel.tree combine leaf (d+1) (2*i) := by
  induction d generalizing i with
  | zero => rfl
  | succ d ih =>
    rw [Parallel.tree, ih, ih, Nat.mul_add, ← Nat.pow_succ']
    rfl

-- The passes of a sum, the fixed tree with zero for the missing leaves, and the
-- strided rounds with barriers of M59 agree without reassociation. They need
-- only that zero and zero are zero.
theorem total_tree (zeros : Arith.add.apply (zero : α) zero = zero) (n : Nat) (term : Nat → α) :
    let leaf (k : Nat) := if k < n then term k else zero
    ∃ d, n ≤ 2^d ∧
      total n term = Arith.add.apply (Parallel.tree Arith.add.apply leaf d 0) zero ∧
      total n term = Arith.add.apply (Parallel.scratch Arith.add.apply leaf d 0) zero := by
  have same : ∀ (leaf : Nat → α) (d : Nat),
      Parallel.scratch Arith.add.apply leaf d 0 = Parallel.tree Arith.add.apply leaf d 0 := by
    intro leaf d
    simpa using Parallel.fixed_tree Arith.add.apply leaf d 0
  simp only [same, and_self]
  induction n using Nat.strongRecOn generalizing term with
  | ind n ih =>
    rw [total]
    split
    · rename_i small
      exact ⟨1, small, rfl⟩
    · obtain ⟨d, enough, tree⟩ := ih (half n) (by unfold half; omega) (neighbours n term)
      refine ⟨d+1, by rw [Nat.pow_succ]; unfold half at enough; omega, ?_⟩
      have leaves : (fun k => if k < half n then neighbours n term k else zero) = fun k =>
          Arith.add.apply (if 2*k < n then term (2*k) else zero)
            (if 2*k+1 < n then term (2*k+1) else zero) := by
        funext k
        split
        · rfl
        · have : half n ≤ k := by omega
          unfold half at this
          rw [if_neg (by omega), if_neg (by omega), zeros]
      rw [tree, leaves, tree_pass Arith.add.apply (fun k => if k < n then term k else zero)]

-- An accepted run computes the graph, for every order of the lanes, all data
-- left in reused buffers and all failures.
theorem parallel_translation_sound (g : Graph) (p : Plan) (code : List String)
    (events : List Event) (h : validateRun g p code events = true)
    (args : List (Datum α)) (accepts : g.Accepts args)
    (mem : Memory α) (loaded : Loaded g args mem) (success : Nat → Bool) :
    ∃ stages d, compile g p = some stages ∧ code = stages.map (emit g.element) ∧
      Safe (slotCount g stages) 0 (fun _ => 0) [] events ∧
      events.filterMap Event.grid = stages.filterMap Stage.dispatchGrid ∧
      g.eval args = some d ∧ d.shape = p.shape ∧
      ∀ device : Schedule α, device.Complete stages 1 →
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
