import Scone.Queue

namespace Scone

/-! ## Accesses of a checked stage -/

-- The accesses (source k, element j) for one term of one thread. Those of a
-- branch that is not selected do not occur.
def Formula.reads (p : Point) (k j : Nat) : Formula → Prop
  | .load s e => s = k ∧ e.eval p = j
  | .padded e n => k = 0 ∧ e.eval p = j ∧ j < n
  | .constant _ => False
  | .binary _ a b => reads p k j a ∨ reads p k j b
  | .cast _ x => reads p k j x

def Stage.limit (s : Stage) (k : Nat) : Nat := s.limits[k]?.getD 0

-- What the execution of a stage relies on. All of it follows from the check.
structure Stage.Bounded (s : Stage) : Prop where
  divided : s.step.Divided
  indexed : s.step.groups * width s.step.gpu < 2^32
  apart : ∀ x ∈ s.step.srcs, x.1 ≠ s.step.dst
  inside : ∀ p k j, p.Below s.step.limit → s.formula.reads p k j → j < s.limit k
  typed : s.Typed
  counted : s.types.length = s.limits.length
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
            · rename_i x hx
              simp only [Option.some.injEq] at h
              subst h
              exact ih _ _ x hx reads
            · contradiction
          · split at h
            · exact ih _ _ f h reads
            · contradiction
          · contradiction
      · contradiction

private theorem widen_reads (type : Precision) (f : Formula) (p : Point) (k j : Nat)
    (h : (type.widen f).reads p k j) : f.reads p k j := by cases type <;> exact h

private theorem limit_get (held : List (Option Content)) (shapes : List (Option Shape))
    (k : Nat) (c : Option Content) (h : held[k]? = some c) :
    (held.map (fun c => (live shapes c).getD 0))[k]?.getD 0 = (live shapes c).getD 0 := by
  simp [h]

theorem step_bounded (g : Graph) (shapes : List (Option Shape)) (types : List (Option Precision)) (env : Slots)
    (t : Step) (s : Stage) (c : Content) (h : checkStep g shapes types env t = some (s, c)) : s.Bounded := by
  obtain ⟨placed, result, sized, same, limits, typed, sources, _⟩ := checkStep_parts g shapes types env t s c h
  obtain ⟨_, _, _, apart, _, divided, indexed⟩ := placed
  refine ⟨by rw [same]; exact divided, by rw [same]; exact indexed, by rw [same]; exact apart, ?_, typed,
    by simp [sources, limits], by rw [same]; exact sized⟩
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
              rcases reads.imp (widen_reads _ _ p k j) (widen_reads _ _ p k j) with reads | reads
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

/-! ## The value of a thread -/

abbrev Storage (α : Type) := Nat → α

variable {α : Type} [Arithmetic α]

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
  | cast to x h => simp only [Formula.evalAt, h agree]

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
  have same : s.exact a i = s.exact b i := by
    unfold Stage.exact
    split
    · rename_i none_
      exact fetch_congr _ _ _ _ fun k j => agree _ k j (below.1 none_) rfl
    · rename_i n some_
      exact congrArg (Arith.add.apply · zero) (fold_congr _ _ _ fun k hk =>
        fetch_congr _ _ _ _ fun k' j => agree _ k' j (below.2 n some_ k hk) rfl)
  simp only [Stage.value, same]

/-! ## The elements of a thread -/

def Lane.holds (l : Lane) (id : Nat) : Prop := ∀ x ∈ l.inside, x.1.eval ⟨id, 0⟩ < x.2

instance (l : Lane) (id : Nat) : Decidable (l.holds id) := by
  unfold Lane.holds; infer_instance

def Lane.place (l : Lane) (id : Nat) : Nat := l.element.eval ⟨id, 0⟩

-- The thread that has the element e.
def Step.owner (t : Step) (e : Nat) : Nat := if t.columns = 0 then e else tileOwner t.columns e

theorem place_reads (f : Formula) (row column : Index) (n : Nat) (p : Point) (k j : Nat)
    (inside : column.eval p < n) (h : (f.place row column n).reads p k j) :
    f.reads ⟨row.eval p * n + column.eval p, p.term⟩ k j := by
  induction f with
  | load s e => exact ⟨h.1, (e.place_eval row column n p inside).symm.trans h.2⟩
  | constant => exact h
  | binary op x y hx hy => exact h.imp hx hy
  | padded e m => exact ⟨h.1, (e.place_eval row column n p inside).symm.trans h.2.1, h.2.2⟩
  | cast to x hx => exact hx h

theorem Stage.Bounded.positive {s : Stage} (bounded : s.Bounded) (tiled : s.step.columns ≠ 0)
    (id : Nat) (active : id < s.step.points.thread) : 0 < s.step.rows := by
  have divided := bounded.divided
  simp only [Step.Divided, if_neg tiled] at divided
  simp only [Step.points, if_neg tiled, divided.2.2.2] at active
  apply Nat.pos_of_ne_zero
  intro none_
  simp [none_, tiles] at active

-- The threads that compute something are part of the grid.
theorem Stage.Bounded.launched {s : Stage} (bounded : s.Bounded) :
    s.step.points.thread ≤ s.step.groups * width s.step.gpu := by
  have divided := bounded.divided
  unfold Step.Divided at divided
  unfold Step.points
  split at divided
  · rename_i plain
    simp only [if_pos plain, divided]
    have positive : 0 < width s.step.gpu := by unfold width; split <;> decide
    have := Nat.div_add_mod (s.step.guard + width s.step.gpu - 1) (width s.step.gpu)
    have := Nat.mod_lt (s.step.guard + width s.step.gpu - 1) positive
    rw [Nat.mul_comm]
    omega
  · rename_i tiled
    simp only [if_neg tiled]
    exact Nat.le_refl _

-- The place of a lane does not depend on the position in a sum.
theorem lane_counts (t : Step) (f : Formula) (l : Lane) (member : l ∈ t.lanes f) :
    l.element.counts = false ∧ ∀ x ∈ l.inside, x.1.counts = false := by
  unfold Step.lanes at member
  split at member
  · simp only [List.mem_singleton] at member
    subst member
    exact ⟨rfl, fun _ h => by simp at h⟩
  · obtain ⟨i, _, rfl⟩ := List.mem_map.mp member
    refine ⟨rfl, fun x h => ?_⟩
    simp only [List.mem_cons, List.not_mem_nil, or_false] at h
    rcases h with rfl | rfl <;> rfl

theorem lane_typed (t : Step) (f : Formula) (l : Lane) (member : l ∈ t.lanes f) (sources : List Precision)
    (p : Precision) : l.formula.typed sources p = f.typed sources p := by
  unfold Step.lanes at member
  split at member
  · simp only [List.mem_singleton] at member
    rw [member]
  · obtain ⟨i, _, rfl⟩ := List.mem_map.mp member
    exact f.place_typed ..

-- All loads of a lane are inside of the sources, also those of a lane past the edge.
theorem lane_reads (s : Stage) (bounded : s.Bounded) (l : Lane) (member : l ∈ s.step.lanes s.formula)
    (p : Point) (active : p.Below s.step.points) (k j : Nat) (reads : l.formula.reads p k j) :
    j < s.limit k := by
  unfold Step.lanes at member
  split at member
  · rename_i plain
    simp only [List.mem_singleton] at member
    subst member
    exact bounded.inside p k j (by simpa [Step.points, Step.limit, plain] using active) reads
  · rename_i tiled
    have rows := bounded.positive tiled p.thread active.1
    have columns := Nat.pos_of_ne_zero tiled
    have divided := bounded.divided
    simp only [Step.Divided, if_neg tiled] at divided
    obtain ⟨i, _, rfl⟩ := List.mem_map.mp member
    have reads := place_reads _ _ _ _ p k j (Nat.mod_lt _ columns) reads
    refine bounded.inside _ k j ?_ reads
    refine And.intro ?_ active.2
    show _ < s.step.guard
    rw [divided.2.2.1]
    exact (row_below _ _ _ _ (Nat.mod_lt _ columns)).mpr (Nat.mod_lt _ rows)

theorem lane_sound (s : Stage) (bounded : s.Bounded) (l : Lane) (member : l ∈ s.step.lanes s.formula)
    (id : Nat) (active : id < s.step.points.thread) (holds : l.holds id) :
    l.place id < s.step.guard ∧ s.step.owner (l.place id) = id ∧
      ∀ (fetch : Nat → Nat → α) (k : Nat),
        l.formula.evalAt fetch ⟨id, k⟩ = s.formula.evalAt fetch ⟨l.place id, k⟩ := by
  unfold Step.lanes at member
  split at member
  · rename_i plain
    simp only [List.mem_singleton] at member
    subst member
    exact ⟨by simpa [Step.points, plain] using active, by simp [Step.owner, plain, Lane.place, Index.eval],
      fun _ _ => rfl⟩
  · rename_i tiled
    have divided := bounded.divided
    simp only [Step.Divided, if_neg tiled] at divided
    obtain ⟨i, hi, rfl⟩ := List.mem_map.mp member
    have hi := List.mem_range.mp hi
    have row := holds (tileRow s.step.columns (i/2), s.step.rows) (by simp)
    have column := holds (tileColumn s.step.columns (i%2), s.step.columns) (by simp)
    refine ⟨?_, ?_, fun fetch k => ?_⟩
    · simp only [Lane.place, Index.eval]
      rw [divided.2.2.1]
      exact (row_below _ _ _ _ column).mpr row
    · simp only [Step.owner, if_neg tiled, Lane.place, Index.eval]
      exact tile_own _ _ _ (by omega) (by omega) ⟨id, 0⟩ column
    · rw [Formula.place_eval _ _ _ _ _ _ (Nat.mod_lt _ (Nat.pos_of_ne_zero tiled))]
      simp only [Lane.place, Index.eval]
      have same : ∀ e : Index, e.counts = false → e.eval ⟨id, k⟩ = e.eval ⟨id, 0⟩ :=
        fun e => e.eval_term id k 0
      rw [same (tileRow _ _) rfl, same (tileColumn _ _) rfl, Nat.mod_eq_of_lt row,
        Nat.mod_eq_of_lt column]

theorem lane_covered (s : Stage) (bounded : s.Bounded) (e : Nat) (inside : e < s.step.guard) :
    s.step.owner e < s.step.points.thread ∧
      ∃ l ∈ s.step.lanes s.formula, l.holds (s.step.owner e) ∧ l.place (s.step.owner e) = e := by
  have divided := bounded.divided
  unfold Step.Divided at divided
  unfold Step.owner Step.points Step.lanes
  split at divided
  · rename_i plain
    simp only [if_pos plain]
    exact ⟨inside, _, List.mem_singleton.mpr rfl, fun _ h => by simp at h, rfl⟩
  · rename_i tiled
    obtain ⟨gpu, _, guard, groups⟩ := divided
    simp only [if_neg tiled]
    rw [guard] at inside
    obtain ⟨below, row, column⟩ := tile_covered _ _ e inside
    refine ⟨by rw [groups, gpu]; exact below, _, List.mem_map.mpr
      ⟨e / s.step.columns % 4 * 2 + e % s.step.columns % 2, List.mem_range.mpr (by omega), rfl⟩, ?_, ?_⟩
    · have first : (e / s.step.columns % 4 * 2 + e % s.step.columns % 2) / 2 = e / s.step.columns % 4 := by
        omega
      have second : (e / s.step.columns % 4 * 2 + e % s.step.columns % 2) % 2 = e % s.step.columns % 2 := by
        omega
      simp only [Lane.holds, first, second, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp,
        forall_eq]
      rw [row, column]
      exact ⟨Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm]), Nat.mod_lt _ (Nat.pos_of_ne_zero tiled)⟩
    · have first : (e / s.step.columns % 4 * 2 + e % s.step.columns % 2) / 2 = e / s.step.columns % 4 := by
        omega
      have second : (e / s.step.columns % 4 * 2 + e % s.step.columns % 2) % 2 = e % s.step.columns % 2 := by
        omega
      simp only [Lane.place, first, second, Index.eval, row, column]
      exact Nat.div_add_mod' e s.step.columns

end Scone
