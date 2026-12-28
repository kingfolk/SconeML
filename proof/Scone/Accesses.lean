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

end Scone
