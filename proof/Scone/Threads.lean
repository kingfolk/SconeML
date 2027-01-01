/- Threads that use one memory at the same time. A device can interleave their
loads and stores in every way. If no thread stores to an address that another
one uses, there is no data race, and all ways lead to the same memory. -/
namespace Scone

-- What each address holds. Memory.lean says what that is for numbers.
abbrev Flat (α : Type) := Nat → α

variable {α : Type}

def Flat.set (m : Flat α) (a : Nat) (x : α) : Flat α := fun b => if b = a then x else m b

-- What a thread still does with the memory, one access after another.
inductive Thread (α : Type) where
  | done
  | undefined                                  -- such as a load outside of a buffer
  | load (a : Nat) (next : α → Thread α)
  | store (a : Nat) (x : α) (next : Thread α)

-- The next access. A thread that has ended does nothing more.
def Thread.step (m : Flat α) : Thread α → Option (Flat α × Thread α)
  | .done => some (m, .done)
  | .undefined => none
  | .load a next => some (m, next (m a))
  | .store a x next => some (m.set a x, next)

def Thread.ended : Thread α → Bool
  | .done => true
  | _ => false

-- Both threads are about to access one address, and at least one of them stores.
def Thread.clashes : Thread α → Thread α → Bool
  | .store a _ _, .store b _ _ | .store a _ _, .load b _ | .load a _, .store b _ _ => a == b
  | _, _ => false

structure Threads (α : Type) where
  memory : Flat α
  count : Nat
  thread : Nat → Thread α                      -- those below the count

def Threads.race (s : Threads α) : Bool :=
  (List.range s.count).any fun i => (List.range s.count).any fun j =>
    i != j && (s.thread i).clashes (s.thread j)

-- The thread i does its next access. A race is undefined behavior.
def Threads.step (s : Threads α) (i : Nat) : Option (Threads α) :=
  if s.race then none
  else if i < s.count then do
    let (m, t) ← (s.thread i).step s.memory
    return { s with memory := m, thread := fun j => if j = i then t else s.thread j }
  else some s

-- The memory after these turns, which the device chooses, if all threads have ended.
def Threads.run (s : Threads α) (turns : List Nat) : Option (Flat α) := do
  let last ← turns.foldlM Threads.step s
  if (List.range s.count).all fun i => (last.thread i).ended then some last.memory else none

/-! ## One thread alone -/

def Thread.alone : Thread α → Flat α → Flat α
  | .done, m | .undefined, m => m
  | .load a next, m => (next (m a)).alone m
  | .store a x next, m => next.alone (m.set a x)

-- Alone, the thread has a meaning, loads only from R and stores only to W.
def Thread.Within (R W : Nat → Prop) : Thread α → Flat α → Prop
  | .done, _ => True
  | .undefined, _ => False
  | .load a next, m => R a ∧ (next (m a)).Within R W m
  | .store a x next, m => W a ∧ next.Within R W (m.set a x)

-- Each thread has ended after this number of accesses.
def Thread.Ends : Nat → Thread α → Prop
  | _, .done | _, .undefined => True
  | 0, .load _ _ | 0, .store _ _ _ => False
  | n+1, .load _ next => ∀ x, (next x).Ends n
  | n+1, .store _ _ next => next.Ends n

theorem Thread.Ends.more {t : Thread α} {n m : Nat} (h : t.Ends n) (le : n ≤ m) : t.Ends m := by
  induction t generalizing n m with
  | done => cases m <;> trivial
  | undefined => cases m <;> trivial
  | load a next ih =>
    cases n with
    | zero => exact h.elim
    | succ n =>
      cases m with
      | zero => omega
      | succ m => exact fun x => ih x (h x) (by omega)
  | store a x next ih =>
    cases n with
    | zero => exact h.elim
    | succ n =>
      cases m with
      | zero => omega
      | succ m => exact ih h (by omega)

-- Only the contents of its own addresses matter for a thread.
theorem Thread.alone_congr {R W : Nat → Prop} (t : Thread α) (m m' : Flat α)
    (same : ∀ a, R a ∨ W a → m a = m' a) (h : t.Within R W m) :
    t.Within R W m' ∧ ∀ a, R a ∨ W a → t.alone m a = t.alone m' a := by
  induction t generalizing m m' with
  | done => exact ⟨trivial, same⟩
  | undefined => exact h.elim
  | load a next ih =>
    have eq := same a (.inl h.1)
    obtain ⟨within, result⟩ := ih (m a) m m' same h.2
    simp only [Thread.Within, Thread.alone, ← eq]
    exact ⟨⟨h.1, within⟩, result⟩
  | store a x next ih =>
    obtain ⟨within, result⟩ := ih (m.set a x) (m'.set a x)
      (fun b hb => by simp only [Flat.set, same b hb]) h.2
    exact ⟨⟨h.1, within⟩, result⟩

theorem Thread.alone_outside {R W : Nat → Prop} (t : Thread α) (m : Flat α) (h : t.Within R W m)
    (a : Nat) (outside : ¬ W a) : t.alone m a = m a := by
  induction t generalizing m with
  | done => rfl
  | undefined => rfl
  | load b next ih => exact ih _ m h.2
  | store b x next ih =>
    rw [Thread.alone, ih _ h.2, Flat.set, if_neg]
    rintro rfl
    exact outside h.1

/-! ## All threads -/

variable (n : Nat) (R W : Nat → Nat → Prop)

-- No thread stores to an address that another thread uses.
def Apart : Prop := ∀ i j a, i < n → j < n → i ≠ j → W i a → ¬ R j a ∧ ¬ W j a

-- What holds after all turns, compared with the first state, before any access.
structure Reached (first s : Threads α) : Prop where
  count : s.count = n
  within : ∀ i < n, (s.thread i).Within (R i) (W i) s.memory
  same : ∀ i < n, ∀ a, R i a ∨ W i a →
    (s.thread i).alone s.memory a = (first.thread i).alone first.memory a
  rest : ∀ a, (∀ i < n, ¬ W i a) → s.memory a = first.memory a

variable {n R W}

theorem Reached.no_race {first s : Threads α} (apart : Apart n R W) (h : Reached n R W first s) :
    s.race = false := by
  rw [Bool.eq_false_iff]
  intro race
  simp only [Threads.race, List.any_eq_true, List.mem_range, h.count, Bool.and_eq_true,
    bne_iff_ne] at race
  obtain ⟨i, hi, j, hj, ne, clash⟩ := race
  have wi := h.within i hi
  have wj := h.within j hj
  cases ti : s.thread i <;> cases tj : s.thread j <;> rw [ti] at clash wi <;> rw [tj] at clash wj <;>
    simp only [Thread.clashes, beq_iff_eq, Bool.false_eq_true] at clash <;> subst clash
  · exact (apart j i _ hj hi (Ne.symm ne) wj.1).1 wi.1
  · exact (apart i j _ hi hj ne wi.1).1 wj.1
  · exact (apart i j _ hi hj ne wi.1).2 wj.1

theorem Reached.step {first s : Threads α} (apart : Apart n R W) (h : Reached n R W first s) (i : Nat) :
    ∃ s', s.step i = some s' ∧ Reached n R W first s' ∧
      (∀ j, j ≠ i → s'.thread j = s.thread j) ∧
      ∀ k, i < n → (s.thread i).Ends k → (s'.thread i).Ends (k-1) := by
  unfold Threads.step
  rw [h.no_race apart, if_neg (by decide), h.count]
  by_cases hi : i < n
  case neg => exact ⟨s, if_neg hi, h, fun _ _ => rfl, fun _ inside => absurd inside hi⟩
  rw [if_pos hi]
  have within := h.within i hi
  have same := h.same i hi
  cases ti : s.thread i with
  | undefined => rw [ti] at within; exact within.elim
  | done =>
    rw [ti] at within same
    refine ⟨_, rfl, ⟨rfl, fun j hj => ?_, fun j hj => ?_, h.rest⟩, fun j ne => if_neg ne,
      fun k _ _ => ?_⟩
    · by_cases e : j = i
      · subst e; simpa using within
      · simpa [e] using h.within j hj
    · by_cases e : j = i
      · subst e; simpa using same
      · simpa [e] using h.same j hj
    · simp only [if_true]
      cases k - 1 <;> trivial
  | load a next =>
    rw [ti] at within same
    refine ⟨_, rfl, ⟨rfl, fun j hj => ?_, fun j hj => ?_, h.rest⟩, fun j ne => if_neg ne,
      fun k _ ends => ?_⟩
    · by_cases e : j = i
      · subst e; simpa using within.2
      · simpa [e] using h.within j hj
    · by_cases e : j = i
      · subst e; simpa using same
      · simpa [e] using h.same j hj
    · cases k with
      | zero => exact ends.elim
      | succ k => simpa using ends (s.memory a)
  | store a x next =>
    rw [ti] at within same
    -- The other threads do not use this address.
    have keeps : ∀ j < n, j ≠ i → ∀ b, R j b ∨ W j b → s.memory b = (s.memory.set a x) b := by
      intro j hj ne b used
      rw [Flat.set, if_neg]
      rintro rfl
      have := apart i j b hi hj (Ne.symm ne) within.1
      exact used.elim this.1 this.2
    refine ⟨_, rfl, ⟨rfl, fun j hj => ?_, fun j hj => ?_, fun b outside => ?_⟩,
      fun j ne => if_neg ne, fun k _ ends => ?_⟩
    · by_cases e : j = i
      · subst e; simpa using within.2
      · simpa [e] using (Thread.alone_congr _ _ _ (keeps j hj e) (h.within j hj)).1
    · by_cases e : j = i
      · subst e; simpa using same
      · intro b used
        simp only [if_neg e]
        rw [← h.same j hj b used]
        exact ((Thread.alone_congr _ _ _ (keeps j hj e) (h.within j hj)).2 b used).symm
    · simp only [Flat.set]
      rw [if_neg, h.rest b outside]
      rintro rfl
      exact outside i hi within.1
    · cases k with
      | zero => exact ends.elim
      | succ k => simpa using ends

-- If each thread gets enough turns, in any order, every access has a meaning, no
-- race occurs and all threads end. Then each address has what its own thread
-- stores there without the others.
theorem race_free (first : Threads α) (apart : Apart first.count R W)
    (within : ∀ i < first.count, (first.thread i).Within (R i) (W i) first.memory) (turns : List Nat)
    (enough : ∀ i < first.count, (first.thread i).Ends (turns.count i)) :
    ∃ m, first.run turns = some m ∧
      (∀ i < first.count, ∀ a, W i a → m a = (first.thread i).alone first.memory a) ∧
      ∀ a, (∀ i < first.count, ¬ W i a) → m a = first.memory a := by
  suffices ∀ s, Reached first.count R W first s → ∃ s', turns.foldlM Threads.step s = some s' ∧
      Reached first.count R W first s' ∧
      ∀ i < first.count, ∀ k, (s.thread i).Ends k → (s'.thread i).Ends (k - turns.count i) by
    obtain ⟨s, run, reached, ends⟩ :=
      this first ⟨rfl, within, fun _ _ _ _ => rfl, fun _ _ => rfl⟩
    have done : ∀ i < first.count, s.thread i = .done := by
      intro i hi
      have ends := ends i hi _ (enough i hi)
      rw [Nat.sub_self] at ends
      have within := reached.within i hi
      cases ti : s.thread i with
      | done => rfl
      | undefined => rw [ti] at within; exact within.elim
      | _ => rw [ti] at ends; exact ends.elim
    refine ⟨s.memory, ?_, fun i hi a own => ?_, reached.rest⟩
    · simp only [Threads.run, run, Option.bind_eq_bind, Option.bind_some]
      rw [if_pos]
      simp only [List.all_eq_true, List.mem_range]
      intro i hi
      rw [done i hi]
      rfl
    · have same := reached.same i hi a (.inr own)
      rwa [done i hi] at same
  clear enough
  induction turns with
  | nil => exact fun s h => ⟨s, rfl, h, fun i _ k h => by simpa using h⟩
  | cons i turns ih =>
    intro s h
    obtain ⟨s1, eq, reached, others, ends⟩ := h.step apart i
    obtain ⟨s2, run, reached, more⟩ := ih s1 reached
    refine ⟨s2, by rw [List.foldlM_cons, eq]; exact run, reached, fun j hj k h => ?_⟩
    by_cases e : j = i
    · subst e
      have := more j hj _ (ends k hj h)
      rwa [List.count_cons_self, Nat.add_comm, Nat.sub_add_eq]
    · rw [List.count_cons_of_ne (Ne.symm e)]
      exact more j hj k (by rwa [others j e])

end Scone
