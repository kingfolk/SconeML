/- Stages that use one memory at the same time, each with many threads. Their loads and
stores can come in every order that the rule of a run allows. If each stage waits for the
earlier ones that use the same addresses, all orders lead to the memory that the stages
leave when they run one after another. -/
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

-- The next access: whether it is a store, and its address.
def Thread.access : Thread α → Option (Bool × Nat)
  | .load a _ => some (false, a)
  | .store a _ _ => some (true, a)
  | _ => none

-- The threads of one stage.
structure Work (α : Type) where
  count : Nat
  thread : Nat → Thread α                      -- those below the count

def Work.ended (w : Work α) : Bool := (List.range w.count).all fun i => (w.thread i).ended

def Work.move (w : Work α) (i : Nat) (t : Thread α) : Work α :=
  { w with thread := fun j => if j = i then t else w.thread j }

structure Shared (α : Type) where
  memory : Flat α
  stages : List (Work α)

def Shared.ended (s : Shared α) (k : Nat) : Bool := s.stages[k]?.all Work.ended

-- A thread is given by the number of its stage and its own number.
def Shared.thread (s : Shared α) (x : Nat × Nat) : Option (Thread α) :=
  s.stages[x.1]?.bind fun w => if x.2 < w.count then some (w.thread x.2) else none

-- Says whether the stage k may access an address now: which stages have ended, then k,
-- whether the access is a store, and the address.
abbrev Rule := (Nat → Bool) → Nat → Bool → Nat → Bool

def Shared.free (rule : Rule) (s : Shared α) (k : Nat) (t : Thread α) : Bool :=
  t.access.all fun (store, a) => rule s.ended k store a

-- The accesses that can come next, each with its thread.
def Shared.next (rule : Rule) (s : Shared α) : List ((Nat × Nat) × Bool × Nat) :=
  (s.stages.zipIdx.flatMap fun (w, k) => (List.range w.count).map (k, ·)).filterMap fun x =>
    (s.thread x).bind fun t => if s.free rule x.1 t then t.access.map (x, ·) else none

-- Two threads are about to access one address, and at least one of them stores.
def Shared.race (rule : Rule) (s : Shared α) : Bool :=
  let all := s.next rule
  all.any fun (x, store, a) => all.any fun (y, store', b) => x != y && a == b && (store || store')

-- A thread does its next access, or waits if the rule does not allow it yet. A race is
-- undefined behavior.
def Shared.step (rule : Rule) (s : Shared α) (x : Nat × Nat) : Option (Shared α) :=
  if s.race rule then none else match s.thread x with
    | none => some s
    | some t => if s.free rule x.1 t then
        (t.step s.memory).map fun (m, t') => ⟨m, s.stages.modify x.1 (·.move x.2 t')⟩
      else some s

-- These threads get a turn, one after another.
def Shared.run (rule : Rule) (s : Shared α) (turns : List (Nat × Nat)) : Option (Shared α) :=
  turns.foldlM (Shared.step rule) s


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

theorem Thread.Within.access {R W : Nat → Prop} {t : Thread α} {m : Flat α} {store : Bool} {a : Nat} (h : t.Within R W m)
    (next : t.access = some (store, a)) : t.ended = false ∧ if store then W a else R a := by
  cases t with
  | done | undefined => cases next
  | load b f => cases next; exact ⟨rfl, h.1⟩
  | store b x t => cases next; exact ⟨rfl, h.1⟩

/-! ## Stages one after another -/

-- The addresses that the threads of a stage load from and store to.
structure Area where
  loads : Nat → Nat → Prop
  stores : Nat → Nat → Prop

-- No thread stores to an address that another thread of the stage uses.
def Area.Apart (r : Area) (n : Nat) : Prop :=
  ∀ i j a, i < n → j < n → i ≠ j → r.stores i a → ¬ r.loads j a ∧ ¬ r.stores j a

-- What a stage leaves in the memory: each address has what its own thread stores there
-- without the others.
structure Work.Leaves (w : Work α) (r : Area) (m m' : Flat α) : Prop where
  own : ∀ i < w.count, ∀ a, r.stores i a → m' a = (w.thread i).alone m a
  rest : ∀ a, (∀ i < w.count, ¬ r.stores i a) → m' a = m a

theorem Work.leaves (w : Work α) (r : Area) (apart : r.Apart w.count) (m : Flat α) : ∃ m', w.Leaves r m m' := by
  classical
  refine ⟨fun a => if h : ∃ i, i < w.count ∧ r.stores i a then (w.thread h.choose).alone m a else m a, ?_, ?_⟩
  · intro i hi a own
    have h : ∃ i, i < w.count ∧ r.stores i a := ⟨i, hi, own⟩
    have same : h.choose = i := Decidable.byContradiction fun ne =>
      (apart _ i a h.choose_spec.1 hi ne h.choose_spec.2).2 own
    simp only [dif_pos h, same]
  · intro a none_
    exact dif_neg fun ⟨i, hi, own⟩ => none_ i hi own

-- From the first memory to the second, if each stage starts after the one before it.
inductive Serial : List (Work α) → List Area → Flat α → Flat α → Prop
  | done : Serial [] [] m m
  | next {w : Work α} {r : Area} {ws : List (Work α)} {rs : List Area} {m m1 m2 : Flat α} (apart : r.Apart w.count)
      (within : ∀ i < w.count, (w.thread i).Within (r.loads i) (r.stores i) m)
      (leaves : w.Leaves r m m1) (rest : Serial ws rs m1 m2) : Serial (w :: ws) (r :: rs) m m2

theorem Work.Leaves.ended {w : Work α} {r : Area} {m m' : Flat α} (h : w.Leaves r m m') (ended : w.ended = true) :
    m' = m := by
  simp only [Work.ended, List.all_eq_true, List.mem_range] at ended
  funext a
  by_cases own : ∃ i, i < w.count ∧ r.stores i a
  · obtain ⟨i, hi, own⟩ := own
    rw [h.own i hi a own]
    have := ended i hi
    cases t : w.thread i <;> simp_all [Thread.ended, Thread.alone]
  · exact h.rest a fun i hi own' => own ⟨i, hi, own'⟩

theorem Serial.ended {ws : List (Work α)} {rs : List Area} {m m' : Flat α} (h : Serial ws rs m m')
    (ended : ∀ w ∈ ws, w.ended = true) : m = m' := by
  induction h with
  | done => rfl
  | next _ _ leaves _ ih =>
    rw [← leaves.ended (ended _ List.mem_cons_self)]
    exact ih fun w hw => ended w (List.mem_cons_of_mem _ hw)

theorem Serial.count {ws : List (Work α)} {rs : List Area} {m m' : Flat α} (h : Serial ws rs m m') :
    ws.length = rs.length := by
  induction h with
  | done => rfl
  | next _ _ _ _ ih => simpa using ih

theorem Serial.get {ws : List (Work α)} {rs : List Area} {m m' : Flat α} (h : Serial ws rs m m') (k : Nat)
    (w : Work α) (at_ : ws[k]? = some w) : ∃ r before, rs[k]? = some r ∧ r.Apart w.count ∧
      ∀ i < w.count, (w.thread i).Within (r.loads i) (r.stores i) before := by
  induction h generalizing k with
  | done => simp at at_
  | next apart within _ _ ih =>
    cases k with
    | zero => cases at_; exact ⟨_, _, rfl, apart, within⟩
    | succ k => exact ih k (by simpa using at_)

/-! ## Stages that overlap

`Serial` holds after each access, always with the same last memory: a stage that has begun
counts with what its threads still do. -/

-- No earlier stage that has not ended uses this address, or it only loads from it too.
def Clear (ws : List (Work α)) (rs : List Area) (k : Nat) (store : Bool) (a : Nat) : Prop :=
  ∀ j < k, ∀ v r, ws[j]? = some v → rs[j]? = some r → v.ended = false →
    ∀ i, ¬ r.stores i a ∧ (store = true → ¬ r.loads i a)

theorem Clear.tail {w : Work α} {r : Area} (h : Clear (w :: ws) (r :: rs) (k+1) store a) : Clear ws rs k store a :=
  fun j hj v r' hv hr => h (j+1) (by omega) v r' (by simpa using hv) (by simpa using hr)

private theorem Clear.same {w : Work α} {r : Area} {m m' : Flat α} (h : Clear (w :: ws) (r :: rs) (k+1) store a)
    (leaves : w.Leaves r m m') : m' a = m a := by
  cases ended : w.ended with
  | true => rw [leaves.ended ended]
  | false => exact leaves.rest a fun i _ => (h 0 (by omega) w r rfl rfl ended i).1

-- The thread i of the stage k loads.
theorem Serial.loaded {ws : List (Work α)} {rs : List Area} {m last : Flat α} (h : Serial ws rs m last) (k i : Nat)
    (w : Work α) (at_ : ws[k]? = some w) (inside : i < w.count) (a : Nat) (next : α → Thread α)
    (thread : w.thread i = .load a next) (clear : Clear ws rs k false a) :
    Serial (ws.modify k (·.move i (next (m a)))) rs m last := by
  induction h generalizing k with
  | done => simp at at_
  | @next w' r ws rs m m1 last apart within leaves rest ih =>
    cases k with
    | zero =>
      obtain rfl : w' = w := by simpa using at_
      refine .next apart (fun j hj => ?_) ⟨fun j hj b own => ?_, leaves.rest⟩ rest
      · by_cases e : j = i
        · subst e
          have := within j hj
          rw [thread] at this
          simpa [Work.move] using this.2
        · simpa [Work.move, e] using within j hj
      · rw [leaves.own j hj b own]
        by_cases e : j = i
        · subst e; simp [Work.move, thread, Thread.alone]
        · simp [Work.move, e]
    | succ k =>
      have := ih k (by simpa using at_) clear.tail
      rw [clear.same leaves] at this
      exact .next apart within leaves this

-- It stores.
theorem Serial.stored {ws : List (Work α)} {rs : List Area} {m last : Flat α} (h : Serial ws rs m last) (k i : Nat)
    (w : Work α) (at_ : ws[k]? = some w) (inside : i < w.count) (a : Nat) (x : α) (next : Thread α)
    (thread : w.thread i = .store a x next) (clear : Clear ws rs k true a) :
    Serial (ws.modify k (·.move i next)) rs (m.set a x) last := by
  induction h generalizing k with
  | done => simp at at_
  | @next w' r ws rs m m1 last apart within leaves rest ih =>
    cases k with
    | zero =>
      obtain rfl : w' = w := by simpa using at_
      have mine := within i inside
      rw [thread] at mine
      -- The other threads do not use this address.
      have keeps : ∀ j < w'.count, j ≠ i → ∀ b, r.loads j b ∨ r.stores j b → m b = (m.set a x) b := by
        intro j hj ne b used
        rw [Flat.set, if_neg]
        rintro rfl
        have := apart i j b inside hj (Ne.symm ne) mine.1
        exact used.elim this.1 this.2
      refine .next apart (fun j hj => ?_) ⟨fun j hj b own => ?_, fun b outside => ?_⟩ rest
      · by_cases e : j = i
        · subst e; simpa [Work.move] using mine.2
        · simpa [Work.move, e] using (Thread.alone_congr _ _ _ (keeps j hj e) (within j hj)).1
      · rw [leaves.own j hj b own]
        by_cases e : j = i
        · subst e; simp [Work.move, thread, Thread.alone]
        · simpa [Work.move, e] using (Thread.alone_congr _ _ _ (keeps j hj e) (within j hj)).2 b (.inr own)
      · rw [leaves.rest b outside, Flat.set, if_neg]
        rintro rfl
        exact outside i inside mine.1
    | succ k =>
      have after := ih k (by simpa using at_) clear.tail
      cases ended : w'.ended with
      | true =>
        have done := ended
        simp only [Work.ended, List.all_eq_true, List.mem_range] at done
        have finished : ∀ j < w'.count, w'.thread j = .done := fun j hj => by
          have := done j hj
          cases t : w'.thread j <;> simp_all [Thread.ended]
        obtain rfl := leaves.ended ended
        refine .next apart (fun j hj => by rw [finished j hj]; trivial)
          ⟨fun j hj b _ => by rw [finished j hj]; rfl, fun _ _ => rfl⟩ after
      | false =>
        have free := clear 0 (by omega) w' r rfl rfl ended
        have keeps : ∀ j, ∀ b, r.loads j b ∨ r.stores j b → m b = (m.set a x) b := by
          intro j b used
          rw [Flat.set, if_neg]
          rintro rfl
          exact used.elim ((free j).2 rfl) (free j).1
        refine .next apart (fun j hj => (Thread.alone_congr _ _ _ (keeps j) (within j hj)).1)
          ⟨fun j hj b own => ?_, fun b outside => ?_⟩ after
        · rw [← (Thread.alone_congr _ _ _ (keeps j) (within j hj)).2 b (.inr own), ← leaves.own j hj b own,
            Flat.set, if_neg]
          rintro rfl
          exact (free j).1 own
        · simp only [Flat.set]
          split
          · rfl
          · exact leaves.rest b outside

-- What the rule has to say for that.
def Rule.Guards (rule : Rule) (rs : List Area) : Prop :=
  ∀ ended k store a, rule ended k store a = true → ∀ r i, rs[k]? = some r → (if store then r.stores i a else r.loads i a) →
    ∀ j < k, ended j = false → ∀ r', rs[j]? = some r' → ∀ n, ¬ r'.stores n a ∧ (store = true → ¬ r'.loads n a)

private theorem Serial.clear {s : Shared α} {rs : List Area} {last : Flat α} (h : Serial s.stages rs s.memory last)
    {rule : Rule} (guards : rule.Guards rs) {x : Nat × Nat} {t : Thread α} (thread : s.thread x = some t)
    (free : s.free rule x.1 t = true) (next : t.access = some (store, a)) :
    ∃ w, s.stages[x.1]? = some w ∧ x.2 < w.count ∧ w.thread x.2 = t ∧ Clear s.stages rs x.1 store a := by
  obtain ⟨w, at_, inside⟩ := Option.bind_eq_some_iff.mp thread
  split at inside
  · rename_i below
    cases inside
    refine ⟨w, at_, below, rfl, fun j hj v r hv hr running => ?_⟩
    obtain ⟨r', before, hr', _, within⟩ := h.get x.1 w at_
    have mine := ((within x.2 below).access next).2
    simp only [Shared.free, next, Option.all_some] at free
    exact guards _ _ _ _ free r' x.2 hr' mine j hj (by simpa [Shared.ended, hv] using running) r hr
  · contradiction

theorem Serial.no_race {s : Shared α} {rs : List Area} {last : Flat α} (h : Serial s.stages rs s.memory last)
    {rule : Rule} (guards : rule.Guards rs) : s.race rule = false := by
  -- Of two accesses, take the one of the earlier stage first.
  have ordered : ∀ (x y : Nat × Nat) (t u : Thread α) (store store' : Bool) (a : Nat), x.1 ≤ y.1 → x ≠ y →
      s.thread x = some t → s.thread y = some u → s.free rule x.1 t = true → s.free rule y.1 u = true →
      t.access = some (store, a) → u.access = some (store', a) → store = false ∧ store' = false := by
    intro x y t u store store' a le ne ht hu free free' next next'
    obtain ⟨w, hw, hi, rfl, _⟩ := h.clear guards ht free next
    obtain ⟨v, hv, hj, rfl, clear⟩ := h.clear guards hu free' next'
    obtain ⟨r, _, hr, apart, within⟩ := h.get x.1 w hw
    obtain ⟨running, mine⟩ := (within x.2 hi).access next
    rcases Nat.lt_or_eq_of_le le with lt | eq
    · have alive : w.ended = false := by
        rw [Bool.eq_false_iff]
        intro ended
        simp only [Work.ended, List.all_eq_true, List.mem_range] at ended
        rw [ended x.2 hi] at running
        cases running
      have apart := clear x.1 lt w r hw hr alive x.2
      cases store with
      | true => exact absurd mine apart.1
      | false =>
        cases store' with
        | true => exact absurd mine (apart.2 rfl)
        | false => exact ⟨rfl, rfl⟩
    · rw [← eq] at hv
      obtain rfl := Option.some.inj (hw.symm.trans hv)
      obtain ⟨_, theirs⟩ := (within y.2 hj).access next'
      have differ : x.2 ≠ y.2 := fun e => ne (Prod.ext eq e)
      cases store with
      | true =>
        have := apart _ _ a hi hj differ mine
        cases store' with
        | true => exact absurd theirs this.2
        | false => exact absurd theirs this.1
      | false =>
        cases store' with
        | true => exact absurd mine (apart _ _ a hj hi (Ne.symm differ) theirs).1
        | false => exact ⟨rfl, rfl⟩
  rw [Bool.eq_false_iff]
  intro race
  simp only [Shared.race, List.any_eq_true, Bool.and_eq_true, bne_iff_ne, beq_iff_eq, Bool.or_eq_true] at race
  obtain ⟨⟨x, store, a⟩, hx, ⟨y, store', b⟩, hy, ⟨ne, same⟩, stores⟩ := race
  dsimp only at ne same stores
  subst same
  have parts : ∀ {x : Nat × Nat} {store : Bool}, (x, store, a) ∈ s.next rule →
      ∃ t, s.thread x = some t ∧ s.free rule x.1 t = true ∧ t.access = some (store, a) := by
    intro x store hx
    obtain ⟨z, _, hz⟩ := List.mem_filterMap.mp hx
    obtain ⟨t, ht, hz⟩ := Option.bind_eq_some_iff.mp hz
    split at hz
    · rename_i free
      obtain ⟨_, next, eq⟩ := Option.map_eq_some_iff.mp hz
      cases eq
      exact ⟨t, ht, free, next⟩
    · contradiction
  obtain ⟨t, ht, free, next⟩ := parts hx
  obtain ⟨u, hu, free', next'⟩ := parts hy
  rcases Nat.le_total x.1 y.1 with le | le
  · have := ordered x y t u _ _ _ le ne ht hu free free' next next'
    simp [this] at stores
  · have := ordered y x u t _ _ _ le (Ne.symm ne) hu ht free' free next' next
    simp [this] at stores

private theorem modify_get (ws : List (Work α)) (k i : Nat) (t : Thread α) (y : Nat) :
    (ws.modify k (·.move i t))[y]? = ws[y]?.map fun w => if k = y then w.move i t else w := by
  rw [List.getElem?_modify]
  rfl

-- The other threads stay as they are.
theorem Shared.moved (s : Shared α) (x : Nat × Nat) (m : Flat α) (t : Thread α) (y : Nat × Nat) :
    Shared.thread ⟨m, s.stages.modify x.1 (·.move x.2 t)⟩ y =
      (s.thread y).map fun u => if y = x then t else u := by
  simp only [Shared.thread, modify_get]
  cases s.stages[y.1]? with
  | none => rfl
  | some w =>
    simp only [Option.map_some, Option.bind_some]
    by_cases stage : x.1 = y.1
    · simp only [if_pos stage, Work.move]
      split
      · by_cases own : y.2 = x.2
        · simp [Prod.ext stage.symm own]
        · have : y ≠ x := fun eq => own (congrArg Prod.snd eq)
          simp [own, this]
      · rfl
    · have : y ≠ x := fun eq => stage (congrArg Prod.fst eq).symm
      simp only [if_neg stage, if_neg this]
      split <;> rfl

-- The same threads, and none of them has more to do than before.
def Shared.Later (s s' : Shared α) : Prop :=
  ∀ y, ∃ f : Thread α → Thread α, s'.thread y = (s.thread y).map f ∧ ∀ t, s.thread y = some t → ∀ n, t.Ends n → (f t).Ends n

theorem Shared.Later.same (s : Shared α) : s.Later s :=
  fun y => ⟨id, by simp, fun _ _ _ h => h⟩

theorem Shared.Later.trans {s s' s'' : Shared α} (h : s.Later s') (h' : s'.Later s'') : s.Later s'' := by
  intro y
  obtain ⟨f, eq, ends⟩ := h y
  obtain ⟨g, eq', ends'⟩ := h' y
  exact ⟨g ∘ f, by rw [eq', eq, Option.map_map], fun t ht n e => ends' (f t) (by rw [eq, ht]; rfl) n (ends t ht n e)⟩

-- One turn has a meaning, and the serial execution still leads to the same memory.
theorem Shared.step_sound {s : Shared α} {rs : List Area} {last : Flat α} (h : Serial s.stages rs s.memory last)
    {rule : Rule} (guards : rule.Guards rs) (x : Nat × Nat) :
    ∃ s', s.step rule x = some s' ∧ Serial s'.stages rs s'.memory last ∧
      s.Later s' ∧ ∀ t, s.thread x = some t → s.free rule x.1 t = true →
        ∃ t', s'.thread x = some t' ∧ ∀ n, t.Ends n → t'.Ends (n-1) := by
  unfold Shared.step
  rw [h.no_race guards, if_neg (by decide)]
  cases thread : s.thread x with
  | none => exact ⟨s, rfl, h, .same s, nofun⟩
  | some t =>
    dsimp only
    split
    case isFalse blocked =>
      exact ⟨s, rfl, h, .same s, fun u hu free => by cases hu; exact absurd free blocked⟩
    case isTrue free =>
    -- The threads after the access.
    have moved (m : Flat α) (t' : Thread α) (less : ∀ n, t.Ends n → t'.Ends (n-1)) :
        s.Later ⟨m, s.stages.modify x.1 (·.move x.2 t')⟩ ∧ ∀ u, some t = some u → s.free rule x.1 u = true →
          ∃ u', Shared.thread ⟨m, s.stages.modify x.1 (·.move x.2 t')⟩ x = some u' ∧ ∀ n, u.Ends n → u'.Ends (n-1) := by
      refine ⟨fun y => ⟨_, s.moved x m t' y, fun u hu n e => ?_⟩, fun u hu _ => ⟨t', by simp [s.moved, thread], ?_⟩⟩
      · split
        · rename_i eq
          rw [eq, thread] at hu
          cases hu
          exact (less n e).more (by omega)
        · exact e
      · cases hu
        exact less
    cases next : t with
    | undefined =>
      obtain ⟨w, hw, hi⟩ := Option.bind_eq_some_iff.mp thread
      split at hi
      · rename_i below
        cases hi
        obtain ⟨_, _, _, _, within⟩ := h.get x.1 w hw
        have := within x.2 below
        rw [next] at this
        exact this.elim
      · contradiction
    | done =>
      subst next
      refine ⟨_, rfl, ?_, moved _ _ fun n _ => by cases n - 1 <;> trivial⟩
      have same : s.stages.modify x.1 (·.move x.2 .done) = s.stages := by
        apply List.ext_getElem?
        intro k
        rw [modify_get]
        cases hk : s.stages[k]? with
        | none => rfl
        | some w =>
          simp only [Option.map_some, Option.some.injEq]
          split
          · rename_i eq
            subst eq
            simp only [Shared.thread, hk, Option.bind_some] at thread
            split at thread
            · simp only [Work.move]
              congr 1
              funext j
              split
              · rename_i eq
                rw [eq]
                exact (Option.some.inj thread).symm
              · rfl
            · contradiction
          · rfl
      show Serial (s.stages.modify x.1 (·.move x.2 .done)) rs s.memory last
      rw [same]
      exact h
    | load a f =>
      subst next
      obtain ⟨w, hw, hi, eq, clear⟩ := h.clear guards thread free rfl
      exact ⟨_, rfl, h.loaded x.1 x.2 w hw hi a f eq clear, moved _ _ fun n e => by
        cases n with
        | zero => exact e.elim
        | succ n => exact e _⟩
    | store a v f =>
      subst next
      obtain ⟨w, hw, hi, eq, clear⟩ := h.clear guards thread free rfl
      exact ⟨_, rfl, h.stored x.1 x.2 w hw hi a v f eq clear, moved _ _ fun n e => by
        cases n with
        | zero => exact e.elim
        | succ n => exact e⟩

/-- Any number of turns, in any order, has a meaning: no race occurs and no thread does
anything undefined. When all threads have ended, the memory is the one that the stages leave
one after another. -/
theorem race_free {s : Shared α} {rs : List Area} {last : Flat α} (h : Serial s.stages rs s.memory last)
    {rule : Rule} (guards : rule.Guards rs) (turns : List (Nat × Nat)) :
    ∃ s', s.run rule turns = some s' ∧ Serial s'.stages rs s'.memory last ∧
      (s'.stages.all Work.ended = true → s'.memory = last) := by
  suffices ∃ s', s.run rule turns = some s' ∧ Serial s'.stages rs s'.memory last by
    obtain ⟨s', run, serial⟩ := this
    exact ⟨s', run, serial, fun ended => serial.ended (List.all_eq_true.mp ended)⟩
  induction turns generalizing s with
  | nil => exact ⟨s, rfl, h⟩
  | cons x turns ih =>
    obtain ⟨s1, eq, serial, _⟩ := s.step_sound h guards x
    obtain ⟨s2, run, serial⟩ := ih serial
    exact ⟨s2, by rw [Shared.run, List.foldlM_cons, eq]; exact run, serial⟩

/-! ## Every run ends -/

-- An access does not wait if all earlier stages have ended.
def Rule.Goes (rule : Rule) : Prop :=
  ∀ ended k store a, (∀ j < k, ended j = true) → rule ended k store a = true

-- Each thread gets a turn again and again.
def Shared.Fair (s : Shared α) (turns : Nat → Nat × Nat) : Prop :=
  ∀ x, (s.thread x).isSome → ∀ n, ∃ m, n ≤ m ∧ turns m = x

private theorem Serial.finished {s : Shared α} {rs : List Area} {last : Flat α} (h : Serial s.stages rs s.memory last)
    (k : Nat) (done : ∀ i t, s.thread (k, i) = some t → t.Ends 0) : s.ended k = true := by
  unfold Shared.ended
  cases hk : s.stages[k]? with
  | none => rfl
  | some w =>
    simp only [Option.all_some, Work.ended, List.all_eq_true, List.mem_range]
    intro i hi
    obtain ⟨_, _, _, _, within⟩ := h.get k w hk
    have within := within i hi
    have := done i (w.thread i) (by simp [Shared.thread, hk, hi])
    cases t : w.thread i <;> rw [t] at this within <;> first | rfl | exact this.elim | exact within.elim

theorem run_ends {s : Shared α} {rs : List Area} {last : Flat α} (h : Serial s.stages rs s.memory last)
    {rule : Rule} (guards : rule.Guards rs) (goes : rule.Goes)
    (bound : ∀ x t, s.thread x = some t → ∃ n, t.Ends n) (turns : Nat → Nat × Nat) (fair : s.Fair turns) :
    ∃ n s', s.run rule ((List.range n).map turns) = some s' ∧ s'.stages.all Work.ended = true ∧ s'.memory = last := by
  -- The state after n turns.
  let At (n : Nat) (s' : Shared α) := s.run rule ((List.range n).map turns) = some s' ∧
    Serial s'.stages rs s'.memory last ∧ s.Later s'
  have next (n : Nat) (s1 : Shared α) (h1 : At n s1) : ∃ s2, At (n+1) s2 ∧ s1.Later s2 ∧
      ∀ t, s1.thread (turns n) = some t → s1.free rule (turns n).1 t = true →
        ∃ t', s2.thread (turns n) = some t' ∧ ∀ n, t.Ends n → t'.Ends (n-1) := by
    obtain ⟨run, serial, later⟩ := h1
    obtain ⟨s2, step, serial, more, less⟩ := s1.step_sound serial guards (turns n)
    refine ⟨s2, ⟨?_, serial, later.trans more⟩, more, less⟩
    rw [Shared.run, List.range_succ, List.map_append, List.foldlM_append]
    exact (congrArg (Option.bind · _) run).trans (by simp [step])
  have reach (m n : Nat) (le : n ≤ m) (s1 : Shared α) (h1 : At n s1) : ∃ s2, At m s2 ∧ s1.Later s2 := by
    induction m with
    | zero => exact ⟨s1, by rwa [show n = 0 by omega] at h1, .same s1⟩
    | succ m ih =>
      by_cases eq : n = m + 1
      · exact ⟨s1, eq ▸ h1, .same s1⟩
      · obtain ⟨s2, h2, later⟩ := ih (by omega)
        obtain ⟨s3, h3, more, _⟩ := next m s2 h2
        exact ⟨s3, h3, later.trans more⟩
  -- The stages before k have ended.
  let Before (k : Nat) (s' : Shared α) := ∀ x t, x.1 < k → s'.thread x = some t → t.Ends 0
  have keeps (s1 s2 : Shared α) (later : s1.Later s2) (x : Nat × Nat) (done : ∀ t, s1.thread x = some t → t.Ends 0) :
      ∀ t, s2.thread x = some t → t.Ends 0 := by
    intro t ht
    obtain ⟨f, eq, ends⟩ := later x
    rw [eq] at ht
    obtain ⟨u, hu, rfl⟩ := Option.map_eq_some_iff.mp ht
    exact ends u hu 0 (done u hu)
  -- Then each thread of the stage k ends.
  have thread (x : Nat × Nat) (b n : Nat) (s1 : Shared α) (h1 : At n s1) (before : Before x.1 s1)
      (left : ∀ t, s1.thread x = some t → t.Ends b) :
      ∃ m s2, At m s2 ∧ s1.Later s2 ∧ ∀ t, s2.thread x = some t → t.Ends 0 := by
    induction b generalizing n s1 with
    | zero => exact ⟨n, s1, h1, .same s1, left⟩
    | succ b ih =>
      cases at_ : s1.thread x with
      | none => exact ⟨n, s1, h1, .same s1, by simp [at_]⟩
      | some t =>
        obtain ⟨f, eq, _⟩ := h1.2.2 x
        obtain ⟨m, le, turn⟩ := fair x (by rw [eq] at at_; cases e : s.thread x <;> simp_all) n
        obtain ⟨s2, h2, later⟩ := reach m n le s1 h1
        obtain ⟨g, eq, ends⟩ := later x
        rw [at_, Option.map_some] at eq
        obtain ⟨s3, h3, more, less⟩ := next m s2 h2
        rw [turn] at less
        have earlier : Before x.1 s2 := fun y u lt => keeps s1 s2 later y (fun t => before y t lt) u
        obtain ⟨t', ht', less⟩ := less (g t) eq (by
          unfold Shared.free
          cases (g t).access with
          | none => rfl
          | some a => exact goes _ _ _ _ fun j hj => h2.2.1.finished j fun i u hu => earlier (j, i) u hj hu)
        obtain ⟨m', s4, h4, final, done⟩ := ih (m+1) s3 h3
          (fun y u lt => keeps s2 s3 more y (fun t => earlier y t lt) u)
          (fun u hu => by rw [ht'] at hu; cases hu; exact less _ (ends t at_ _ (left t at_)))
        exact ⟨m', s4, h4, (later.trans more).trans final, done⟩
  have stage (k c : Nat) : (∃ n s1, At n s1 ∧ Before k s1) →
      ∃ n s1, At n s1 ∧ Before k s1 ∧ ∀ i t, i < c → s1.thread (k, i) = some t → t.Ends 0 := by
    intro ⟨n, s1, h1, before⟩
    induction c with
    | zero => exact ⟨n, s1, h1, before, by simp⟩
    | succ c ih =>
      obtain ⟨n2, s2, h2, before, some_⟩ := ih
      have limit : ∃ b, ∀ t, s2.thread (k, c) = some t → t.Ends b := by
        obtain ⟨f, eq, ends⟩ := h2.2.2 (k, c)
        cases at_ : s.thread (k, c) with
        | none => exact ⟨0, by simp [eq, at_]⟩
        | some t =>
          obtain ⟨b, hb⟩ := bound _ t at_
          exact ⟨b, fun u hu => by rw [eq, at_] at hu; cases hu; exact ends t at_ b hb⟩
      obtain ⟨b, left⟩ := limit
      obtain ⟨n3, s3, h3, later, done⟩ := thread (k, c) b n2 s2 h2 before left
      refine ⟨n3, s3, h3, fun y u lt => keeps s2 s3 later y (fun t => before y t lt) u, fun i t hi ht => ?_⟩
      by_cases e : i = c
      · subst e; exact done t ht
      · exact keeps s2 s3 later (k, i) (fun t => some_ i t (by omega)) t ht
  have all (k : Nat) : ∃ n s1, At n s1 ∧ Before k s1 := by
    induction k with
    | zero => exact ⟨0, s, ⟨rfl, h, .same s⟩, by simp [Before]⟩
    | succ k ih =>
      obtain ⟨n, s1, h1, before, done⟩ := stage k ((s.stages[k]?.map Work.count).getD 0) ih
      refine ⟨n, s1, h1, fun x t lt ht => ?_⟩
      by_cases e : x.1 = k
      · subst e
        refine done x.2 t ?_ ht
        obtain ⟨f, eq, _⟩ := h1.2.2 x
        rw [eq] at ht
        obtain ⟨u, hu, _⟩ := Option.map_eq_some_iff.mp ht
        obtain ⟨w, hw, hu⟩ := Option.bind_eq_some_iff.mp hu
        split at hu
        · simpa [hw] using ‹_›
        · contradiction
      · exact before x t (by omega) ht
  obtain ⟨n, s1, ⟨run, serial, _⟩, before⟩ := all rs.length
  have ended : ∀ w ∈ s1.stages, w.ended = true := by
    intro w hw
    obtain ⟨k, hk⟩ := List.mem_iff_getElem?.mp hw
    have inside : k < s1.stages.length := (List.getElem?_eq_some_iff.mp hk).1
    have := serial.finished k fun i t ht => before (k, i) t (by rw [← serial.count]; exact inside) ht
    simpa [Shared.ended, hk] using this
  exact ⟨n, s1, run, List.all_eq_true.mpr ended, serial.ended ended⟩

end Scone
