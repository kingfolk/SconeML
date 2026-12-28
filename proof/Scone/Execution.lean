import Scone.Host
import Scone.Metal
import Scone.Source

/- A whole run, in the memory that it got. Metal stages run their shader, host
stages the OCaml text. -/
namespace Scone

open Metal (Buffers)

variable {F : Floats} {t : Element}

-- The host reads the live prefix of each source, and writes the whole result.
def hostReads (s : Stage) (b : Buffers α) : Option (List (List α)) :=
  (List.range s.limits.length).mapM fun k =>
    if s.limit k ≤ b.capacity k then some (List.ofFn fun j : Fin (s.limit k) => b.data k j)
    else none

-- What the binding holds for a host stage.
structure Held where
  element : Element         -- the record of operations
  guard : Int               -- the output length
  terms : Option Int        -- the number of terms of a sum
  tree : Host.Tree

def Held.text (h : Held) : Option String := Host.code h.element h.guard h.terms h.tree

def Stage.device (s : Stage) (held : Held) (order : List Lane) (b : Buffers (t.Number F))
    (capacity : Nat) (old : Storage (t.Number F)) : Option (Storage (t.Number F)) :=
  if s.step.gpu then
    (Metal.shader t s).run b s.step.grid.gy capacity (order.map s.step.grid.globalId) old
  else do
    let out ← Host.stage held.element (← hostReads s b) held.guard held.terms held.tree
    if out.length ≤ capacity then some fun i => out[i]?.getD (old i) else none

private theorem reads_sound (s : Stage) (b : Buffers α) (sources : ∀ k, s.limit k ≤ b.capacity k) :
    hostReads s b = some ((List.range s.limits.length).map
      fun k => List.ofFn fun j : Fin (s.limit k) => b.data k j) :=
  Host.mapM_some _ _ fun k _ => if_pos (sources k)

theorem element_of (F : Floats) (t : Element) : Element.of (t.Number F) = t := by cases t <;> rfl

theorem device_sound (s : Stage) (held : Held) (order : List Lane) (b : Buffers (t.Number F))
    (capacity : Nat) (old : Storage (t.Number F)) (bounded : s.Bounded)
    (text : s.step.gpu = false → held.text = some (emit t s))
    (sources : ∀ k, s.limit k ≤ b.capacity k) (output : s.step.guard ≤ capacity)
    (perm : order.Perm s.step.grid.lanes) :
    s.device held order b capacity old = some (stores s b.data order old) := by
  unfold Stage.device
  cases gpu : s.step.gpu with
  | true =>
    rw [if_pos rfl]
    exact Metal.run_sound s order b capacity old bounded sources output perm
  | false =>
    rw [if_neg (by decide), reads_sound s b sources]
    generalize reads : (List.range s.limits.length).map
      (fun k => List.ofFn fun j : Fin (s.limit k) => b.data k j) = xss
    have source : ∀ k, xss[k]?.getD [] = List.ofFn fun j : Fin (s.limit k) => b.data k j := by
      intro k
      subst reads
      by_cases inside : k < s.limits.length
      · rw [List.getElem?_map, List.getElem?_range inside]
        rfl
      · have : s.limit k = 0 := by simp [Stage.limit, inside]
        simp [inside, this]
    simp only [Option.bind_eq_bind, Option.bind_some]
    rw [Host.stage_sound s gpu bounded xss (fun k => by simp [source k]) held.element held.guard
      held.terms held.tree (by rw [element_of]; exact text gpu)]
    simp only [Option.bind_some, Stage.output, List.length_ofFn, if_pos output]
    congr 1
    funext i
    rw [(stores_sound s b.data order old bounded perm).2 i]
    by_cases active : i < s.step.guard
    · simp only [active, List.getElem?_ofFn, dif_pos, Option.getD_some, if_true]
      apply value_congr s _ _ i active
      intro p k j below _ reads
      have inside := bounded.inside p k j below reads
      simp [fetchFrom, readZero, source k, inside]
    · simp [active]

/-! ## One memory

All private buffers of a run are blocks of one memory. Nothing is known about
its contents when the run starts: a block can come from the pool with the data
of another run. Addresses count numbers, which have 4 bytes in both types. -/

abbrev Flat (α : Type) := Nat → α

variable {α : Type} [Arithmetic α]

-- Where each slot is, and how long. A slot without a block has no elements.
structure Layout where
  start : Nat → Nat
  capacity : Nat → Nat

def Layout.Apart (l : Layout) : Prop :=
  ∀ a b, a ≠ b → ∀ i j, i < l.capacity a → j < l.capacity b → l.start a + i ≠ l.start b + j

def Flat.view (m : Flat α) (l : Layout) (slot : Nat) : Storage α := fun i => m (l.start slot + i)

-- A stage has no meaning if it stores past the end of its output, so only the
-- words of this block can change.
def Flat.store (m : Flat α) (l : Layout) (slot : Nat) (out : Storage α) : Flat α := fun a =>
  if l.start slot ≤ a ∧ a < l.start slot + l.capacity slot then out (a - l.start slot) else m a

def Flat.write (m : Flat α) (l : Layout) (slot : Nat) (xs : List α) : Option (Flat α) :=
  if xs.length ≤ l.capacity slot then
    some (m.store l slot fun i => xs[i]?.getD (m.view l slot i))
  else none

def Flat.read (m : Flat α) (l : Layout) (slot n : Nat) : Option (List α) :=
  if n ≤ l.capacity slot then some (List.ofFn fun i : Fin n => m.view l slot i) else none

def Stage.slot (s : Stage) (k : Nat) : Nat := (s.step.srcs[k]?.map Prod.fst).getD 0

-- The stages in order. If one of them fails, the run has no result.
def launch (held : Nat → Held) (order : Nat → List Lane) (l : Layout) (success : Nat → Bool) :
    List Stage → Nat → Flat (t.Number F) → Option (Flat (t.Number F))
  | [], _, m => some m
  | s :: ss, version, m =>
    if success version then do
      let out ← s.device (held version) (order version)
        ⟨fun k => l.capacity (s.slot k), fun k => m.view l (s.slot k)⟩
        (l.capacity s.step.dst) (m.view l s.step.dst)
      launch held order l success ss (version+1) (m.store l s.step.dst out)
    else none

def load (l : Layout) : List (Datum α) → Nat → Flat α → Option (Flat α)
  | [], _, m => some m
  | d :: ds, i, m => do load l ds (i+1) (← m.write l i d.elements)

-- What a run does with memory: copy the inputs, run the stages, read the result.
def process (p : Plan) (stages : List Stage) (held : Nat → Held) (order : Nat → List Lane)
    (l : Layout) (success : Nat → Bool) (args : List (Datum (t.Number F))) (m : Flat (t.Number F)) : Option (List (t.Number F)) := do
  let m ← load l args 0 m
  let m ← launch held order l success stages 1 m
  m.read l p.slot (size p.shape)

-- The binding sends the text of what it holds to the checker.
def Printed (t : Element) (held : Nat → Held) : List Stage → Nat → Prop
  | [], _ => True
  | s :: ss, version =>
    (s.step.gpu = false → (held version).text = some (emit t s)) ∧ Printed t held ss (version+1)

def Complete (order : Nat → List Lane) : List Stage → Nat → Prop
  | [], _ => True
  | s :: ss, version => (order version).Perm s.step.grid.lanes ∧ Complete order ss (version+1)

-- The data of a slot starts with these words.
def Flat.Has (m : Flat α) (l : Layout) (slot : Nat) (v : List α) : Prop :=
  v.length ≤ l.capacity slot ∧ ∀ i, i < v.length → m.view l slot i = readZero v i

theorem Flat.has_store (m : Flat α) (l : Layout) (slot : Nat) (out : Storage α) (v : List α)
    (room : v.length ≤ l.capacity slot) (same : ∀ i, i < v.length → out i = readZero v i) :
    (m.store l slot out).Has l slot v := by
  refine ⟨room, fun i hi => ?_⟩
  simp only [Flat.view, Flat.store]
  rw [if_pos (by omega), Nat.add_sub_cancel_left, same i hi]

-- A store leaves every other slot as it is.
theorem Flat.keeps (m : Flat α) (l : Layout) (apart : l.Apart) (slot other : Nat) (out : Storage α)
    (ne : other ≠ slot) (v : List α) (h : m.Has l other v) : (m.store l slot out).Has l other v := by
  refine ⟨h.1, fun i hi => ?_⟩
  have := h.1
  rw [← h.2 i hi]
  simp only [Flat.view, Flat.store]
  rw [if_neg]
  intro inside
  exact apart other slot ne i (l.start other + i - l.start slot) (by omega) (by omega) (by omega)

theorem Flat.read_has (m : Flat α) (l : Layout) (slot : Nat) (v : List α) (h : m.Has l slot v) :
    m.read l slot v.length = some v := by
  rw [Flat.read, if_pos h.1]
  congr 1
  apply List.ext_getElem (by simp)
  intro i hi _
  simp only [List.length_ofFn] at hi
  simp [h.2 i hi, readZero, hi]

theorem load_sound (l : Layout) (apart : l.Apart) (args : List (Datum α)) (first : Nat) (m : Flat α)
    (room : ∀ i d, args[i]? = some d → d.elements.length ≤ l.capacity (first + i)) :
    ∃ m', load l args first m = some m' ∧
      (∀ i d, args[i]? = some d → m'.Has l (first + i) d.elements) ∧
      ∀ slot v, slot < first → m.Has l slot v → m'.Has l slot v := by
  induction args generalizing first m with
  | nil => exact ⟨m, rfl, by simp, fun _ _ _ h => h⟩
  | cons d ds ih =>
    have fits := room 0 d rfl
    simp only [Nat.add_zero] at fits
    let m1 := m.store l first fun i => d.elements[i]?.getD (m.view l first i)
    have here : m1.Has l first d.elements := by
      apply Flat.has_store _ _ _ _ _ fits
      intro i hi
      simp [readZero, hi]
    obtain ⟨m', eq, loaded, kept⟩ := ih (first+1) m1 (fun i e he => by
      have := room (i+1) e (by simpa using he)
      rwa [Nat.add_assoc, Nat.add_comm 1 i])
    refine ⟨m', ?_, ?_, ?_⟩
    · simp only [load, Flat.write, if_pos fits]
      exact eq
    · intro i e he
      cases i with
      | zero =>
        simp only [List.getElem?_cons_zero, Option.some.injEq] at he
        subst he
        exact kept first _ (by omega) here
      | succ i =>
        have := loaded i e (by simpa using he)
        rwa [Nat.add_assoc, Nat.add_comm 1 i] at this
    · intro slot v before h
      exact kept slot v (by omega) (Flat.keeps m l apart first slot _ (by omega) v h)

section Launch
variable (g : Graph) (vals : List (Option (Datum (g.element.Number F))))

-- Every slot that the checker knows has its data at the start of its block.
def Stored (env : Slots) (l : Layout) (m : Flat (g.element.Number F)) : Prop :=
  ∀ slot e, env slot = some e → ∃ v, Represents g vals e.content v ∧ m.Has l slot v

-- One stage on the shared memory.
private theorem stage_stored (args : List (Datum (g.element.Number F))) (shapes : List (Option Shape))
    (step : ∀ (r : Nat) (n : Node), g.nodes[r]? = some n → vals[r]?.join = n.value args vals)
    (typed : ∀ r : Nat, shapes[r]?.join = vals[r]?.join.map Datum.shape)
    (env : Slots) (t : Step) (s : Stage) (c : Content) (version : Nat)
    (h : checkStep g shapes env t = some (s, c)) (l : Layout) (apart : l.Apart) (m : Flat (g.element.Number F))
    (stored : Stored g vals env l m) (held : Held) (order : List Lane)
    (room : s.step.guard ≤ l.capacity s.step.dst)
    (text : s.step.gpu = false → held.text = some (emit g.element s))
    (perm : order.Perm s.step.grid.lanes) :
    ∃ out, s.device held order ⟨fun k => l.capacity (s.slot k), fun k => m.view l (s.slot k)⟩
        (l.capacity s.step.dst) (m.view l s.step.dst) = some out ∧
      Stored g vals (env.set t.dst ⟨c, version⟩) l (m.store l s.step.dst out) := by
  obtain ⟨placed, _, _, same, limits⟩ := checkStep_parts g shapes env t s c h
  have bounded := step_bounded g shapes env t s c h
  -- The data of each source, read back from the memory.
  let length (slot : Nat) := (live shapes ((env slot).map Entry.content)).getD 0
  let data (slot : Nat) : List (g.element.Number F) := List.ofFn fun i : Fin (length slot) => m.view l slot i
  have source : ∀ x ∈ t.srcs, ∃ e, env x.1 = some e ∧
      Represents g vals e.content (data x.1) ∧ m.Has l x.1 (data x.1) := by
    intro x hx
    obtain ⟨e, he, _⟩ := Option.map_eq_some_iff.mp (placed.2.2.2.2.1 x hx)
    obtain ⟨v, rep, has⟩ := stored x.1 e he
    have len : length x.1 = v.length := by
      simp [length, he, represents_length g vals shapes typed e.content v rep]
    have : data x.1 = v := by
      apply List.ext_getElem (by simp [data, len])
      intro i _ hi
      simp [data, has.2 i hi, readZero, hi]
    exact ⟨e, he, this ▸ rep, this ▸ has⟩
  have limit : ∀ k x, t.srcs[k]? = some x → s.limit k = (data x.1).length ∧ s.slot k = x.1 := by
    intro k x hk
    simp [Stage.limit, limits, heldBy, hk, Stage.slot, same, data, length]
  have none_ : ∀ k, t.srcs[k]? = none → s.limit k = 0 := by
    intro k hk
    simp [Stage.limit, limits, heldBy, hk]
  have sources : ∀ k, s.limit k ≤ l.capacity (s.slot k) := by
    intro k
    cases hk : t.srcs[k]? with
    | none => rw [none_ k hk]; exact Nat.zero_le _
    | some x =>
      obtain ⟨len, slot⟩ := limit k x hk
      obtain ⟨_, _, _, has⟩ := source x (List.mem_of_getElem? hk)
      rw [len, slot]
      exact has.1
  refine ⟨_, device_sound s held order ⟨_, _⟩ _ _ bounded text sources room perm, ?_⟩
  have output : ∀ i, i < s.step.guard →
      stores s (fun k => m.view l (s.slot k)) order (m.view l s.step.dst) i =
        readZero (s.output (t.srcs.map fun x => data x.1)) i := by
    intro i active
    rw [(stores_sound s _ order _ bounded perm).2 i, if_pos active]
    simp only [Stage.output, readZero, List.getElem?_ofFn, dif_pos active, Option.getD_some]
    apply value_congr s _ _ i active
    intro p k j below _ reads
    have inside := bounded.inside p k j below reads
    cases hk : t.srcs[k]? with
    | none => rw [none_ k hk] at inside; omega
    | some x =>
      obtain ⟨len, slot⟩ := limit k x hk
      obtain ⟨_, _, _, has⟩ := source x (List.mem_of_getElem? hk)
      rw [len] at inside
      simp only [slot, fetchFrom, List.getElem?_map, hk, Option.map_some, Option.getD_some]
      exact has.2 j inside
  intro slot e he
  simp only [Slots.set] at he
  split at he
  · rename_i eq
    subst eq
    simp only [Option.some.injEq] at he
    subst he
    refine ⟨s.output (t.srcs.map fun x => data x.1), ?_, ?_⟩
    · apply stage_sound g vals (element_of F g.element) args shapes step typed env t s c h _ _ (by simp)
      intro k c' hk
      simp only [heldBy, List.getElem?_map, Option.map_eq_some_iff] at hk
      obtain ⟨x, hx, e', he', rfl⟩ := hk
      obtain ⟨e, he, rep, _⟩ := source x (List.mem_of_getElem? hx)
      rw [he] at he'
      cases he'
      exact ⟨data x.1, by simp [hx], rep⟩
    · rw [same]
      apply Flat.has_store
      · simpa [Stage.output, same] using room
      · intro i hi
        have := output i (by simpa [Stage.output] using hi)
        rw [same] at this
        exact this
  · rename_i ne
    obtain ⟨v, rep, has⟩ := stored slot e he
    exact ⟨v, rep, Flat.keeps m l apart _ slot _ (by rw [same]; exact ne) v has⟩

theorem launch_sound (args : List (Datum (g.element.Number F))) (shapes : List (Option Shape))
    (step : ∀ (r : Nat) (n : Node), g.nodes[r]? = some n → vals[r]?.join = n.value args vals)
    (typed : ∀ r : Nat, shapes[r]?.join = vals[r]?.join.map Datum.shape)
    (held : Nat → Held) (order : Nat → List Lane) (l : Layout) (apart : l.Apart)
    (success : Nat → Bool) (ts : List Step) (env env' : Slots) (stages : List Stage)
    (version : Nat) (m : Flat (g.element.Number F))
    (h : checkSteps g shapes env version ts = some (env', stages))
    (room : ∀ s ∈ stages, s.step.guard ≤ l.capacity s.step.dst)
    (printed : Printed g.element held stages version) (complete : Complete order stages version)
    (stored : Stored g vals env l m) :
    (∀ m', launch held order l success stages version m = some m' → Stored g vals env' l m') ∧
    (succeeds success stages version = true →
      ∃ m', launch held order l success stages version m = some m') := by
  induction ts generalizing env stages version m with
  | nil =>
    simp only [checkSteps, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    simp only [launch, Option.some.injEq, forall_eq']
    exact ⟨stored, fun _ => ⟨m, rfl⟩⟩
  | cons t ts ih =>
    simp only [checkSteps] at h
    split at h
    · rename_i s c checked
      simp only [Option.map_eq_some_iff, Prod.mk.injEq, Prod.exists] at h
      obtain ⟨_, rest, tail, rfl, rfl⟩ := h
      obtain ⟨out, eq, next⟩ := stage_stored g vals args shapes step typed env t s c version
        checked l apart m stored (held version) (order version) (room s (by simp))
        printed.1 complete.1
      rw [launch, succeeds]
      cases success version with
      | false => simp
      | true =>
        simp only [if_true, eq, Option.bind_eq_bind, Option.bind_some, Bool.true_and]
        exact ih _ _ _ _ tail (fun u hu => room u (by simp [hu]))
          printed.2 complete.2 next
    · contradiction

end Launch

/-! ## The blocks of a run

The trace says which memory each slot got. The bytes of a slot are counted from
the lowest block of the run. -/

structure Block where
  slot : Nat
  start : Nat
  bytes : Nat
  busy : Nat                -- the last unfinished submission that uses it
  deriving DecidableEq

def Event.block? : Event → Option Block
  | .block slot start bytes busy => some ⟨slot, start, bytes, busy⟩
  | _ => none

def blocks (events : List Event) : List Block := events.filterMap Event.block?

-- The trace without the blocks, for the audit of the queue.
def accesses (events : List Event) : List Event := events.filter (·.block?.isNone)

def layout (bs : List Block) : Layout where
  start slot := ((bs.find? (·.slot == slot)).map (·.start / 4)).getD 0
  capacity slot := ((bs.find? (·.slot == slot)).map (·.bytes / 4)).getD 0

def Block.apart (a b : Block) : Prop := a.start + a.bytes ≤ b.start ∨ b.start + b.bytes ≤ a.start

-- A slot takes a block once, before its first data. No earlier work still uses
-- the block. The slot keeps it until all work of the run is finished.
def Taken : List Nat → List Event → Prop
  | _, [] => True
  | slots, .block slot _ _ busy :: es => slot ∉ slots ∧ busy = 0 ∧ Taken (slot :: slots) es
  | slots, .write slot bytes :: es => (bytes = 0 ∨ slot ∈ slots) ∧ Taken slots es
  | slots, .read slot bytes _ :: es => (bytes = 0 ∨ slot ∈ slots) ∧ Taken slots es
  | slots, .submit _ dst _ srcs :: es =>
    (dst ∈ slots ∧ ∀ s ∈ srcs, s.1 ∈ slots) ∧ Taken slots es
  | slots, .complete _ :: es => Taken slots es
  | _, .seal :: es => blocks es = []
  | slots, .retire _ :: es => Taken slots es

-- One case for each event, so that the time is linear in the length of the trace.
instance decideTaken : (slots : List Nat) → (es : List Event) → Decidable (Taken slots es)
  | _, [] => isTrue trivial
  | slots, .block slot _ _ busy :: es =>
    have := decideTaken (slot :: slots) es
    inferInstanceAs (Decidable (slot ∉ slots ∧ busy = 0 ∧ Taken (slot :: slots) es))
  | slots, .write slot bytes :: es =>
    have := decideTaken slots es
    inferInstanceAs (Decidable ((bytes = 0 ∨ slot ∈ slots) ∧ Taken slots es))
  | slots, .read slot bytes _ :: es =>
    have := decideTaken slots es
    inferInstanceAs (Decidable ((bytes = 0 ∨ slot ∈ slots) ∧ Taken slots es))
  | slots, .submit _ dst _ srcs :: es =>
    have := decideTaken slots es
    inferInstanceAs (Decidable ((dst ∈ slots ∧ ∀ s ∈ srcs, s.1 ∈ slots) ∧ Taken slots es))
  | slots, .complete _ :: es => decideTaken slots es
  | _, .seal :: es => inferInstanceAs (Decidable (blocks es = []))
  | slots, .retire _ :: es => decideTaken slots es

-- The blocks are disjoint and hold everything that the plan stores.
def Placed (g : Graph) (ss : List Stage) (bs : List Block) : Prop :=
  (∀ b ∈ bs, 4 ∣ b.start) ∧ bs.Pairwise Block.apart ∧
  (∀ x ∈ g.inputs.zipIdx, size x.1 ≤ (layout bs).capacity x.2) ∧
  ∀ s ∈ ss, s.step.guard ≤ (layout bs).capacity s.step.dst

instance (g : Graph) (ss : List Stage) (bs : List Block) : Decidable (Placed g ss bs) := by
  unfold Placed Block.apart; infer_instance

private theorem blocks_apart (bs : List Block) (h : bs.Pairwise Block.apart) (x y : Block)
    (hx : x ∈ bs) (hy : y ∈ bs) (ne : x ≠ y) : x.apart y := by
  induction h with
  | nil => cases hx
  | cons first _ ih =>
    rcases List.mem_cons.mp hx with ex | mx <;> rcases List.mem_cons.mp hy with ey | my
    · exact absurd (ex.trans ey.symm) ne
    · exact ex ▸ first y my
    · exact ey ▸ (first x mx).symm
    · exact ih mx my

theorem layout_apart (bs : List Block) (aligned : ∀ b ∈ bs, 4 ∣ b.start)
    (apart : bs.Pairwise Block.apart) : (layout bs).Apart := by
  intro a b ne i j hi hj eq
  simp only [layout] at hi hj eq
  cases ha : bs.find? (·.slot == a) with
  | none => simp [ha] at hi
  | some x =>
    cases hb : bs.find? (·.slot == b) with
    | none => simp [hb] at hj
    | some y =>
      simp only [ha, hb, Option.map_some, Option.getD_some] at hi hj eq
      have xs : x.slot = a := by simpa using List.find?_some ha
      have ys : y.slot = b := by simpa using List.find?_some hb
      have xm := List.mem_of_find?_eq_some ha
      have ym := List.mem_of_find?_eq_some hb
      have differ : x ≠ y := fun e => ne (by rw [← xs, ← ys, e])
      have sep := blocks_apart bs apart x y xm ym differ
      have := aligned x xm
      have := aligned y ym
      unfold Block.apart at sep
      omega

/-! ## Verdicts -/

-- The two verdicts of the checker, before a pipeline exists and after a run.
-- The graph of a plan can come without the program that it was written as.
def check (q : Option Program) (g : Graph) (p : Plan) (code sources : List String) : Bool :=
  q.all (checkSource g) && validate g p code &&
    (compile g p).any (Metal.validateSources g.element · sources)

def checkRun (q : Option Program) (g : Graph) (p : Plan) (code sources : List String)
    (events : List Event) : Bool :=
  q.all (checkSource g) && validateRun g p code (accesses events) &&
    (compile g p).any (fun stages => Metal.validateSources g.element stages sources &&
      decide (Placed g stages (blocks events))) && decide (Taken [] events)

-- An accepted run computes the graph with the accepted Metal source and the
-- OCaml executor, in the memory that it got, for every order of the threads,
-- all data that was in this memory before, and all failures.
theorem execution_sound (q : Option Program) (g : Graph) (p : Plan) (code sources : List String)
    (events : List Event) (h : checkRun q g p code sources events = true)
    (args : List (Datum (g.element.Number F))) (accepts : g.Accepts args) :
    ∃ stages d, compile g p = some stages ∧ code = stages.map (emit g.element) ∧
      sources = stages.map (Metal.source g.element) ∧
      Safe (slotCount g stages) 0 (fun _ => 0) [] (accesses events) ∧ Taken [] events ∧
      (accesses events).filterMap Event.grid = stages.filterMap Stage.dispatchGrid ∧
      g.eval args = some d ∧ d.shape = p.shape ∧
      ∀ (held : Nat → Held) (order : Nat → List Lane) (success : Nat → Bool) (m : Flat (g.element.Number F)),
        Printed g.element held stages 1 → Complete order stages 1 →
        let result := process p stages held order (layout (blocks events)) success args m
        (∀ v, result = some v → v = d.elements) ∧
        (succeeds success stages 1 = true → result = some d.elements) := by
  simp only [checkRun, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨_, valid⟩, more⟩, taken⟩ := h
  obtain ⟨stages, compiled, text, trace⟩ := validated_run g p code _ valid
  obtain ⟨safe, grids⟩ := audit_sound trace
  simp only [compiled, Option.any_some, Metal.validateSources, Bool.and_eq_true,
    decide_eq_true_eq] at more
  obtain ⟨texts, aligned, apart, inputs, room⟩ := more
  have apart := layout_apart _ aligned apart
  generalize layout (blocks events) = l at inputs room apart
  have whole := compiled
  unfold compile at whole
  split at whole
  · rename_i ordered
    split at whole
    · rename_i env' stages' steps
      split at whole
      · rename_i final
        simp only [Option.some.injEq] at whole
        subst whole
        obtain ⟨⟨content, _⟩, he, rfl⟩ := Option.map_eq_some_iff.mp final.1
        have shape := final.2
        rw [g.shapes_sound args accepts] at shape
        obtain ⟨d, value, shape⟩ := Option.map_eq_some_iff.mp shape
        refine ⟨stages', d, compiled, text, texts, safe, taken, grids, value, shape,
          fun held order success m printed complete => ?_⟩
        have count : args.length = g.inputs.length := by rw [← accepts.1]; simp
        obtain ⟨m1, loaded, has, _⟩ := load_sound l apart args 0 m (by
          intro i e he
          have at_ : g.inputs[i]? = some e.shape := by rw [← accepts.1]; simp [he]
          have := inputs (e.shape, i) (by
            rw [List.mem_iff_getElem?]
            exact ⟨i, by simp [at_]⟩)
          simpa [Datum.sized] using this)
        have stored : Stored g (g.values args) (initial g) l m1 := by
          intro slot e he
          unfold initial at he
          split at he
          · rename_i inside
            obtain ⟨r, hr, rfl⟩ := Option.map_eq_some_iff.mp he
            obtain ⟨hk, eq, _⟩ := List.findIdx?_eq_some_iff_getElem.mp hr
            have node : g.nodes[r]? = some (.input slot) := by
              rw [List.getElem?_eq_getElem hk]; simpa using eq
            have hs : slot < args.length := by omega
            have at_ : args[slot]? = some args[slot] := List.getElem?_eq_getElem hs
            have value : (g.values args)[r]?.join = some args[slot] := by
              rw [g.value_step args ordered _ r node, Node.value, at_]
            exact ⟨_, ⟨args[slot], value, rfl⟩, by simpa using has slot _ at_⟩
          · contradiction
        obtain ⟨some_, total⟩ := launch_sound g (g.values args) args g.shapes
          (fun r n hn => g.value_step args ordered n r hn) (g.shapes_sound args accepts)
          held order l apart success p.steps _ _ _ 1 m1 steps room printed complete stored
        have final : ∀ m2, launch held order l success stages' 1 m1 = some m2 →
            m2.read l p.slot (size p.shape) = some d.elements := by
          intro m2 eq
          obtain ⟨v, ⟨d', hd', rfl⟩, has⟩ := some_ m2 eq p.slot _ he
          rw [value] at hd'
          cases hd'
          have := Flat.read_has m2 l p.slot _ has
          rwa [Datum.sized, shape] at this
        simp only [process, loaded, Option.bind_eq_bind, Option.bind_some]
        constructor
        · intro v hv
          obtain ⟨m2, eq, read⟩ := Option.bind_eq_some_iff.mp hv
          rw [final m2 eq] at read
          exact (Option.some.inj read).symm
        · intro good
          obtain ⟨m2, eq⟩ := total good
          rw [eq]
          exact final m2 eq
      · contradiction
    · contradiction
  · contradiction

-- The same for a program: a result is the one that its text means.
theorem program_sound (q : Program) (g : Graph) (p : Plan) (code sources : List String)
    (events : List Event) (h : checkRun (some q) g p code sources events = true)
    (args : List (Datum (g.element.Number F))) (accepts : g.Accepts args) :
    ∃ stages d, compile g p = some stages ∧ q.Means args d ∧ d.shape = p.shape ∧
      ∀ (held : Nat → Held) (order : Nat → List Lane) (success : Nat → Bool) (m : Flat (g.element.Number F)),
        Printed g.element held stages 1 → Complete order stages 1 →
        let result := process p stages held order (layout (blocks events)) success args m
        (∀ v, result = some v → v = d.elements) ∧
        (succeeds success stages 1 = true → result = some d.elements) := by
  obtain ⟨stages, d, compiled, _, _, _, _, _, value, shape, sound⟩ :=
    execution_sound (some q) g p code sources events h args accepts
  simp only [checkRun, Option.all_some, Bool.and_eq_true] at h
  obtain ⟨e, means, same⟩ := source_sound g q h.1.1.1 args accepts
  obtain rfl := Option.some.inj (value.symm.trans same)
  exact ⟨stages, d, compiled, means, shape, sound⟩

end Scone
