import Scone.Host
import Scone.Metal
import Scone.Meaning

/- A whole run, in the memory that it got. Metal stages run their shader, host
stages the OCaml text. -/
namespace Scone

open Metal (Buffers Range Device Rounds)

variable {t : Element}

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

private theorem reads_sound (s : Stage) (b : Buffers α) (sources : ∀ k, s.limit k ≤ b.capacity k) :
    hostReads s b = some ((List.range s.limits.length).map
      fun k => List.ofFn fun j : Fin (s.limit k) => b.data k j) :=
  Host.mapM_some _ _ fun k _ => if_pos (sources k)

/-! ## One memory

All private buffers of a run are blocks of one memory. Nothing is known about
its contents when the run starts: a block can come from the pool with the data
of another run. -/

variable {α : Type} [Arithmetic α]

-- Where each slot is, and how long. A slot without a block has no elements.
structure Layout where
  start : Nat → Nat
  capacity : Nat → Nat

def Layout.Apart (l : Layout) : Prop :=
  ∀ a b, a ≠ b → ∀ i j, i < l.capacity a → j < l.capacity b → l.start a + i ≠ l.start b + j

def Flat.view (m : Flat α) (l : Layout) (slot : Nat) : Storage α := fun i => m (l.start slot + i)

def Layout.range (l : Layout) (slot : Nat) : Range := ⟨l.start slot, l.capacity slot⟩

-- Nothing stores past the end of a slot, so only the words of its block can change.
def Flat.store (m : Flat α) (l : Layout) (slot : Nat) (out : Storage α) : Flat α := fun a =>
  if l.start slot ≤ a ∧ a < l.start slot + l.capacity slot then out (a - l.start slot) else m a

def Flat.write (m : Flat α) (l : Layout) (slot : Nat) (xs : List α) : Option (Flat α) :=
  if xs.length ≤ l.capacity slot then
    some (m.store l slot fun i => xs[i]?.getD (m.view l slot i))
  else none

def Flat.read (m : Flat α) (l : Layout) (slot n : Nat) : Option (List α) :=
  if n ≤ l.capacity slot then some (List.ofFn fun i : Fin n => m.view l slot i) else none

def Stage.slot (s : Stage) (k : Nat) : Nat := (s.step.srcs[k]?.map Prod.fst).getD 0

-- What a stage does with the memory. The device chooses the turns of the threads. The
-- memory has numbers, so it does not say which NaN it holds. The host computes with bits,
-- and Host.bits_sound shows that those of a NaN do not matter.
def Stage.device [Device] (s : Stage) (held : Held) (turns : List Nat) (l : Layout) (m : Flat (t.Number)) :
    Option (Flat (t.Number)) :=
  if s.step.gpu then
    (Metal.shader t s).run (fun k => l.range (s.slot k)) (l.range s.step.dst) s.step.grid turns m
  else do
    let sources ← hostReads s ⟨fun k => l.capacity (s.slot k), fun k => m.view l (s.slot k)⟩
    let output ← Host.stage held.element (sources.map (·.map Host.bits)) held.guard held.terms held.tree
    m.write l s.step.dst (output.map Host.number)

-- The stages in order. If one of them fails, the run has no result.
def launch [Device] (held : Nat → Held) (turns : Nat → List Nat) (l : Layout) (success : Nat → Bool) :
    List Stage → Nat → Flat (t.Number) → Option (Flat (t.Number))
  | [], _, m => some m
  | s :: ss, version, m =>
    if success version then do
      launch held turns l success ss (version+1) (← s.device (held version) (turns version) l m)
    else none

-- Slots of `given` already have their data, and the host leaves them alone.
def load (l : Layout) (given : List Nat) : List (Datum α) → Nat → Flat α → Option (Flat α)
  | [], _, m => some m
  | d :: ds, i, m => do load l given ds (i+1) (← if i ∈ given then some m else m.write l i d.elements)

-- What a run does with memory: copy the inputs, run the stages, read results.
def perform [Device] (stages : List Stage) (held : Nat → Held) (turns : Nat → List Nat) (l : Layout)
    (success : Nat → Bool) (given : List Nat) (results : List (Nat × Shape)) (args : List (Datum (t.Number)))
    (m : Flat (t.Number)) : Option (Flat (t.Number) × List (List (t.Number))) := do
  let m ← load l given args 0 m
  let m ← launch held turns l success stages 1 m
  return (m, ← results.mapM fun x => m.read l x.1 (size x.2))

-- A run on its own copies all inputs and reads all results.
def process [Device] (p : Plan) (stages : List Stage) (held : Nat → Held) (turns : Nat → List Nat)
    (l : Layout) (success : Nat → Bool) (args : List (Datum (t.Number))) (m : Flat (t.Number)) : Option (List (List (t.Number))) :=
  (perform stages held turns l success [] p.results args m).map Prod.snd

-- The binding sends the text of what it holds to the checker.
def Printed (t : Element) (held : Nat → Held) : List Stage → Nat → Prop
  | [], _ => True
  | s :: ss, version =>
    (s.step.gpu = false → (held version).text = some (emit t s)) ∧ Printed t held ss (version+1)

-- The device runs each thread of each grid to its end.
def Complete (t : Element) (turns : Nat → List Nat) : List Stage → Nat → Prop
  | [], _ => True
  | s :: ss, version =>
    (s.step.gpu = true → ∀ id < s.step.grid.gx * s.step.grid.tx,
      (Metal.shader t s).accesses ≤ (turns version).count id) ∧ Complete t turns ss (version+1)

-- The data of a slot starts with these words.
def Flat.Has (m : Flat α) (l : Layout) (slot : Nat) (v : List α) : Prop :=
  v.length ≤ l.capacity slot ∧ ∀ i, i < v.length → m.view l slot i = readZero v i

omit [Arithmetic α] in
theorem Flat.store_rest (m : Flat α) (l : Layout) (slot : Nat) (out : Storage α) (a : Nat)
    (outside : ∀ i < l.capacity slot, a ≠ l.start slot + i) : m.store l slot out a = m a := by
  rw [Flat.store, if_neg]
  intro inside
  exact outside (a - l.start slot) (by omega) (by omega)

theorem Flat.has_store (m : Flat α) (l : Layout) (slot : Nat) (out : Storage α) (v : List α)
    (room : v.length ≤ l.capacity slot) (same : ∀ i, i < v.length → out i = readZero v i) :
    (m.store l slot out).Has l slot v := by
  refine ⟨room, fun i hi => ?_⟩
  simp only [Flat.view, Flat.store]
  rw [if_pos (by omega), Nat.add_sub_cancel_left, same i hi]

-- What changes only one slot leaves the others as they are.
theorem Flat.keeps (m m' : Flat α) (l : Layout) (apart : l.Apart) (slot other : Nat)
    (rest : ∀ a, (∀ i < l.capacity slot, a ≠ l.start slot + i) → m' a = m a)
    (ne : other ≠ slot) (v : List α) (h : m.Has l other v) : m'.Has l other v := by
  refine ⟨h.1, fun i hi => ?_⟩
  rw [← h.2 i hi]
  exact rest _ fun j hj => apart other slot ne i j (Nat.lt_of_lt_of_le hi h.1) hj

theorem Flat.read_has (m : Flat α) (l : Layout) (slot : Nat) (v : List α) (h : m.Has l slot v) :
    m.read l slot v.length = some v := by
  rw [Flat.read, if_pos h.1]
  congr 1
  apply List.ext_getElem (by simp)
  intro i hi _
  simp only [List.length_ofFn] at hi
  simp [h.2 i hi, readZero, hi]

theorem load_sound (l : Layout) (apart : l.Apart) (given : List Nat) (args : List (Datum α)) (first : Nat) (m : Flat α)
    (room : ∀ i d, args[i]? = some d → d.elements.length ≤ l.capacity (first + i))
    (there : ∀ i d, args[i]? = some d → first + i ∈ given → m.Has l (first + i) d.elements) :
    ∃ m', load l given args first m = some m' ∧
      (∀ i d, args[i]? = some d → m'.Has l (first + i) d.elements) ∧
      ∀ slot v, slot < first → m.Has l slot v → m'.Has l slot v := by
  induction args generalizing first m with
  | nil => exact ⟨m, rfl, by simp, fun _ _ _ h => h⟩
  | cons d ds ih =>
    have fits := room 0 d rfl
    simp only [Nat.add_zero] at fits
    -- One step, with or without a copy, gives the first input its data and changes no other slot.
    have one : ∃ m1, (if first ∈ given then some m else m.write l first d.elements) = some m1 ∧
        m1.Has l first d.elements ∧ ∀ slot v, slot ≠ first → m.Has l slot v → m1.Has l slot v := by
      split
      · rename_i mem
        exact ⟨m, rfl, there 0 d rfl mem, fun _ _ _ h => h⟩
      · refine ⟨_, if_pos fits, Flat.has_store _ _ _ _ _ fits fun i hi => by simp [readZero, hi], fun slot v ne h => ?_⟩
        exact Flat.keeps m _ l apart first slot (m.store_rest l first _) ne v h
    obtain ⟨m1, step, here, others⟩ := one
    have shift (i : Nat) : first + 1 + i = first + (i+1) := by omega
    obtain ⟨m', eq, loaded, kept⟩ := ih (first+1) m1
      (fun i e he => by rw [shift]; exact room (i+1) e (by simpa using he))
      (fun i e he mem => by
        rw [shift] at mem ⊢
        exact others _ _ (by omega) (there (i+1) e (by simpa using he) mem))
    refine ⟨m', ?_, ?_, ?_⟩
    · simp only [load, step, Option.bind_eq_bind, Option.bind_some]
      exact eq
    · intro i e he
      cases i with
      | zero =>
        simp only [List.getElem?_cons_zero, Option.some.injEq] at he
        subst he
        exact kept first _ (by omega) here
      | succ i =>
        rw [← shift]
        exact loaded i e (by simpa using he)
    · intro slot v before h
      exact kept slot v (by omega) (others slot v (by omega) h)

omit [Arithmetic α] in
-- What the host has for the other slots does not matter.
theorem load_congr (l : Layout) (given : List Nat) (xs ys : List (Datum α)) (first : Nat) (m : Flat α)
    (count : xs.length = ys.length) (same : ∀ i, first + i ∉ given → xs[i]? = ys[i]?) :
    load l given xs first m = load l given ys first m := by
  induction xs generalizing ys first m with
  | nil => rw [List.length_eq_zero_iff.mp count.symm]
  | cons x xs ih =>
    cases ys with
    | nil => cases count
    | cons y ys =>
      have rest (m : Flat α) := ih ys (first+1) m (Nat.succ.inj count) fun i h => by
        have := same (i+1) (by rwa [Nat.add_comm i 1, ← Nat.add_assoc])
        simpa using this
      simp only [load]
      split
      · simp only [Option.bind_eq_bind, Option.bind_some, rest]
      · rename_i copied
        have : x = y := by simpa using same 0 copied
        simp only [this, rest]

-- For all turns of the threads, the output has the values of the stage, and all
-- other memory stays as it is.
theorem device_sound [Device] [Rounds t] (s : Stage) (held : Held) (turns : List Nat) (l : Layout) (apart : l.Apart)
    (m : Flat (t.Number)) (bounded : s.Bounded)
    (text : s.step.gpu = false → held.text = some (emit t s))
    (sources : ∀ k, s.limit k ≤ l.capacity (s.slot k)) (room : s.step.guard ≤ l.capacity s.step.dst)
    (other : ∀ k, 0 < s.limit k → s.slot k ≠ s.step.dst)
    (enough : s.step.gpu = true → ∀ id < s.step.grid.gx * s.step.grid.tx,
      (Metal.shader t s).accesses ≤ turns.count id) :
    ∃ m', s.device held turns l m = some m' ∧
      (∀ i < s.step.guard, m'.view l s.step.dst i = s.value (fun k => m.view l (s.slot k)) i) ∧
      ∀ a, (∀ i < l.capacity s.step.dst, a ≠ l.start s.step.dst + i) → m' a = m a := by
  unfold Stage.device
  cases gpu : s.step.gpu with
  | true =>
    obtain ⟨m', run, output, rest⟩ := Metal.run_sound s (fun k => l.range (s.slot k))
      (l.range s.step.dst) turns m bounded sources room
      (fun k i j hi hj => apart _ _ (other k (by omega)) i j (Nat.lt_of_lt_of_le hi (sources k)) hj)
      (enough gpu)
    exact ⟨m', by rw [if_pos rfl]; exact run, output,
      fun a outside => rest a fun i hi => outside i (Nat.lt_of_lt_of_le hi room)⟩
  | false =>
    rw [if_neg (by decide), reads_sound s _ sources]
    generalize reads : (List.range s.limits.length).map
      (fun k => List.ofFn fun j : Fin (s.limit k) => m.view l (s.slot k) j) = xss
    have source : ∀ k, xss[k]?.getD [] = List.ofFn fun j : Fin (s.limit k) => m.view l (s.slot k) j := by
      intro k
      subst reads
      by_cases inside : k < s.limits.length
      · rw [List.getElem?_map, List.getElem?_range inside]
        rfl
      · have : s.limit k = 0 := by simp [Stage.limit, inside]
        simp [inside, this]
    simp only [Option.bind_eq_bind, Option.bind_some]
    have back : (xss.map (·.map Host.bits)).map (·.map Host.number) = xss := by
      have same (xs : List t.Number) : (xs.map Host.bits).map Host.number = xs := by
        rw [List.map_map]
        exact (List.map_congr_left fun x _ => Host.number_bits x).trans (List.map_id xs)
      rw [List.map_map]
      exact (List.map_congr_left fun xs _ => same xs).trans (List.map_id xss)
    obtain ⟨output, run, result⟩ := Option.map_eq_some_iff.mp (Host.bits_sound s gpu bounded
      (xss.map (·.map Host.bits)) (fun k => by
        have := congrArg List.length (source k)
        cases at_ : xss[k]? <;> simp_all) held.element held.guard held.terms held.tree (text gpu))
    rw [back] at result
    simp only [run, Option.bind_some, result, Flat.write, Stage.output, List.length_ofFn, if_pos room]
    refine ⟨_, rfl, fun i active => ?_, m.store_rest l _ _⟩
    simp only [Flat.view, Flat.store]
    rw [if_pos (by omega), Nat.add_sub_cancel_left]
    simp only [List.getElem?_ofFn, dif_pos active, Option.getD_some]
    apply value_congr s _ _ i active
    intro p k j below _ reads
    have inside := bounded.inside p k j below reads
    simp [fetchFrom, readZero, source k, inside, Flat.view]

section Launch
variable [Device] (g : Graph) (vals : List (Option (Datum (g.element.Number))))

-- Every slot that the checker knows has its data at the start of its block.
def Stored (env : Slots) (l : Layout) (m : Flat (g.element.Number)) : Prop :=
  ∀ slot e, env slot = some e → ∃ v, Represents vals e.content v ∧ m.Has l slot v

-- One stage on the shared memory.
private theorem stage_stored [Rounds g.element] (args : List (Datum (g.element.Number))) (shapes : List (Option Shape))
    (step : ∀ (r : Nat) (n : Node), g.nodes[r]? = some n → vals[r]?.join = n.value args vals)
    (typed : ∀ r : Nat, shapes[r]?.join = vals[r]?.join.map Datum.shape)
    (env : Slots) (t : Step) (s : Stage) (c : Content) (version : Nat)
    (h : checkStep g shapes env t = some (s, c)) (l : Layout) (apart : l.Apart) (m : Flat (g.element.Number))
    (stored : Stored g vals env l m) (held : Held) (turns : List Nat)
    (room : s.step.guard ≤ l.capacity s.step.dst)
    (text : s.step.gpu = false → held.text = some (emit g.element s))
    (enough : s.step.gpu = true → ∀ id < s.step.grid.gx * s.step.grid.tx,
      (Metal.shader g.element s).accesses ≤ turns.count id) :
    ∃ m', s.device held turns l m = some m' ∧
      Stored g vals (env.set t.dst ⟨c, version⟩) l m' := by
  obtain ⟨placed, _, _, same, limits⟩ := checkStep_parts g shapes env t s c h
  have bounded := step_bounded g shapes env t s c h
  -- The data of each source, read back from the memory.
  let length (slot : Nat) := (live shapes ((env slot).map Entry.content)).getD 0
  let data (slot : Nat) : List (g.element.Number) := List.ofFn fun i : Fin (length slot) => m.view l slot i
  have source : ∀ x ∈ t.srcs, ∃ e, env x.1 = some e ∧
      Represents vals e.content (data x.1) ∧ m.Has l x.1 (data x.1) := by
    intro x hx
    obtain ⟨e, he, _⟩ := Option.map_eq_some_iff.mp (placed.2.2.2.2.1 x hx)
    obtain ⟨v, rep, has⟩ := stored x.1 e he
    have len : length x.1 = v.length := by
      simp [length, he, represents_length vals shapes typed e.content v rep]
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
  have other : ∀ k, 0 < s.limit k → s.slot k ≠ s.step.dst := by
    intro k some_
    cases hk : t.srcs[k]? with
    | none => rw [none_ k hk] at some_; contradiction
    | some x =>
      rw [(limit k x hk).2]
      exact bounded.apart x (by rw [same]; exact List.mem_of_getElem? hk)
  obtain ⟨m', run, values, rest⟩ := device_sound s held turns l apart m bounded text sources room
    other enough
  refine ⟨m', run, ?_⟩
  have output : ∀ i, i < s.step.guard →
      m'.view l s.step.dst i = readZero (s.output (t.srcs.map fun x => data x.1)) i := by
    intro i active
    rw [values i active]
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
    · apply stage_sound g vals (element_of g.element) args shapes step typed env t s c h _ _ (by simp)
      intro k c' hk
      simp only [heldBy, List.getElem?_map, Option.map_eq_some_iff] at hk
      obtain ⟨x, hx, e', he', rfl⟩ := hk
      obtain ⟨e, he, rep, _⟩ := source x (List.mem_of_getElem? hx)
      rw [he] at he'
      cases he'
      exact ⟨data x.1, by simp [hx], rep⟩
    · rw [same] at output room
      exact ⟨by simpa [Stage.output, same] using room,
        fun i hi => output i (by simpa [Stage.output, same] using hi)⟩
  · rename_i ne
    obtain ⟨v, rep, has⟩ := stored slot e he
    exact ⟨v, rep, Flat.keeps m m' l apart _ slot rest (by rw [same]; exact ne) v has⟩

theorem launch_sound [Rounds g.element] (args : List (Datum (g.element.Number))) (shapes : List (Option Shape))
    (step : ∀ (r : Nat) (n : Node), g.nodes[r]? = some n → vals[r]?.join = n.value args vals)
    (typed : ∀ r : Nat, shapes[r]?.join = vals[r]?.join.map Datum.shape)
    (held : Nat → Held) (turns : Nat → List Nat) (l : Layout) (apart : l.Apart)
    (success : Nat → Bool) (ts : List Step) (env env' : Slots) (stages : List Stage)
    (version : Nat) (m : Flat (g.element.Number))
    (h : checkSteps g shapes env version ts = some (env', stages))
    (room : ∀ s ∈ stages, s.step.guard ≤ l.capacity s.step.dst)
    (printed : Printed g.element held stages version) (complete : Complete g.element turns stages version)
    (stored : Stored g vals env l m) :
    (∀ m', launch held turns l success stages version m = some m' → Stored g vals env' l m') ∧
    (succeeds success stages version = true →
      ∃ m', launch held turns l success stages version m = some m') := by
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
      obtain ⟨m1, eq, next⟩ := stage_stored g vals args shapes step typed env t s c version
        checked l apart m stored (held version) (turns version) (room s (by simp))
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

-- A slot takes a block once, before its first data, which can also be those that an
-- earlier run left there. No earlier work still uses the block. The slot keeps it
-- until all work of the run is finished.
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
  | slots, .take slot _ :: es => slot ∈ slots ∧ Taken slots es
  | slots, .keep .. :: es => Taken slots es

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
  | slots, .take slot _ :: es =>
    have := decideTaken slots es
    inferInstanceAs (Decidable (slot ∈ slots ∧ Taken slots es))
  | slots, .keep .. :: es => decideTaken slots es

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

-- The numbers in `before` are those of the state. They are empty for a run that takes all
-- inputs from the host, and the feed is empty for one that leaves nothing on the device.
def checkRun (q : Option Program) (g : Graph) (p : Plan) (code sources : List String)
    (events : List Event) (feed : Feed := []) (before : List Nat := []) : Bool :=
  q.all (checkSource g) && validateRun g p code feed before (accesses events) &&
    (compile g p).any (fun stages => Metal.validateSources g.element stages sources &&
      decide (Placed g stages (blocks events))) && decide (Taken [] events)

private theorem All.others_from {R : β → γ → Prop} (h : All R xs ys) (P : Nat → Bool) (n : Nat) :
    All R (((xs.zipIdx n).filter fun x => P x.2).map Prod.fst) (((ys.zipIdx n).filter fun x => P x.2).map Prod.fst) := by
  induction h generalizing n with
  | nil => exact .nil
  | cons first _ ih =>
    simp only [List.zipIdx_cons, List.filter_cons]
    split
    · exact .cons first (ih (n+1))
    · exact ih (n+1)

theorem All.others {R : β → γ → Prop} (h : All R xs ys) (feed : Feed) : All R (feed.others xs) (feed.others ys) :=
  h.others_from (fun j => j ∉ feed.map Prod.snd) 0

theorem All.get {R : β → γ → Prop} (h : All R xs ys) (i : Nat) (hx : xs[i]? = some x) (hy : ys[i]? = some y) : R x y := by
  induction h generalizing i with
  | nil => simp at hx
  | cons first _ ih =>
    cases i with
    | zero => cases hx; cases hy; exact first
    | succ i => exact ih i (by simpa using hx) (by simpa using hy)

theorem Feed.others_none (xs : List β) : Feed.others [] xs = xs := by
  have all : xs.zipIdx.filter (fun x => x.2 ∉ ([] : List (Nat × Nat)).map Prod.snd) = xs.zipIdx :=
    List.filter_eq_self.mpr fun _ _ => by simp
  rw [Feed.others, all, List.zipIdx_map_fst]

-- An accepted run computes the graph with the accepted Metal source and the
-- OCaml executor, in the memory that it got, for every order of all accesses,
-- all data that was in this memory before, and all failures. If the slots of the
-- state have its data before, those of the next state have them after.
theorem perform_sound [Device] (q : Option Program) (g : Graph) [Rounds g.element] (p : Plan) (code sources : List String)
    (events : List Event) (feed : Feed) (before : List Nat)
    (h : checkRun q g p code sources events feed before = true)
    (args : List (Datum (g.element.Number))) (accepts : g.Accepts args) :
    ∃ stages ds, compile g p = some stages ∧ code = stages.map (emit g.element) ∧
      sources = stages.map (Metal.source g.element) ∧
      Safe (closing (slotCount g stages) (feed.stays p before (feed.numbers (accesses events)))) 0 (fun _ => 0) []
        (accesses events) ∧ Taken [] events ∧
      (accesses events).filterMap Event.grid = stages.filterMap Stage.dispatchGrid ∧
      g.eval args = some ds ∧ ds.map Datum.shape = p.results.map Prod.snd ∧
      ∀ (held : Nat → Held) (turns : Nat → List Nat) (success : Nat → Bool) (m : Flat (g.element.Number)),
        let l := layout (blocks events)
        Printed g.element held stages 1 → Complete g.element turns stages 1 →
        (∀ x ∈ feed.given before, ∀ d : Datum (g.element.Number), args[x.1]? = some d →
          d.elements.length ≤ l.capacity x.1 → m.Has l x.1 d.elements) →
        let result := perform stages held turns l success ((feed.given before).map Prod.fst) (feed.others p.results) args m
        (∀ out, result = some out → out.2 = (feed.others ds).map Datum.elements ∧
          ∀ (j : Nat) x d, p.results[j]? = some x → ds[j]? = some d → out.1.Has l x.1 d.elements) ∧
        (succeeds success stages 1 = true → ∃ out, result = some out) := by
  simp only [checkRun, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨_, valid⟩, more⟩, taken⟩ := h
  obtain ⟨stages, compiled, text, trace⟩ := validated_run g p code feed before _ valid
  obtain ⟨_, _, _, safe, grids, _⟩ := audit_sound trace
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
        obtain ⟨ds, value, shapes, all⟩ := results_hold g args accepts env' p.results final
        refine ⟨stages', ds, compiled, text, texts, safe, taken, grids, value, shapes,
          fun held turns success m printed complete there => ?_⟩
        have count : args.length = g.inputs.length := by rw [← accepts.1]; simp
        have wide : ∀ i e, args[i]? = some e → e.elements.length ≤ l.capacity (0 + i) := by
          intro i e he
          have at_ : g.inputs[i]? = some e.shape := by rw [← accepts.1]; simp [he]
          have := inputs (e.shape, i) (by
            rw [List.mem_iff_getElem?]
            exact ⟨i, by simp [at_]⟩)
          simpa [Datum.sized] using this
        obtain ⟨m1, loaded, has, _⟩ := load_sound l apart ((feed.given before).map Prod.fst) args 0 m wide (by
          intro i e he mem
          have fits := wide i e he
          simp only [Nat.zero_add] at mem fits ⊢
          obtain ⟨x, hx, rfl⟩ := List.mem_map.mp mem
          exact there x hx e he fits)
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
          held turns l apart success p.steps _ _ _ 1 m1 steps room printed complete stored
        -- The slot of a result has its data after the last stage.
        have final : ∀ m2, launch held turns l success stages' 1 m1 = some m2 →
            All (fun (x : Nat × Shape) d => d.shape = x.2 ∧ m2.Has l x.1 d.elements) p.results ds := by
          intro m2 eq
          refine all.mono fun x d holds => ⟨holds.1, ?_⟩
          obtain ⟨_, e, r, he, content, hd⟩ := holds
          obtain ⟨v, rep, has⟩ := some_ m2 eq x.1 e he
          rw [content] at rep
          obtain ⟨d', hd', rfl⟩ := rep
          rw [hd] at hd'
          cases hd'
          exact has
        have read : ∀ m2, launch held turns l success stages' 1 m1 = some m2 →
            (feed.others p.results).mapM (fun x => m2.read l x.1 (size x.2)) =
              some ((feed.others ds).map Datum.elements) := by
          intro m2 eq
          refine ((final m2 eq).others feed).mapM fun x d holds => ?_
          have := Flat.read_has m2 l x.1 _ holds.2
          rwa [Datum.sized, holds.1] at this
        simp only [perform, loaded, Option.bind_eq_bind, Option.bind_some]
        constructor
        · intro out hv
          obtain ⟨m2, eq, hv⟩ := Option.bind_eq_some_iff.mp hv
          rw [read m2 eq] at hv
          cases hv
          exact ⟨rfl, fun j x d hx hd => ((final m2 eq).get j hx hd).2⟩
        · intro good
          obtain ⟨m2, eq⟩ := total good
          simp only [eq, Option.bind_some, read m2 eq]
          exact ⟨_, rfl⟩
      · contradiction
    · contradiction
  · contradiction

-- A run on its own.
theorem execution_sound [Device] (q : Option Program) (g : Graph) [Rounds g.element] (p : Plan) (code sources : List String)
    (events : List Event) (h : checkRun q g p code sources events = true)
    (args : List (Datum (g.element.Number))) (accepts : g.Accepts args) :
    ∃ stages ds, compile g p = some stages ∧ code = stages.map (emit g.element) ∧
      sources = stages.map (Metal.source g.element) ∧
      Safe ((List.range (slotCount g stages)).map Event.retire) 0 (fun _ => 0) [] (accesses events) ∧ Taken [] events ∧
      (accesses events).filterMap Event.grid = stages.filterMap Stage.dispatchGrid ∧
      g.eval args = some ds ∧ ds.map Datum.shape = p.results.map Prod.snd ∧
      ∀ (held : Nat → Held) (turns : Nat → List Nat) (success : Nat → Bool) (m : Flat (g.element.Number)),
        Printed g.element held stages 1 → Complete g.element turns stages 1 →
        let result := process p stages held turns (layout (blocks events)) success args m
        (∀ vs, result = some vs → vs = ds.map Datum.elements) ∧
        (succeeds success stages 1 = true → result = some (ds.map Datum.elements)) := by
  obtain ⟨stages, ds, compiled, code_, sources_, safe, taken, grids, value, shapes, sound⟩ :=
    perform_sound q g p code sources events [] [] h args accepts
  refine ⟨stages, ds, compiled, code_, sources_, ?_, taken, grids, value, shapes,
    fun held turns success m printed complete => ?_⟩
  · have all (n : Nat) : closing n (Feed.stays [] p [] (Feed.numbers [] (accesses events))) =
        (List.range n).map Event.retire := by
      simp only [closing, Feed.stays, Feed.slots, Feed.given, Feed.inputs, List.filterMap_nil, List.map_nil,
        List.zip_nil_left, List.filter_nil, List.append_nil, List.nil_append]
      rw [List.filter_eq_self.mpr fun _ _ => by simp]
    rwa [all] at safe
  · obtain ⟨right, total⟩ := sound held turns success m printed complete (by simp [Feed.given, Feed.inputs])
    simp only [Feed.others_none] at right total
    constructor
    · intro vs hv
      obtain ⟨out, run, rfl⟩ := Option.map_eq_some_iff.mp hv
      exact (right out run).1
    · intro good
      obtain ⟨out, run⟩ := total good
      exact Option.map_eq_some_iff.mpr ⟨out, run, (right out run).1⟩

-- The same for a program: the results are those that its text means, in their order.
theorem program_sound [Device] (q : Program) (g : Graph) [Rounds g.element] (p : Plan) (code sources : List String)
    (events : List Event) (h : checkRun (some q) g p code sources events = true)
    (args : List (Datum (g.element.Number))) (accepts : g.Accepts args) :
    ∃ stages ds, compile g p = some stages ∧ q.Means args ds ∧ ds.map Datum.shape = p.results.map Prod.snd ∧
      ∀ (held : Nat → Held) (turns : Nat → List Nat) (success : Nat → Bool) (m : Flat (g.element.Number)),
        Printed g.element held stages 1 → Complete g.element turns stages 1 →
        let result := process p stages held turns (layout (blocks events)) success args m
        (∀ vs, result = some vs → vs = ds.map Datum.elements) ∧
        (succeeds success stages 1 = true → result = some (ds.map Datum.elements)) := by
  obtain ⟨stages, ds, compiled, _, _, _, _, _, value, shapes, sound⟩ :=
    execution_sound (some q) g p code sources events h args accepts
  simp only [checkRun, Option.all_some, Bool.and_eq_true] at h
  obtain ⟨e, means, same⟩ := source_sound g q h.1.1.1 args accepts
  obtain rfl := Option.some.inj (value.symm.trans same)
  exact ⟨stages, ds, compiled, means, shapes, sound⟩

end Scone
