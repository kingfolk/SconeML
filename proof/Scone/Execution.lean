import Scone.Host
import Scone.Metal
import Scone.Meaning

/- A whole run, in the memory that it got. Metal stages run their shader, host
stages the OCaml text. -/
namespace Scone

open Metal (Buffers Range Device Rounds)

variable {t : Element}

-- What the binding holds for a host stage.
structure Held where
  element : Element         -- the record of operations
  out : Precision           -- of the output buffer
  guard : Int               -- the output length
  terms : Option Int        -- the number of terms of a sum
  tree : Host.Tree

def Held.text (h : Held) : Option String := Host.code h.element h.out h.guard h.terms h.tree

/-! ## One memory

All private buffers of a run are blocks of one memory. Nothing is known about
its contents when the run starts: a block can come from the pool with the data
of another run. -/

variable {α : Type} [Arithmetic α] [DecidableEq α]

-- Where each slot is, and how long, in units of 2 bytes. A slot without a block has no
-- elements.
structure Layout where
  start : Nat → Nat
  capacity : Nat → Nat

def Layout.Apart (l : Layout) : Prop :=
  ∀ a b, a ≠ b → ∀ i j, i < l.capacity a → j < l.capacity b → l.start a + i ≠ l.start b + j

def Layout.range (l : Layout) (slot : Nat) : Range := ⟨l.start slot, l.capacity slot⟩

-- What the host does with the block of a slot. Nothing is stored past its end. An f16 number
-- is an f32 number for the host: `widen` and `narrow` of Host.lean convert the bits.
def Flat.write (m : Flat (Cell α)) (l : Layout) (p : Precision) (slot : Nat) (xs : List α) : Option (Flat (Cell α)) :=
  if xs.length * p.cells ≤ l.capacity slot then some (m.fill p (l.start slot) xs) else none

def Flat.read (m : Flat (Cell α)) (l : Layout) (p : Precision) (slot n : Nat) : Option (List α) :=
  if n * p.cells ≤ l.capacity slot then
    (List.range n).mapM fun i => m.element p (l.start slot + i * p.cells)
  else none

def Stage.slot (s : Stage) (k : Nat) : Nat := (s.step.srcs[k]?.map Prod.fst).getD 0

-- The host reads the live prefix of each source, and writes the whole result.
def hostReads (s : Stage) (l : Layout) (m : Flat (Cell α)) : Option (List (List α)) :=
  s.types.zipIdx.mapM fun (p, k) => m.read l p (s.slot k) (s.limit k)

-- What a stage does with the memory. The device chooses the turns of the threads. The
-- memory has numbers, so it does not say which NaN it holds. The host computes with bits,
-- and Host.bits_sound shows that those of a NaN do not matter.
def Stage.device [Device] (s : Stage) (held : Held) (turns : List Nat) (l : Layout) (m : Flat (Cell t.Number)) :
    Option (Flat (Cell t.Number)) :=
  if s.step.gpu then
    (Metal.shader t s).run (fun k => l.range (s.slot k)) (l.range s.step.dst) s.step.grid turns m
  else do
    let sources ← hostReads s l m
    let output ← Host.stage held.element (sources.map (·.map Host.bits)) held.guard held.terms held.tree
    m.write l held.out s.step.dst (output.map Host.number)

-- The stages in order. If one of them fails, the run has no result.
def launch [Device] (held : Nat → Held) (turns : Nat → List Nat) (l : Layout) (success : Nat → Bool) :
    List Stage → Nat → Flat (Cell t.Number) → Option (Flat (Cell t.Number))
  | [], _, m => some m
  | s :: ss, version, m =>
    if success version then do
      launch held turns l success ss (version+1) (← s.device (held version) (turns version) l m)
    else none

-- Slots of `given` already have their data, and the host leaves them alone. The inputs and the
-- results of a plan are full numbers.
def load (l : Layout) (given : List Nat) : List (Datum α) → Nat → Flat (Cell α) → Option (Flat (Cell α))
  | [], _, m => some m
  | d :: ds, i, m => do load l given ds (i+1) (← if i ∈ given then some m else m.write l .full i d.elements)

-- What a run does with memory: copy the inputs, run the stages, read results.
def perform [Device] (stages : List Stage) (held : Nat → Held) (turns : Nat → List Nat) (l : Layout)
    (success : Nat → Bool) (given : List Nat) (results : List (Nat × Shape)) (args : List (Datum (t.Number)))
    (m : Flat (Cell t.Number)) : Option (Flat (Cell t.Number) × List (List (t.Number))) := do
  let m ← load l given args 0 m
  let m ← launch held turns l success stages 1 m
  return (m, ← results.mapM fun x => m.read l .full x.1 (size x.2))

-- A run on its own copies all inputs and reads all results.
def process [Device] (p : Plan) (stages : List Stage) (held : Nat → Held) (turns : Nat → List Nat)
    (l : Layout) (success : Nat → Bool) (args : List (Datum (t.Number)))
    (m : Flat (Cell t.Number)) : Option (List (List (t.Number))) :=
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

-- The data of a slot starts with these numbers.
def Flat.Has (m : Flat (Cell α)) (l : Layout) (p : Precision) (slot : Nat) (v : List α) : Prop :=
  v.length * p.cells ≤ l.capacity slot ∧
    ∀ i, i < v.length → m.element p (l.start slot + i * p.cells) = some (readZero v i)

theorem Flat.has_fill (m : Flat (Cell α)) (l : Layout) (slot : Nat) (v : List α)
    (room : v.length * Precision.full.cells ≤ l.capacity slot) :
    (m.fill .full (l.start slot) v).Has l .full slot v :=
  ⟨room, fun i hi => (m.element_fill .full _ v i v[i] (List.getElem?_eq_getElem hi)).trans (by
    simp [Precision.round, readZero, hi])⟩

omit [Arithmetic α] [DecidableEq α] in
-- What is written to a slot stays in its block.
theorem Flat.block_rest (m m' : Flat (Cell α)) (l : Layout) (slot n : Nat) (room : n ≤ l.capacity slot)
    (rest : ∀ a, a < l.start slot ∨ l.start slot + n ≤ a → m' a = m a) (a : Nat)
    (outside : ∀ i < l.capacity slot, a ≠ l.start slot + i) : m' a = m a := by
  refine rest a (Decidable.byContradiction fun inside => ?_)
  exact outside (a - l.start slot) (by omega) (by omega)

-- What changes only one slot leaves the others as they are.
theorem Flat.keeps (m m' : Flat (Cell α)) (l : Layout) (apart : l.Apart) (slot other : Nat)
    (rest : ∀ a, (∀ i < l.capacity slot, a ≠ l.start slot + i) → m' a = m a)
    (ne : other ≠ slot) (p : Precision) (v : List α) (h : m.Has l p other v) : m'.Has l p other v := by
  refine ⟨h.1, fun i hi => ?_⟩
  rw [← h.2 i hi]
  have inside := Nat.le_trans (p.inside hi) h.1
  refine element_congr _ _ _ _ fun b low high => rest _ fun j hj eq => ?_
  exact apart other slot ne (b - l.start other) j (by omega) hj (by omega)

theorem Flat.read_has (m : Flat (Cell α)) (l : Layout) (p : Precision) (slot : Nat) (v : List α)
    (h : m.Has l p slot v) : m.read l p slot v.length = some v := by
  rw [Flat.read, if_pos h.1, Host.mapM_some (readZero v) _ fun i hi => h.2 i (List.mem_range.mp hi)]
  congr 1
  apply List.ext_getElem (by simp)
  intro i hi _
  simp only [List.length_map, List.length_range] at hi
  simp [readZero, hi]

theorem load_sound (l : Layout) (apart : l.Apart) (given : List Nat) (args : List (Datum α)) (first : Nat)
    (m : Flat (Cell α))
    (room : ∀ i d, args[i]? = some d → d.elements.length * Precision.full.cells ≤ l.capacity (first + i))
    (there : ∀ i d, args[i]? = some d → first + i ∈ given → m.Has l .full (first + i) d.elements) :
    ∃ m', load l given args first m = some m' ∧
      (∀ i d, args[i]? = some d → m'.Has l .full (first + i) d.elements) ∧
      ∀ slot v, slot < first → m.Has l .full slot v → m'.Has l .full slot v := by
  induction args generalizing first m with
  | nil => exact ⟨m, rfl, by simp, fun _ _ _ h => h⟩
  | cons d ds ih =>
    have fits := room 0 d rfl
    simp only [Nat.add_zero] at fits
    -- One step, with or without a copy, gives the first input its data and changes no other slot.
    have one : ∃ m1, (if first ∈ given then some m else m.write l .full first d.elements) = some m1 ∧
        m1.Has l .full first d.elements ∧ ∀ slot v, slot ≠ first → m.Has l .full slot v → m1.Has l .full slot v := by
      split
      · rename_i mem
        exact ⟨m, rfl, there 0 d rfl mem, fun _ _ _ h => h⟩
      · refine ⟨_, if_pos fits, m.has_fill l first _ fits, fun slot v ne h => ?_⟩
        exact Flat.keeps m _ l apart first slot
          (Flat.block_rest m _ l first _ fits (m.fill_rest .full _ _)) ne .full v h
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

omit [DecidableEq α] in
-- What the host has for the other slots does not matter.
theorem load_congr (l : Layout) (given : List Nat) (xs ys : List (Datum α)) (first : Nat) (m : Flat (Cell α))
    (count : xs.length = ys.length) (same : ∀ i, first + i ∉ given → xs[i]? = ys[i]?) :
    load l given xs first m = load l given ys first m := by
  induction xs generalizing ys first m with
  | nil => rw [List.length_eq_zero_iff.mp count.symm]
  | cons x xs ih =>
    cases ys with
    | nil => cases count
    | cons y ys =>
      have rest (m : Flat (Cell α)) := ih ys (first+1) m (Nat.succ.inj count) fun i h => by
        have := same (i+1) (by rwa [Nat.add_comm i 1, ← Nat.add_assoc])
        simpa using this
      simp only [load]
      split
      · simp only [Option.bind_eq_bind, Option.bind_some, rest]
      · rename_i copied
        have : x = y := by simpa using same 0 copied
        simp only [this, rest]

theorem half_half : {e : Element} → (x : e.Number) → Arithmetic.half (Arithmetic.half x) = Arithmetic.half x
  | .i32, _ => rfl
  | .f32, x => x.half_half

-- It does not matter whether a sum is rounded before it is stored or by the store.
theorem round_once (s : Stage) (data : Nat → Nat → t.Number) (i : Nat) :
    s.out.round (s.exact data i) = s.out.round (s.value data i) := by
  unfold Stage.value
  cases s.step.terms with
  | none => rfl
  | some _ =>
    cases s.out with
    | full => rfl
    | half => exact (half_half _).symm

-- For all turns of the threads, the output has the values of the stage, and all
-- other memory stays as it is.
theorem device_sound [Device] [Rounds t] (s : Stage) (held : Held) (turns : List Nat) (l : Layout) (apart : l.Apart)
    (m : Flat (Cell t.Number)) (bounded : s.Bounded) (data : Nat → Nat → t.Number)
    (text : s.step.gpu = false → held.text = some (emit t s))
    (stored : Metal.Stored s (fun k => l.range (s.slot k)) m data)
    (sources : Metal.Room s fun k => l.range (s.slot k))
    (room : s.step.guard * s.out.cells ≤ l.capacity s.step.dst)
    (other : ∀ k, 0 < s.limit k → s.slot k ≠ s.step.dst)
    (enough : s.step.gpu = true → ∀ id < s.step.grid.gx * s.step.grid.tx,
      (Metal.shader t s).accesses ≤ turns.count id) :
    ∃ m', s.device held turns l m = some m' ∧
      (∀ i < s.step.guard, m'.element s.out (l.start s.step.dst + i * s.out.cells) =
        some (s.out.round (s.value data i))) ∧
      ∀ a, (∀ i < l.capacity s.step.dst, a ≠ l.start s.step.dst + i) → m' a = m a := by
  unfold Stage.device
  cases gpu : s.step.gpu with
  | true =>
    obtain ⟨m', run, output, rest⟩ := Metal.run_sound s (fun k => l.range (s.slot k))
      (l.range s.step.dst) turns m data stored bounded sources room
      (fun k p i j type hi hj => by
        have some_ : 0 < s.limit k := by
          apply Nat.pos_of_ne_zero
          intro none_
          rw [none_, Nat.zero_mul] at hi
          omega
        exact apart _ _ (other k some_) i j (Nat.lt_of_lt_of_le hi (sources k p type)) hj)
      (enough gpu)
    exact ⟨m', by rw [if_pos rfl]; exact run, output, Flat.block_rest m m' l _ _ room rest⟩
  | false =>
    have read : hostReads s l m = some (s.types.zipIdx.map fun x => (List.range (s.limit x.2)).map (data x.2)) := by
      refine Host.mapM_some _ _ fun (p, k) hx => ?_
      have type : s.types[k]? = some p := List.mem_zipIdx_iff_getElem?.mp hx
      refine (if_pos (sources k p type)).trans ?_
      exact Host.mapM_some _ _ fun i hi => stored k i p type (List.mem_range.mp hi)
    rw [if_neg (by decide), read]
    generalize reads : s.types.zipIdx.map (fun x => (List.range (s.limit x.2)).map (data x.2)) = xss
    have source : ∀ k, xss[k]?.getD [] = (List.range (s.limit k)).map (data k) := by
      intro k
      subst reads
      by_cases inside : k < s.types.length
      · simp [inside]
      · have : s.limit k = 0 := by simp [Stage.limit, ← bounded.counted, inside]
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
        cases at_ : xss[k]? <;> simp_all) held.element held.out held.guard held.terms held.tree (text gpu))
    have out := (Host.code_unique t s gpu _ _ _ _ _ (text gpu)).2.1
    rw [back] at result
    have count : (s.exacts xss).length = s.step.guard := by simp [Stage.exacts]
    simp only [run, Option.bind_some, result, out, Flat.write, count, if_pos room]
    refine ⟨_, rfl, fun i active => ?_, Flat.block_rest m _ l _ _ (by rw [count]; exact room) (m.fill_rest _ _ _)⟩
    refine (m.element_fill _ _ _ i (s.exact (fetchFrom xss) i) ?_).trans ?_
    · simp [Stage.exacts, active]
    rw [round_once]
    congr 2
    apply value_congr s _ _ i active
    intro p k j below _ reads
    have inside := bounded.inside p k j below reads
    simp [fetchFrom, readZero, source k, inside]

/-! ## f16 numbers stay as they are

An f16 node has numbers of f16 only. So no store of a run rounds. -/

theorem half_zero_ : (e : Element) → Arithmetic.half (zero : e.Number) = zero
  | .i32 => rfl
  | .f32 => by decide +kernel

def Settled (p : Precision) (xs : List t.Number) : Prop := ∀ i, p.round (readZero xs i) = readZero xs i

theorem Graph.settled (g : Graph) (args : List (Datum g.element.Number)) (ordered : g.ordered = true) (r : Nat)
    (d : Datum g.element.Number) (value : (g.values args)[r]?.join = some d) (p : Precision)
    (type : g.precisions[r]?.join = some p) : Settled p d.elements := by
  cases p with
  | full => exact fun _ => rfl
  | half =>
  induction r using Nat.strongRecOn generalizing d with
  | ind r ih =>
  cases node : g.nodes[r]? with
  | none =>
    have : g.precisions[r]? = none := by
      have : g.precisions.length = g.nodes.length := by simp [Graph.precisions, scan_length]
      simp_all
    simp [this] at type
  | some n =>
  rw [g.precision_step ordered n r node] at type
  rw [g.value_step args ordered n r node] at value
  cases n with
  | input | constant => simp [Node.precision] at type
  | binary op a b =>
    -- Only a product has f16 numbers, and it rounds them itself.
    simp only [Node.precision] at type
    split at type
    · simp only [Node.value] at value
      split at value
      · rename_i x y _ _
        obtain ⟨s, _, rfl⟩ := Option.map_eq_some_iff.mp value
        have one : ∀ cs, Arithmetic.half (op.at x y cs) = op.at x y cs := by
          intro cs
          cases op with
          | each => simp only [Binary.precision] at type; split at type <;> cases type
          | matmul q =>
            simp only [Binary.precision] at type
            split at type
            · cases type; exact half_half _
            · cases type
        intro i
        by_cases inside : i < size s
        · rw [tabulate_read s _ i inside]; exact one _
        · have : readZero (tabulate s fun cs => op.at x y cs).elements i = zero := by simp [tabulate, readZero, inside]
          rw [this]
          exact half_zero_ _
      · cases value
    · cases type
  | unary op a =>
    have before : a < r := by simpa using ordered_operands 0 g.nodes ordered r _ node a (by simp [Node.operands])
    obtain ⟨q, qa, type⟩ := Option.bind_eq_some_iff.mp type
    obtain ⟨x, xa, value⟩ := Option.bind_eq_some_iff.mp value
    obtain ⟨s, _, rfl⟩ := Option.map_eq_some_iff.mp value
    have one : ∀ cs, Arithmetic.half (op.at x s cs) = op.at x s cs := by
      intro cs
      cases op with
      | cast to =>
        simp only [Unary.precision] at type
        split at type
        · cases type; exact half_half _
        · cases type
      | sum | sumAxis => simp only [Unary.precision] at type; split at type <;> cases type
      | transpose | reshape | broadcast => cases type; exact ih a before x xa qa _
    intro i
    by_cases inside : i < size s
    · rw [tabulate_read s _ i inside]; exact one _
    · have : readZero (tabulate s fun cs => op.at x s cs).elements i = zero := by simp [tabulate, readZero, inside]
      rw [this]
      exact half_zero_ _

section Launch
variable [Device] (g : Graph) (vals : List (Option (Datum (g.element.Number)))) (types : List (Option Precision))

-- Every slot that the checker knows has its data at the start of its block, with the type of
-- the node.
def Stored (env : Slots) (l : Layout) (m : Flat (Cell g.element.Number)) : Prop :=
  ∀ slot e, env slot = some e →
    ∃ v, Represents vals e.content v ∧ m.Has l (Content.precision types (some e.content)) slot v

-- One stage on the shared memory.
private theorem stage_stored [Rounds g.element] (args : List (Datum (g.element.Number))) (shapes : List (Option Shape))
    (step : ∀ (r : Nat) (n : Node), g.nodes[r]? = some n → vals[r]?.join = n.value args vals)
    (typed : ∀ r : Nat, shapes[r]?.join = vals[r]?.join.map Datum.shape)
    (precise : Precise g types)
    (settled : ∀ (r : Nat) d p, vals[r]?.join = some d → types[r]?.join = some p → Settled p d.elements)
    (env : Slots) (t : Step) (s : Stage) (c : Content) (version : Nat)
    (h : checkStep g shapes types env t = some (s, c)) (l : Layout) (apart : l.Apart)
    (m : Flat (Cell g.element.Number)) (stored : Stored g vals types env l m) (held : Held) (turns : List Nat)
    (room : s.step.guard * s.out.cells ≤ l.capacity s.step.dst)
    (text : s.step.gpu = false → held.text = some (emit g.element s))
    (enough : s.step.gpu = true → ∀ id < s.step.grid.gx * s.step.grid.tx,
      (Metal.shader g.element s).accesses ≤ turns.count id) :
    ∃ m', s.device held turns l m = some m' ∧
      Stored g vals types (env.set t.dst ⟨c, version⟩) l m' := by
  obtain ⟨placed, _, _, same, limits, _, sorts, out⟩ := checkStep_parts g shapes types env t s c h
  have bounded := step_bounded g shapes types env t s c h
  -- The data of each source, read back from the memory.
  let type (slot : Nat) := Content.precision types ((env slot).map Entry.content)
  let length (slot : Nat) := (live shapes ((env slot).map Entry.content)).getD 0
  let data (slot : Nat) : List (g.element.Number) :=
    List.ofFn fun i : Fin (length slot) => (m.element (type slot) (l.start slot + i * (type slot).cells)).getD zero
  have source : ∀ x ∈ t.srcs, ∃ e, env x.1 = some e ∧
      Represents vals e.content (data x.1) ∧ m.Has l (type x.1) x.1 (data x.1) := by
    intro x hx
    obtain ⟨e, he, _⟩ := Option.map_eq_some_iff.mp (placed.2.2.2.2.1 x hx)
    obtain ⟨v, rep, has⟩ := stored x.1 e he
    have len : length x.1 = v.length := by
      simp [length, he, represents_length vals shapes typed e.content v rep]
    have sort : type x.1 = Content.precision types (some e.content) := by simp [type, he]
    have : data x.1 = v := by
      apply List.ext_getElem (by simp [data, len])
      intro i _ hi
      simp [data, sort, has.2 i hi, readZero, hi]
    exact ⟨e, he, this ▸ rep, by rw [this, sort]; exact has⟩
  have limit : ∀ k x, t.srcs[k]? = some x →
      s.limit k = (data x.1).length ∧ s.slot k = x.1 ∧ s.types[k]? = some (type x.1) := by
    intro k x hk
    simp [Stage.limit, limits, sorts, heldBy, hk, Stage.slot, same, data, length, type]
  have none_ : ∀ k, t.srcs[k]? = none → s.types[k]? = none ∧ s.limit k = 0 := by
    intro k hk
    simp [Stage.limit, limits, sorts, heldBy, hk]
  have room_ : Metal.Room s fun k => l.range (s.slot k) := by
    intro k p sort
    cases hk : t.srcs[k]? with
    | none => rw [(none_ k hk).1] at sort; cases sort
    | some x =>
      obtain ⟨len, slot, sort'⟩ := limit k x hk
      obtain ⟨_, _, _, has⟩ := source x (List.mem_of_getElem? hk)
      cases sort'.symm.trans sort
      show _ ≤ l.capacity (s.slot k)
      rw [len, slot]
      exact has.1
  have sources : Metal.Stored s (fun k => l.range (s.slot k)) m (fetchFrom (t.srcs.map fun x => data x.1)) := by
    intro k i p sort inside
    cases hk : t.srcs[k]? with
    | none => rw [(none_ k hk).1] at sort; cases sort
    | some x =>
      obtain ⟨len, slot, sort'⟩ := limit k x hk
      obtain ⟨_, _, _, has⟩ := source x (List.mem_of_getElem? hk)
      cases sort'.symm.trans sort
      rw [len] at inside
      simp only [slot, fetchFrom, List.getElem?_map, hk, Option.map_some, Option.getD_some]
      exact has.2 i inside
  have other : ∀ k, 0 < s.limit k → s.slot k ≠ s.step.dst := by
    intro k some_
    cases hk : t.srcs[k]? with
    | none => rw [(none_ k hk).2] at some_; contradiction
    | some x =>
      rw [(limit k x hk).2.1]
      exact bounded.apart x (by rw [same]; exact List.mem_of_getElem? hk)
  obtain ⟨m', run, values, rest⟩ := device_sound s held turns l apart m bounded _ text sources room_ room
    other enough
  refine ⟨m', run, ?_⟩
  intro slot e he
  simp only [Slots.set] at he
  split at he
  · rename_i eq
    subst eq
    simp only [Option.some.injEq] at he
    subst he
    have rep : Represents vals c (s.output (t.srcs.map fun x => data x.1)) := by
      apply stage_sound g vals (element_of g.element) args shapes types step typed precise env t s c h _ _ (by simp)
      intro k c' hk
      simp only [heldBy, List.getElem?_map, Option.map_eq_some_iff] at hk
      obtain ⟨x, hx, e', he', rfl⟩ := hk
      obtain ⟨e, he, rep, _⟩ := source x (List.mem_of_getElem? hx)
      rw [he] at he'
      cases he'
      exact ⟨data x.1, by simp [hx], rep⟩
    -- The numbers that the stage stores have the type of the block already.
    have kept : Settled s.out (s.output (t.srcs.map fun x => data x.1)) := by
      rw [out]
      cases c with
      | pass => exact fun _ => rfl
      | node r =>
        obtain ⟨d, hd, eq⟩ := rep
        rw [eq]
        simp only [Content.precision]
        cases sort : types[r]?.join with
        | none => exact fun _ => rfl
        | some p => exact settled r d p hd sort
    refine ⟨_, rep, ?_⟩
    simp only [← out]
    rw [same] at values room
    refine ⟨by simpa [Stage.output, same] using room, fun i hi => ?_⟩
    have active : i < t.guard := by simpa [Stage.output, same] using hi
    have here := kept i
    have value : readZero (s.output (t.srcs.map fun x => data x.1)) i =
        s.value (fetchFrom (t.srcs.map fun x => data x.1)) i := by
      simp [Stage.output, readZero, same, active]
    rw [value] at here ⊢
    rw [values i active, here]
  · rename_i ne
    obtain ⟨v, rep, has⟩ := stored slot e he
    exact ⟨v, rep, Flat.keeps m m' l apart _ slot rest (by rw [same]; exact ne) _ v has⟩

theorem launch_sound [Rounds g.element] (args : List (Datum (g.element.Number))) (shapes : List (Option Shape))
    (step : ∀ (r : Nat) (n : Node), g.nodes[r]? = some n → vals[r]?.join = n.value args vals)
    (typed : ∀ r : Nat, shapes[r]?.join = vals[r]?.join.map Datum.shape)
    (precise : Precise g types)
    (settled : ∀ (r : Nat) d p, vals[r]?.join = some d → types[r]?.join = some p → Settled p d.elements)
    (held : Nat → Held) (turns : Nat → List Nat) (l : Layout) (apart : l.Apart)
    (success : Nat → Bool) (ts : List Step) (env env' : Slots) (stages : List Stage)
    (version : Nat) (m : Flat (Cell g.element.Number))
    (h : checkSteps g shapes types env version ts = some (env', stages))
    (room : ∀ s ∈ stages, s.step.guard * s.out.cells ≤ l.capacity s.step.dst)
    (printed : Printed g.element held stages version) (complete : Complete g.element turns stages version)
    (stored : Stored g vals types env l m) :
    (∀ m', launch held turns l success stages version m = some m' → Stored g vals types env' l m') ∧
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
      obtain ⟨m1, eq, next⟩ := stage_stored g vals types args shapes step typed precise settled env t s c version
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
  start slot := ((bs.find? (·.slot == slot)).map (·.start / 2)).getD 0
  capacity slot := ((bs.find? (·.slot == slot)).map (·.bytes / 2)).getD 0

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
  (∀ x ∈ g.inputs.zipIdx, size x.1 * Precision.full.cells ≤ (layout bs).capacity x.2) ∧
  ∀ s ∈ ss, s.step.guard * s.out.cells ≤ (layout bs).capacity s.step.dst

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
      ∀ (held : Nat → Held) (turns : Nat → List Nat) (success : Nat → Bool) (m : Flat (Cell g.element.Number)),
        let l := layout (blocks events)
        Printed g.element held stages 1 → Complete g.element turns stages 1 →
        (∀ x ∈ feed.given before, ∀ d : Datum (g.element.Number), args[x.1]? = some d →
          d.elements.length * Precision.full.cells ≤ l.capacity x.1 → m.Has l .full x.1 d.elements) →
        let result := perform stages held turns l success ((feed.given before).map Prod.fst) (feed.others p.results) args m
        (∀ out, result = some out → out.2 = (feed.others ds).map Datum.elements ∧
          ∀ (j : Nat) x d, p.results[j]? = some x → ds[j]? = some d → out.1.Has l .full x.1 d.elements) ∧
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
  dsimp only at whole
  split at whole
  · rename_i well
    have ordered := well.1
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
        have wide : ∀ i e, args[i]? = some e → e.elements.length * Precision.full.cells ≤ l.capacity (0 + i) := by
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
        have stored : Stored g (g.values args) g.precisions (initial g) l m1 := by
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
            have type : g.precisions[r]?.join = some .full := g.precision_step ordered _ r node
            exact ⟨_, ⟨args[slot], value, rfl⟩, by simpa [Content.precision, type] using has slot _ at_⟩
          · contradiction
        obtain ⟨some_, total⟩ := launch_sound g (g.values args) g.precisions args g.shapes
          (fun r n hn => g.value_step args ordered n r hn) (g.shapes_sound args accepts)
          (g.precise ordered well.2.1) (fun r d p value type => g.settled args ordered r d value p type)
          held turns l apart success p.steps _ _ _ 1 m1 steps room printed complete stored
        -- The slot of a result has its data after the last stage.
        have final : ∀ m2, launch held turns l success stages' 1 m1 = some m2 →
            All (fun (x : Nat × Shape) d => d.shape = x.2 ∧ m2.Has l .full x.1 d.elements) p.results ds := by
          intro m2 eq
          refine all.mono fun x d holds => ⟨holds.1, ?_⟩
          obtain ⟨_, e, r, root, he, content, hd⟩ := holds
          obtain ⟨v, rep, has⟩ := some_ m2 eq x.1 e he
          rw [content] at rep has
          simp only [Content.precision, well.2.2 r root, Option.getD_some] at has
          obtain ⟨d', hd', rfl⟩ := rep
          rw [hd] at hd'
          cases hd'
          exact has
        have read : ∀ m2, launch held turns l success stages' 1 m1 = some m2 →
            (feed.others p.results).mapM (fun x => m2.read l .full x.1 (size x.2)) =
              some ((feed.others ds).map Datum.elements) := by
          intro m2 eq
          refine ((final m2 eq).others feed).mapM fun x d holds => ?_
          have := Flat.read_has m2 l .full x.1 _ holds.2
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
      ∀ (held : Nat → Held) (turns : Nat → List Nat) (success : Nat → Bool) (m : Flat (Cell g.element.Number)),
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
      ∀ (held : Nat → Held) (turns : Nat → List Nat) (success : Nat → Bool) (m : Flat (Cell g.element.Number)),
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
