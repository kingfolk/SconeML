import Scone.Host
import Scone.Metal
import Scone.Source

/- A whole run. Metal stages run their shader, host stages the OCaml text. -/
namespace Scone

open Metal (Buffers fitsWords)

-- The host reads the live prefix of each source, and writes the whole result.
def hostReads (s : Stage) (b : Buffers) : Option (List (List Word)) :=
  (List.range s.limits.length).mapM fun k =>
    if s.limit k ≤ b.capacity k then some (List.ofFn fun j : Fin (s.limit k) => b.data k j)
    else none

-- What the binding holds for a host stage: the output length and the tree.
abbrev Held := Int × Host.Tree

def Stage.device (s : Stage) (held : Held) (order : List Lane) (b : Buffers) (capacity : Nat)
    (old : Storage) : Option Storage :=
  if s.step.gpu then
    (Metal.shader s).run b capacity (order.map s.step.grid.globalId) old
  else do
    let out ← Host.stage (← hostReads s b) held.1 held.2
    if out.length ≤ capacity then some fun i => out[i]?.getD (old i) else none

private theorem reads_sound (s : Stage) (b : Buffers) (sources : ∀ k, s.limit k ≤ b.capacity k) :
    hostReads s b = some ((List.range s.limits.length).map
      fun k => List.ofFn fun j : Fin (s.limit k) => b.data k j) :=
  Host.mapM_some _ _ fun k _ => if_pos (sources k)

theorem device_sound (s : Stage) (held : Held) (order : List Lane) (b : Buffers) (capacity : Nat)
    (old : Storage) (bounded : s.Bounded)
    (fits : (!s.step.gpu || fitsWords s.step.guard s.formula) = true)
    (text : s.step.gpu = false → Host.code held.1 held.2 = some (emit s))
    (sources : ∀ k, s.limit k ≤ b.capacity k) (output : s.step.guard ≤ capacity)
    (perm : order.Perm s.step.grid.lanes) :
    s.device held order b capacity old = some (stores s b.data order old) := by
  unfold Stage.device
  cases gpu : s.step.gpu with
  | true =>
    rw [if_pos rfl]
    exact Metal.run_sound s order b capacity old bounded (by simpa [gpu] using fits) sources
      output perm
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
    rw [Host.stage_sound s gpu bounded xss (fun k => by simp [source k]) held.1 held.2 (text gpu)]
    simp only [Option.bind_some, Stage.output, List.length_ofFn, if_pos output]
    congr 1
    funext i
    rw [(stores_sound s b.data order old bounded perm).2 i]
    by_cases active : i < s.step.guard
    · simp only [active, List.getElem?_ofFn, dif_pos, Option.getD_some, if_true]
      apply fetch_congr
      intro k j reads
      have inside := bounded.inside i k j active reads
      simp [fetchFrom, readZero, source k, inside]
    · simp [active]

/-! ## Plans -/

-- What else a run may choose for each version: the number of elements that the
-- sources and the output have.
structure Sizes where
  sources : Nat → Nat → Nat
  output : Nat → Nat

def Sizes.Enough (z : Sizes) : List Stage → Nat → Prop
  | [], _ => True
  | s :: ss, version =>
    (∀ k, s.limit k ≤ z.sources version k) ∧ s.step.guard ≤ z.output version ∧
      z.Enough ss (version+1)

-- The binding sends the text of what it holds to the checker.
def Printed (held : Nat → Held) : List Stage → Nat → Prop
  | [], _ => True
  | s :: ss, version =>
    (s.step.gpu = false → Host.code (held version).1 (held version).2 = some (emit s)) ∧
      Printed held ss (version+1)

-- As `interleave`, but each stage runs its program.
def launch (held : Nat → Held) (d : Schedule) (z : Sizes) (success : Nat → Bool) :
    List Stage → Nat → Memory → Memory
  | [], _, mem => mem
  | s :: ss, version, mem =>
    let value := if success version then do
      let vs ← s.sources mem
      let out ← s.device (held version) (d.order version)
        ⟨z.sources version, backing s vs (d.stale version)⟩ (z.output version) (d.old version)
      return List.ofFn fun i : Fin s.step.guard => out i.val
      else none
    launch held d z success ss (version+1) (mem.set s.step.dst value)

theorem launch_refines (held : Nat → Held) (d : Schedule) (z : Sizes) (success : Nat → Bool)
    (ss : List Stage) (version : Nat) (mem : Memory) (bounded : ∀ s ∈ ss, s.Bounded)
    (fits : ∀ s ∈ ss, (!s.step.gpu || fitsWords s.step.guard s.formula) = true)
    (printed : Printed held ss version)
    (complete : d.Complete ss version) (enough : z.Enough ss version) :
    launch held d z success ss version mem = interleave d success ss version mem := by
  induction ss generalizing version mem with
  | nil => rfl
  | cons s ss ih =>
    obtain ⟨sources, output, rest⟩ := enough
    rw [launch, interleave]
    simp only [device_sound s _ _ ⟨z.sources version, _⟩ _ _ (bounded s (by simp))
      (fits s (by simp)) printed.1 sources output complete.1]
    rw [ih _ _ (fun u hu => bounded u (List.mem_cons_of_mem _ hu))
      (fun u hu => fits u (List.mem_cons_of_mem _ hu)) printed.2 complete.2 rest]
    congr 2
    split
    · cases s.sources mem <;> rfl
    · rfl

-- The two verdicts of the checker, before a pipeline exists and after a run.
-- The graph of a plan can come without the program that it was written as.
def check (q : Option Program) (g : Graph) (p : Plan) (code sources : List String) : Bool :=
  q.all (checkSource g) && validate g p code &&
    (compile g p).any (Metal.validateSources · sources)

def checkRun (q : Option Program) (g : Graph) (p : Plan) (code sources : List String)
    (events : List Event) : Bool :=
  q.all (checkSource g) && validateRun g p code events &&
    (compile g p).any (Metal.validateSources · sources)

-- An accepted run computes the graph with the accepted Metal source and the
-- OCaml executor, for every order of the threads, all data in reused buffers
-- and all failures.
theorem execution_sound (q : Option Program) (g : Graph) (p : Plan) (code sources : List String)
    (events : List Event) (h : checkRun q g p code sources events = true)
    (args : List Datum) (accepts : g.Accepts args)
    (mem : Memory) (loaded : Loaded g args mem) (success : Nat → Bool) :
    ∃ stages d, compile g p = some stages ∧ code = stages.map emit ∧
      sources = stages.map Metal.source ∧
      Safe (slotCount g stages) 0 (fun _ => 0) [] events ∧
      events.filterMap Event.grid = stages.filterMap Stage.dispatchGrid ∧
      g.eval args = some d ∧ d.shape = p.shape ∧
      ∀ (held : Nat → Held) (schedule : Schedule) (sizes : Sizes),
        Printed held stages 1 → schedule.Complete stages 1 → sizes.Enough stages 1 →
        (∀ v, launch held schedule sizes success stages 1 mem p.slot = some v →
          v = d.elements) ∧
        (succeeds success stages 1 = true →
          launch held schedule sizes success stages 1 mem p.slot = some d.elements) := by
  simp only [checkRun, Bool.and_eq_true] at h
  obtain ⟨stages, d, compiled, code, safe, grids, value, shape, sound⟩ :=
    parallel_translation_sound g p code events h.1.2 args accepts mem loaded success
  have texts := h.2
  simp only [compiled, Option.any_some, Metal.validateSources, Bool.and_eq_true,
    decide_eq_true_eq, List.all_eq_true] at texts
  refine ⟨stages, d, compiled, code, texts.1, safe, grids, value, shape,
    fun held schedule sizes printed complete enough => ?_⟩
  rw [launch_refines held schedule sizes success stages 1 mem (plan_bounded g p stages compiled)
    texts.2 printed complete enough]
  exact sound schedule complete

-- The same for a program: a result is the one that its text means.
theorem program_sound (q : Program) (g : Graph) (p : Plan) (code sources : List String)
    (events : List Event) (h : checkRun (some q) g p code sources events = true)
    (args : List Datum) (accepts : g.Accepts args)
    (mem : Memory) (loaded : Loaded g args mem) (success : Nat → Bool) :
    ∃ stages d, compile g p = some stages ∧ q.Means args d ∧ d.shape = p.shape ∧
      ∀ (held : Nat → Held) (schedule : Schedule) (sizes : Sizes),
        Printed held stages 1 → schedule.Complete stages 1 → sizes.Enough stages 1 →
        (∀ v, launch held schedule sizes success stages 1 mem p.slot = some v →
          v = d.elements) ∧
        (succeeds success stages 1 = true →
          launch held schedule sizes success stages 1 mem p.slot = some d.elements) := by
  obtain ⟨stages, d, compiled, _, _, _, _, value, shape, sound⟩ :=
    execution_sound (some q) g p code sources events h args accepts mem loaded success
  simp only [checkRun, Option.all_some, Bool.and_eq_true] at h
  obtain ⟨e, means, same⟩ := source_sound g q h.1.1 args accepts
  obtain rfl := Option.some.inj (value.symm.trans same)
  exact ⟨stages, d, compiled, means, shape, sound⟩

end Scone
