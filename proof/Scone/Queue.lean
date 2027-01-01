import Scone.Translation

namespace Scone

-- The two triples passed to dispatchThreadgroups. Keep all six dimensions
-- so a change of layout cannot pass by preserving just the total lane count.
structure Grid where
  gx : Nat
  gy : Nat
  gz : Nat
  tx : Nat
  ty : Nat
  tz : Nat
  deriving DecidableEq, Repr

def Step.grid (t : Step) : Grid := ⟨t.groups, 1, 1, width t.gpu, 1, 1⟩

def Stage.dispatchGrid (s : Stage) : Option Grid :=
  if s.step.gpu ∧ s.step.groups ≠ 0 then some s.step.grid else none

-- Submission tickets are positive and process-wide. Zero denotes a host
-- producer or a fresh zero buffer. Completions are successful observations
-- in submission order, not timestamps of hardware interrupts.
inductive Event
  | write (slot bytes : Nat)
  | read (slot bytes writer : Nat)
  | submit (ticket dst : Nat) (grid : Grid) (srcs : List (Nat × Nat)) -- slot, writer
  | complete (ticket : Nat)
  | seal
  | retire (slot : Nat)
  | block (slot start bytes busy : Nat) -- the slot takes over memory
  deriving DecidableEq, Repr

def Event.grid : Event → Option Grid
  | .submit _ _ grid _ => some grid
  | _ => none

def slotCount (g : Graph) (ss : List Stage) : Nat :=
  ss.foldl (fun m s => max m (s.step.dst + 1)) g.inputs.length

-- The last producer of each slot.
abbrev Writers := Nat → Nat
def Writers.set (w : Writers) (slot ticket : Nat) : Writers :=
  fun i => if i = slot then ticket else w i

-- A submission reads the most recent producer of each source. All earlier
-- uses of a reused slot precede it on the same ordered device queue. Host
-- operations require an empty queue. The terminal state retires every private
-- slot once.
inductive Safe (slots : Nat) : Nat → Writers → List Nat → List Event → Prop
  | submit (later : last < ticket) (apart : ∀ s ∈ srcs, s.1 ≠ dst)
      (current : ∀ s ∈ srcs, s.2 = writers s.1)
      (rest : Safe slots ticket (writers.set dst ticket) (pending ++ [ticket]) es) :
      Safe slots last writers pending (.submit ticket dst grid srcs :: es)
  | complete (rest : Safe slots last writers pending es) :
      Safe slots last writers (ticket :: pending) (.complete ticket :: es)
  | read (current : writer = writers slot) (rest : Safe slots last writers [] es) :
      Safe slots last writers [] (.read slot bytes writer :: es)
  | write (rest : Safe slots last (writers.set slot 0) [] es) :
      Safe slots last writers [] (.write slot bytes :: es)
  | seal : Safe slots last writers [] (.seal :: (List.range slots).map Event.retire)

theorem Safe.drain (pending : List Nat) (h : Safe slots last writers [] es) :
    Safe slots last writers pending (pending.map Event.complete ++ es) := by
  induction pending with
  | nil => exact h
  | cons _ _ ih => exact .complete ih

-- The host reads its sources in order.
def Stage.reads (s : Stage) (writers : Writers) : List Event :=
  (s.step.srcs.zip s.limits).map fun (src, n) => .read src.1 (4*n) (writers src.1)

theorem Safe.reads (s : Stage) (h : Safe slots last writers [] es) :
    Safe slots last writers [] (s.reads writers ++ es) := by
  unfold Stage.reads
  induction s.step.srcs.zip s.limits with
  | nil => exact h
  | cons _ _ ih => exact .read rfl ih

theorem reads_grid (s : Stage) (writers : Writers) :
    (s.reads writers).filterMap Event.grid = [] := by
  unfold Stage.reads
  induction s.step.srcs.zip s.limits with
  | nil => rfl
  | cons _ _ _ => simp [Event.grid]

-- After the last stage the host reads the results in order.
def finalReads (results : List (Nat × Shape)) (writers : Writers) : List Event :=
  results.map fun (slot, shape) => .read slot (4 * size shape) (writers slot)

theorem Safe.finalReads (results : List (Nat × Shape)) (h : Safe slots last writers [] es) :
    Safe slots last writers [] (finalReads results writers ++ es) := by
  unfold Scone.finalReads
  induction results with
  | nil => exact h
  | cons _ _ ih => exact .read rfl ih

theorem finalReads_grid (results : List (Nat × Shape)) (writers : Writers) :
    (finalReads results writers).filterMap Event.grid = [] := by
  unfold finalReads
  induction results with
  | nil => rfl
  | cons _ _ _ => simp [Event.grid]

-- Regenerate every field except the actual ticket choices. Interleaved
-- submissions from other plans may leave gaps. An empty grid issues none.
def schedule (slots : Nat) (results : List (Nat × Shape)) : List Stage → List Nat → Nat → Writers →
    List Nat → Option (List Event)
  | [], ids, _, writers, pending =>
    if ids.isEmpty then
      some (pending.map Event.complete ++ (finalReads results writers ++
        .seal :: (List.range slots).map Event.retire))
    else none
  | s :: ss, ids, last, writers, pending =>
    let t := s.step
    if t.gpu then
      if t.groups = 0 then schedule slots results ss ids last writers pending
      else match ids with
        | [] => none
        | ticket :: tail =>
          if last < ticket ∧ ∀ s ∈ t.srcs, s.1 ≠ t.dst then
            (schedule slots results ss tail ticket (writers.set t.dst ticket)
              (pending ++ [ticket])).map (fun es =>
                .submit ticket t.dst t.grid (t.srcs.map fun s => (s.1, writers s.1)) :: es)
          else none
    else
      (schedule slots results ss ids last (writers.set t.dst 0) []).map (fun es =>
        pending.map Event.complete ++ (s.reads writers ++ .write t.dst (4*t.guard) :: es))

theorem schedule_sound (ss : List Stage)
    (h : schedule slots results ss ids last writers pending = some events) :
    Safe slots last writers pending events ∧
    events.filterMap Event.grid = ss.filterMap Stage.dispatchGrid := by
  induction ss generalizing ids last writers pending events with
  | nil =>
    simp only [schedule] at h
    split at h
    · cases h
      refine ⟨.drain pending (.finalReads results .seal), ?_⟩
      simp [Event.grid, finalReads_grid]
    · contradiction
  | cons s ss ih =>
    simp only [schedule] at h
    split at h
    · rename_i gpu
      split at h
      · rename_i empty
        simpa [Stage.dispatchGrid, empty] using ih h
      · split at h
        · contradiction
        · split at h
          · rename_i ok
            obtain ⟨_, step, rfl⟩ := Option.map_eq_some_iff.mp h
            obtain ⟨safe, grids⟩ := ih step
            refine ⟨.submit ok.1 ?_ ?_ safe, ?_⟩
            · intro x hx
              obtain ⟨y, hy, rfl⟩ := List.mem_map.mp hx
              exact ok.2 y hy
            · intro x hx
              obtain ⟨y, _, rfl⟩ := List.mem_map.mp hx
              rfl
            · simp_all [Event.grid, Stage.dispatchGrid]
          · contradiction
    · obtain ⟨_, step, rfl⟩ := Option.map_eq_some_iff.mp h
      obtain ⟨safe, grids⟩ := ih step
      refine ⟨.drain pending (.reads s (.write safe)), ?_⟩
      simp_all [Event.grid, Stage.dispatchGrid, reads_grid]

def Event.issued : Event → Option Nat
  | .submit ticket _ _ _ => some ticket
  | _ => none

def Event.finished : Event → Option Nat
  | .complete ticket => some ticket
  | _ => none

def Event.active : Event → Bool
  | .seal | .retire _ | .block .. => false
  | _ => true

-- In the entire run, and also at any continuation with outstanding work,
-- all obligations are discharged in order before the first retirement.
theorem Safe.accounted (h : Safe slots last writers pending events) :
    ∃ body : List Event,
      events = body ++ .seal :: (List.range slots).map Event.retire ∧
      body.all Event.active = true ∧
      pending ++ body.filterMap Event.issued = body.filterMap Event.finished := by
  induction h with
  | «seal» => exact ⟨[], rfl, rfl, rfl⟩
  | submit _ _ _ _ ih | complete _ ih | read _ _ ih | write _ ih =>
    obtain ⟨body, rfl, live, balance⟩ := ih
    refine ⟨_ :: body, rfl, ?_, ?_⟩
    · simp [Event.active, live]
    · simpa [Event.issued, Event.finished] using balance

-- The host fills the input slots first.
def loads (g : Graph) : List Event :=
  g.inputs.zipIdx.map fun (shape, i) => .write i (4 * size shape)

theorem Safe.loads (inputs : List (Shape × Nat)) (writers : Writers)
    (h : ∀ w, (∀ i, writers i = 0 → w i = 0) → Safe slots last w [] es) :
    Safe slots last writers []
      (inputs.map (fun (shape, i) => Event.write i (4 * size shape)) ++ es) := by
  induction inputs generalizing writers with
  | nil => exact h writers (fun _ e => e)
  | cons x xs ih =>
    refine .write (ih _ fun w hw => h w fun i e => hw i ?_)
    simp only [Writers.set]
    split
    · rfl
    · exact e

def audit (g : Graph) (p : Plan) (ss : List Stage) (events : List Event) : Bool :=
  let ids := events.filterMap Event.issued
  decide ((schedule (slotCount g ss) p.results ss ids 0 (fun _ => 0) []).map
    (fun es => loads g ++ es) = some events)

theorem audit_sound (h : audit g p ss events = true) :
    Safe (slotCount g ss) 0 (fun _ => 0) [] events ∧
    events.filterMap Event.grid = ss.filterMap Stage.dispatchGrid := by
  simp only [audit, decide_eq_true_eq] at h
  obtain ⟨_, step, rfl⟩ := Option.map_eq_some_iff.mp h
  obtain ⟨safe, grids⟩ := schedule_sound ss step
  constructor
  · apply Safe.loads
    intro w hw
    have : w = fun _ => 0 := funext fun i => hw i rfl
    rw [this]
    exact safe
  · have none_ : (loads g).filterMap Event.grid = [] := by
      unfold loads
      induction g.inputs.zipIdx with
      | nil => rfl
      | cons _ _ _ => simp [Event.grid]
    rw [List.filterMap_append, none_, List.nil_append, grids]

def validateRun (g : Graph) (p : Plan) (code : List String) (events : List Event) : Bool :=
  match compile g p with
  | some stages => decide (code = stages.map (emit g.element)) && audit g p stages events
  | none => false

theorem validated_run (g : Graph) (p : Plan) (code : List String) (events : List Event)
    (h : validateRun g p code events = true) :
    ∃ stages, compile g p = some stages ∧ code = stages.map (emit g.element) ∧
      audit g p stages events = true := by
  unfold validateRun at h
  split at h
  · rename_i stages e
    simp only [Bool.and_eq_true, decide_eq_true_eq] at h
    exact ⟨stages, e, h⟩
  · contradiction

end Scone
