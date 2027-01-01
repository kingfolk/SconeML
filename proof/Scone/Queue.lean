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
  | take (slot number : Nat) -- it has the contents that an earlier run left under this number
  | keep (slot number : Nat) -- its contents stay after the run, under this number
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
-- operations require an empty queue. Work of earlier runs is finished, so a
-- slot with their contents has no producer either. After the seal comes only
-- the given end of the run.
inductive Safe (ending : List Event) : Nat → Writers → List Nat → List Event → Prop
  | submit (later : last < ticket) (apart : ∀ s ∈ srcs, s.1 ≠ dst)
      (current : ∀ s ∈ srcs, s.2 = writers s.1)
      (rest : Safe ending ticket (writers.set dst ticket) (pending ++ [ticket]) es) :
      Safe ending last writers pending (.submit ticket dst grid srcs :: es)
  | complete (rest : Safe ending last writers pending es) :
      Safe ending last writers (ticket :: pending) (.complete ticket :: es)
  | read (current : writer = writers slot) (rest : Safe ending last writers [] es) :
      Safe ending last writers [] (.read slot bytes writer :: es)
  | write (rest : Safe ending last (writers.set slot 0) [] es) :
      Safe ending last writers [] (.write slot bytes :: es)
  | take (rest : Safe ending last (writers.set slot 0) [] es) :
      Safe ending last writers [] (.take slot number :: es)
  | seal : Safe ending last writers [] (.seal :: ending)

theorem Safe.drain (pending : List Nat) (h : Safe ending last writers [] es) :
    Safe ending last writers pending (pending.map Event.complete ++ es) := by
  induction pending with
  | nil => exact h
  | cons _ _ ih => exact .complete ih

-- The size of a number in a buffer.
def Precision.bytes : Precision → Nat
  | .full => 4
  | .half => 2

-- The host reads its sources in order.
def Stage.reads (s : Stage) (writers : Writers) : List Event :=
  (s.step.srcs.zip (s.limits.zip s.types)).map fun (src, n, p) => .read src.1 (p.bytes * n) (writers src.1)

theorem Safe.reads (s : Stage) (h : Safe ending last writers [] es) :
    Safe ending last writers [] (s.reads writers ++ es) := by
  unfold Stage.reads
  induction s.step.srcs.zip (s.limits.zip s.types) with
  | nil => exact h
  | cons _ _ ih => exact .read rfl ih

theorem reads_grid (s : Stage) (writers : Writers) :
    (s.reads writers).filterMap Event.grid = [] := by
  unfold Stage.reads
  induction s.step.srcs.zip (s.limits.zip s.types) with
  | nil => rfl
  | cons _ _ _ => simp [Event.grid]

-- After the last stage the host reads the results in order.
def finalReads (results : List (Nat × Shape)) (writers : Writers) : List Event :=
  results.map fun (slot, shape) => .read slot (4 * size shape) (writers slot)

theorem Safe.finalReads (results : List (Nat × Shape)) (h : Safe ending last writers [] es) :
    Safe ending last writers [] (finalReads results writers ++ es) := by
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
def schedule (ending : List Event) (results : List (Nat × Shape)) : List Stage → List Nat → Nat → Writers →
    List Nat → Option (List Event)
  | [], ids, _, writers, pending =>
    if ids.isEmpty then
      some (pending.map Event.complete ++ (finalReads results writers ++
        .seal :: ending))
    else none
  | s :: ss, ids, last, writers, pending =>
    let t := s.step
    if t.gpu then
      if t.groups = 0 then schedule ending results ss ids last writers pending
      else match ids with
        | [] => none
        | ticket :: tail =>
          if last < ticket ∧ ∀ s ∈ t.srcs, s.1 ≠ t.dst then
            (schedule ending results ss tail ticket (writers.set t.dst ticket)
              (pending ++ [ticket])).map (fun es =>
                .submit ticket t.dst t.grid (t.srcs.map fun s => (s.1, writers s.1)) :: es)
          else none
    else
      (schedule ending results ss ids last (writers.set t.dst 0) []).map (fun es =>
        pending.map Event.complete ++ (s.reads writers ++ .write t.dst (s.out.bytes * t.guard) :: es))

theorem schedule_sound (ss : List Stage)
    (calm : ending.filterMap Event.grid = [])
    (h : schedule ending results ss ids last writers pending = some events) :
    Safe ending last writers pending events ∧
    events.filterMap Event.grid = ss.filterMap Stage.dispatchGrid := by
  induction ss generalizing ids last writers pending events with
  | nil =>
    simp only [schedule] at h
    split at h
    · cases h
      refine ⟨.drain pending (.finalReads results .seal), ?_⟩
      simp [Event.grid, finalReads_grid, calm]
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
  | .seal | .retire _ | .block .. | .keep .. => false
  | _ => true

-- In the entire run, and also at any continuation with outstanding work,
-- all obligations are discharged in order before the first retirement.
theorem Safe.accounted (h : Safe ending last writers pending events) :
    ∃ body : List Event,
      events = body ++ .seal :: ending ∧
      body.all Event.active = true ∧
      pending ++ body.filterMap Event.issued = body.filterMap Event.finished := by
  induction h with
  | «seal» => exact ⟨[], rfl, rfl, rfl⟩
  | submit _ _ _ _ ih | complete _ ih | read _ _ ih | write _ ih | take _ ih =>
    obtain ⟨body, rfl, live, balance⟩ := ih
    refine ⟨_ :: body, rfl, ?_, ?_⟩
    · simp [Event.active, live]
    · simpa [Event.issued, Event.finished] using balance

/-! ## State

A run can leave results on the device for the next one. The recorder gives a number to the
contents of such a buffer, and takes it away when something writes there. -/

-- Inputs of a run that are results of the run before it: the places of the input and the result.
abbrev Feed := List (Nat × Nat)

def Feed.inputs (feed : Feed) : List Nat := feed.map Prod.fst

-- The slots of the new state.
def Feed.slots (feed : Feed) (p : Plan) : List Nat :=
  feed.filterMap fun x => p.results[x.2]?.map Prod.fst

-- The results that are not state. The host reads only these.
def Feed.others (feed : Feed) (xs : List β) : List β :=
  (xs.zipIdx.filter fun x => x.2 ∉ feed.map Prod.snd).map Prod.fst

-- Each part of the state has one input and one result, with the same shape.
def Feed.Fits (feed : Feed) (g : Graph) (p : Plan) : Prop :=
  feed.inputs.Pairwise (· < ·) ∧ (feed.slots p).Nodup ∧
  ∀ x ∈ feed, (g.inputs[x.1]?).isSome ∧ g.inputs[x.1]? = p.results[x.2]?.map Prod.snd

instance (feed : Feed) (g : Graph) (p : Plan) : Decidable (feed.Fits g p) := by
  unfold Feed.Fits; infer_instance

def Event.taken : Event → Option (Nat × Nat)
  | .take slot number => some (slot, number)
  | _ => none

def Event.kept : Event → Option (Nat × Nat)
  | .keep slot number => some (slot, number)
  | _ => none

-- The numbers of the state after a run. They come first among those that stay.
def Feed.numbers (feed : Feed) (events : List Event) : List Nat :=
  ((events.filterMap Event.kept).map Prod.snd).take feed.length

-- The state before a run is in the slots of its inputs.
def Feed.given (feed : Feed) (before : List Nat) : List (Nat × Nat) := feed.inputs.zip before

-- What stays after the seal: the new state, and also the old one, since nobody has checked
-- the run at this time.
def Feed.stays (feed : Feed) (p : Plan) (before numbers : List Nat) : List (Nat × Nat) :=
  (feed.slots p).zip numbers ++ (feed.given before).filter fun x => x.1 ∉ feed.slots p

def closing (slots : Nat) (stays : List (Nat × Nat)) : List Event :=
  stays.map (fun x => .keep x.1 x.2) ++
    ((List.range slots).filter fun slot => slot ∉ stays.map Prod.fst).map Event.retire

-- The host first fills the input slots that have no contents from the run before.
def loads (g : Graph) (given : List (Nat × Nat)) : List Event :=
  given.map (fun x => .take x.1 x.2) ++
    (g.inputs.zipIdx.filter fun x => x.2 ∉ given.map Prod.fst).map fun x => .write x.2 (4 * size x.1)

theorem Safe.takes (given : List (Nat × Nat)) (h : Safe ending last (fun _ => 0) [] es) :
    Safe ending last (fun _ => 0) [] (given.map (fun x => Event.take x.1 x.2) ++ es) := by
  have same (slot : Nat) : Writers.set (fun _ => 0) slot 0 = fun _ => 0 := by
    funext i; simp [Writers.set]
  induction given with
  | nil => exact h
  | cons x xs ih => exact .take (by rw [same]; exact ih)

theorem Safe.writes (inputs : List (Shape × Nat)) (h : Safe ending last (fun _ => 0) [] es) :
    Safe ending last (fun _ => 0) []
      (inputs.map (fun x => Event.write x.2 (4 * size x.1)) ++ es) := by
  have same (slot : Nat) : Writers.set (fun _ => 0) slot 0 = fun _ => 0 := by
    funext i; simp [Writers.set]
  induction inputs with
  | nil => exact h
  | cons x xs ih => exact .write (by rw [same]; exact ih)

-- Without a feed this is a run on its own: all inputs come from the host and nothing stays.
def audit (g : Graph) (p : Plan) (ss : List Stage) (feed : Feed) (before : List Nat)
    (events : List Event) : Bool :=
  let ids := events.filterMap Event.issued
  let numbers := feed.numbers events
  decide (feed.Fits g p ∧ (before = [] ∨ before.length = feed.length) ∧ numbers.length = feed.length ∧
    (schedule (closing (slotCount g ss) (feed.stays p before numbers)) (feed.others p.results) ss ids 0
      (fun _ => 0) []).map (fun es => loads g (feed.given before) ++ es) = some events)

private theorem nothing (xs : List β) : xs.filterMap (fun _ => (none : Option γ)) = [] :=
  List.filterMap_eq_nil_iff.mpr fun _ _ => rfl

-- The stages and the host's part in them take nothing over and leave nothing.
private theorem schedule_quiet (v : Event → Option β) (submit : ∀ a b c d, v (.submit a b c d) = none)
    (complete : ∀ a, v (.complete a) = none) (read : ∀ a b c, v (.read a b c) = none)
    (write : ∀ a b, v (.write a b) = none) (sealed : v .seal = none) (ss : List Stage)
    (h : schedule ending results ss ids last writers pending = some events) :
    events.filterMap v = ending.filterMap v := by
  induction ss generalizing ids last writers pending events with
  | nil =>
    simp only [schedule] at h
    split at h
    · cases h
      simp [finalReads, List.filterMap_map, Function.comp_def, complete, sealed, read, nothing]
    · contradiction
  | cons s ss ih =>
    simp only [schedule] at h
    split at h
    · split at h
      · exact ih h
      · split at h
        · contradiction
        · split at h
          · obtain ⟨_, step, rfl⟩ := Option.map_eq_some_iff.mp h
            rw [List.filterMap_cons, submit, ih step]
          · contradiction
    · obtain ⟨_, step, rfl⟩ := Option.map_eq_some_iff.mp h
      simp [Stage.reads, List.filterMap_map, Function.comp_def, complete, read, write, nothing, ih step]

theorem audit_sound (h : audit g p ss feed before events = true) :
    feed.Fits g p ∧ (before = [] ∨ before.length = feed.length) ∧
    (feed.numbers events).length = feed.length ∧
    Safe (closing (slotCount g ss) (feed.stays p before (feed.numbers events))) 0 (fun _ => 0) [] events ∧
    events.filterMap Event.grid = ss.filterMap Stage.dispatchGrid ∧
    events.filterMap Event.taken = feed.given before ∧
    events.filterMap Event.kept = feed.stays p before (feed.numbers events) := by
  simp only [audit, decide_eq_true_eq] at h
  obtain ⟨fits, old, new, h⟩ := h
  refine ⟨fits, old, new, ?_⟩
  generalize feed.numbers events = numbers at h ⊢
  obtain ⟨_, step, rfl⟩ := Option.map_eq_some_iff.mp h
  obtain ⟨safe, grids⟩ := schedule_sound ss (by
    simp [closing, List.filterMap_map, Function.comp_def, Event.grid, nothing]) step
  have taken := schedule_quiet Event.taken (by simp [Event.taken]) (by simp [Event.taken])
    (by simp [Event.taken]) (by simp [Event.taken]) rfl ss step
  have kept := schedule_quiet Event.kept (by simp [Event.kept]) (by simp [Event.kept])
    (by simp [Event.kept]) (by simp [Event.kept]) rfl ss step
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [loads, List.append_assoc]
    exact .takes _ (.writes _ safe)
  · simp [loads, List.filterMap_map, Function.comp_def, Event.grid, nothing, grids]
  · rw [List.filterMap_append, taken]
    simp [loads, closing, List.filterMap_map, Function.comp_def, Event.taken, nothing]
  · rw [List.filterMap_append, kept]
    simp [loads, closing, List.filterMap_map, Function.comp_def, Event.kept, nothing]

def validateRun (g : Graph) (p : Plan) (code : List String) (feed : Feed) (before : List Nat)
    (events : List Event) : Bool :=
  match compile g p with
  | some stages => decide (code = stages.map (emit g.element)) && audit g p stages feed before events
  | none => false

theorem validated_run (g : Graph) (p : Plan) (code : List String) (feed : Feed) (before : List Nat)
    (events : List Event) (h : validateRun g p code feed before events = true) :
    ∃ stages, compile g p = some stages ∧ code = stages.map (emit g.element) ∧
      audit g p stages feed before events = true := by
  unfold validateRun at h
  split at h
  · rename_i stages e
    simp only [Bool.and_eq_true, decide_eq_true_eq] at h
    exact ⟨stages, e, h⟩
  · contradiction

end Scone
