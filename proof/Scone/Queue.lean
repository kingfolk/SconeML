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

-- Work that the host has not yet seen to be finished.
structure Submission where
  ticket : Nat
  dst : Nat
  srcs : List Nat

-- A submission reads the most recent producer of each source. All earlier
-- uses of a reused slot precede it on the same ordered device queue. The host
-- does not wait for everything: a read comes after the completion of the last
-- producer, and a write after that of all work that uses the slot. Work of
-- earlier runs is finished, so a slot with their contents has no producer
-- either. Before the given end of the run all work is finished.
inductive Safe (ending : Writers → List Event) : Nat → Writers → List Submission → List Event → Prop
  | submit (later : last < ticket) (apart : ∀ s ∈ srcs, s.1 ≠ dst)
      (current : ∀ s ∈ srcs, s.2 = writers s.1)
      (rest : Safe ending ticket (writers.set dst ticket) (pending ++ [⟨ticket, dst, srcs.map Prod.fst⟩]) es) :
      Safe ending last writers pending (.submit ticket dst grid srcs :: es)
  | complete (rest : Safe ending last writers pending es) :
      Safe ending last writers (first :: pending) (.complete first.ticket :: es)
  | read (current : writer = writers slot) (written : ∀ p ∈ pending, p.dst ≠ slot)
      (rest : Safe ending last writers pending es) :
      Safe ending last writers pending (.read slot bytes writer :: es)
  | write (unused : ∀ p ∈ pending, p.dst ≠ slot ∧ slot ∉ p.srcs)
      (rest : Safe ending last (writers.set slot 0) pending es) :
      Safe ending last writers pending (.write slot bytes :: es)
  | take (rest : Safe ending last (writers.set slot 0) [] es) :
      Safe ending last writers [] (.take slot number :: es)
  | finished : Safe ending last writers [] (ending writers)

def completions (pending : List Submission) : List Event := pending.map fun p => .complete p.ticket

theorem Safe.drain (now later : List Submission) (h : Safe ending last writers later es) :
    Safe ending last writers (now ++ later) (completions now ++ es) := by
  induction now with
  | nil => exact h
  | cons _ _ ih => exact .complete ih

-- The size of a number in a buffer.
def Precision.bytes : Precision → Nat
  | .full => 4
  | .half => 2

-- What a stage does with the queue. The host reads its sources in order and then writes the
-- result. An empty grid is not submitted.
inductive Operation where
  | launch (s : Stage)
  | access (store : Bool) (slot bytes : Nat)

def Stage.operations (s : Stage) : List Operation :=
  if s.step.gpu then if s.dispatchGrid.isSome then [.launch s] else []
  else s.step.srcs.zipIdx.map (fun (src, k) => .access false src.1 ((s.types[k]?.getD .full).bytes * s.limits[k]?.getD 0)) ++
    [.access true s.step.dst (s.out.bytes * s.step.guard)]

-- After the last stage the host reads the results in order.
def finalReads (results : List (Nat × Shape)) (writers : Writers) : List Event :=
  results.map fun (slot, shape) => .read slot (4 * size shape) (writers slot)

theorem finalReads_grid (results : List (Nat × Shape)) (writers : Writers) :
    (finalReads results writers).filterMap Event.grid = [] := by
  unfold finalReads
  induction results with
  | nil => rfl
  | cons _ _ _ => simp [Event.grid]

-- At each access of the host: how many submissions it has seen to be finished.
def counts : Nat → List Event → List Nat
  | _, [] => []
  | n, .complete _ :: es => counts (n+1) es
  | n, .read .. :: es | n, .write .. :: es => n :: counts n es
  | n, _ :: es => counts n es

-- Regenerate every field except the actual ticket choices and the times at which
-- the host waits. It can wait earlier than it has to. Interleaved submissions from
-- other plans may leave gaps between the tickets.
def schedule (ending : Writers → List Event) : List Operation → (ids seen : List Nat) → (done last : Nat) → Writers →
    List Submission → Option (List Event)
  | [], ids, _, _, _, writers, pending =>
    if ids.isEmpty then some (completions pending ++ ending writers) else none
  | .launch s :: rest, ticket :: ids, seen, done, last, writers, pending =>
    let t := s.step
    if last < ticket ∧ ∀ x ∈ t.srcs, x.1 ≠ t.dst then
      (schedule ending rest ids seen done ticket (writers.set t.dst ticket)
        (pending ++ [⟨ticket, t.dst, t.srcs.map Prod.fst⟩])).map fun es =>
          .submit ticket t.dst t.grid (t.srcs.map fun x => (x.1, writers x.1)) :: es
    else none
  | .access store slot bytes :: rest, ids, n :: seen, done, last, writers, pending =>
    let later := pending.drop (n - done)
    if done ≤ n ∧ n - done ≤ pending.length ∧ ∀ p ∈ later, p.dst ≠ slot ∧ (store = true → slot ∉ p.srcs) then
      (schedule ending rest ids seen n last (if store then writers.set slot 0 else writers) later).map fun es =>
        completions (pending.take (n - done)) ++
          (if store then .write slot bytes else .read slot bytes (writers slot)) :: es
    else none
  | _ :: _, _, _, _, _, _, _ => none

theorem completions_quiet (v : Event → Option β) (quiet : ∀ a, v (.complete a) = none) (pending : List Submission) :
    (completions pending).filterMap v = [] := by
  simp [completions, List.filterMap_map, Function.comp_def, quiet]

theorem schedule_sound (ops : List Operation) (calm : ∀ w, (ending w).filterMap Event.grid = [])
    (h : schedule ending ops ids seen done last writers pending = some events) :
    Safe ending last writers pending events ∧
    events.filterMap Event.grid = ops.filterMap fun | .launch s => some s.step.grid | _ => none := by
  have quiet := completions_quiet Event.grid fun _ => rfl
  induction ops generalizing ids seen done last writers pending events with
  | nil =>
    simp only [schedule] at h
    split at h
    · cases h
      refine ⟨?_, by simp [quiet, calm]⟩
      have := Safe.drain (ending := ending) (last := last) (writers := writers) pending [] .finished
      rwa [List.append_nil] at this
    · contradiction
  | cons op ops ih =>
    cases op with
    | launch s =>
      cases ids with
      | nil => simp [schedule] at h
      | cons ticket ids =>
        simp only [schedule] at h
        split at h
        · rename_i ok
          obtain ⟨_, step, rfl⟩ := Option.map_eq_some_iff.mp h
          obtain ⟨safe, grids⟩ := ih step
          refine ⟨.submit ok.1 (fun x hx => ?_) (fun x hx => ?_) ?_, by simp [Event.grid, grids]⟩
          · obtain ⟨y, hy, rfl⟩ := List.mem_map.mp hx
            exact ok.2 y hy
          · obtain ⟨y, _, rfl⟩ := List.mem_map.mp hx
            rfl
          · rwa [List.map_map]
        · contradiction
    | access store slot bytes =>
      cases seen with
      | nil => simp [schedule] at h
      | cons n seen =>
        simp only [schedule] at h
        split at h
        · rename_i ok
          obtain ⟨es, step, rfl⟩ := Option.map_eq_some_iff.mp h
          obtain ⟨safe, grids⟩ := ih step
          constructor
          · have : Safe ending last writers (pending.drop (n - done))
                ((if store then .write slot bytes else .read slot bytes (writers slot)) :: es) := by
              cases store with
              | true => exact .write (fun p hp => ⟨(ok.2.2 p hp).1, (ok.2.2 p hp).2 rfl⟩) safe
              | false => exact .read rfl (fun p hp => (ok.2.2 p hp).1) safe
            have := Safe.drain (pending.take (n - done)) _ this
            rwa [List.take_append_drop] at this
          · rw [List.filterMap_append, quiet, List.nil_append, List.filterMap_cons, grids]
            cases store <;> rfl
        · contradiction

theorem operations_grid (ss : List Stage) :
    ((ss.flatMap Stage.operations).filterMap fun | .launch s => some s.step.grid | _ => none) =
      ss.filterMap Stage.dispatchGrid := by
  induction ss with
  | nil => rfl
  | cons s ss ih =>
    rw [List.flatMap_cons, List.filterMap_append, ih, List.filterMap_cons]
    cases gpu : s.step.gpu with
    | true => by_cases empty : s.step.groups = 0 <;> simp [Stage.operations, Stage.dispatchGrid, gpu, empty]
    | false =>
      have none_ : s.dispatchGrid = none := by simp [Stage.dispatchGrid, gpu]
      simp only [Stage.operations, gpu, none_]
      simp [List.filterMap_map, Function.comp_def]

/-! ## What the host has seen -/

-- The counts of each stage: one for each source, in order, and one for the result.
def parts : List Stage → List Nat → List (List Nat)
  | [], _ => []
  | s :: ss, seen =>
    if s.step.gpu then [] :: parts ss seen
    else seen.take (s.step.srcs.length + 1) :: parts ss (seen.drop (s.step.srcs.length + 1))

-- The number of submissions before the stage j.
def rank (ss : List Stage) (j : Nat) : Nat := ((ss.take j).filterMap Stage.dispatchGrid).length

-- When the host reads a slot, it has seen the end of each submission that writes there. When it
-- writes one, it has also seen the end of those that read it.
def Observed (ss : List Stage) (seen : List (List Nat)) : Prop :=
  ∀ (k : Nat) s, ss[k]? = some s → s.step.gpu = false → ∀ j < k, ∀ e, ss[j]? = some e → e.dispatchGrid.isSome →
    let count (q : Nat) := ((seen[k]?.getD [])[q]?).getD 0
    (∀ (q : Nat) x, s.step.srcs[q]? = some x → e.step.dst = x.1 → rank ss j < count q) ∧
    (e.step.dst = s.step.dst ∨ s.step.dst ∈ e.step.srcs.map Prod.fst → rank ss j < count s.step.srcs.length)

-- `sent` are all submissions so far. The host has seen the end of the first `done`.
private def Waiting (sent : List Stage) (done : Nat) (pending : List Submission) : Prop :=
  done ≤ sent.length ∧ pending.map (fun p => (p.dst, p.srcs)) =
    (sent.drop done).map fun s => (s.step.dst, s.step.srcs.map Prod.fst)

private theorem accesses_observed (accesses : List (Bool × Nat × Nat)) (rest : List Operation) (sent : List Stage)
    (h : schedule ending (accesses.map (fun x => .access x.1 x.2.1 x.2.2) ++ rest) ids seen done last writers pending =
      some events) (waiting : Waiting sent done pending) :
    ∃ mine seen' done' writers' pending' events', seen = mine ++ seen' ∧ mine.length = accesses.length ∧
      schedule ending rest ids seen' done' last writers' pending' = some events' ∧ Waiting sent done' pending' ∧
      ∀ (q : Nat) x, accesses[q]? = some x → ∀ (r : Nat) e, sent[r]? = some e →
        (e.step.dst = x.2.1 ∨ (x.1 = true ∧ x.2.1 ∈ e.step.srcs.map Prod.fst)) → r < (mine[q]?).getD 0 := by
  induction accesses generalizing seen done writers pending events with
  | nil => exact ⟨[], seen, done, writers, pending, events, rfl, rfl, h, waiting, by simp⟩
  | cons x accesses ih =>
    cases seen with
    | nil => simp [schedule] at h
    | cons n seen =>
      simp only [List.map_cons, List.cons_append, schedule] at h
      split at h
      · rename_i ok
        obtain ⟨le, room, free⟩ := ok
        obtain ⟨_, step, _⟩ := Option.map_eq_some_iff.mp h
        have length : pending.length = sent.length - done := by
          simpa using congrArg List.length waiting.2
        have next : Waiting sent n (pending.drop (n - done)) := by
          refine ⟨by have := waiting.1; omega, ?_⟩
          rw [List.map_drop, waiting.2, ← List.map_drop, List.drop_drop]
          congr 3
          omega
        obtain ⟨mine, seen', done', writers', pending', events', rfl, count, after, waiting', right⟩ := ih step next
        refine ⟨n :: mine, seen', done', writers', pending', events', rfl, by simp [count], after, waiting',
          fun q y hy r e he uses => ?_⟩
        cases q with
        | succ q => exact right q y (by simpa using hy) r e he uses
        | zero =>
          cases hy
          simp only [List.getElem?_cons_zero, Option.getD_some]
          -- Otherwise it is one of those that the host has not seen finished.
          refine Decidable.byContradiction fun late => ?_
          have : (e.step.dst, e.step.srcs.map Prod.fst) ∈ (pending.drop (n - done)).map fun p => (p.dst, p.srcs) := by
            rw [next.2]
            refine List.mem_map.mpr ⟨e, List.mem_iff_getElem?.mpr ⟨r - n, ?_⟩, rfl⟩
            rw [List.getElem?_drop, show n + (r - n) = r by omega, he]
          obtain ⟨p, hp, eq⟩ := List.mem_map.mp this
          obtain ⟨dst, srcs⟩ := Prod.mk.inj eq
          have := free p hp
          rcases uses with same | ⟨store, same⟩
          · exact this.1 (dst.trans same)
          · exact this.2 store (srcs ▸ same)
      · contradiction

theorem schedule_observed (ss : List Stage)
    (h : schedule ending (ss.flatMap Stage.operations) ids seen 0 last writers [] = some events) :
    Observed ss (parts ss seen) := by
  suffices ∀ (sent : List Stage) ids seen done last writers pending events,
      schedule ending (ss.flatMap Stage.operations) ids seen done last writers pending = some events →
      Waiting sent done pending →
      ∀ (k : Nat) s, ss[k]? = some s → s.step.gpu = false →
        ∀ (r : Nat) e, (sent ++ (ss.take k).filter (·.dispatchGrid.isSome))[r]? = some e →
          let count (q : Nat) := (((parts ss seen)[k]?.getD [])[q]?).getD 0
          (∀ (q : Nat) x, s.step.srcs[q]? = some x → e.step.dst = x.1 → r < count q) ∧
          (e.step.dst = s.step.dst ∨ s.step.dst ∈ e.step.srcs.map Prod.fst → r < count s.step.srcs.length) by
    intro k s hs host j hj e he some_
    refine this [] _ _ _ _ _ _ _ h ⟨Nat.le_refl 0, rfl⟩ k s hs host (rank ss j) e ?_
    -- The stage j is this one of the submissions.
    have split : ss.take k = ss.take j ++ e :: (ss.take k).drop (j+1) := by
      have inside : j < (ss.take k).length := by
        have := (List.getElem?_eq_some_iff.mp he).1
        rw [List.length_take]; omega
      have at_ : (ss.take k)[j] = e := by
        have : (ss.take k)[j]? = some e := by rw [List.getElem?_take, if_pos hj, he]
        exact (List.getElem?_eq_some_iff.mp this).2
      conv => lhs; rw [← List.take_append_drop j (ss.take k), List.drop_eq_getElem_cons inside, at_]
      rw [List.take_take, Nat.min_eq_left (Nat.le_of_lt hj)]
    have count (xs : List Stage) : (xs.filterMap Stage.dispatchGrid).length = (xs.filter (·.dispatchGrid.isSome)).length := by
      induction xs with
      | nil => rfl
      | cons x xs ih => cases hx : x.dispatchGrid <;> simp [hx, ih]
    rw [List.nil_append, split, List.filter_append, rank, count, List.getElem?_append_right (Nat.le_refl _), Nat.sub_self,
      List.filter_cons, if_pos some_]
    rfl
  clear h
  induction ss with
  | nil => simp
  | cons t ss ih =>
    intro sent ids seen done last writers pending events h waiting k s hs host r e he
    rw [List.flatMap_cons] at h
    cases gpu : t.step.gpu with
    | true =>
      cases k with
      | zero => cases hs; rw [gpu] at host; cases host
      | succ k =>
        simp only [parts, gpu, if_true, List.getElem?_cons_succ]
        simp only [Stage.operations, gpu, if_true] at h
        cases some_ : t.dispatchGrid.isSome with
        | false =>
          rw [some_] at h
          refine ih sent _ _ _ _ _ _ _ h waiting k s (by simpa using hs) host r e ?_
          simpa [some_] using he
        | true =>
          rw [some_] at h
          cases ids with
          | nil => simp [schedule] at h
          | cons ticket ids =>
            simp only [if_true, List.cons_append, List.nil_append, schedule] at h
            split at h
            · obtain ⟨_, step, _⟩ := Option.map_eq_some_iff.mp h
              refine ih (sent ++ [t]) _ _ _ _ _ _ _ step ⟨?_, ?_⟩ k s (by simpa using hs) host r e ?_
              · simp only [List.length_append]; have := waiting.1; omega
              · rw [List.drop_append_of_le_length waiting.1, List.map_append, List.map_append, waiting.2]
                rfl
              · simpa [some_] using he
            · contradiction
    | false =>
      let accesses : List (Bool × Nat × Nat) :=
        t.step.srcs.zipIdx.map (fun (src, k) => (false, src.1, (t.types[k]?.getD .full).bytes * t.limits[k]?.getD 0)) ++
          [(true, t.step.dst, t.out.bytes * t.step.guard)]
      have same : t.operations = accesses.map fun x => .access x.1 x.2.1 x.2.2 := by
        simp [Stage.operations, gpu, accesses]
      rw [same] at h
      obtain ⟨mine, seen', done', writers', pending', events', rfl, count, after, waiting', right⟩ :=
        accesses_observed accesses _ sent h waiting
      have count : mine.length = t.step.srcs.length + 1 := by rw [count]; simp [accesses]
      have silent : t.dispatchGrid.isSome = false := by simp [Stage.dispatchGrid, gpu]
      simp only [parts, gpu, Bool.false_eq_true, if_false]
      rw [List.take_append_of_le_length (by omega), List.take_of_length_le (by omega),
        List.drop_append_of_le_length (by omega), List.drop_of_length_le (by omega), List.nil_append]
      cases k with
      | zero =>
        cases hs
        simp only [List.take_zero, List.filter_nil, List.append_nil] at he
        refine ⟨fun q x hx writes => ?_, fun uses => ?_⟩
        · have inside : q < t.step.srcs.length := (List.getElem?_eq_some_iff.mp hx).1
          refine right q (false, x.1, (t.types[q]?.getD .full).bytes * t.limits[q]?.getD 0) ?_ r e he (.inl writes)
          simp only [accesses]
          rw [List.getElem?_append_left (by simpa using inside)]
          simp [hx]
        · refine right t.step.srcs.length (true, t.step.dst, t.out.bytes * t.step.guard) ?_ r e he
            (uses.imp id fun h => ⟨rfl, h⟩)
          simp only [accesses]
          rw [List.getElem?_append_right (by simp)]
          simp
      | succ k =>
        simp only [List.getElem?_cons_succ]
        refine ih sent _ _ _ _ _ _ _ after waiting' k s (by simpa using hs) host r e ?_
        simpa [silent] using he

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
-- all obligations are discharged in order before its end.
theorem Safe.accounted (h : Safe ending last writers pending events) :
    ∃ (body : List Event) (writers' : Writers),
      events = body ++ ending writers' ∧
      body.all Event.active = true ∧
      pending.map Submission.ticket ++ body.filterMap Event.issued = body.filterMap Event.finished := by
  induction h with
  | finished => exact ⟨[], _, rfl, rfl, rfl⟩
  | submit _ _ _ _ ih | complete _ ih | read _ _ _ ih | write _ _ ih | take _ ih =>
    obtain ⟨body, writers', rfl, live, balance⟩ := ih
    refine ⟨_ :: body, writers', rfl, ?_, ?_⟩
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
  | cons x xs ih => exact .write (by simp) (by rw [same]; exact ih)

-- After the last stage the host reads the results and seals the run.
def endOfRun (g : Graph) (p : Plan) (ss : List Stage) (feed : Feed) (before numbers : List Nat) (writers : Writers) :
    List Event :=
  finalReads (feed.others p.results) writers ++ .seal :: closing (slotCount g ss) (feed.stays p before numbers)

-- The accesses of the host that belong to the stages come after one event for each input.
def hostCounts (inputs : Nat) (events : List Event) : List Nat := counts 0 (events.drop inputs)

-- Without a feed this is a run on its own: all inputs come from the host and nothing stays.
def audit (g : Graph) (p : Plan) (ss : List Stage) (feed : Feed) (before : List Nat)
    (events : List Event) : Bool :=
  let ids := events.filterMap Event.issued
  let numbers := feed.numbers events
  decide (feed.Fits g p ∧ (before = [] ∨ before.length = feed.length) ∧ numbers.length = feed.length ∧
    events.take g.inputs.length = loads g (feed.given before) ∧
    schedule (endOfRun g p ss feed before numbers) (ss.flatMap Stage.operations) ids (hostCounts g.inputs.length events) 0 0
      (fun _ => 0) [] = some (events.drop g.inputs.length))

private theorem nothing (xs : List β) : xs.filterMap (fun _ => (none : Option γ)) = [] :=
  List.filterMap_eq_nil_iff.mpr fun _ _ => rfl

-- The stages and the host's part in them take nothing over and leave nothing.
private theorem schedule_quiet (v : Event → Option β) (submit : ∀ a b c d, v (.submit a b c d) = none)
    (complete : ∀ a, v (.complete a) = none) (read : ∀ a b c, v (.read a b c) = none)
    (write : ∀ a b, v (.write a b) = none) (ops : List Operation)
    (h : schedule ending ops ids seen done last writers pending = some events) :
    ∃ writers', events.filterMap v = (ending writers').filterMap v := by
  have quiet := completions_quiet v complete
  induction ops generalizing ids seen done last writers pending events with
  | nil =>
    simp only [schedule] at h
    split at h
    · cases h
      exact ⟨writers, by simp [quiet]⟩
    · contradiction
  | cons op ops ih =>
    cases op with
    | launch s =>
      cases ids with
      | nil => simp [schedule] at h
      | cons ticket ids =>
        simp only [schedule] at h
        split at h
        · obtain ⟨_, step, rfl⟩ := Option.map_eq_some_iff.mp h
          obtain ⟨w, eq⟩ := ih step
          exact ⟨w, by rw [List.filterMap_cons, submit, eq]⟩
        · contradiction
    | access store slot bytes =>
      cases seen with
      | nil => simp [schedule] at h
      | cons n seen =>
        simp only [schedule] at h
        split at h
        · obtain ⟨_, step, rfl⟩ := Option.map_eq_some_iff.mp h
          obtain ⟨w, eq⟩ := ih step
          refine ⟨w, ?_⟩
          rw [List.filterMap_append, quiet, List.nil_append, List.filterMap_cons, eq]
          cases store <;> simp [read, write]
        · contradiction

theorem audit_sound (h : audit g p ss feed before events = true) :
    feed.Fits g p ∧ (before = [] ∨ before.length = feed.length) ∧
    (feed.numbers events).length = feed.length ∧
    Safe (endOfRun g p ss feed before (feed.numbers events)) 0 (fun _ => 0) [] events ∧
    events.filterMap Event.grid = ss.filterMap Stage.dispatchGrid ∧
    Observed ss (parts ss (hostCounts g.inputs.length events)) ∧
    events.filterMap Event.taken = feed.given before ∧
    events.filterMap Event.kept = feed.stays p before (feed.numbers events) := by
  simp only [audit, decide_eq_true_eq] at h
  obtain ⟨fits, old, new, first, step⟩ := h
  refine ⟨fits, old, new, ?_⟩
  generalize feed.numbers events = numbers at step ⊢
  have whole : events = loads g (feed.given before) ++ events.drop g.inputs.length := by
    rw [← first, List.take_append_drop]
  have observed := schedule_observed ss step
  obtain ⟨safe, grids⟩ := schedule_sound _ (fun w => by
    simp [endOfRun, closing, finalReads_grid, List.filterMap_map, Function.comp_def, Event.grid, nothing]) step
  rw [operations_grid] at grids
  obtain ⟨w, taken⟩ := schedule_quiet Event.taken (by simp [Event.taken]) (by simp [Event.taken])
    (by simp [Event.taken]) (by simp [Event.taken]) _ step
  obtain ⟨w', kept⟩ := schedule_quiet Event.kept (by simp [Event.kept]) (by simp [Event.kept])
    (by simp [Event.kept]) (by simp [Event.kept]) _ step
  refine ⟨?_, ?_, observed, ?_, ?_⟩
  · rw [whole, loads, List.append_assoc]
    exact .takes _ (.writes _ safe)
  · rw [whole, List.filterMap_append, grids]
    simp [loads, List.filterMap_map, Function.comp_def, Event.grid, nothing]
  · rw [whole, List.filterMap_append, taken]
    simp [loads, endOfRun, closing, finalReads, List.filterMap_map, Function.comp_def, Event.taken, nothing]
  · rw [whole, List.filterMap_append, kept]
    simp [loads, endOfRun, closing, finalReads, List.filterMap_map, Function.comp_def, Event.kept, nothing]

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
