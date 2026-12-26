import Scone.Translation

namespace Scone

-- Submission tickets are positive and process-wide. Zero denotes a host
-- producer or a fresh zero buffer. Completions are successful observations
-- in submission order, not timestamps of hardware interrupts.
inductive Event
  | write (slot bytes : Nat)
  | read (slot bytes writer : Nat)
  | submit (ticket src dst writer : Nat)
  | complete (ticket : Nat)
  | seal
  | retire (slot : Nat)
  deriving DecidableEq, Repr

def slotCount (ts : List Step) : Nat :=
  1 + ts.foldl (fun m t => max m t.dst) 0

-- A submission consumes the most recent producer. All earlier uses of a
-- reused slot precede it on the same ordered device queue. Host operations
-- require an empty queue. The terminal state retires every private slot once.
inductive Safe (slots : Nat) : Nat → Nat → List Nat → List Event → Prop
  | submit (later : last < ticket) (different : src ≠ dst)
      (rest : Safe slots ticket ticket (pending ++ [ticket]) es) :
      Safe slots last writer pending (.submit ticket src dst writer :: es)
  | complete (rest : Safe slots last writer pending es) :
      Safe slots last writer (ticket :: pending) (.complete ticket :: es)
  | read (rest : Safe slots last writer [] es) :
      Safe slots last writer [] (.read slot bytes writer :: es)
  | write (rest : Safe slots last 0 [] es) :
      Safe slots last writer [] (.write slot bytes :: es)
  | seal : Safe slots last writer [] (.seal :: (List.range slots).map Event.retire)

theorem Safe.drain (pending : List Nat) (h : Safe slots last writer [] es) :
    Safe slots last writer pending (pending.map Event.complete ++ es) := by
  induction pending with
  | nil => exact h
  | cons _ _ ih => exact .complete ih

-- Regenerate every field except the actual ticket choices. Interleaved
-- submissions from other plans may leave gaps. An empty grid issues none.
def schedule (slots : Nat) : List Step → List Nat → Nat → Nat → Nat → Nat →
    List Nat → Option (List Event)
  | [], ids, slot, size, _, writer, pending =>
    if ids.isEmpty then
      some (pending.map Event.complete ++
        .read slot (4*size) writer :: .seal :: (List.range slots).map Event.retire)
    else none
  | t :: ts, ids, _, _, last, writer, pending =>
    if t.gpu then
      if t.groups = 0 then schedule slots ts ids t.dst t.guard last writer pending
      else match ids with
        | [] => none
        | ticket :: tail =>
          if last < ticket ∧ t.src ≠ t.dst then
            (schedule slots ts tail t.dst t.guard ticket ticket (pending ++ [ticket])).map
              (fun es => .submit ticket t.src t.dst writer :: es)
          else none
    else
      (schedule slots ts ids t.dst t.guard last 0 []).map (fun es =>
        pending.map Event.complete ++
          .read t.src (4*t.count) writer :: .write t.dst (4*t.guard) :: es)

theorem schedule_safe (ts : List Step)
    (h : schedule slots ts ids slot size last writer pending = some events) :
    Safe slots last writer pending events := by
  induction ts generalizing ids slot size last writer pending events with
  | nil =>
    simp only [schedule] at h
    split at h
    · cases h
      exact .drain pending (.read .seal)
    · contradiction
  | cons t ts ih =>
    simp only [schedule] at h
    split at h
    · split at h
      · exact ih h
      · split at h
        · contradiction
        · split at h
          · rename_i ok
            obtain ⟨_, step, rfl⟩ := Option.map_eq_some_iff.mp h
            exact .submit ok.1 ok.2 (ih step)
          · contradiction
    · obtain ⟨_, step, rfl⟩ := Option.map_eq_some_iff.mp h
      exact .drain pending (.read (.write (ih step)))

def Event.issued : Event → Option Nat
  | .submit ticket _ _ _ => some ticket
  | _ => none

def Event.finished : Event → Option Nat
  | .complete ticket => some ticket
  | _ => none

def Event.active : Event → Bool
  | .seal | .retire _ => false
  | _ => true

-- In the entire run, and also at any continuation with outstanding work,
-- all obligations are discharged in order before the first retirement.
theorem Safe.accounted (h : Safe slots last writer pending events) :
    ∃ body : List Event,
      events = body ++ .seal :: (List.range slots).map Event.retire ∧
      body.all Event.active = true ∧
      pending ++ body.filterMap Event.issued = body.filterMap Event.finished := by
  induction h with
  | «seal» => exact ⟨[], rfl, rfl, rfl⟩
  | submit _ _ _ ih | complete _ ih | read _ ih | write _ ih =>
    obtain ⟨body, rfl, live, balance⟩ := ih
    refine ⟨_ :: body, rfl, ?_, ?_⟩
    · simp [Event.active, live]
    · simpa [Event.issued, Event.finished] using balance

def audit (s : Source) (ts : List Step) (events : List Event) : Bool :=
  let ids := events.filterMap Event.issued
  decide ((schedule (slotCount ts) ts ids 0 s.n 0 0 []).map
    (fun es => .write 0 (4*s.n) :: es) = some events)

theorem audit_safe (h : audit s ts events = true) :
    Safe (slotCount ts) 0 0 [] events := by
  simp only [audit, decide_eq_true_eq] at h
  obtain ⟨_, step, rfl⟩ := Option.map_eq_some_iff.mp h
  exact .write (schedule_safe ts step)

def validateRun (g : Graph) (s : Source) (ts : List Step) (code : List String)
    (events : List Event) : Bool :=
  validate g s ts code && audit s ts events

theorem audited_translation_sound (g : Graph) (s : Source) (ts : List Step)
    (code : List String) (events : List Event) (mem : Pending) (xs : Vec)
    (success : Nat → Bool) (input : mem 0 = some xs) (len : xs.length = g.n)
    (h : validateRun g s ts code events = true) :
    Safe (slotCount ts) 0 0 [] events ∧ code = ts.map emit ∧
    executeCode success ts mem 0 =
      (if ts.all (fun t => success t.version) then g.run xs else none) := by
  obtain ⟨plan, trace⟩ := Bool.and_eq_true_iff.mp h
  exact ⟨audit_safe trace, translation_sound g s ts code mem xs success input len plan⟩

end Scone
