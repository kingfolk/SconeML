import Scone.Evidence

/- The checker process of a binding. It keeps the plans that it accepted, so a run sends
only its events and the name of its plan. The answer is that for the complete evidence. -/
namespace Scone

/-! ## A plan that was accepted -/

-- What a run needs of it, and the verdict about it.
structure Known where
  args : List String
  evidence : Evidence
  stages : List Stage
  read : readEvidence args = some evidence
  plain : evidence.plain = true
  text : evidence.arguments = args
  compiled : compile evidence.graph evidence.plan = some stages
  valid : check evidence.program evidence.graph evidence.plan evidence.code evidence.sources = true

def Known.of (args : List String) : Option Known :=
  match read : readEvidence args with
  | none => none
  | some e =>
    match compiled : compile e.graph e.plan with
    | none => none
    | some stages =>
      if h : e.plain = true ∧ e.arguments = args ∧ check e.program e.graph e.plan e.code e.sources = true then
        some ⟨args, e, stages, read, h.1, h.2.1, compiled, h.2.2⟩
      else none

theorem Known.of_args (args : List String) (k : Known) (h : Known.of args = some k) : k.args = args := by
  unfold Known.of at h
  split at h
  · contradiction
  · split at h
    · contradiction
    · split at h
      · cases h; rfl
      · contradiction

-- Only the events of a run are new.
def Known.run (k : Known) (events : List Event) (feed : Feed := []) (before : List Nat := []) : Bool :=
  audit k.evidence.graph k.evidence.plan k.stages feed before (accesses events) &&
    decide (Placed k.evidence.graph k.stages (blocks events)) && decide (Taken [] events)

theorem Known.run_eq (k : Known) (events : List Event) (feed : Feed) (before : List Nat) :
    checkRun k.evidence.program k.evidence.graph k.evidence.plan k.evidence.code k.evidence.sources events feed before =
      k.run events feed before := by
  have valid := k.valid
  simp only [check, validate, k.compiled, Option.any_some, Bool.and_eq_true] at valid
  simp only [checkRun, validateRun, k.compiled, Option.any_some, valid, Bool.true_and, Known.run]

def Known.runs (k : Known) (feed : Feed) : List Nat → List (List Event) → Bool
  | _, [] => true
  | before, events :: rest => k.run events feed before && k.runs feed (feed.numbers events) rest

theorem Known.runs_eq (k : Known) (feed : Feed) (before : List Nat) (runs : List (List Event)) :
    checkSequence k.evidence.program k.evidence.graph k.evidence.plan k.evidence.code k.evidence.sources feed before runs =
      k.runs feed before runs := by
  induction runs generalizing before with
  | nil => rfl
  | cons events rest ih => simp only [checkSequence, Known.runs, k.run_eq, ih]

-- The verdict about evidence that ends with this plan, for the part before the plan.
def Known.judge (k : Known) (start : List String) : Verdict :=
  match start with
  | ["queue", trace] =>
    match readTrace trace with
    | some events => if traceText events = trace then (if k.run events then .accepted else .inconsistent) else .malformed
    | none => .malformed
  | "steps" :: inputs :: results :: before :: count :: traces =>
    if count.toNat? = some traces.length then
      match readFeed inputs results before, traces.mapM readTrace with
      | some (feed, old), some runs =>
        if runs ≠ [] ∧ sequenceText feed old runs [] = start then
          if k.runs feed old runs then .accepted else .inconsistent
        else .malformed
      | _, _ => .malformed
    else Scone.judge (start ++ k.args)
  | _ => Scone.judge (start ++ k.args)

private theorem sequence_rest (feed : Feed) (before : List Nat) (runs : List (List Event)) (rest : List String) :
    sequenceText feed before runs rest = sequenceText feed before runs [] ++ rest := by
  simp [sequenceText]

private theorem judge_steps (args : List String) :
    Scone.judge ("steps" :: args) =
      match readSequence ("steps" :: args) with
      | some (feed, before, runs, e) =>
        if runs ≠ [] ∧ e.plain ∧ sequenceText feed before runs e.arguments = "steps" :: args then
          if checkSequence e.program e.graph e.plan e.code e.sources feed before runs then .accepted
          else .inconsistent
        else .malformed
      | none => .malformed := rfl

theorem Known.judge_eq (k : Known) (start : List String) : k.judge start = Scone.judge (start ++ k.args) := by
  unfold Known.judge
  split
  · rename_i trace
    simp only [List.cons_append, List.nil_append, Scone.judge, k.read]
    cases readTrace trace with
    | none => rfl
    | some events => simp only [k.plain, k.text, true_and, k.run_eq]
  · rename_i inputs results before count traces
    split
    · rename_i number
      have parts : readSequence ("steps" :: inputs :: results :: before :: count :: (traces ++ k.args)) =
          (readFeed inputs results before).bind fun x => (traces.mapM readTrace).map fun runs =>
            (x.1, x.2, runs, k.evidence) := by
        simp only [readSequence, number, List.splitAt_eq, List.take_left, List.drop_left,
          Option.bind_eq_bind, Option.bind_some, k.read]
        cases readFeed inputs results before with
        | none => rfl
        | some x => cases traces.mapM readTrace <;> rfl
      simp only [List.cons_append, judge_steps, parts]
      cases readFeed inputs results before with
      | none => rfl
      | some x =>
        obtain ⟨feed, old⟩ := x
        cases traces.mapM readTrace with
        | none => rfl
        | some runs =>
          have same : sequenceText feed old runs k.evidence.arguments =
              "steps" :: inputs :: results :: before :: count :: (traces ++ k.args) ↔
              sequenceText feed old runs [] = "steps" :: inputs :: results :: before :: count :: traces := by
            rw [sequence_rest, k.text]
            constructor
            · intro h
              exact List.append_cancel_right (bs := k.args) (by simpa using h)
            · intro h
              rw [h]; simp
          simp only [Option.bind_some, Option.map_some, k.plain, true_and, same, k.runs_eq]
    · rfl
  · rfl

theorem Known.accepted (k : Known) : Scone.judge k.args = .accepted := by
  have valid := k.valid
  have read := k.read
  have first : k.args = "scone16" :: k.args.tail := by rw [← k.text]; rfl
  have text := k.text
  rw [first] at read text ⊢
  have rule : Scone.judge ("scone16" :: k.args.tail) = match readEvidence ("scone16" :: k.args.tail) with
      | some e =>
        if e.plain ∧ e.arguments = "scone16" :: k.args.tail then
          if check e.program e.graph e.plan e.code e.sources then .accepted else .inconsistent
        else .malformed
      | none => .malformed := rfl
  rw [rule, read]
  simp only [k.plain, text, and_self, if_true, valid]

/-! ## Answers -/

-- The mode of the evidence and the verdict about it.
def words (mode : String) : Verdict → String × UInt32
  | .accepted => (s!"{mode} accepted", 0)
  | .malformed => ("malformed evidence", 2)
  | .inconsistent =>
    (if mode = "queue" ∨ mode = "steps" then "inconsistent plan or queue trace" else
      "inconsistent source, graph, stages, launch geometry, data dependencies or emitted code", 3)

-- Or the value of a graph, the graph of a program, or the numbers after a conversion.
def response (args : List String) : String × UInt32 :=
  match args with
  | "value" :: rest =>
    match valueText rest with
    | some text => (s!"value {text}", 0)
    | none => ("no value", 3)
  | "graph" :: rest =>
    match graphText rest with
    | some text => (s!"graph {text}", 0)
    | none => ("no graph", 3)
  | "cast" :: rest =>
    match castText rest with
    | some text => (s!"cast {text}", 0)
    | none => ("no cast", 3)
  | _ => words (args.headD "") (judge args)

-- The plans of a process with the names that the binding gave to them. It forgets the oldest ones.
abbrev Plans := List (String × Known)

def Plans.limit : Nat := 64

-- Two requests are only for a process. `plan` comes before a name and a plan, and is answered as the
-- plan alone. `with` comes before the name and the part of the evidence that precedes the plan.
def reply (plans : Plans) (request : List String) : String × Plans :=
  match request with
  | "plan" :: name :: args =>
    match Known.of args with
    | some k => ((words "scone16" .accepted).1, ((name, k) :: plans.filter (·.1 ≠ name)).take Plans.limit)
    | none => ((response args).1, plans)
  | "with" :: name :: start =>
    match plans.lookup name with
    | some k => if start.head? = some "queue" ∨ start.head? = some "steps" then
        ((words (start.headD "") (k.judge start)).1, plans) else ("malformed evidence", plans)
    | none => ("unknown plan", plans)
  | _ => ((response request).1, plans)

def Plans.after (plans : Plans) (requests : List (List String)) : Plans :=
  requests.foldl (fun plans request => (reply plans request).2) plans

private theorem reply_kept (plans : Plans) (request : List String) (x : String × Known)
    (h : x ∈ (reply plans request).2) : x ∈ plans ∨ request = "plan" :: x.1 :: x.2.args := by
  unfold reply at h
  split at h
  · split at h
    · rename_i k of_
      rcases List.mem_cons.mp (List.mem_of_mem_take h) with rfl | h
      · exact .inr (by rw [Known.of_args _ _ of_])
      · exact .inl (List.mem_filter.mp h).1
    · exact .inl h
  · split at h
    · split at h <;> exact .inl h
    · exact .inl h
  · exact .inl h

private theorem after_kept (plans : Plans) (requests : List (List String)) (x : String × Known)
    (h : x ∈ plans.after requests) : x ∈ plans ∨ ("plan" :: x.1 :: x.2.args) ∈ requests := by
  induction requests generalizing plans with
  | nil => exact .inl h
  | cons request rest ih =>
    rcases ih _ h with h | h
    · rcases reply_kept plans request x h with h | rfl
      · exact .inl h
      · exact .inr (by simp)
    · exact .inr (List.mem_cons_of_mem _ h)

private theorem lookup_member [BEq α] [LawfulBEq α] (a : α) (b : β) (xs : List (α × β)) (h : xs.lookup a = some b) :
    (a, b) ∈ xs := by
  induction xs with
  | nil => simp at h
  | cons x xs ih =>
    obtain ⟨c, d⟩ := x
    simp only [List.lookup_cons] at h
    split at h
    · rename_i same
      cases h
      exact List.mem_cons.mpr (.inl (by rw [eq_of_beq same]))
    · exact List.mem_cons_of_mem _ (ih h)

/-- A request with the name of a plan has the answer of the complete evidence, for a plan that had this
name in an earlier request and was accepted. So if the binding gives each name to one plan, it
can send only the events of a run. Otherwise the process says that it does not know the plan. -/
theorem kept_plan (requests : List (List String)) (name mode : String) (start : List String)
    (h : mode = "queue" ∨ mode = "steps") :
    let plans := Plans.after [] requests
    (reply plans ("with" :: name :: mode :: start)).1 = "unknown plan" ∨
      ∃ args, ("plan" :: name :: args) ∈ requests ∧ judge args = .accepted ∧
        (reply plans ("with" :: name :: mode :: start)).1 = (response (mode :: start ++ args)).1 := by
  intro plans
  have rule : reply plans ("with" :: name :: mode :: start) = match plans.lookup name with
      | some k => if (mode :: start).head? = some "queue" ∨ (mode :: start).head? = some "steps" then
          ((words ((mode :: start).headD "") (k.judge (mode :: start))).1, plans) else ("malformed evidence", plans)
      | none => ("unknown plan", plans) := rfl
  rw [rule]
  cases found : plans.lookup name with
  | none => exact .inl rfl
  | some k =>
    refine .inr ⟨k.args, ?_, k.accepted, ?_⟩
    · rcases after_kept [] requests (name, k) (lookup_member _ _ _ found) with h | h
      · simp at h
      · exact h
    · dsimp only
      rw [k.judge_eq]
      rcases h with rfl | rfl <;> simp [response]

end Scone
