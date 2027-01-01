import Scone.Execution

/- Runs of one plan one after another. A part of the results stays on the device and is
input of the next run. -/
namespace Scone

open Metal (Device Rounds)

/-! ## The meaning -/

-- The new state, in the order of the feed.
def Feed.pick (feed : Feed) (ds : List β) : List β := feed.filterMap fun x => ds[x.2]?

-- The inputs of a step: the state where the feed says so, and otherwise what the host has.
-- Before the first step there is no state.
def Feed.place (feed : Feed) (state host : List β) : List β :=
  host.zipIdx.map fun x => ((feed.inputs.zip state).lookup x.2).getD x.1

-- Each step means the values of the program for the inputs of the host and the state that
-- the step before it computed.
inductive Program.Steps {α : Type} [Arithmetic α] (q : Program) (feed : Feed) :
    List (Datum α) → List (List (Datum α)) → List (List (Datum α)) → Prop
  | done : q.Steps feed state [] []
  | next (means : q.Means (feed.place state host) ds) (rest : q.Steps feed (feed.pick ds) hosts dss) :
      q.Steps feed state (host :: hosts) (ds :: dss)

/-! ## The check -/

-- Every run takes exactly the numbers that the accepted run before it left. So it cannot use
-- an older state, or one that a failed or rejected run left.
def checkSequence (q : Option Program) (g : Graph) (p : Plan) (code sources : List String) (feed : Feed) :
    List Nat → List (List Event) → Bool
  | _, [] => true
  | before, events :: rest => checkRun q g p code sources events feed before &&
      checkSequence q g p code sources feed (feed.numbers events) rest

/-! ## The runs -/

-- One run: what the recorder, the device and the host did.
structure Run (t : Element) where
  events : List Event
  held : Nat → Held
  turns : List (Nat × Nat)           -- which thread of which stage goes on next
  success : Nat → Bool
  host : List (Datum t.Number)       -- for all inputs, but those of the state are not used
  memory : Flat (Cell t.Number)      -- before the run
  after : Flat (Cell t.Number)
  results : List (List t.Number)     -- what the host reads

variable {α : Type} [Arithmetic α] [DecidableEq α]

-- What the recorder says about a slot: its contents are the data with this number.
def Marked (contents : Nat → Flat (Cell α)) (l : Layout) (m : Flat (Cell α)) (marks : List (Nat × Nat)) : Prop :=
  ∀ x ∈ marks, ∀ i < l.capacity x.1, m (l.start x.1 + i) = contents x.2 i

def Run.layout (r : Run t) : Layout := Scone.layout (blocks r.events)

-- What the host waited for.
def Run.seen (r : Run t) (stages : List Stage) : List (List Nat) :=
  observed stages r.host.length (accesses r.events)

-- The run took place as the plan says, and the numbers in its events are true. Between two
-- runs nothing is said about the memory, except that a number stands for the same data.
structure Run.Happened [Device] (r : Run t) (p : Plan) (stages : List Stage) (feed : Feed)
    (contents : Nat → Flat (Cell t.Number)) : Prop where
  printed : Printed t r.held stages 1
  finished : perform stages r.held r.turns r.layout (r.seen stages) r.success ((r.events.filterMap Event.taken).map Prod.fst)
    (feed.others p.results) r.host r.memory = some (r.after, r.results)
  taken : Marked contents r.layout r.memory (r.events.filterMap Event.taken)
  kept : Marked contents r.layout r.after (r.events.filterMap Event.kept)

-- The data with a number begin with the elements of a tensor. A state has full numbers.
def Kept (contents : Nat → Flat (Cell α)) (number : Nat) (d : Datum α) : Prop :=
  ∀ i < d.elements.length,
    (contents number).element .full (i * Precision.full.cells) = some (readZero d.elements i)

-- So they are in a block that has these data, and the other way round.
omit [Arithmetic α] in
private theorem marked_element (contents : Flat (Cell α)) (l : Layout) (m : Flat (Cell α)) (slot n i : Nat)
    (same : ∀ i < l.capacity slot, m (l.start slot + i) = contents i)
    (room : n * Precision.full.cells ≤ l.capacity slot) (inside : i < n) :
    m.element .full (l.start slot + i * Precision.full.cells) = contents.element .full (i * Precision.full.cells) := by
  have part := Precision.full.inside inside
  refine Flat.element_moved _ _ _ _ _ fun j hj => ?_
  rw [Nat.add_assoc]
  exact same _ (by omega)

private theorem accesses_marks (v : Event → Option β) (quiet : ∀ a b c d, v (.block a b c d) = none)
    (events : List Event) : (accesses events).filterMap v = events.filterMap v := by
  unfold accesses
  induction events with
  | nil => rfl
  | cons e es ih =>
    cases e <;> simp_all [Event.block?, List.filterMap_cons]

private theorem zip_fst (as : List β) (bs : List γ) (cs : List δ) (same : bs.length = cs.length) :
    (as.zip bs).map Prod.fst = (as.zip cs).map Prod.fst := by
  induction as generalizing bs cs with
  | nil => rfl
  | cons a as ih =>
    cases bs <;> cases cs <;> simp_all
    exact ih _ _ same

private theorem lookup_mem (xs : List (Nat × β)) (i : Nat) (d : β) (h : xs.lookup i = some d) : (i, d) ∈ xs := by
  induction xs with
  | nil => cases h
  | cons x xs ih =>
    rw [List.lookup_cons] at h
    split at h
    · rename_i eq
      cases h
      rw [beq_iff_eq.mp eq]
      exact List.mem_cons_self
    · exact List.mem_cons_of_mem _ (ih h)

-- The input with a number is the tensor of the state in the same place.
private theorem lookup_state {R : Nat → β → Prop} (h : All R before state) (inputs : List Nat)
    (order : inputs.Pairwise (· < ·)) (x : Nat × Nat) (mem : x ∈ inputs.zip before) :
    ∃ d, (inputs.zip state).lookup x.1 = some d ∧ R x.2 d := by
  induction h generalizing inputs with
  | nil => simp at mem
  | @cons n d before state first _ ih =>
    cases inputs with
    | nil => simp at mem
    | cons i inputs =>
      obtain ⟨above, order⟩ := List.pairwise_cons.mp order
      simp only [List.zip_cons_cons, List.mem_cons, List.lookup_cons] at mem ⊢
      rcases mem with rfl | mem
      · exact ⟨d, by simp, first⟩
      · have later := above x.1 (List.of_mem_zip mem).1
        have differ : (x.1 == i) = false := by simp; omega
        rw [differ]
        exact ih inputs order mem

private theorem picks (feed : Feed) (p : Plan) (numbers : List Nat) (count : numbers.length = feed.length)
    (ds : List (Datum α)) (contents : Nat → Flat (Cell α)) (l : Layout) (m : Flat (Cell α))
    (present : ∀ x ∈ feed, ∃ r d, p.results[x.2]? = some r ∧ ds[x.2]? = some d ∧ m.Has l .full r.1 d.elements)
    (marked : Marked contents l m ((feed.slots p).zip numbers)) : All (Kept contents) numbers (feed.pick ds) := by
  induction feed generalizing numbers with
  | nil => rw [List.length_eq_zero_iff.mp count]; exact .nil
  | cons x feed ih =>
    cases numbers with
    | nil => cases count
    | cons n numbers =>
      obtain ⟨r, d, hr, hd, has⟩ := present x List.mem_cons_self
      simp only [Feed.slots, List.filterMap_cons, hr, Option.map_some, List.zip_cons_cons] at marked
      simp only [Feed.pick, List.filterMap_cons, hd]
      refine .cons (fun i hi => ?_) (ih numbers (Nat.succ.inj count)
        (fun y hy => present y (List.mem_cons_of_mem _ hy)) fun y hy => marked y (List.mem_cons_of_mem _ hy))
      rw [← marked_element _ l m r.1 _ i (marked (r.1, n) List.mem_cons_self) has.1 hi]
      exact has.2 i hi

-- A state has the shapes of its inputs.
def Feed.Shaped (feed : Feed) (g : Graph) (state : List (Datum α)) : Prop :=
  ∀ x ∈ feed.inputs.zip state, g.inputs[x.1]? = some x.2.shape

omit [Arithmetic α] [DecidableEq α] in
private theorem pick_shaped (feed : Feed) (g : Graph) (ds : List (Datum α))
    (present : ∀ x ∈ feed, ∃ d, ds[x.2]? = some d ∧ g.inputs[x.1]? = some d.shape) : feed.Shaped g (feed.pick ds) := by
  unfold Feed.Shaped Feed.inputs Feed.pick
  induction feed with
  | nil => simp
  | cons x feed ih =>
    obtain ⟨d, hd, shape⟩ := present x List.mem_cons_self
    simp only [List.filterMap_cons, hd, List.map_cons, List.zip_cons_cons, List.mem_cons]
    rintro y (rfl | hy)
    · exact shape
    · exact ih (fun z hz => present z (List.mem_cons_of_mem _ hz)) y hy

private theorem place_get (feed : Feed) (state host : List β) (i : Nat) :
    (feed.place state host)[i]? = host[i]?.map fun d => ((feed.inputs.zip state).lookup i).getD d := by
  simp only [Feed.place, List.getElem?_map, List.getElem?_zipIdx, Nat.zero_add, Option.map_map]
  rfl

private theorem place_accepts (feed : Feed) (g : Graph) (state host : List (Datum (g.element.Number)))
    (shaped : feed.Shaped g state) (shapes : host.map Datum.shape = g.inputs) : g.Accepts (feed.place state host) := by
  refine ⟨List.ext_getElem? fun i => ?_, element_of g.element⟩
  have here : g.inputs[i]? = host[i]?.map Datum.shape := by rw [← shapes, List.getElem?_map]
  rw [List.getElem?_map, place_get, here]
  cases at_ : host[i]? with
  | none => rfl
  | some d =>
    cases found : (feed.inputs.zip state).lookup i with
    | none => rfl
    | some e =>
      have := shaped _ (lookup_mem _ _ _ found)
      rw [here, at_] at this
      simpa using this.symm

-- One step takes the state with the numbers before it, and leaves the next one.
theorem next_sound [Device] (q : Program) (g : Graph) [Rounds g.element] (p : Plan) (code sources : List String)
    (feed : Feed) (stages : List Stage) (compiled : compile g p = some stages)
    (contents : Nat → Flat (Cell g.element.Number)) (before : List Nat) (r : Run g.element)
    (h : checkRun (some q) g p code sources r.events feed before = true)
    (happened : r.Happened p stages feed contents) (shapes : r.host.map Datum.shape = g.inputs)
    (state : List (Datum (g.element.Number))) (old : All (Kept contents) before state) (shaped : feed.Shaped g state) :
    ∃ ds, q.Means (feed.place state r.host) ds ∧ r.results = (feed.others ds).map Datum.elements ∧
      All (Kept contents) (feed.numbers r.events) (feed.pick ds) ∧ feed.Shaped g (feed.pick ds) := by
  have accepts := place_accepts feed g state r.host shaped shapes
  obtain ⟨stages', ds, compiled', _, _, _, _, _, value, results, sound⟩ :=
    perform_sound (some q) g p code sources r.events feed before h _ accepts
  obtain rfl := Option.some.inj (compiled.symm.trans compiled')
  simp only [checkRun, Option.all_some, Bool.and_eq_true] at h
  obtain ⟨e, means, same⟩ := source_sound g q h.1.1.1 _ accepts
  obtain rfl := Option.some.inj (value.symm.trans same)
  obtain ⟨_, _, _, trace⟩ := validated_run g p code feed before _ h.1.1.2
  obtain ⟨fits, _, new, _, _, _, taken, kept⟩ := audit_sound trace
  have numbers : feed.numbers (accesses r.events) = feed.numbers r.events := by
    rw [Feed.numbers, accesses_marks Event.kept (by intros; rfl), Feed.numbers]
  rw [accesses_marks _ (by intros; rfl)] at taken kept
  rw [numbers] at kept new
  have slots : (feed.given before).map Prod.fst = (feed.inputs.zip state).map Prod.fst :=
    zip_fst _ _ _ old.length
  have start := happened.finished
  rw [taken] at start
  have run : perform stages r.held r.turns r.layout (r.seen stages) r.success ((feed.given before).map Prod.fst)
      (feed.others p.results) (feed.place state r.host) r.memory = some (r.after, r.results) := by
    rw [← start]
    unfold perform
    rw [load_congr r.layout _ (feed.place state r.host) r.host 0 r.memory (by simp [Feed.place])]
    intro i other
    rw [Nat.zero_add, slots] at other
    rw [place_get]
    cases found : (feed.inputs.zip state).lookup i with
    | none => simp
    | some e => exact absurd (List.mem_map_of_mem (lookup_mem _ _ _ found)) other
  have right := (sound r.held r.success r.memory happened.printed (by
    intro x hx d hd room
    refine ⟨room, fun i hi => ?_⟩
    obtain ⟨e, found, same⟩ := lookup_state old feed.inputs fits.1 x hx
    rw [place_get, found] at hd
    obtain ⟨_, _, rfl⟩ := Option.map_eq_some_iff.mp hd
    simp only [Option.getD_some] at hi room ⊢
    rw [← same i hi]
    exact marked_element _ _ _ _ _ i (happened.taken x (by rw [taken]; exact hx)) room hi)).1 r.turns _ (by
      have count : r.host.length = g.inputs.length := by rw [← shapes, List.length_map]
      rwa [Run.seen, count] at run)
  have count : ds.length = p.results.length := by simpa using congrArg List.length results
  have present : ∀ x ∈ feed, ∃ r d, p.results[x.2]? = some r ∧ ds[x.2]? = some d ∧
      g.inputs[x.1]? = some d.shape := by
    intro x hx
    obtain ⟨some_, same⟩ := fits.2.2 x hx
    rw [same] at some_
    cases hr : p.results[x.2]? with
    | none => simp [hr] at some_
    | some r =>
      have : (ds.map Datum.shape)[x.2]? = some r.2 := by rw [results, List.getElem?_map, hr]; rfl
      rw [List.getElem?_map] at this
      obtain ⟨d, hd, shape⟩ := Option.map_eq_some_iff.mp this
      exact ⟨r, d, rfl, hd, by rw [same, hr, shape]; rfl⟩
  refine ⟨ds, means, right.1, ?_, pick_shaped feed g ds fun x hx => ?_⟩
  · refine picks feed p _ new ds contents r.layout r.after (fun x hx => ?_) fun y hy => ?_
    · obtain ⟨s, d, hs, hd, _⟩ := present x hx
      exact ⟨s, d, hs, hd, right.2 x.2 s d hs hd⟩
    · exact happened.kept y (by rw [kept]; exact List.mem_append_left _ hy)
  · obtain ⟨_, d, _, hd, shape⟩ := present x hx
    exact ⟨d, hd, shape⟩

/-- Accepted runs one after another compute the steps of the program. Each of them reads the
state that the accepted run before it computed, and nothing else: whatever else the
process did between the two, as failed and rejected runs of the same plan. -/
theorem sequence_sound [Device] (q : Program) (g : Graph) [Rounds g.element] (p : Plan) (code sources : List String)
    (feed : Feed) (stages : List Stage) (compiled : compile g p = some stages)
    (contents : Nat → Flat (Cell g.element.Number)) (before : List Nat) (runs : List (Run g.element))
    (h : checkSequence (some q) g p code sources feed before (runs.map Run.events) = true)
    (happened : ∀ r ∈ runs, r.Happened p stages feed contents)
    (shapes : ∀ r ∈ runs, r.host.map Datum.shape = g.inputs)
    (state : List (Datum (g.element.Number))) (old : All (Kept contents) before state) (shaped : feed.Shaped g state) :
    ∃ dss, q.Steps feed state (runs.map Run.host) dss ∧
      All (fun (r : Run g.element) ds => r.results = (feed.others ds).map Datum.elements ∧
        All (Kept contents) (feed.numbers r.events) (feed.pick ds)) runs dss := by
  induction runs generalizing before state with
  | nil => exact ⟨[], .done, .nil⟩
  | cons r runs ih =>
    simp only [List.map_cons, checkSequence, Bool.and_eq_true] at h
    obtain ⟨ds, means, results, new, next⟩ := next_sound q g p code sources feed stages compiled contents before r
      h.1 (happened r List.mem_cons_self) (shapes r List.mem_cons_self) state old shaped
    obtain ⟨dss, steps, right⟩ := ih (feed.numbers r.events) h.2
      (fun s hs => happened s (List.mem_cons_of_mem _ hs)) (fun s hs => shapes s (List.mem_cons_of_mem _ hs))
      (feed.pick ds) new next
    exact ⟨ds :: dss, .next means steps, .cons ⟨results, new⟩ right⟩

end Scone
