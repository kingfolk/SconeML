import Scone.Queue

namespace Scone

-- The checked grids have unit y and z dimensions. A host iteration has
-- one lane. Metal enumerates (threadgroup x, thread x within the group).
abbrev Lane := Nat × Nat

def Grid.lanes (g : Grid) : List Lane :=
  (List.range (g.gx * g.tx)).map fun i => (i / g.tx, i % g.tx)

def Grid.globalId (g : Grid) (lane : Lane) : Nat := g.tx * lane.1 + lane.2

theorem lane_coordinates (t : Step) (order : List Lane)
    (perm : order.Perm t.grid.lanes) (lane : Lane) (member : lane ∈ order) :
    lane.1 < t.grid.gx ∧ lane.2 < t.grid.tx := by
  have positive : 0 < t.grid.tx := by simp [Step.grid, width]; split <;> decide
  obtain ⟨i, hi, rfl⟩ := List.mem_map.mp (perm.mem_iff.mp member)
  exact ⟨(Nat.div_lt_iff_lt_mul positive).mpr (List.mem_range.mp hi),
    Nat.mod_lt i positive⟩

theorem global_ids (t : Step) (order : List Lane) (perm : order.Perm t.grid.lanes) :
    (order.map t.grid.globalId).Perm (List.range (t.groups * width t.gpu)) := by
  have mapped := perm.map t.grid.globalId
  simpa [Grid.lanes, Grid.globalId, Step.grid, List.map_map, Function.comp_def,
    Nat.div_add_mod] using mapped

-- A lane reads the original immutable source. The output is a physical
-- slot, including stale values past the new live prefix. Retain the emitted
-- store offset here so the proof must use the checked addressing condition.
abbrev Storage := Nat → Word

def storeLane (t : Step) (src : Storage) (old : Storage) (thread : Nat) : Storage :=
  fun i => if thread < t.guard ∧ i = thread + t.offset then
    Formula.evalAt src thread (lower t) else old i

def stores (t : Step) (src : Storage) (order : List Lane) (old : Storage) : Storage :=
  (order.map t.grid.globalId).foldl (storeLane t src) old

private theorem fold_stores (t : Step) (src : Storage) (ids : List Nat) (old : Storage)
    (i : Nat) (offset : t.offset = 0) :
    ids.foldl (storeLane t src) old i =
      if i ∈ ids ∧ i < t.guard then Formula.evalAt src i (lower t) else old i := by
  induction ids generalizing old with
  | nil => simp
  | cons j ids ih =>
    rw [List.foldl_cons, ih]
    by_cases same : i = j
    · subst j
      by_cases active : i < t.guard <;> simp [storeLane, offset, active]
    · simp [storeLane, offset, same]

-- Every global ID occurs once. All active writes are present, and no
-- inactive lane or previous version can change a live result.
theorem stores_sound (t : Step) (src : Storage) (order : List Lane) (old : Storage)
    (valid : t.Valid n slot ver gpu) (perm : order.Perm t.grid.lanes) :
    (order.map t.grid.globalId).Nodup ∧
    ∀ i, stores t src order old i =
      if i < t.guard then Formula.evalAt src i (lower t) else old i := by
  have all := global_ids t order perm
  refine ⟨all.symm.nodup List.nodup_range, fun i => ?_⟩
  unfold Step.Valid at valid
  rw [stores, fold_stores _ _ _ _ _ (by omega)]
  simp only [all.mem_iff, List.mem_range]
  by_cases active : i < t.guard
  · have inside : i < t.groups * width t.gpu := by omega
    simp [inside]
  · simp [active]

-- Reads are those taken by the selected branch of the lowered formula.
-- A masked-off load does not access the source buffer.
def Formula.reads (i j : Nat) : Formula → Prop
  | .load => i = j
  | .padded right n => (if right then 2*i+1 else 2*i) = j ∧ j < n
  | .constant _ => False
  | .add a b | .mul a b => reads i j a ∨ reads i j b

theorem read_addresses (t : Step) (i j : Nat) (valid : t.Valid n slot ver gpu)
    (active : i < t.guard) (reads : Formula.reads i j (lower t)) :
    j < t.count ∧ ∀ k, (t.src, j) ≠ (t.dst, k) := by
  refine ⟨?_, fun k eq => valid.2.1 (congrArg Prod.fst eq).symm⟩
  have count : t.count = n := valid.2.2.2.2.2.2.2.1
  have limit : t.guard = extent t.op n := valid.2.2.2.2.2.2.2.2.1
  rw [limit] at active
  cases op : t.op <;> simp [lower, op, Formula.reads, extent] at active reads <;>
    omega

private theorem fetch_congr (a b : Storage) (i : Nat) (f : Formula)
    (agree : ∀ j, Formula.reads i j f → a j = b j) :
    Formula.evalAt a i f = Formula.evalAt b i f := by
  induction f with
  | load => exact agree i rfl
  | constant => rfl
  | padded right n =>
    by_cases inside : (if right then 2*i+1 else 2*i) < n
    · simp only [Formula.evalAt, if_pos inside]
      exact agree _ ⟨rfl, inside⟩
    · simp only [Formula.evalAt, if_neg inside]
  | add _ _ l r | mul _ _ l r =>
    simp only [Formula.evalAt, l (fun j h => agree j (.inl h)),
      r (fun j h => agree j (.inr h))]

-- A reused source may contain arbitrary data after its live prefix.
def backing (t : Step) (xs : Vec) (stale : Storage) : Storage :=
  fun i => if i < t.count then readZero xs i else stale i

theorem prefix_reads (t : Step) (xs : Vec) (stale : Storage) (i : Nat)
    (valid : t.Valid n slot ver gpu) (active : i < t.guard) :
    Formula.evalAt (backing t xs stale) i (lower t) = Formula.eval xs i (lower t) := by
  apply fetch_congr
  intro j reads
  exact if_pos (read_addresses t i j valid active reads).1

def interleavedGrid (t : Step) (order : List Lane) (stale old : Storage) (xs : Vec) : Vec :=
  List.ofFn fun i : Fin t.guard => stores t (backing t xs stale) order old i.val

theorem grid_independent (t : Step) (order : List Lane) (stale old : Storage)
    (valid : t.Valid n slot ver gpu) (perm : order.Perm t.grid.lanes) :
    interleavedGrid t order stale old = executeLaneGrid t := by
  funext xs
  unfold interleavedGrid executeLaneGrid
  congr 1
  funext i
  rw [(stores_sound t _ order old valid perm).2 i.val, if_pos i.isLt]
  exact prefix_reads t xs stale i.val valid i.isLt

-- Model every stage, including asynchronous failure and destination reuse.
-- The scheduler need not use the same order for different versions.
abbrev LaneOrder := Step → List Lane

def Complete (order : LaneOrder) (ts : List Step) : Prop :=
  ∀ t ∈ ts, (order t).Perm t.grid.lanes

def interleavedCode (order : LaneOrder) (stale : Step → Storage) (success : Nat → Bool) :
    List Step → Pending → Nat → Option Vec
  | [], mem, slot => mem slot
  | t :: ts, mem, _ =>
    let old := readZero ((mem t.dst).getD [])
    let value := if success t.version then
      (mem t.src).map (interleavedGrid t (order t) (stale t) old) else none
    interleavedCode order stale success ts (fun i => if i = t.dst then value else mem i) t.dst

theorem interleaved_refines (order : LaneOrder) (stale : Step → Storage) (success : Nat → Bool)
    (mem : Pending) (plan : Ordered ts n slot ver gpu) (complete : Complete order ts) :
    interleavedCode order stale success ts mem slot = executeCode success ts mem slot := by
  induction plan generalizing mem with
  | done => rfl
  | @next ts ver t n slot gpu valid _ ih =>
    rw [interleavedCode, executeCode, grid_independent t _ _ _ valid
      (complete t (by simp))]
    exact ih _ (fun u hu => complete u (List.mem_cons_of_mem _ hu))

-- A compact pair stage reads the same padded leaves as the first level
-- of the fixed tree, even when the input is empty or has an odd tail.
private theorem halve_read (xs : Vec) (i : Nat) :
    readZero (halve xs) i = readZero xs (2*i) + readZero xs (2*i+1) := by
  cases xs with
  | nil => cases i <;> simp [readZero, halve]
  | cons x xs => simpa [halve] using pair_read (x::xs) i

private theorem tree_halve (xs : Vec) (d i : Nat) :
    Parallel.tree (· + ·) (readZero (halve xs)) d i =
    Parallel.tree (· + ·) (readZero xs) (d+1) (2*i) := by
  induction d generalizing i with
  | zero => simp [Parallel.tree, halve_read]
  | succ d ih =>
    rw [Parallel.tree, Parallel.tree, ih, ih, Nat.mul_add, Nat.pow_succ']

-- The second equality connects compact, out-of-place dispatches to the
-- strided barrier model from M59. No reassociation is used here.
theorem reduction_order (ops : List Op) (xs : Vec) (h : reduction xs.length ops = true)
    (k : Nat) :
    readZero (eval ops xs) k =
      Parallel.tree (· + ·) (readZero xs) ops.length (k * 2^ops.length) ∧
    readZero (eval ops xs) k =
      Parallel.scratch (· + ·) (readZero xs) ops.length (k * 2^ops.length) := by
  rw [Parallel.fixed_tree, and_self]
  induction ops generalizing xs with
  | nil => simp [eval, Parallel.tree]
  | cons op ops ih =>
    cases op <;> simp [reduction] at h
    simp only [eval, applyOp, List.length_cons]
    rw [ih (halve xs) (by rwa [halve_length]), tree_halve, Nat.pow_succ',
      Nat.mul_left_comm 2 k]

def mapped (s : Source) (xs : Vec) : Vec := xs.map (fun x => x * s.a + s.b)

def treeResult (s : Source) (xs : Vec) (depth : Nat) : Vec :=
  if s.reduce then [Parallel.tree (· + ·) (readZero (mapped s xs)) depth 0]
  else mapped s xs

private theorem suffix_order (s : Source) (xs : Vec) (len : xs.length = s.n)
    (ops : List Op) (h : suffixOK s ops = true) :
    eval ops (mapped s xs) = treeResult s xs ops.length := by
  unfold suffixOK at h
  unfold treeResult
  split at h
  · rename_i scalar
    rw [if_pos scalar]
    have red : reduction (mapped s xs).length ops = true := by simpa [mapped, len]
    have root := (reduction_order ops (mapped s xs) red 0).1
    rw [reduced ops _ red] at root ⊢
    simpa [readZero] using root
  · rename_i vector
    rw [if_neg vector]
    cases ops <;> simp_all [eval]

-- Count pair rounds after a single fused map or after two separate maps.
def rounds (ops : List Op) : Nat := match ops with
  | .affine _ _ :: rest => rest.length
  | .mul _ :: .add _ :: rest => rest.length
  | _ => 0

theorem operations_order (s : Source) (ops : List Op) (xs : Vec)
    (len : xs.length = s.n) (h : operations s ops = true) :
    source s xs = treeResult s xs (rounds ops) := by
  rw [← operations_sound s xs len ops h]
  unfold operations at h
  split at h
  · simp only [Bool.and_eq_true, decide_eq_true_eq] at h
    obtain ⟨⟨rfl, rfl⟩, h⟩ := h
    exact suffix_order s xs len _ h
  · simp only [Bool.and_eq_true, decide_eq_true_eq] at h
    obtain ⟨⟨rfl, rfl⟩, h⟩ := h
    simp only [rounds, eval, applyOp, List.map_map, Function.comp_def]
    exact suffix_order s xs len _ h
  · contradiction

-- The checker need never enumerate the lanes. Its accepted plan witnesses
-- the preconditions for every permutation of every emitted grid.
theorem parallel_translation_sound (g : Graph) (s : Source) (ts : List Step)
    (code : List String) (events : List Event) (mem : Pending) (xs : Vec)
    (order : LaneOrder) (stale : Step → Storage) (success : Nat → Bool)
    (input : mem 0 = some xs) (len : xs.length = g.n)
    (h : validateRun g s ts code events = true) (complete : Complete order ts) :
    Safe (slotCount ts) 0 0 [] events ∧
    events.filterMap Event.grid = ts.filterMap Step.dispatchGrid ∧
    code = ts.map emit ∧
    g.run xs = some (treeResult s xs (rounds (ts.map Step.op))) ∧
    interleavedCode order stale success ts mem 0 =
      (if ts.all (fun t => success t.version) then g.run xs else none) := by
  obtain ⟨safe, emitted, run⟩ :=
    audited_translation_sound g s ts code events mem xs success input len h
  obtain ⟨plan, trace⟩ := Bool.and_eq_true_iff.mp h
  simp only [validate, check, Bool.and_eq_true] at plan
  have graph := plan.1.1
  have size : g.n = s.n := by
    simp only [Graph.matchesSource, Bool.and_eq_true, decide_eq_true_eq] at graph
    exact graph.1.1
  refine ⟨safe, (audit_sound trace).2, emitted, ?_, ?_⟩
  · rw [graph_sound g s xs graph,
      operations_order s _ xs (len.trans size) plan.1.2.1.2]
  · rw [interleaved_refines order stale success mem (ordered ts plan.1.2.2) complete, run]

end Scone
