import Std
import Scone.Parallel

/- The checked IR is deliberately small. A vector is its live prefix, regardless
of the capacity of the physical slot. All arithmetic on data wraps. -/
namespace Scone
abbrev Word := BitVec 32
abbrev Vec := List Word

structure Source where
  n : Nat
  a : Word
  b : Word
  reduce : Bool

def sum : Vec → Word
  | [] => 0
  | x :: xs => x + sum xs

def pairs : Vec → Vec
  | [] => []
  | [x] => [x]
  | x :: y :: xs => (x + y) :: pairs xs

theorem pairs_sum (xs : Vec) : sum (pairs xs) = sum xs := by
  induction xs using pairs.induct with
  | case1 => rfl
  | case2 => rfl
  | case3 x y xs ih => simp [pairs, sum, ih, BitVec.add_assoc]

theorem pairs_length (xs : Vec) : (pairs xs).length = (xs.length + 1) / 2 := by
  induction xs using pairs.induct with
  | case1 => rfl
  | case2 => simp [pairs]
  | case3 x y xs ih => simp [pairs, ih]; omega

-- The last pass for an empty input emits a single identity.
def halve (xs : Vec) : Vec := if xs.isEmpty then [0] else pairs xs
def half (n : Nat) : Nat := max 1 ((n+1)/2)

theorem halve_sum (xs : Vec) : sum (halve xs) = sum xs := by
  cases xs with
  | nil => simp [halve, sum]
  | cons x xs => simpa [halve] using pairs_sum (x :: xs)

theorem halve_length (xs : Vec) : (halve xs).length = half xs.length := by
  cases xs with
  | nil => rfl
  | cons x xs => simp [halve, pairs_length, half]; omega

def source (s : Source) (xs : Vec) : Vec :=
  let ys := xs.map (fun x => x * s.a + s.b)
  if s.reduce then [sum ys] else ys

inductive Op where
  | mul (a : Word)
  | add (b : Word)
  | affine (a b : Word)
  | pair
  deriving DecidableEq, Repr

def applyOp (op : Op) (xs : Vec) : Vec := match op with
  | .mul a => xs.map (· * a)
  | .add b => xs.map (· + b)
  | .affine a b => xs.map (fun x => x * a + b)
  | .pair => halve xs

def extent (op : Op) (n : Nat) := if op = .pair then half n else n

theorem length_op (op : Op) (xs : Vec) :
    (applyOp op xs).length = extent op xs.length := by
  cases op <;> simp [applyOp, extent, halve_length]

def eval : List Op → Vec → Vec
  | [], xs => xs
  | op :: rest, xs => eval rest (applyOp op xs)

def reduction : Nat → List Op → Bool
  | n, [] => decide (n = 1)
  | n, .pair :: ops => reduction (half n) ops
  | _, _ => false

theorem reduced (ops : List Op) (xs : Vec) (h : reduction xs.length ops = true) :
    eval ops xs = [sum xs] := by
  induction ops generalizing xs with
  | nil =>
    simp [reduction] at h
    obtain ⟨x, rfl⟩ := List.length_eq_one_iff.mp h
    simp [eval, sum]
  | cons op ops ih =>
    cases op <;> simp [reduction] at h
    simp only [eval, applyOp]
    rw [ih (halve xs) (by rwa [halve_length]), halve_sum]

def suffixOK (s : Source) (ops : List Op) :=
  if s.reduce then reduction s.n ops else ops.isEmpty

def operations (s : Source) : List Op → Bool
  | .affine a b :: rest => decide (a = s.a ∧ b = s.b) && suffixOK s rest
  | .mul a :: .add b :: rest => decide (a = s.a ∧ b = s.b) && suffixOK s rest
  | _ => false

theorem suffix_sound (s : Source) (xs : Vec) (hlen : xs.length = s.n)
    (rest : List Op) (h : suffixOK s rest = true) :
    eval rest xs = (if s.reduce then [sum xs] else xs) := by
  unfold suffixOK at h
  split at h
  · simp_all [reduced rest xs (by rwa [hlen])]
  · cases rest <;> simp_all [eval]

theorem operations_sound (s : Source) (xs : Vec) (hlen : xs.length = s.n)
    (ops : List Op) (h : operations s ops = true) : eval ops xs = source s xs := by
  unfold operations at h
  split at h
  · simp only [Bool.and_eq_true, decide_eq_true_eq] at h
    obtain ⟨⟨rfl, rfl⟩, h⟩ := h
    exact suffix_sound s _ (by simp [applyOp, hlen]) _ h
  · simp only [Bool.and_eq_true, decide_eq_true_eq] at h
    obtain ⟨⟨rfl, rfl⟩, h⟩ := h
    simp only [eval, applyOp, List.map_map, Function.comp_def]
    exact suffix_sound s _ (by simp [hlen]) _ h
  · contradiction

-- Threads have flat indices in [0, groups*width). The same IR represents
-- a CPU loop (width 1) and the guarded Metal grid (width 32).
structure Step where
  op : Op
  gpu : Bool
  src : Nat
  dst : Nat
  version : Nat
  waitFor : Nat
  transfer : Bool
  count : Nat
  guard : Nat
  offset : Nat
  groups : Nat
  deriving Repr

def width (gpu : Bool) : Nat := if gpu then 32 else 1

def Step.Valid (t : Step) (n slot version : Nat) (gpu : Bool) : Prop :=
  t.src = slot ∧ t.dst ≠ t.src ∧ t.dst > 0 ∧ t.dst ≤ 64 ∧
  t.version = version ∧ t.waitFor = version ∧ t.transfer = (gpu != t.gpu) ∧
  t.count = n ∧ t.guard = extent t.op n ∧ t.offset = 0 ∧
  t.groups = (t.guard + width t.gpu - 1) / width t.gpu ∧
  t.guard ≤ t.groups * width t.gpu ∧ t.groups * width t.gpu < 2^32

instance (t : Step) (n slot version : Nat) (gpu : Bool) :
    Decidable (t.Valid n slot version gpu) := by unfold Step.Valid; infer_instance

def checkSteps : List Step → Nat → Nat → Nat → Bool → Bool
  | [], _, _, _, _ => true
  | t :: ts, n, slot, version, gpu =>
    decide (t.Valid n slot version gpu) &&
    checkSteps ts t.guard t.dst (version+1) t.gpu

def check (s : Source) (ts : List Step) : Bool :=
  decide (s.n < 2^32) && operations s (ts.map Step.op) && checkSteps ts s.n 0 0 false

def writes (t : Step) (thread index : Nat) : Prop :=
  thread < t.groups * width t.gpu ∧ thread < t.guard ∧ index = thread + t.offset

theorem exact_writer (t : Step) (h : t.Valid n slot version gpu)
    (i : Nat) (inBounds : i < extent t.op n) :
    writes t i i ∧ ∀ j, writes t j i → j = i := by
  unfold Step.Valid at h
  unfold writes
  constructor
  · omega
  · intro j hj; omega

theorem guarded (t : Step) (h : t.Valid n slot version gpu)
    (w : writes t thread index) : index < extent t.op n ∧ thread < 2^32 := by
  unfold Step.Valid at h
  unfold writes at w
  omega

theorem pair_indices (n i : Nat) (hn : n < 2^32) (hi : i < half n) :
    2*i+1 < 2^32 ∧ (n ≠ 0 → 2*i < n) := by
  unfold half at hi
  omega

abbrev Memory := Nat → Vec

def run : List Step → Memory → Nat → Vec
  | [], mem, slot => mem slot
  | t :: ts, mem, _ =>
    let ys := applyOp t.op (mem t.src)
    run ts (fun i => if i = t.dst then ys else mem i) t.dst

theorem plan_sound (ts : List Step) (mem : Memory) (slot version : Nat) (gpu : Bool)
    (h : checkSteps ts (mem slot).length slot version gpu = true) :
    run ts mem slot = eval (ts.map Step.op) (mem slot) := by
  induction ts generalizing mem slot version gpu with
  | nil => rfl
  | cons t ts ih =>
    simp only [checkSteps, Bool.and_eq_true, decide_eq_true_eq] at h
    have src := h.1.1
    have guardEq : t.guard = extent t.op (mem slot).length := h.1.2.2.2.2.2.2.2.2.1
    simp only [run, List.map_cons, eval, src]
    rw [ih _ _ (version+1) t.gpu]
    · simp
    · simpa [length_op, guardEq] using h.2

theorem accepted (s : Source) (ts : List Step) (mem : Memory)
    (len : (mem 0).length = s.n) (h : check s ts = true) :
    run ts mem 0 = source s (mem 0) := by
  simp only [check, Bool.and_eq_true] at h
  rw [plan_sound ts mem 0 0 false (by rw [len]; exact h.2)]
  exact operations_sound s _ len _ h.1.2

-- Element semantics of the guarded adjacent-pair loads, including an odd tail.
def readZero (xs : Vec) (i : Nat) : Word := xs[i]?.getD 0

theorem pair_read (xs : Vec) (i : Nat) :
    readZero (pairs xs) i = readZero xs (2*i) + readZero xs (2*i+1) := by
  induction xs using pairs.induct generalizing i with
  | case1 => simp [pairs, readZero]
  | case2 x =>
    cases i with
    | zero => simp [readZero, pairs]
    | succ i =>
      have h : 2 * (i+1) = i * 2 + 2 := by omega
      simp [readZero, pairs, h, Nat.add_assoc]
  | case3 x y xs ih =>
    cases i with
    | zero => simp [pairs, readZero]
    | succ i =>
      have h : 2 * (i+1) = 2*i + 2 := by omega
      have k : 2 * (i+1)+1 = (2*i+1)+2 := by omega
      rw [k, h, pairs]
      simpa [readZero] using ih i

def laneValue (op : Op) (xs : Vec) (i : Nat) : Word :=
  match op with
  | .mul a => readZero xs i * a
  | .add b => readZero xs i + b
  | .affine a b => readZero xs i * a + b
  | .pair => readZero xs (2*i) + readZero xs (2*i+1)

theorem stage_read (op : Op) (xs : Vec) (i : Nat) (hi : i < extent op xs.length) :
    readZero (applyOp op xs) i = laneValue op xs i := by
  cases op with
  | pair =>
    cases xs with
    | nil => cases i <;> simp [readZero, applyOp, halve, laneValue]
    | cons x xs => simpa [applyOp, halve, laneValue] using pair_read (x::xs) i
  | _ =>
    simp [extent] at hi
    simp [applyOp, readZero, laneValue, hi]

-- The observable value at each output of either target is independent of
-- the enumeration of threads. Padded threads cannot contribute a write.
theorem launch_sound (t : Step) (xs : Vec)
    (h : t.Valid xs.length slot version gpu)
    (i : Nat) (hi : i < (applyOp t.op xs).length) :
    writes t i i ∧ ∀ j, writes t j i →
      j = i ∧ laneValue t.op xs j = readZero (applyOp t.op xs) i := by
  rw [length_op] at hi
  obtain ⟨w, unique⟩ := exact_writer t h i hi
  refine ⟨w, fun j hj => ?_⟩
  rw [unique j hj, stage_read _ _ _ hi]
  exact ⟨rfl, rfl⟩

-- A trace witnesses each dependency on the immediately preceding version.
-- The previous slot stays live through its reader. Only older slots may be
-- overwritten. A transfer is mandatory iff the producer changed device.
inductive Ordered : List Step → Nat → Nat → Nat → Bool → Prop where
  | done : Ordered [] n slot ver gpu
  | next (h : t.Valid n slot ver gpu)
      (tail : Ordered ts t.guard t.dst (ver+1) t.gpu) :
      Ordered (t :: ts) n slot ver gpu

theorem ordered (ts : List Step) (h : checkSteps ts n slot ver gpu = true) :
    Ordered ts n slot ver gpu := by
  induction ts generalizing n slot ver gpu with
  | nil => exact .done
  | cons t ts ih =>
    simp only [checkSteps, Bool.and_eq_true, decide_eq_true_eq] at h
    exact .next h.1 (ih h.2)

theorem placement_independent (s : Source) (a b : List Step) (mem : Memory)
    (len : (mem 0).length = s.n) (ha : check s a = true) (hb : check s b = true) :
    run a mem 0 = run b mem 0 := by
  rw [accepted s a mem len ha, accepted s b mem len hb]

-- An asynchronous writer may fail after submission. Its result and every
-- dependent value are then invalid. Reusing a destination replaces the old
-- version, including its status. Only a valid final version is observable.
abbrev Pending := Nat → Option Vec

def dispatch (success : Nat → Bool) : List Step → Pending → Nat → Option Vec
  | [], mem, slot => mem slot
  | t :: ts, mem, _ =>
    let value := if success t.version then (mem t.src).map (applyOp t.op) else none
    dispatch success ts (fun i => if i = t.dst then value else mem i) t.dst

theorem dependency (success : Nat → Bool) (ts : List Step) (mem : Pending)
    (h : Ordered ts n slot ver gpu) :
    dispatch success ts mem slot =
      if ts.all (fun t => success t.version) then
        (mem slot).map (eval (ts.map Step.op)) else none := by
  induction h generalizing mem with
  | @done n slot ver gpu => simp [dispatch, eval, Option.map]; cases mem slot <;> rfl
  | @next ts ver t n slot gpu valid _ ih =>
    rw [dispatch, ih]
    simp only [List.all_cons, List.map_cons, valid.1, if_true]
    cases success t.version <;> cases ts.all (fun t => success t.version) <;>
      cases mem slot <;> simp [eval]

theorem checked_dispatch (s : Source) (ts : List Step) (mem : Pending) (xs : Vec)
    (success : Nat → Bool) (input : mem 0 = some xs) (len : xs.length = s.n)
    (h : check s ts = true) :
    dispatch success ts mem 0 =
      if ts.all (fun t => success t.version) then some (source s xs) else none := by
  simp only [check, Bool.and_eq_true] at h
  rw [dependency success ts mem (ordered ts h.2), input, Option.map_some,
      operations_sound s xs len _ h.1.2]

end Scone
