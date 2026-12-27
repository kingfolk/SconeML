import Scone.Interleaving

/- The Metal source of a stage. The checker writes the complete shader itself
and compares bytes with the text that the backend gives to the Metal compiler.
Here is what that text means, and a proof that it is the checked stage. -/
namespace Scone.Metal

/-! ## The part of the language that stages use -/

inductive Ty where
  | uint
  | int
  | bool

-- Each constructor is one closed form of the text, with its own parentheses.
-- No rule of precedence is needed to read it.
inductive Expr : Ty → Type where
  | thread : Expr .uint                                 -- global_id.x
  | number (n : Word) : Expr .uint                      -- 65u
  | binary (op : Arith) (a b : Expr .uint) : Expr .uint -- (a + b)
  | signed (n : Word) : Expr .int                       -- as_type<int>(5u)
  | wrap (op : Arith) (a b : Expr .int) : Expr .int     -- k_int(k_uint(a) + k_uint(b))
  | load (k : Nat) (i : Expr .uint) : Expr .int         -- a0[i]
  | less (a b : Expr .uint) : Expr .bool                -- (a < b)
  | choose (c : Expr .bool) (a b : Expr .int) : Expr .int -- (c ? a : b)

-- An int is a signed number, not its bits. as_type converts between them.
abbrev Ty.Value : Ty → Type
  | .uint => Word
  | .int => Int
  | .bool => Bool

def asInt (bits : Word) : Int := bits.toInt
def asUint (n : Int) : Word := BitVec.ofInt 32 n

theorem asUint_asInt (bits : Word) : asUint (asInt bits) = bits := BitVec.ofInt_toInt

-- Bound buffers: how many elements each has, and the bits of all of them.
structure Buffers where
  capacity : Nat → Nat
  data : Nat → Storage

-- None is undefined behavior, here a load outside of a buffer. The operator
-- ?: evaluates only the operand that it selects. Unsigned arithmetic wraps.
def Expr.eval (b : Buffers) (thread : Word) : {t : Ty} → Expr t → Option t.Value
  | _, .thread => some thread
  | _, .number n => some n
  | _, .binary op x y => do return op.apply (← x.eval b thread) (← y.eval b thread)
  | _, .signed n => some (asInt n)
  | _, .wrap op x y => do
    return asInt (op.apply (asUint (← x.eval b thread)) (asUint (← y.eval b thread)))
  | _, .load k i => do
    let j ← i.eval b thread
    if j.toNat < b.capacity k then some (asInt (b.data k j.toNat)) else none
  | _, .less x y => do return decide ((← x.eval b thread).toNat < (← y.eval b thread).toNat)
  | _, .choose c x y => do
    if (← c.eval b thread) then x.eval b thread else y.eval b thread

structure Shader where
  sources : Nat
  guard : Word
  value : Expr .int

-- One thread of the grid: if (global_id.x < guard) output[global_id.x] = value;
def Shader.thread (s : Shader) (b : Buffers) (capacity : Nat) (out : Storage) (id : Nat) :
    Option Storage := do
  let thread : Word := BitVec.ofNat 32 id
  if thread.toNat < s.guard.toNat then
    let v ← s.value.eval b thread
    if thread.toNat < capacity then
      some fun i => if i = thread.toNat then asUint v else out i
    else none
  else some out

/-! ## The text -/

def symbol : Arith → String
  | .add => " + "
  | .sub => " - "
  | .mul => " * "

def Expr.text : {t : Ty} → Expr t → String
  | _, .thread => "global_id.x"
  | _, .number n => s!"{n.toNat}u"
  | _, .binary op a b => "(" ++ a.text ++ symbol op ++ b.text ++ ")"
  | _, .signed n => s!"as_type<int>({n.toNat}u)"
  | _, .wrap op a b => "k_int(k_uint(" ++ a.text ++ ")" ++ symbol op ++ "k_uint(" ++ b.text ++ "))"
  | _, .load k i => s!"a{k}[" ++ i.text ++ "]"
  | _, .less a b => "(" ++ a.text ++ " < " ++ b.text ++ ")"
  | _, .choose c a b => "(" ++ c.text ++ " ? " ++ a.text ++ " : " ++ b.text ++ ")"

-- The backend defines the two conversions only if there is arithmetic.
def Expr.wraps : {t : Ty} → Expr t → Bool
  | _, .wrap .. => true
  | _, .choose _ a b => a.wraps || b.wraps
  | _, _ => false

def Shader.text (s : Shader) : String :=
  "#include <metal_stdlib>\nusing namespace metal;\n#pragma STDC FP_CONTRACT OFF\n" ++
  (if s.value.wraps then
    "inline int k_int(uint x) { return as_type<int>(x); }\n" ++
    "inline uint k_uint(int x) { return as_type<uint>(x); }\n" else "") ++
  "kernel void compute_kernel(\n" ++
  String.join ((List.range s.sources).map fun k =>
    s!"    device const int *a{k} [[buffer({k})]],\n") ++
  s!"    device int *a{s.sources} [[buffer({s.sources})]],\n" ++
  s!"    constant uint *arguments [[buffer({s.sources+1})]],\n" ++
  "    uint3 global_id [[thread_position_in_grid]],\n" ++
  "    uint3 local_id [[thread_position_in_threadgroup]],\n" ++
  "    uint3 group_id [[threadgroup_position_in_grid]],\n" ++
  "    uint3 group_count [[threadgroups_per_grid]],\n" ++
  "    uint local_index [[thread_index_in_threadgroup]]) {\n" ++
  s!"  if ((global_id.x < {s.guard.toNat}u)) " ++ "{\n" ++
  s!"    a{s.sources}[global_id.x] = " ++ s.value.text ++ ";\n  }\n}\n"

/-! ## The shader of a stage -/

private def index (right : Bool) : Expr .uint :=
  let left := .binary .mul .thread (.number 2)
  if right then .binary .add left (.number 1) else left

def translate : Formula → Expr .int
  | .load k scalar => .load k (if scalar then .number 0 else .thread)
  | .constant v => .signed v
  | .binary op a b => .wrap op (translate a) (translate b)
  | .padded right n =>
    .choose (.less (index right) (.number (BitVec.ofNat 32 n))) (.load 0 (index right)) (.signed 0)

def shader (s : Stage) : Shader :=
  ⟨s.limits.length, BitVec.ofNat 32 s.step.guard, translate s.formula⟩

-- Indices and lengths are 32-bit words on the device. A pass reads elements
-- 2i and 2i+1 for each i below the guard.
def fitsWords (guard : Nat) : Formula → Bool
  | .load .. => true
  | .constant _ => true
  | .binary _ a b => fitsWords guard a && fitsWords guard b
  | .padded _ n => decide (n < 2^32 ∧ 2*guard ≤ 2^32)

-- Host stages have no Metal source.
def source (s : Stage) : String := if s.step.gpu then (shader s).text else ""

def validateSources (stages : List Stage) (sources : List String) : Bool :=
  decide (sources = stages.map source) &&
    stages.all fun s => !s.step.gpu || fitsWords s.step.guard s.formula

/-! ## The shader computes the stage -/

private theorem eval_index (b : Buffers) (i : Nat) (right : Bool) :
    (index right).eval b (BitVec.ofNat 32 i) =
      some (BitVec.ofNat 32 (if right then 2*i+1 else 2*i)) := by
  cases right <;>
    simp [index, Expr.eval, Arith.apply, Nat.mul_comm, BitVec.ofNat_mul, BitVec.ofNat_add]

private theorem toNat_small {n : Nat} (h : n < 2^32) : (BitVec.ofNat 32 n).toNat = n := by
  rw [BitVec.toNat_ofNat, Nat.mod_eq_of_lt h]

-- Wrapping on the unsigned bits is the arithmetic of the source language, and
-- every load that a selected branch performs is inside of its buffer.
theorem translate_sound (b : Buffers) (guard i : Nat) (f : Formula) (active : i < guard)
    (word : i < 2^32) (fits : fitsWords guard f = true)
    (inside : ∀ k j, f.reads i k j → j < b.capacity k) :
    (translate f).eval b (BitVec.ofNat 32 i) = some (asInt (f.evalAt b.data i)) := by
  induction f with
  | load k scalar =>
    have bound := inside k _ ⟨rfl, rfl⟩
    cases scalar <;>
      simp_all [translate, Expr.eval, Formula.evalAt, Nat.mod_eq_of_lt]
  | constant v => rfl
  | binary op x y hx hy =>
    simp only [fitsWords, Bool.and_eq_true] at fits
    simp only [translate, Expr.eval, hx fits.1 (fun k j h => inside k j (.inl h)),
      hy fits.2 (fun k j h => inside k j (.inr h)), Formula.evalAt, Option.bind_eq_bind,
      Option.bind_some, Option.pure_def, asUint_asInt]
  | padded right n =>
    simp only [fitsWords, decide_eq_true_eq] at fits
    have small : (if right then 2*i+1 else 2*i) < 2^32 := by split <;> omega
    have bound := fun live => inside 0 _ ⟨rfl, rfl, live⟩
    simp only [translate, Expr.eval, eval_index, toNat_small small, toNat_small fits.1,
      Formula.evalAt, Option.bind_eq_bind, Option.bind_some, Option.pure_def]
    by_cases live : (if right then 2*i+1 else 2*i) < n
    · simp [live, bound live]
    · simp [live]

theorem thread_sound (s : Stage) (b : Buffers) (capacity : Nat) (out : Storage) (id : Nat)
    (bounded : s.Bounded) (fits : fitsWords s.step.guard s.formula = true)
    (sources : ∀ k, s.limit k ≤ b.capacity k) (output : s.step.guard ≤ capacity)
    (launched : id < s.step.groups * width s.step.gpu) :
    (shader s).thread b capacity out id = some (storeLane s b.data out id) := by
  have word := Nat.lt_trans launched bounded.indexed
  have guard := Nat.lt_of_le_of_lt bounded.covered bounded.indexed
  simp only [Shader.thread, shader, toNat_small word, toNat_small guard]
  by_cases active : id < s.step.guard
  · rw [if_pos active, translate_sound b s.step.guard id s.formula active word fits
      fun k j h => Nat.lt_of_lt_of_le (bounded.inside id k j active h) (sources k)]
    simp only [Option.bind_eq_bind, Option.bind_some, if_pos (Nat.lt_of_lt_of_le active output),
      asUint_asInt]
    congr 1
    funext j
    simp [storeLane, active]
  · rw [if_neg active]
    congr 1
    funext j
    simp [storeLane, active]

-- A stage on its device. The host evaluates the formula, the device runs the
-- threads of the shader in the given order.
def device (s : Stage) (order : List Lane) (b : Buffers) (capacity : Nat) (old : Storage) :
    Option Storage :=
  if s.step.gpu then
    (order.map s.step.grid.globalId).foldlM ((shader s).thread b capacity) old
  else some (stores s b.data order old)

theorem device_sound (s : Stage) (order : List Lane) (b : Buffers) (capacity : Nat)
    (old : Storage) (bounded : s.Bounded)
    (fits : (!s.step.gpu || fitsWords s.step.guard s.formula) = true)
    (sources : ∀ k, s.limit k ≤ b.capacity k) (output : s.step.guard ≤ capacity)
    (perm : order.Perm s.step.grid.lanes) :
    device s order b capacity old = some (stores s b.data order old) := by
  unfold device stores
  split
  · rename_i gpu
    have fits : fitsWords s.step.guard s.formula = true := by simpa [gpu] using fits
    have launched : ∀ id ∈ order.map s.step.grid.globalId,
        id < s.step.groups * width s.step.gpu := fun id member =>
      List.mem_range.mp ((global_ids s.step order perm).mem_iff.mp member)
    revert launched old
    generalize order.map s.step.grid.globalId = ids
    intro old launched
    induction ids generalizing old with
    | nil => rfl
    | cons id ids ih =>
      rw [List.foldlM_cons, thread_sound s b capacity old id bounded fits sources output
        (launched id (by simp))]
      exact ih _ fun x hx => launched x (List.mem_cons_of_mem _ hx)
  · rfl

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

-- As `interleave`, but Metal stages run their source text.
def launch (d : Schedule) (z : Sizes) (success : Nat → Bool) :
    List Stage → Nat → Memory → Memory
  | [], _, mem => mem
  | s :: ss, version, mem =>
    let value := if success version then do
      let vs ← s.sources mem
      let out ← device s (d.order version) ⟨z.sources version, backing s vs (d.stale version)⟩
        (z.output version) (d.old version)
      return List.ofFn fun i : Fin s.step.guard => out i.val
      else none
    launch d z success ss (version+1) (mem.set s.step.dst value)

theorem launch_refines (d : Schedule) (z : Sizes) (success : Nat → Bool) (ss : List Stage)
    (version : Nat) (mem : Memory) (bounded : ∀ s ∈ ss, s.Bounded)
    (fits : ∀ s ∈ ss, (!s.step.gpu || fitsWords s.step.guard s.formula) = true)
    (complete : d.Complete ss version) (enough : z.Enough ss version) :
    launch d z success ss version mem = interleave d success ss version mem := by
  induction ss generalizing version mem with
  | nil => rfl
  | cons s ss ih =>
    obtain ⟨sources, output, rest⟩ := enough
    rw [launch, interleave]
    simp only [device_sound s _ ⟨z.sources version, _⟩ _ _ (bounded s (by simp))
      (fits s (by simp)) sources output complete.1]
    rw [ih _ _ (fun u hu => bounded u (List.mem_cons_of_mem _ hu))
      (fun u hu => fits u (List.mem_cons_of_mem _ hu)) complete.2 rest]
    congr 2
    split
    · cases s.sources mem <;> rfl
    · rfl

-- The two verdicts of the checker, before a pipeline exists and after a run.
def check (g : Graph) (p : Plan) (code sources : List String) : Bool :=
  validate g p code && (compile g p).any (validateSources · sources)

def checkRun (g : Graph) (p : Plan) (code sources : List String) (events : List Event) : Bool :=
  validateRun g p code events && (compile g p).any (validateSources · sources)

-- An accepted run computes the graph with the accepted Metal source, for every
-- order of the threads, all data in reused buffers and all failures.
theorem metal_translation_sound (g : Graph) (p : Plan) (code sources : List String)
    (events : List Event) (h : checkRun g p code sources events = true)
    (args : List Datum) (accepts : g.Accepts args)
    (mem : Memory) (loaded : Loaded g args mem) (success : Nat → Bool) :
    ∃ stages d, compile g p = some stages ∧ code = stages.map emit ∧
      sources = stages.map source ∧
      Safe (slotCount g stages) 0 (fun _ => 0) [] events ∧
      events.filterMap Event.grid = stages.filterMap Stage.dispatchGrid ∧
      g.eval args = some d ∧ d.shape = p.shape ∧
      ∀ (schedule : Schedule) (sizes : Sizes), schedule.Complete stages 1 →
        sizes.Enough stages 1 →
        (∀ v, launch schedule sizes success stages 1 mem p.slot = some v → v = d.elements) ∧
        (succeeds success stages 1 = true →
          launch schedule sizes success stages 1 mem p.slot = some d.elements) := by
  simp only [checkRun, Bool.and_eq_true] at h
  obtain ⟨stages, d, compiled, code, safe, grids, value, shape, sound⟩ :=
    parallel_translation_sound g p code events h.1 args accepts mem loaded success
  have texts := h.2
  simp only [compiled, Option.any_some, validateSources, Bool.and_eq_true, decide_eq_true_eq,
    List.all_eq_true] at texts
  refine ⟨stages, d, compiled, code, texts.1, safe, grids, value, shape,
    fun schedule sizes complete enough => ?_⟩
  rw [launch_refines schedule sizes success stages 1 mem (plan_bounded g p stages compiled)
    texts.2 complete enough]
  exact sound schedule complete

end Scone.Metal
