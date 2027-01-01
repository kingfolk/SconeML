import Scone.Decimal
import Scone.Plan

/- The instructions of a plan. The checker writes each host loop and each
Metal kernel text itself, from the graph and the plan, and compares bytes. -/
namespace Scone

def u32 (n : Nat) := s!"(u32 {n})"
def gid := "(global_id 0)"
def counter := "term"

def Element.name : Element → String
  | .i32 => "i32"
  | .f32 => "f32"

-- A number of the program in its own syntax. F32 numbers are written as bits.
def Element.literal : Element → Word → String
  | .i32, k => "(i32 " ++ decimal k.toInt ++ ")"
  | .f32, k => "(f32 0x" ++ hex k ++ ")"

-- For the Metal compiler a product with one is its other operand, even if this
-- is a subnormal number, which the product makes zero. So a kernel hides the f32
-- numbers of a program: it adds a zero to their bits that only the launch knows.
def Element.hidden : Element → Word → String
  | .i32, k => Element.i32.literal k
  | .f32, k => "(bits f32 (add " ++ u32 k.toNat ++ " (sub (group_count 1) (u32 1))))"

-- Only f32 graphs have conversions.
def Precision.name : Precision → String
  | .full => "f32"
  | .half => "f16"

-- The type of the elements of a buffer. No accepted plan has one of i16.
def Element.buffer : Element → Precision → String
  | t, .full => t.name
  | .i32, .half => "i16"
  | .f32, .half => "f16"

def Element.constant (t : Element) (gpu : Bool) : Word → String :=
  if gpu then t.hidden else t.literal

def Arith.name : Arith → String
  | .add => "add"
  | .sub => "sub"
  | .mul => "mul"
  | .minimum => "minimum"
  | .maximum => "maximum"

def Index.text : Index → String
  | .thread => gid
  | .term => counter
  | .number n => u32 n
  | .plus a b => "(add " ++ a.text ++ " " ++ b.text ++ ")"
  | .times a n => "(mul " ++ a.text ++ " " ++ u32 n ++ ")"
  | .quotient a n => "(div " ++ a.text ++ " " ++ u32 n ++ ")"
  | .remainder a n => "(rem " ++ a.text ++ " " ++ u32 n ++ ")"

-- The host executes a typed expression tree. The GPU receives exactly
-- the bytes below as input to the kernel parser. No whitespace is ignored. Only
-- the passes of a sum have padded loads.
def Formula.text (t : Element) (gpu : Bool) : Formula → String
  | .load k e => s!"(load x{k} " ++ e.text ++ ")"
  | .constant k => t.constant gpu k
  | .binary op x y => s!"({op.name} " ++ text t gpu x ++ " " ++ text t gpu y ++ ")"
  | .padded e n =>
    "(select (lt " ++ e.text ++ " " ++ u32 n ++ ") (load x0 " ++ e.text ++ ") " ++ t.constant gpu 0 ++ ")"
  | .cast to x => "(convert " ++ to.name ++ " " ++ text t gpu x ++ ")"

-- A host stage names the number of terms before the formula of one term.
def terms : Option Nat → String
  | none => ""
  | some n => s!"sum {n} "

-- A lane past the edge of a result stores nothing.
def Lane.guarded (l : Lane) (store : String) : String :=
  let tests := l.inside.map fun (e, n) => "(lt " ++ e.text ++ " " ++ u32 n ++ ")"
  match tests with
  | [] => store
  | test :: rest => "(if " ++ rest.foldl (fun a b => "(and " ++ a ++ " " ++ b ++ ")") test ++
      " (then\n" ++ store ++ "))\n"

-- A sum of f32 numbers is rounded once, when it is stored in a buffer of f16 numbers.
def Precision.stored (total : String) : Precision → String
  | .full => total
  | .half => s!"(convert {Precision.half.name} {total})"

-- The statements of an active thread. The last term has the number n-1. For no
-- terms this is -1, since the bounds of a loop are signed, and nothing runs.
def store (t : Element) (s : Stage) : String := match s.step.terms with
  | none => "(store y " ++ gid ++ " " ++ s.formula.text t true ++ ")\n"
  | some n =>
    let lanes := (s.step.lanes s.formula).zipIdx
    String.join (lanes.map fun (_, i) => s!"(var total{i} " ++ t.hidden 0 ++ ")\n") ++
    "(for " ++ counter ++ " (u32 0) (sub " ++ u32 n ++ " (u32 1))\n" ++
    String.join (lanes.map fun (l, i) =>
      s!"(set total{i} (add total{i} " ++ l.formula.text t true ++ "))\n") ++ ")\n" ++
    String.join (lanes.map fun (l, i) => l.guarded
      ("(store y " ++ l.element.text ++ " " ++ s.out.stored (s!"(add total{i} " ++ t.hidden 0 ++ ")") ++ ")\n"))

private def lines (parts : List String) : String := String.join (parts.map (· ++ "\n"))

def emit (t : Element) (s : Stage) : String :=
  let guard := u32 s.step.guard
  let active := u32 s.step.points.thread
  let sources := s.limits.zipIdx
  if !s.step.gpu then
    s!"host {t.buffer s.out} {s.step.guard} " ++ terms s.step.terms ++ s.formula.text t false else
    "(kernel stage (group 32 1 1)\n" ++
    lines (s.types.zipIdx.map fun (p, k) => s!"(input x{k} {t.buffer p})") ++
    s!"(output y {t.buffer s.out})\n" ++
    "(requires (and (eq (group_count 1) (u32 1)) (eq (group_count 2) (u32 1))))\n" ++
    lines (sources.map fun (n, k) => "(requires (le " ++ u32 n ++ s!" (length x{k})))") ++
    "(requires (le " ++ guard ++ " (length y)))\n" ++
    "(if (lt " ++ gid ++ " " ++ active ++ ") (then\n" ++
    store t s ++ "))\n)"

def validate (g : Graph) (p : Plan) (code : List String) : Bool :=
  match compile g p with
  | some stages => decide (code = stages.map (emit g.element))
  | none => false

theorem validated (g : Graph) (p : Plan) (code : List String) (h : validate g p code = true) :
    ∃ stages, compile g p = some stages ∧ code = stages.map (emit g.element) := by
  unfold validate at h
  split at h
  · rename_i stages e
    exact ⟨stages, e, by simpa using h⟩
  · contradiction

variable {α : Type} [Arithmetic α]

-- The accepted instructions are the reference text of stages that compute
-- the graph, for any previous contents of the slots.
theorem translation_sound (g : Graph) (p : Plan) (code : List String)
    (h : validate g p code = true) (args : List (Datum α)) (accepts : g.Accepts args)
    (mem : Memory α) (loaded : Loaded g args mem) (success : Nat → Bool) :
    ∃ stages ds, code = stages.map (emit g.element) ∧ g.eval args = some ds ∧
      ds.map Datum.shape = p.results.map Prod.snd ∧
      (∀ vs, p.results.mapM (fun x => execute success stages 1 mem x.1) = some vs → vs = ds.map Datum.elements) ∧
      (succeeds success stages 1 = true →
        p.results.mapM (fun x => execute success stages 1 mem x.1) = some (ds.map Datum.elements)) := by
  obtain ⟨stages, compiled, text⟩ := validated g p code h
  obtain ⟨ds, rest⟩ := plan_sound g p stages compiled args accepts mem loaded success
  exact ⟨stages, ds, text, rest⟩

end Scone
