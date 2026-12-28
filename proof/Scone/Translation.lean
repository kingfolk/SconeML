import Scone.Decimal
import Scone.Plan

/- The instructions of a plan. The checker writes each host loop and each
Metal kernel text itself, from the graph and the plan, and compares bytes. -/
namespace Scone

def u32 (n : Nat) := s!"(u32 {n})"
def gid := "(global_id 0)"
def counter := "term"

def Arith.name : Arith → String
  | .add => "add"
  | .sub => "sub"
  | .mul => "mul"

def Index.text : Index → String
  | .thread => gid
  | .term => counter
  | .number n => u32 n
  | .plus a b => "(add " ++ a.text ++ " " ++ b.text ++ ")"
  | .times a n => "(mul " ++ a.text ++ " " ++ u32 n ++ ")"
  | .quotient a n => "(div " ++ a.text ++ " " ++ u32 n ++ ")"
  | .remainder a n => "(rem " ++ a.text ++ " " ++ u32 n ++ ")"

-- The host executes a typed expression tree. The GPU receives exactly
-- the bytes below as input to the kernel parser. No whitespace is ignored.
def Formula.text : Formula → String
  | .load k e => s!"(load x{k} " ++ e.text ++ ")"
  | .constant k => "(i32 " ++ decimal k.toInt ++ ")"
  | .binary op x y => s!"({op.name} " ++ text x ++ " " ++ text y ++ ")"
  | .padded e n =>
    "(select (lt " ++ e.text ++ " " ++ u32 n ++ ") (load x0 " ++ e.text ++ ") (i32 0))"

-- A host stage names the number of terms before the formula of one term.
def terms : Option Nat → String
  | none => ""
  | some n => s!"sum {n} "

-- The statements of an active thread. The last term has the number n-1. For no
-- terms this is -1, since the bounds of a loop are signed, and nothing runs.
def store (s : Stage) : String := match s.step.terms with
  | none => "(store y " ++ gid ++ " " ++ s.formula.text ++ ")\n"
  | some n =>
    "(var total (i32 0))\n" ++
    "(for " ++ counter ++ " (u32 0) (sub " ++ u32 n ++ " (u32 1))\n" ++
    "(set total (add total " ++ s.formula.text ++ "))\n)\n" ++
    "(store y " ++ gid ++ " total)\n"

private def lines (parts : List String) : String := String.join (parts.map (· ++ "\n"))

def emit (s : Stage) : String :=
  let guard := u32 s.step.guard
  let sources := s.limits.zipIdx
  if !s.step.gpu then s!"host {s.step.guard} " ++ terms s.step.terms ++ s.formula.text else
    "(kernel stage (group 32 1 1)\n" ++
    lines (sources.map fun (_, k) => s!"(input x{k} i32)") ++
    "(output y i32)\n" ++
    "(requires (and (eq (group_count 1) (u32 1)) (eq (group_count 2) (u32 1))))\n" ++
    lines (sources.map fun (n, k) => "(requires (le " ++ u32 n ++ s!" (length x{k})))") ++
    "(requires (le " ++ guard ++ " (length y)))\n" ++
    "(if (lt " ++ gid ++ " " ++ guard ++ ") (then\n" ++
    store s ++ "))\n)"

def validate (g : Graph) (p : Plan) (code : List String) : Bool :=
  match compile g p with
  | some stages => decide (code = stages.map emit)
  | none => false

theorem validated (g : Graph) (p : Plan) (code : List String) (h : validate g p code = true) :
    ∃ stages, compile g p = some stages ∧ code = stages.map emit := by
  unfold validate at h
  split at h
  · rename_i stages e
    exact ⟨stages, e, by simpa using h⟩
  · contradiction

-- The accepted instructions are the reference text of stages that compute
-- the graph, for any previous contents of the slots.
theorem translation_sound (g : Graph) (p : Plan) (code : List String)
    (h : validate g p code = true) (args : List Datum) (accepts : g.Accepts args)
    (mem : Memory) (loaded : Loaded g args mem) (success : Nat → Bool) :
    ∃ stages d, code = stages.map emit ∧ g.eval args = some d ∧ d.shape = p.shape ∧
      (∀ v, execute success stages 1 mem p.slot = some v → v = d.elements) ∧
      (succeeds success stages 1 = true →
        execute success stages 1 mem p.slot = some d.elements) := by
  obtain ⟨stages, compiled, text⟩ := validated g p code h
  obtain ⟨d, rest⟩ := plan_sound g p stages compiled args accepts mem loaded success
  exact ⟨stages, d, text, rest⟩

end Scone
