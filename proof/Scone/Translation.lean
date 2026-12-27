import Scone.Plan

/- The instructions of a plan. The checker writes each host loop and each
Metal kernel text itself, from the graph and the plan, and compares bytes. -/
namespace Scone

private def u32 (n : Nat) := s!"(u32 {n})"
private def gid := "(global_id 0)"
private def signed (k : Word) : Int := k.toInt

private def Arith.name : Arith → String
  | .add => "add"
  | .sub => "sub"
  | .mul => "mul"

-- The host executes a typed expression tree. The GPU receives exactly
-- the bytes below as input to the kernel parser. No whitespace is ignored.
def Formula.text : Formula → String
  | .load k scalar => s!"(load x{k} " ++ (if scalar then u32 0 else gid) ++ ")"
  | .constant k => s!"(i32 {signed k})"
  | .binary op x y => s!"({op.name} " ++ text x ++ " " ++ text y ++ ")"
  | .padded right n =>
    let base := "(mul " ++ gid ++ " (u32 2))"
    let j := if right then "(add " ++ base ++ " (u32 1))" else base
    "(select (lt " ++ j ++ " " ++ u32 n ++ ") (load x0 " ++ j ++ ") (i32 0))"

private def lines (parts : List String) : String := String.join (parts.map (· ++ "\n"))

def emit (s : Stage) : String :=
  let guard := u32 s.step.guard
  let sources := s.limits.zipIdx
  if !s.step.gpu then s!"host {s.step.guard} " ++ s.formula.text else
    "(kernel stage (group 32 1 1)\n" ++
    lines (sources.map fun (_, k) => s!"(input x{k} i32)") ++
    "(output y i32)\n" ++
    "(requires (and (eq (group_count 1) (u32 1)) (eq (group_count 2) (u32 1))))\n" ++
    lines (sources.map fun (n, k) => "(requires (le " ++ u32 n ++ s!" (length x{k})))") ++
    "(requires (le " ++ guard ++ " (length y)))\n" ++
    "(if (lt " ++ gid ++ " " ++ guard ++ ") (then\n" ++
    "(store y " ++ gid ++ " " ++ s.formula.text ++ ")\n))\n)"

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
