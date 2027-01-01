import Scone.Semantics

/- A graph that is being built, node after node. Each node has a shape from the
beginning, and nodes never change, so a node keeps its value when others follow. -/
namespace Scone

-- The nodes so far, with their shapes.
abbrev Tape := List (Node × Shape)

def Tape.nodes (t : Tape) : List Node := t.map Prod.fst
def Tape.shapes (t : Tape) : List (Option Shape) := t.map fun x => some x.2

-- Adds nodes, or fails.
abbrev Build := StateT Tape Option

-- A node has the next number. It must have a shape, also if nothing uses it.
def push (e : Element) (inputs : List Shape) (n : Node) : Build Nat := fun t =>
  (n.shape e inputs t.shapes).map fun s => (t.length, t ++ [(n, s)])

/-! ## Values -/

variable {α : Type} [Arithmetic α]

def Tape.values (t : Tape) (args : List (Datum α)) : List (Option (Datum α)) :=
  scan (Node.value args) [] t.nodes

theorem scan_append {α : Type} (f : List α → Node → α) (env : List α) (ns : List Node) (n : Node) :
    scan f env (ns ++ [n]) = scan f env ns ++ [f (scan f env ns) n] := by
  induction ns generalizing env with
  | nil => rfl
  | cons m ns ih => exact ih _

theorem Tape.values_push (t : Tape) (args : List (Datum α)) (n : Node) (s : Shape) :
    Tape.values (t ++ [(n, s)]) args = t.values args ++ [n.value args (t.values args)] := by
  simp [Tape.values, Tape.nodes, scan_append]

theorem Tape.values_length (t : Tape) (args : List (Datum α)) : (t.values args).length = t.length := by
  simp [Tape.values, Tape.nodes, scan_length]

-- Each node has a value of its shape.
def Tape.Valued (t : Tape) (args : List (Datum α)) : Prop :=
  (t.values args).map (Option.map Datum.shape) = t.shapes

-- The later tape has the same nodes at the beginning.
def Tape.Before (t u : Tape) : Prop := ∃ more, u = t ++ more

theorem Tape.Before.refl (t : Tape) : t.Before t := ⟨[], by simp⟩
theorem Tape.Before.trans {t u v : Tape} : t.Before u → u.Before v → t.Before v := by
  rintro ⟨a, rfl⟩ ⟨b, rfl⟩
  exact ⟨a ++ b, by simp⟩

theorem Tape.values_before {t u : Tape} (h : t.Before u) (args : List (Datum α)) (i : Nat) (d : Datum α)
    (at_ : (t.values args)[i]?.join = some d) : (u.values args)[i]?.join = some d := by
  obtain ⟨more, rfl⟩ := h
  have inside : i < (t.values args).length := by
    rcases Nat.lt_or_ge i (t.values args).length with lt | ge
    · exact lt
    · simp [List.getElem?_eq_none ge] at at_
  have : Tape.values (t ++ more) args = scan (Node.value args) (t.values args) more.nodes := by
    simp only [Tape.values, Tape.nodes, List.map_append]
    generalize t.map Prod.fst = ns
    generalize more.map Prod.fst = ms
    generalize ([] : List (Option (Datum α))) = env
    induction ns generalizing env with
    | nil => rfl
    | cons n ns ih => exact ih _
  rw [this, scan_prefix _ _ _ _ inside, at_]

end Scone
