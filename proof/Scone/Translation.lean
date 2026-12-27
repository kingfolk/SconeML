import Scone

namespace Scone

-- Node IDs are positions in the original topologically ordered tensor graph.
inductive Node where
  | input
  | constant (bits : Word)
  | mul (left right : Nat)
  | add (left right : Nat)
  | sum (operand : Nat)

structure Graph where
  n : Nat
  root : Nat
  nodes : List Node

inductive Datum where
  | vector (xs : Vec)
  | scalar (x : Word)

private def binary (f : Word → Word → Word) : Option Datum → Option Datum → Option Datum
  | some (.vector xs), some (.scalar k) => some (.vector (xs.map (fun x => f x k)))
  | _, _ => none

private def total : Option Datum → Option Datum
  | some (.vector xs) => some (.scalar (sum xs))
  | _ => none

private def elements : Datum → Vec
  | .vector xs => xs
  | .scalar x => [x]

-- Execute each node once using earlier values. A missing edge or unsupported
-- operand shape produces no result, including when the input vector is empty.
private def compute (xs : Vec) (env : List (Option Datum)) : Node → Option Datum
  | .input => some (.vector xs)
  | .constant k => some (.scalar k)
  | .mul a b => binary (· * ·) (env[a]?.join) (env[b]?.join)
  | .add a b => binary (· + ·) (env[a]?.join) (env[b]?.join)
  | .sum a => total (env[a]?.join)

def Graph.result (g : Graph) (xs : Vec) : Option Datum :=
  let env := g.nodes.foldl (fun env n => env ++ [compute xs env n]) []
  env[g.root]?.join

def Graph.run (g : Graph) (xs : Vec) : Option Vec :=
  (g.result xs).map elements

-- The checker expands edges symbolically, independently of the recognizer
-- that proposed the constants, result shape and stage sequence.
inductive Expr where
  | missing
  | input
  | constant (bits : Word)
  | mul (a b : Expr)
  | add (a b : Expr)
  | sum (a : Expr)
  deriving DecidableEq

private def expand (env : List Expr) : Node → Expr
  | .input => .input
  | .constant k => .constant k
  | .mul a b => .mul (env[a]?.getD .missing) (env[b]?.getD .missing)
  | .add a b => .add (env[a]?.getD .missing) (env[b]?.getD .missing)
  | .sum a => .sum (env[a]?.getD .missing)

private def interpret (xs : Vec) : Expr → Option Datum
  | .missing => none
  | .input => some (.vector xs)
  | .constant k => some (.scalar k)
  | .mul a b => binary (· * ·) (interpret xs a) (interpret xs b)
  | .add a b => binary (· + ·) (interpret xs a) (interpret xs b)
  | .sum a => total (interpret xs a)

private theorem lookup (xs : Vec) (env : List Expr) (i : Nat) :
    (env.map (interpret xs))[i]?.join = interpret xs (env[i]?.getD .missing) := by
  rw [List.getElem?_map]
  cases env[i]? <;> rfl

private theorem expanded (xs : Vec) (env : List Expr) (nodes : List Node) :
    nodes.foldl (fun vs n => vs ++ [compute xs vs n]) (env.map (interpret xs)) =
    (nodes.foldl (fun es n => es ++ [expand es n]) env).map (interpret xs) := by
  induction nodes generalizing env with
  | nil => rfl
  | cons n ns ih =>
    rw [List.foldl_cons, List.foldl_cons, ← ih, List.map_append, List.map_singleton]
    have single : compute xs (env.map (interpret xs)) n = interpret xs (expand env n) := by
      cases n <;> simp only [compute, expand, interpret, lookup]
    rw [single]

def Graph.expression (g : Graph) : Expr :=
  let env := g.nodes.foldl (fun es n => es ++ [expand es n]) []
  env[g.root]?.getD .missing

def Source.expression (s : Source) : Expr :=
  let y := Expr.add (.mul .input (.constant s.a)) (.constant s.b)
  if s.reduce then .sum y else y

def Node.edges : Node → List Nat
  | .mul a b | .add a b => [a, b]
  | .sum a => [a]
  | _ => []

def Graph.matchesSource (g : Graph) (s : Source) : Bool :=
  decide (g.n = s.n ∧ g.root + 1 = g.nodes.length ∧
    g.nodes.length = (if s.reduce then 6 else 5) ∧ g.expression = s.expression) &&
  (List.range g.root).all (fun i => (g.nodes.drop (i+1)).any (fun n => n.edges.contains i))

-- Rank is part of the observation, even for vectors of length one.
theorem graph_result (g : Graph) (s : Source) (xs : Vec)
    (h : g.matchesSource s = true) :
    g.result xs = some (if s.reduce then
      Datum.scalar (sum (xs.map (fun x => x * s.a + s.b))) else
      Datum.vector (xs.map (fun x => x * s.a + s.b))) := by
  simp only [Graph.matchesSource, Bool.and_eq_true, decide_eq_true_eq] at h
  have agree : g.result xs = interpret xs g.expression := by
    dsimp only [Graph.result, Graph.expression]
    have e := expanded xs [] g.nodes
    simp only [List.map_nil] at e
    rw [e, lookup]
  rw [agree, h.1.2.2.2]
  cases hs : s.reduce <;>
    simp [Source.expression, hs, interpret, binary, total, List.map_map, Function.comp_def]

theorem graph_sound (g : Graph) (s : Source) (xs : Vec)
    (h : g.matchesSource s = true) : g.run xs = some (source s xs) := by
  rw [Graph.run, graph_result g s xs h]
  cases hs : s.reduce <;> simp [hs, elements, source]

-- Lowering target for one lane. A pair load tests its index against
-- the live prefix, never the capacity of a reused buffer.
inductive Formula where
  | load
  | padded (right : Bool) (limit : Nat)
  | constant (value : Word)
  | add (x y : Formula)
  | mul (x y : Formula)

def Formula.evalAt (fetch : Nat → Word) (i : Nat) : Formula → Word
  | .load => fetch i
  | .padded right n =>
    let j := if right then 2*i+1 else 2*i
    if j < n then fetch j else 0
  | .constant v => v
  | .add x y => evalAt fetch i x + evalAt fetch i y
  | .mul x y => evalAt fetch i x * evalAt fetch i y

def Formula.eval (xs : Vec) := Formula.evalAt (readZero xs)

def lower (s : Step) : Formula :=
  match s.op with
  | .mul a => .mul .load (.constant a)
  | .add b => .add .load (.constant b)
  | .affine a b => .add (.mul .load (.constant a)) (.constant b)
  | .pair => .add (.padded false s.count) (.padded true s.count)

private theorem padded_read (xs : Vec) (j : Nat) :
    (if j < xs.length then readZero xs j else 0) = readZero xs j := by
  split
  · rfl
  · rename_i h
    simp [readZero, List.getElem?_eq_none (Nat.le_of_not_lt h)]

theorem lower_sound (t : Step) (xs : Vec) (h : t.Valid xs.length slot ver gpu)
    (i : Nat) (hi : i < (applyOp t.op xs).length) :
    Formula.eval xs i (lower t) = readZero (applyOp t.op xs) i := by
  have count : t.count = xs.length := h.2.2.2.2.2.2.2.1
  rw [length_op] at hi
  rw [stage_read _ _ _ hi]
  cases op : t.op <;>
    simp [lower, op, Formula.eval, Formula.evalAt, count, laneValue]
  congr 1 <;> apply padded_read

private def u32 (n : Nat) := s!"(u32 {n})"
private def gid := "(global_id 0)"
private def signed (k : Word) : Int := k.toInt

-- The host executes a typed expression tree. The GPU receives exactly
-- the bytes below as input to the kernel parser. No whitespace is ignored.
def Formula.text : Formula → String
  | .load => "(load x " ++ gid ++ ")"
  | .constant k => s!"(i32 {signed k})"
  | .mul x y => "(mul " ++ text x ++ " " ++ text y ++ ")"
  | .add x y => "(add " ++ text x ++ " " ++ text y ++ ")"
  | .padded right n =>
    let base := "(mul " ++ gid ++ " (u32 2))"
    let j := if right then "(add " ++ base ++ " (u32 1))" else base
    "(select (lt " ++ j ++ " " ++ u32 n ++ ") (load x " ++ j ++ ") (i32 0))"

def emit (t : Step) : String :=
  let value := (lower t).text
  if !t.gpu then s!"host {t.groups} {t.offset} " ++ value else
    "(kernel stage (group 32 1 1)\n(input x i32)\n(output y i32)\n" ++
    "(requires (and (eq (group_count 1) (u32 1)) (eq (group_count 2) (u32 1))))\n" ++
    "(requires (le " ++ u32 t.count ++ " (length x)))\n" ++
    "(requires (le " ++ u32 t.guard ++ " (length y)))\n" ++
    "(if (lt " ++ gid ++ " " ++ u32 t.guard ++ ") (then\n" ++
    "(store y (add " ++ gid ++ " " ++ u32 t.offset ++ ") " ++ value ++ ")\n))\n)"

def validate (g : Graph) (s : Source) (ts : List Step) (code : List String) : Bool :=
  g.matchesSource s && check s ts && decide (code = ts.map emit)

-- Execute the lowered formula at each active lane instead of using applyOp.
-- launch_sound supplies the unique writer for each position in this prefix.
def executeLaneGrid (t : Step) (xs : Vec) : Vec :=
  List.ofFn (fun i : Fin t.guard => Formula.eval xs i.val (lower t))

theorem grid_sound (t : Step) (xs : Vec) (h : t.Valid xs.length slot ver gpu) :
    executeLaneGrid t xs = applyOp t.op xs := by
  have length : t.guard = extent t.op xs.length := h.2.2.2.2.2.2.2.2.1
  apply List.ext_getElem
  · simp [executeLaneGrid, length, length_op]
  · intro i _ hi
    simp only [executeLaneGrid, List.getElem_ofFn]
    rw [lower_sound t xs h i hi]
    simp [readZero, hi]

def executeCode (success : Nat → Bool) : List Step → Pending → Nat → Option Vec
  | [], mem, slot => mem slot
  | t :: ts, mem, _ =>
    let value := if success t.version then (mem t.src).map (executeLaneGrid t) else none
    executeCode success ts (fun i => if i = t.dst then value else mem i) t.dst

theorem code_refines (success : Nat → Bool) (ts : List Step) (mem : Pending)
    (h : Ordered ts n slot ver gpu)
    (len : ∀ xs, mem slot = some xs → xs.length = n) :
    executeCode success ts mem slot = dispatch success ts mem slot := by
  induction h generalizing mem with
  | done => rfl
  | @next ts ver t n slot gpu valid _ ih =>
    have src := valid.1
    have equal : (mem t.src).map (executeLaneGrid t) = (mem t.src).map (applyOp t.op) := by
      rw [src]
      cases e : mem slot with
      | none => rfl
      | some xs =>
        have ht : t.Valid xs.length slot ver gpu := by rwa [len xs e]
        simp only [Option.map_some, grid_sound _ _ ht]
    rw [executeCode, dispatch, equal]
    apply ih
    intro ys eq
    simp only [if_true, src] at eq
    cases e : mem slot with
    | none => simp [e] at eq
    | some xs =>
      have guardEq : t.guard = extent t.op n := valid.2.2.2.2.2.2.2.2.1
      have out : applyOp t.op xs = ys := by
        cases ok : success t.version <;> simp_all
      rw [← out, length_op, len xs e, guardEq]

-- For arbitrary previous slot contents, accepted code agrees with the
-- source graph. On a failed producer no output can be observed.
theorem translation_sound (g : Graph) (s : Source) (ts : List Step) (code : List String)
    (mem : Pending) (xs : Vec) (success : Nat → Bool)
    (input : mem 0 = some xs) (len : xs.length = g.n)
    (h : validate g s ts code = true) :
    code = ts.map emit ∧
    executeCode success ts mem 0 =
      (if ts.all (fun t => success t.version) then g.run xs else none) := by
  simp only [validate, Bool.and_eq_true, decide_eq_true_eq] at h
  have hn := h.1.1
  simp only [Graph.matchesSource, Bool.and_eq_true, decide_eq_true_eq] at hn
  refine ⟨h.2, ?_⟩
  have size : ∀ ys, mem 0 = some ys → ys.length = s.n := by
    intro ys eq
    rw [input, Option.some.injEq] at eq
    rw [← eq, len, hn.1.1]
  have plan := h.1.2
  simp only [check, Bool.and_eq_true] at plan
  rw [code_refines success ts mem (ordered ts plan.2) size,
      checked_dispatch s ts mem xs success input (len.trans hn.1.1) h.1.2,
      graph_sound g s xs h.1.1]

end Scone
