import Scone.Semantics

/- The source language: what is written between [%verified and its bracket, the rules for
its names, and the value of a program without gradients. Forward.lean has the graph of a
program, and Meaning.lean says what a program means and checks that a graph has this
meaning. Neither the PPX nor the builder of graphs is trusted. -/
namespace Scone

-- An operation on one tensor as it is written. Axes may count from the end, and
-- one extent of a new shape may be -1.
inductive Form where
  | sum (axis : Option Int) (keep : Bool) -- a kept axis has one element
  | transpose (axes : Option (List Int))  -- without axes, all of them are reversed
  | reshape (shape : List Int)
  | broadcast (shape : List Int)
  | cast (to : Precision)                 -- to_f32 and to_f16
  deriving DecidableEq

-- An operation on two tensors as it is written. The text does not say which type a matrix
-- product has.
inductive BinaryForm where
  | each (op : Arith)
  | matmul
  deriving DecidableEq

inductive Term where
  | var (x : String)
  | number (t : Element) (bits : Word)  -- a literal
  | binary (form : BinaryForm) (a b : Term)
  | unary (form : Form) (a : Term)
  | bind (bindings : List (String × Term)) (body : Term)  -- let x = a and y = b in body
  | define (f : String) (params : List String) (body rest : Term)  -- let f x y = body in rest
  | call (f : String) (args : List Term)
  | grad (loss : Term) (xs : List String) -- the derivatives of a scalar for the elements of each x
  | tuple (ts : List Term)              -- a, b
  | split (ys : List String) (a body : Term) -- let y, z = a in body

structure Program where
  params : List String
  body : Term

/-! ## The rules -/

def natural (n : Int) : Option Nat := if 0 ≤ n then some n.toNat else none

def axisOf (s : Shape) (a : Int) : Option Nat := natural (if a < 0 then a + s.length else a)

-- The operations that are meant for an operand of shape s and type p, one after another.
-- The sum along the only axis of a vector is the sum of all its elements. A conversion to the
-- type that the operand has already is no operation.
def Form.resolve (e : Element) (p : Precision) (s : Shape) : Form → Option (List Unary)
  | .sum none keep => some (.sum :: if keep then [.reshape (s.map fun _ => 1)] else [])
  | .sum (some a) keep => do
    let axis ← axisOf s a
    some ((if s.length = 1 ∧ axis = 0 then .sum else .sumAxis axis) ::
      if keep then [.reshape (s.set axis 1)] else [])
  | .transpose none => some [.transpose (List.range s.length).reverse]
  | .transpose (some axes) => (axes.mapM (axisOf s)).map fun axes => [.transpose axes]
  | .reshape shape =>
    match shape.mapM natural with
    | some t => some [.reshape t]
    | none =>
      let known := size ((shape.filter (· != -1)).map Int.toNat)
      if shape.count (-1) = 1 ∧ known > 0 ∧ size s % known = 0 then
        (shape.mapM fun n => if n = -1 then some (size s / known) else natural n).map
          fun t => [.reshape t]
      else none
  | .broadcast shape => (shape.mapM natural).map fun t => [.broadcast t]
  | .cast to => if e = .f32 then some (if p = to then [] else [.cast to]) else none

-- A matrix product has the type of its left operand, and no value if the right one has another.
def BinaryForm.resolve (p : Precision) : BinaryForm → Binary
  | .each op => .each op
  | .matmul => .matmul p

inductive Meaning (α : Type) where
  | value (a : α)
  | function (params : List String) (body : Term)

-- The names in scope, the innermost first. The names behind a function are
-- those that were in scope at its definition.
abbrev Scope (α : Type) := List (String × Meaning α)

def find (x : String) : Scope α → Option (Meaning α × Scope α)
  | [] => none
  | (y, e) :: rest => if x = y then some (e, rest) else find x rest

-- Names that are bound together differ. The name _ cannot be used.
def distinct (names : List String) : Bool := decide (names.filter (· != "_")).Nodup

def valueOf [Alternative m] (env : Scope α) (x : String) : m α :=
  match find x env with
  | some (.value a, _) => pure a
  | _ => failure

def values (names : List String) (vs : List α) : Scope α :=
  (names.zip vs).map fun (x, v) => (x, .value v)

-- A term has a list of values. This is one value, unless the term is a tuple, the
-- gradients for several inputs, or ends in one of them. An operand has one value.
def single [Monad m] [Alternative m] (x : m (List α)) : m α := do
  match ← x with
  | [a] => pure a
  | _ => failure

-- What the operations of the language do. Over data they compute values. In Forward.lean
-- the same rules add nodes to a graph, which is the state of m.
structure Domain (m : Type → Type) (α : Type) where
  constant : Element → Word → m α
  binary : BinaryForm → α → α → m α
  unary : Form → α → m α
  gradient : α → List α → m (List α)    -- of the first value, for the elements of each other one

-- A program has no recursion. The number bounds the depth of the evaluation,
-- and a program has the same value for all numbers that suffice. Operands and values
-- that are bound together are computed in the order of the text.
def Term.eval [Monad m] [Alternative m] (D : Domain m α) : Nat → Scope α → Term → m (List α)
  | 0, _, _ => failure
  | n+1, env, t =>
    match t with
    | .var x => do return [← valueOf env x]
    | .number t k => do return [← D.constant t k]
    | .binary f a b => do
      let x ← single (eval D n env a)
      let y ← single (eval D n env b)
      return [← D.binary f x y]
    | .unary f a => do
      let x ← single (eval D n env a)
      return [← D.unary f x]
    | .bind bs body =>
      if distinct (bs.map Prod.fst) then do
        let vs ← bs.mapM fun b => single (eval D n env b.2)
        eval D n (values (bs.map Prod.fst) vs ++ env) body
      else failure
    | .split ys a body => do
      let vs ← eval D n env a
      if ys.length = vs.length ∧ distinct ys then eval D n (values ys vs ++ env) body else failure
    | .tuple ts => ts.mapM fun t => single (eval D n env t)
    | .define f params body rest => eval D n ((f, .function params body) :: env) rest
    | .call f args =>
      match find f env with
      | some (.function params body, scope) =>
        if params.length = args.length ∧ distinct params then do
          let vs ← args.mapM fun a => single (eval D n env a)
          eval D n (values params vs ++ scope) body
        else failure
      | _ => failure
    | .grad loss xs => do
      let a ← single (eval D n env loss)
      D.gradient a (← xs.mapM (valueOf env))

-- A tensor with its type.
abbrev Typed (α : Type) := Precision × Datum α

def Typed.unary [Arithmetic α] (x : Typed α) (op : Unary) : Option (Typed α) := do
  return (← op.precision (Element.of α) x.1, ← x.2.unary op)

def Typed.binary [Arithmetic α] (x y : Typed α) (op : Binary) : Option (Typed α) := do
  return (← op.precision x.1 y.1, ← x.2.binary op y.2)

-- A literal has the type of the inputs. Nothing is converted unless the text says so. A value
-- does not tell how it was computed, so it has no gradient.
def data [Arithmetic α] : Domain Option (Typed α) where
  constant t k := if t = Element.of α then some (.full, scalar (Arithmetic.word k)) else none
  binary f x y := x.binary y (f.resolve x.1)
  unary f x := do (← f.resolve (Element.of α) x.1 x.2.shape).foldlM Typed.unary x
  gradient _ _ := none

def Program.eval [Arithmetic α] (p : Program) (depth : Nat) (args : List (Datum α)) : Option (List (Datum α)) :=
  if p.params.length = args.length ∧ distinct p.params then
    (p.body.eval data depth (values p.params (args.map (.full, ·)))).map (·.map Prod.snd)
  else none

/-! ## Two evaluations of the same text -/

inductive Related (R : α → β → Prop) : Scope α → Scope β → Prop where
  | nil : Related R [] []
  | value (x : String) : R a b → Related R env env' →
    Related R ((x, .value a) :: env) ((x, .value b) :: env')
  | function (f : String) (params : List String) (body : Term) : Related R env env' →
    Related R ((f, .function params body) :: env) ((f, .function params body) :: env')

theorem related_values {R : α → β → Prop} (names : List String) (h : All R as bs)
    (e : Related R env env') :
    Related R (values names as ++ env) (values names bs ++ env') := by
  induction h generalizing names with
  | nil => simpa [values] using e
  | cons r _ ih =>
    cases names with
    | nil => simpa [values] using e
    | cons x names => exact .value x r (ih names)

end Scone
