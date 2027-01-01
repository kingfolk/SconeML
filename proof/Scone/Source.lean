import Scone.Semantics

/- The source language: what is written between [%verified and its bracket. This
file says what such a program means, and checks that a graph has this meaning.
Neither the PPX nor the builder of graphs is trusted. -/
namespace Scone

-- An operation on one tensor as it is written. Axes may count from the end, and
-- one extent of a new shape may be -1.
inductive Form where
  | sum (axis : Option Int) (keep : Bool) -- a kept axis has one element
  | transpose (axes : Option (List Int))  -- without axes, all of them are reversed
  | reshape (shape : List Int)
  | broadcast (shape : List Int)
  deriving DecidableEq

inductive Term where
  | var (x : String)
  | number (t : Element) (bits : Word)  -- a literal
  | binary (op : Binary) (a b : Term)
  | unary (form : Form) (a : Term)
  | bind (bindings : List (String × Term)) (body : Term)  -- let x = a and y = b in body
  | define (f : String) (params : List String) (body rest : Term)  -- let f x y = body in rest
  | call (f : String) (args : List Term)
  | grad (loss : Term) (x : String)     -- the derivatives of a scalar for each element of x

structure Program where
  params : List String
  body : Term

/-! ## The meaning -/

def natural (n : Int) : Option Nat := if 0 ≤ n then some n.toNat else none

def axisOf (s : Shape) (a : Int) : Option Nat := natural (if a < 0 then a + s.length else a)

-- The operations that are meant for an operand of shape s, one after another.
-- The sum along the only axis of a vector is the sum of all its elements.
def Form.resolve (s : Shape) : Form → Option (List Unary)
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

def values (names : List String) (vs : List α) : Scope α :=
  (names.zip vs).map fun (x, v) => (x, .value v)

-- What the operations of the language do. Programs have one meaning over data. Other
-- domains follow the same rules over the nodes of a graph: the checker finds them in a
-- finished one, and Forward.lean adds them to a new one, which is the state of m.
structure Domain (m : Type → Type) (α : Type) where
  constant : Element → Word → m α
  binary : Binary → α → α → m α
  unary : Form → α → m α
  gradient : α → α → m α                -- of the first value, for the elements of the second

-- A program has no recursion. The number bounds the depth of the evaluation,
-- and a program has the same value for all numbers that suffice. Operands and values
-- that are bound together are computed in the order of the text.
def Term.eval [Monad m] [Alternative m] (D : Domain m α) : Nat → Scope α → Term → m α
  | 0, _, _ => failure
  | n+1, env, t =>
    match t with
    | .var x =>
      match find x env with
      | some (.value a, _) => pure a
      | _ => failure
    | .number t k => D.constant t k
    | .binary op a b => do
      let x ← eval D n env a
      let y ← eval D n env b
      D.binary op x y
    | .unary f a => do D.unary f (← eval D n env a)
    | .bind bs body =>
      if distinct (bs.map Prod.fst) then do
        let vs ← bs.mapM fun b => eval D n env b.2
        eval D n (values (bs.map Prod.fst) vs ++ env) body
      else failure
    | .define f params body rest => eval D n ((f, .function params body) :: env) rest
    | .call f args =>
      match find f env with
      | some (.function params body, scope) =>
        if params.length = args.length ∧ distinct params then do
          let vs ← args.mapM (eval D n env)
          eval D n (values params vs ++ scope) body
        else failure
      | _ => failure
    | .grad loss x => do
      let y ← eval D n env loss
      match find x env with
      | some (.value w, _) => D.gradient y w
      | _ => failure

-- A literal has the type of the tensors. A value does not tell how it was computed, so it
-- has no gradient.
def data [Arithmetic α] : Domain Option (Datum α) where
  constant t k := if t = Element.of α then some (scalar (Arithmetic.word k)) else none
  binary op x y := x.binary op y
  unary f x := do (← f.resolve x.shape).foldlM (fun x op => x.unary op) x
  gradient _ _ := none

def Program.eval [Arithmetic α] (p : Program) (depth : Nat) (args : List (Datum α)) : Option (Datum α) :=
  if p.params.length = args.length ∧ distinct p.params then
    p.body.eval data depth (values p.params args)
  else none

def Program.Means [Arithmetic α] (p : Program) (args : List (Datum α)) (d : Datum α) : Prop :=
  ∃ depth, p.eval depth args = some d

private theorem mapM_mono {f g : α → Option β} (h : ∀ x y, f x = some y → g x = some y)
    (xs : List α) (ys : List β) (e : xs.mapM f = some ys) : xs.mapM g = some ys := by
  induction xs generalizing ys with
  | nil => exact e
  | cons x xs ih =>
    simp only [List.mapM_cons, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def,
      Option.some.injEq] at e ⊢
    obtain ⟨y, hy, zs, hz, rfl⟩ := e
    exact ⟨y, h x y hy, zs, ih zs hz, rfl⟩

theorem eval_mono (D : Domain Option α) (n : Nat) (env : Scope α) (t : Term) (a : α)
    (h : t.eval D n env = some a) : t.eval D (n+1) env = some a := by
  induction n generalizing env t a with
  | zero => simp [Term.eval] at h
  | succ n ih =>
    cases t with
    | var x => exact h
    | number t k => exact h
    | binary op x y =>
      simp only [Term.eval, Option.bind_eq_bind, Option.bind_eq_some_iff] at h ⊢
      obtain ⟨u, hu, v, hv, h⟩ := h
      exact ⟨u, ih _ _ _ hu, v, ih _ _ _ hv, h⟩
    | unary f x =>
      simp only [Term.eval, Option.bind_eq_bind, Option.bind_eq_some_iff] at h ⊢
      obtain ⟨u, hu, h⟩ := h
      exact ⟨u, ih _ _ _ hu, h⟩
    | bind bs body =>
      simp only [Term.eval] at h ⊢
      split at h
      · rename_i differ
        rw [if_pos differ]
        simp only [Option.bind_eq_bind, Option.bind_eq_some_iff] at h ⊢
        obtain ⟨vs, hv, h⟩ := h
        exact ⟨vs, mapM_mono (fun b y => ih env b.2 y) _ _ hv, ih _ _ _ h⟩
      · contradiction
    | define f params body rest => exact ih _ _ _ (by simpa only [Term.eval] using h)
    | call f args =>
      simp only [Term.eval] at h ⊢
      split at h
      · rename_i params body scope found
        split at h
        · rename_i same
          rw [if_pos same]
          simp only [Option.bind_eq_bind, Option.bind_eq_some_iff] at h ⊢
          obtain ⟨vs, hv, h⟩ := h
          exact ⟨vs, mapM_mono (fun b y => ih env b y) _ _ hv, ih _ _ _ h⟩
        · contradiction
      · contradiction
    | grad loss x =>
      simp only [Term.eval, Option.bind_eq_bind, Option.bind_eq_some_iff] at h ⊢
      obtain ⟨y, hy, h⟩ := h
      exact ⟨y, ih _ _ _ hy, h⟩

theorem Program.eval_mono [Arithmetic α] (p : Program) (m n : Nat) (le : m ≤ n) (args : List (Datum α)) (d : Datum α)
    (h : p.eval m args = some d) : p.eval n args = some d := by
  induction le with
  | refl => exact h
  | step _ ih =>
    unfold Program.eval at ih ⊢
    split at ih
    · rename_i same
      rw [if_pos same]
      exact Scone.eval_mono data _ _ _ _ ih
    · contradiction

theorem Program.means_unique [Arithmetic α] (p : Program) (args : List (Datum α)) (d e : Datum α)
    (hd : p.Means args d) (he : p.Means args e) : d = e := by
  obtain ⟨m, hm⟩ := hd
  obtain ⟨n, hn⟩ := he
  have a := p.eval_mono m (max m n) (Nat.le_max_left _ _) args d hm
  have b := p.eval_mono n (max m n) (Nat.le_max_right _ _) args e hn
  exact Option.some.inj (a.symm.trans b)

/-! ## Programs and graphs -/

-- If the operations of two domains keep a relation, so does every program.
structure Domain.Refines (D : Domain Option α) (E : Domain Option β) (R : α → β → Prop) : Prop where
  constant : ∀ t k a, D.constant t k = some a → ∃ b, E.constant t k = some b ∧ R a b
  binary : ∀ op a a' b b', R a b → R a' b' → ∀ c, D.binary op a a' = some c →
    ∃ d, E.binary op b b' = some d ∧ R c d
  unary : ∀ f a b, R a b → ∀ c, D.unary f a = some c → ∃ d, E.unary f b = some d ∧ R c d
  gradient : ∀ a a' b b', R a b → R a' b' → ∀ c, D.gradient a a' = some c →
    ∃ d, E.gradient b b' = some d ∧ R c d

inductive Related (R : α → β → Prop) : Scope α → Scope β → Prop where
  | nil : Related R [] []
  | value (x : String) : R a b → Related R env env' →
    Related R ((x, .value a) :: env) ((x, .value b) :: env')
  | function (f : String) (params : List String) (body : Term) : Related R env env' →
    Related R ((f, .function params body) :: env) ((f, .function params body) :: env')

inductive All (R : α → β → Prop) : List α → List β → Prop where
  | nil : All R [] []
  | cons : R a b → All R as bs → All R (a :: as) (b :: bs)

theorem All.length {R : α → β → Prop} (h : All R as bs) : as.length = bs.length := by
  induction h <;> simp_all

private theorem find_value {R : α → β → Prop} {env : Scope α} {env' : Scope β}
    (h : Related R env env') (x : String) (a : α) (rest : Scope α)
    (found : find x env = some (.value a, rest)) :
    ∃ b rest', find x env' = some (.value b, rest') ∧ R a b := by
  induction h with
  | nil => simp [find] at found
  | value y r _ ih =>
    rw [find] at found ⊢
    split at found
    · simp only [Option.some.injEq, Prod.mk.injEq, Meaning.value.injEq] at found
      obtain ⟨rfl, rfl⟩ := found
      rename_i same
      exact ⟨_, _, if_pos same, r⟩
    · rename_i other
      rw [if_neg other]
      exact ih found
  | function y _ _ _ ih =>
    rw [find] at found ⊢
    split at found
    · simp at found
    · rename_i other
      rw [if_neg other]
      exact ih found

private theorem find_function {R : α → β → Prop} {env : Scope α} {env' : Scope β}
    (h : Related R env env') (f : String) (params : List String) (body : Term) (rest : Scope α)
    (found : find f env = some (.function params body, rest)) :
    ∃ rest', find f env' = some (.function params body, rest') ∧ Related R rest rest' := by
  induction h with
  | nil => simp [find] at found
  | value y _ _ ih =>
    rw [find] at found ⊢
    split at found
    · simp at found
    · rename_i other
      rw [if_neg other]
      exact ih found
  | function y _ _ r ih =>
    rw [find] at found ⊢
    split at found
    · simp only [Option.some.injEq, Prod.mk.injEq, Meaning.function.injEq] at found
      obtain ⟨⟨rfl, rfl⟩, rfl⟩ := found
      rename_i same
      exact ⟨_, if_pos same, r⟩
    · rename_i other
      rw [if_neg other]
      exact ih found

theorem related_values {R : α → β → Prop} (names : List String) (h : All R as bs)
    (e : Related R env env') :
    Related R (values names as ++ env) (values names bs ++ env') := by
  induction h generalizing names with
  | nil => simpa [values] using e
  | cons r _ ih =>
    cases names with
    | nil => simpa [values] using e
    | cons x names => exact .value x r (ih names)

private theorem mapM_all {R : α → β → Prop} {f : γ → Option α} {g : γ → Option β}
    (h : ∀ x a, f x = some a → ∃ b, g x = some b ∧ R a b) (xs : List γ) (as : List α)
    (e : xs.mapM f = some as) : ∃ bs, xs.mapM g = some bs ∧ All R as bs := by
  induction xs generalizing as with
  | nil =>
    simp only [List.mapM_nil, Option.pure_def, Option.some.injEq] at e
    subst e
    exact ⟨[], rfl, .nil⟩
  | cons x xs ih =>
    simp only [List.mapM_cons, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def,
      Option.some.injEq] at e ⊢
    obtain ⟨a, ha, as, hs, rfl⟩ := e
    obtain ⟨b, hb, r⟩ := h x a ha
    obtain ⟨bs, hbs, rs⟩ := ih as hs
    exact ⟨_, ⟨b, hb, bs, hbs, rfl⟩, .cons r rs⟩

theorem eval_refines {D : Domain Option α} {E : Domain Option β} {R : α → β → Prop} (ref : D.Refines E R)
    (n : Nat) (env : Scope α) (env' : Scope β) (rel : Related R env env') (t : Term) (a : α)
    (h : t.eval D n env = some a) : ∃ b, t.eval E n env' = some b ∧ R a b := by
  induction n generalizing env env' t a with
  | zero => simp [Term.eval] at h
  | succ n ih =>
    cases t with
    | var x =>
      simp only [Term.eval] at h ⊢
      split at h
      · rename_i v rest found
        obtain ⟨b, rest', found', r⟩ := find_value rel x v rest found
        obtain rfl := Option.some.inj h
        exact ⟨b, by rw [found']; rfl, r⟩
      · contradiction
    | number t k => exact ref.constant t k a (by simpa only [Term.eval] using h)
    | binary op x y =>
      simp only [Term.eval, Option.bind_eq_bind, Option.bind_eq_some_iff] at h ⊢
      obtain ⟨u, hu, v, hv, h⟩ := h
      obtain ⟨u', hu', ru⟩ := ih _ _ rel _ _ hu
      obtain ⟨v', hv', rv⟩ := ih _ _ rel _ _ hv
      obtain ⟨c, hc, rc⟩ := ref.binary op u v u' v' ru rv a h
      exact ⟨c, ⟨u', hu', v', hv', hc⟩, rc⟩
    | unary f x =>
      simp only [Term.eval, Option.bind_eq_bind, Option.bind_eq_some_iff] at h ⊢
      obtain ⟨u, hu, h⟩ := h
      obtain ⟨u', hu', ru⟩ := ih _ _ rel _ _ hu
      obtain ⟨c, hc, rc⟩ := ref.unary f u u' ru a h
      exact ⟨c, ⟨u', hu', hc⟩, rc⟩
    | bind bs body =>
      simp only [Term.eval] at h ⊢
      split at h
      · rename_i differ
        rw [if_pos differ]
        simp only [Option.bind_eq_bind, Option.bind_eq_some_iff] at h ⊢
        obtain ⟨vs, hv, h⟩ := h
        obtain ⟨vs', hv', rs⟩ := mapM_all (fun b y => ih env env' rel b.2 y) _ _ hv
        obtain ⟨b, hb, r⟩ := ih _ _ (related_values _ rs rel) _ _ h
        exact ⟨b, ⟨vs', hv', hb⟩, r⟩
      · contradiction
    | define f params body rest =>
      simp only [Term.eval] at h ⊢
      exact ih _ _ (.function f params body rel) _ _ h
    | call f args =>
      simp only [Term.eval] at h ⊢
      split at h
      · rename_i params body scope found
        obtain ⟨scope', found', inner⟩ := find_function rel f params body scope found
        split at h
        · rename_i same
          simp only [Option.bind_eq_bind, Option.bind_eq_some_iff] at h
          obtain ⟨vs, hv, h⟩ := h
          obtain ⟨vs', hv', rs⟩ := mapM_all (fun b y => ih env env' rel b y) _ _ hv
          obtain ⟨b, hb, r⟩ := ih _ _ (related_values _ rs inner) _ _ h
          refine ⟨b, ?_, r⟩
          rw [found']
          simp only [if_pos same, Option.bind_eq_bind, hv', Option.bind_some, hb]
        · contradiction
      · contradiction
    | grad loss x =>
      simp only [Term.eval, Option.bind_eq_bind, Option.bind_eq_some_iff] at h ⊢
      obtain ⟨y, hy, h⟩ := h
      obtain ⟨y', hy', ry⟩ := ih _ _ rel _ _ hy
      split at h
      · rename_i w rest found
        obtain ⟨w', rest', found', rw_⟩ := find_value rel x w rest found
        obtain ⟨c, hc, rc⟩ := ref.gradient y w y' w' ry rw_ a h
        exact ⟨c, ⟨y', hy', by rw [found']; exact hc⟩, rc⟩
      · contradiction

/-! ## The check of a graph -/

def Node.rename (f : Nat → Nat) : Node → Node
  | .binary op a b => .binary op (f a) (f b)
  | .unary op a => .unary op (f a)
  | n => n

-- The first node that is written like node i. A program that computes a value
-- twice has two such nodes, and one value.
def first (names : List Node) (i : Nat) : Nat :=
  match names[i]? with
  | some n => (names.findIdx? (· == n)).getD i
  | none => i

-- Each node with the first nodes for its operands.
def Graph.names (g : Graph) : List Node :=
  scan (fun env n => n.rename (first env)) [] g.nodes

def nodes (e : Element) (names : List Node) (shapes : List (Option Shape)) : Domain Option Nat where
  constant t k := if t = e then names.findIdx? (· == .constant k) else none
  binary op a b := names.findIdx? (· == .binary op a b)
  unary f a := do
    let ops ← f.resolve (← shapes[a]?.join)
    ops.foldlM (fun a op => names.findIdx? (· == .unary op a)) a
  gradient _ _ := none

-- Far more than a program of 256 nodes needs.
def depth : Nat := 4096

def checkSource (g : Graph) (p : Program) : Bool :=
  let names := g.names
  let inputs := (List.range g.inputs.length).mapM fun i => names.findIdx? (· == .input i)
  g.ordered && g.shapes.all Option.isSome &&
    decide (names = g.nodes.map (Node.rename (first names))) &&
    decide (p.params.length = g.inputs.length) && distinct p.params &&
    match inputs with
    | some ids => p.body.eval (nodes g.element names g.shapes) depth (values p.params ids) ==
        some (first names g.root)
    | none => false

private theorem rename_value [Arithmetic α] (args : List (Datum α)) (env : List (Option (Datum α))) (f : Nat → Nat)
    (n : Node) (same : ∀ a ∈ n.operands, env[f a]?.join = env[a]?.join) :
    (n.rename f).value args env = n.value args env := by
  cases n with
  | binary op a b =>
    simp only [Node.rename, Node.value, same a (by simp [Node.operands]),
      same b (by simp [Node.operands])]
  | unary op a => simp only [Node.rename, Node.value, same a (by simp [Node.operands])]
  | _ => rfl

private theorem ordered_operands (i : Nat) (ns : List Node) (h : orderedFrom i ns = true)
    (r : Nat) (n : Node) (at_ : ns[r]? = some n) : ∀ a ∈ n.operands, a < i + r := by
  induction ns generalizing i r with
  | nil => simp at at_
  | cons m ns ih =>
    simp only [orderedFrom, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at h
    cases r with
    | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq] at at_
      subst at_
      simpa using h.1
    | succ r =>
      intro a ha
      have := ih (i+1) h.2 r (by simpa using at_) a ha
      omega

private theorem findIdx_eq (names : List Node) (n : Node) (r : Nat)
    (h : names.findIdx? (· == n) = some r) : names[r]? = some n ∧
      ∀ k, names[k]? = some n → r ≤ k := by
  obtain ⟨hr, eq, before⟩ := List.findIdx?_eq_some_iff_getElem.mp h
  refine ⟨by rw [List.getElem?_eq_getElem hr]; simpa using eq, fun k hk => ?_⟩
  apply Nat.le_of_not_lt
  intro lt
  obtain ⟨_, at_⟩ := List.getElem?_eq_some_iff.mp hk
  exact before k lt (by simp [at_])

-- Nodes with the same name have the same value.
private theorem first_value [Arithmetic α] (g : Graph) (args : List (Datum α)) (names : List Node)
    (ordered : g.ordered = true) (named : names = g.nodes.map (Node.rename (first names)))
    (i : Nat) : (g.values args)[first names i]?.join = (g.values args)[i]?.join := by
  induction i using Nat.strongRecOn with
  | ind i ih =>
    unfold first
    split
    · rename_i n at_
      cases found : names.findIdx? (· == n) with
      | none => rfl
      | some r =>
        obtain ⟨atr, least⟩ := findIdx_eq names n r found
        have le := least i at_
        have step : ∀ k ≤ i, names[k]? = some n →
            (g.values args)[k]?.join = n.value args (g.values args) := by
          intro k hk eq
          rw [named, List.getElem?_map] at eq
          simp only [Option.map_eq_some_iff] at eq
          obtain ⟨m, hm, rfl⟩ := eq
          rw [g.value_step args ordered m k hm, rename_value args _ (first names) m]
          intro a ha
          have := ordered_operands 0 g.nodes ordered k m hm a ha
          exact ih a (by omega)
        exact (step r le atr).trans (step i (Nat.le_refl i) at_).symm
    · rfl

private theorem named_value [Arithmetic α] (g : Graph) (args : List (Datum α)) (names : List Node)
    (ordered : g.ordered = true) (named : names = g.nodes.map (Node.rename (first names)))
    (n : Node) (r : Nat) (h : names.findIdx? (· == n) = some r) :
    (g.values args)[r]?.join = n.value args (g.values args) ∧ r < g.nodes.length := by
  obtain ⟨atr, _⟩ := findIdx_eq names n r h
  rw [named, List.getElem?_map] at atr
  simp only [Option.map_eq_some_iff] at atr
  obtain ⟨m, hm, rfl⟩ := atr
  refine ⟨?_, (List.getElem?_eq_some_iff.mp hm).1⟩
  rw [g.value_step args ordered m r hm, rename_value args _ (first names) m]
  exact fun a _ => first_value g args names ordered named a

private theorem range_get (xs : List α) :
    (List.range xs.length).mapM (fun i => xs[i]?) = some xs := by
  suffices h : ∀ n ≤ xs.length, (List.range n).mapM (fun i => xs[i]?) = some (xs.take n) by
    simpa using h xs.length (Nat.le_refl _)
  intro n
  induction n with
  | zero => intro _; rfl
  | succ n ih =>
    intro le
    rw [List.range_succ, List.mapM_append, ih (by omega)]
    simp [List.getElem?_eq_getElem (show n < xs.length by omega)]

-- Every accepted program has a value, and the graph has the same one.
theorem source_sound [Arithmetic α] (g : Graph) (p : Program) (h : checkSource g p = true)
    (args : List (Datum α)) (accepts : g.Accepts args) :
    ∃ d, p.Means args d ∧ g.eval args = some d := by
  simp only [checkSource, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at h
  obtain ⟨⟨⟨⟨⟨ordered, shaped⟩, named⟩, count⟩, differ⟩, h⟩ := h
  generalize g.names = names at named h
  have defined : ∀ r < g.nodes.length, ∃ d, (g.values args)[r]?.join = some d := by
    intro r hr
    have length : r < g.shapes.length := by simpa [Graph.shapes, scan_length] using hr
    have some_ := shaped _ (List.getElem_mem length)
    have shape := g.shapes_sound args accepts r
    rw [List.getElem?_eq_getElem length, Option.join_some] at shape
    rw [shape] at some_
    simpa [Option.isSome_iff_exists] using some_
  have at_ : ∀ n r, names.findIdx? (· == n) = some r →
      ∃ d, n.value args (g.values args) = some d ∧ (g.values args)[r]?.join = some d := by
    intro n r found
    obtain ⟨value, inside⟩ := named_value g args names ordered named n r found
    obtain ⟨d, hd⟩ := defined r inside
    exact ⟨d, value ▸ hd, hd⟩
  have ref : (nodes g.element names g.shapes).Refines data (fun r d => (g.values args)[r]?.join = some d) := by
    refine ⟨fun t k r found => ?_, fun op a b x y hx hy r found => ?_, fun f a x hx r found => ?_,
      fun _ _ _ _ _ _ _ found => nomatch found⟩
    · simp only [nodes] at found
      split at found
      · rename_i same
        obtain ⟨d, value, hd⟩ := at_ _ r found
        exact ⟨d, by simpa only [data, same, accepts.2, if_true] using value, hd⟩
      · contradiction
    · obtain ⟨d, value, hd⟩ := at_ _ r found
      simp only [Node.value, hx, hy] at value
      exact ⟨d, value, hd⟩
    · simp only [nodes, g.shapes_sound args accepts, hx, Option.map_some, Option.bind_eq_bind,
        Option.bind_some, Option.bind_eq_some_iff] at found
      obtain ⟨ops, resolved, found⟩ := found
      have steps : ∃ d, ops.foldlM (fun x op => x.unary op) x = some d ∧
          (g.values args)[r]?.join = some d := by
        clear resolved
        induction ops generalizing a x with
        | nil =>
          simp only [List.foldlM_nil, Option.pure_def, Option.some.injEq] at found
          exact ⟨x, rfl, found ▸ hx⟩
        | cons op ops ih =>
          simp only [List.foldlM_cons, Option.bind_eq_bind, Option.bind_eq_some_iff] at found
          obtain ⟨b, first, found⟩ := found
          obtain ⟨y, value, hy⟩ := at_ _ b first
          simp only [Node.value, hx, Option.bind_some] at value
          obtain ⟨d, rest, hd⟩ := ih b y hy found
          exact ⟨d, by simp only [List.foldlM_cons, value, Option.bind_eq_bind, Option.bind_some,
            rest], hd⟩
      obtain ⟨d, value, hd⟩ := steps
      exact ⟨d, by simp only [data, resolved, Option.bind_eq_bind, Option.bind_some, value], hd⟩
  split at h
  · rename_i ids inputs
    have h := eq_of_beq h
    have inputs' : ∃ xs, (List.range g.inputs.length).mapM (fun i => args[i]?) = some xs ∧
        All (fun r d => (g.values args)[r]?.join = some d) ids xs :=
      mapM_all (fun i r found => at_ _ r found) _ _ inputs
    obtain ⟨xs, all, related⟩ := inputs'
    have length : args.length = g.inputs.length := by rw [← accepts.1]; simp
    rw [← length, range_get, Option.some.injEq] at all
    subst all
    obtain ⟨d, value, root⟩ := eval_refines ref depth _ _
      (by simpa using related_values p.params related .nil) p.body _ h
    rw [first_value g args names ordered named] at root
    exact ⟨d, ⟨depth, by rw [Program.eval, if_pos ⟨count.trans length.symm, differ⟩, value]⟩, root⟩
  · contradiction

end Scone
