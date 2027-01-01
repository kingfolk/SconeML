import Scone.Forward

/- What a program means, and the check that a graph has this meaning. -/
namespace Scone

/-! ## The meaning -/

variable {α : Type} [Arithmetic α]

-- A program means the values of its graph. These are the values of the text by the rules for
-- data, unless there is a gradient, which depends on the nodes: see `means_eval`.
def Program.Means (p : Program) (args : List (Datum α)) (ds : List (Datum α)) : Prop :=
  ∃ depth g, p.graph depth (Element.of α) (args.map Datum.shape) = some g ∧ g.eval args = some ds

theorem Program.means_eval (p : Program) (direct : p.body.direct = true) (args ds : List (Datum α)) :
    p.Means args ds ↔ ∃ depth, p.eval depth args = some ds := by
  simp only [Program.Means, ← p.graph_eval direct, Option.bind_eq_some_iff]

private theorem run_bind {f : β → Build γ} {x : Build β} {t : Tape} {r : γ × Tape} :
    (x >>= f) t = some r ↔ ∃ b u, x t = some (b, u) ∧ f b u = some r := by
  have run : (x >>= f) t = (x t).bind fun r => f r.1 r.2 := rfl
  rw [run, Option.bind_eq_some_iff]
  exact ⟨fun ⟨⟨b, u⟩, first, rest⟩ => ⟨b, u, first, rest⟩, fun ⟨b, u, first, rest⟩ => ⟨(b, u), first, rest⟩⟩

private theorem mapM_mono {f g : β → Build γ} (h : ∀ x t r, f x t = some r → g x t = some r)
    (xs : List β) (t : Tape) (r : List γ × Tape) (e : xs.mapM f t = some r) : xs.mapM g t = some r := by
  induction xs generalizing t r with
  | nil => exact e
  | cons x xs ih =>
    rw [List.mapM_cons, run_bind] at e ⊢
    obtain ⟨y, u, hy, e⟩ := e
    rw [run_bind] at e
    obtain ⟨ys, v, hys, e⟩ := e
    exact ⟨y, u, h x t _ hy, run_bind.mpr ⟨ys, v, ih u _ hys, e⟩⟩

private theorem single_mono {x y : Build (List β)} (h : ∀ t r, x t = some r → y t = some r) (t : Tape) (r : β × Tape)
    (e : single x t = some r) : single y t = some r := by
  unfold single at e ⊢
  rw [run_bind] at e ⊢
  obtain ⟨vs, u, first, rest⟩ := e
  exact ⟨vs, u, h _ _ first, rest⟩

private theorem eval_mono (D : Domain Build β) (n : Nat) (env : Scope β) (p : Term) (t : Tape) (r : List β × Tape)
    (h : p.eval D n env t = some r) : p.eval D (n+1) env t = some r := by
  induction n generalizing env p t r with
  | zero => contradiction
  | succ n ih =>
    have one {env : Scope β} {p : Term} := single_mono fun t r => ih env p t r
    cases p with
    | var x => exact h
    | number k bits => exact h
    | binary op a b =>
      unfold Term.eval at h ⊢
      dsimp only at h ⊢
      rw [run_bind] at h ⊢
      obtain ⟨x, u, hx, h⟩ := h
      rw [run_bind] at h
      obtain ⟨y, v, hy, h⟩ := h
      exact ⟨x, u, one _ _ hx, run_bind.mpr ⟨y, v, one _ _ hy, h⟩⟩
    | unary f a =>
      unfold Term.eval at h ⊢
      dsimp only at h ⊢
      rw [run_bind] at h ⊢
      obtain ⟨x, u, hx, h⟩ := h
      exact ⟨x, u, one _ _ hx, h⟩
    | bind bs body =>
      unfold Term.eval at h ⊢
      dsimp only at h ⊢
      split at h
      · rename_i differ
        rw [if_pos differ, run_bind]
        rw [run_bind] at h
        obtain ⟨vs, u, hv, h⟩ := h
        exact ⟨vs, u, mapM_mono (fun _ => one) _ _ _ hv, ih _ _ _ _ h⟩
      · contradiction
    | split ys a body =>
      unfold Term.eval at h ⊢
      dsimp only at h ⊢
      rw [run_bind] at h ⊢
      obtain ⟨vs, u, hv, h⟩ := h
      refine ⟨vs, u, ih _ _ _ _ hv, ?_⟩
      dsimp only at h ⊢
      split at h
      · rename_i fits
        rw [if_pos fits]
        exact ih _ _ _ _ h
      · contradiction
    | tuple ts => exact mapM_mono (fun _ => one) _ _ _ h
    | define f params body rest => exact ih _ _ _ _ h
    | call f args =>
      unfold Term.eval at h ⊢
      dsimp only at h ⊢
      generalize find f env = found at h ⊢
      match found, h with
      | some (.function params body, scope), h =>
        dsimp only at h ⊢
        split at h
        · rename_i same
          rw [if_pos same, run_bind]
          rw [run_bind] at h
          obtain ⟨vs, u, hv, h⟩ := h
          exact ⟨vs, u, mapM_mono (fun _ => one) _ _ _ hv, ih _ _ _ _ h⟩
        · contradiction
      | some (.value _, _), h => contradiction
      | none, h => contradiction
    | grad loss xs =>
      unfold Term.eval at h ⊢
      dsimp only at h ⊢
      rw [run_bind] at h ⊢
      obtain ⟨y, u, hy, h⟩ := h
      exact ⟨y, u, one _ _ hy, h⟩

-- A larger number gives the same graph.
theorem Program.graph_mono (p : Program) (m n : Nat) (le : m ≤ n) (e : Element) (inputs : List Shape) (g : Graph)
    (h : p.graph m e inputs = some g) : p.graph n e inputs = some g := by
  induction le with
  | refl => exact h
  | step _ ih =>
    simp only [Program.graph, Program.build, Option.map_eq_some_iff] at ih ⊢
    obtain ⟨r, built, rest⟩ := ih
    split at built
    · rename_i same
      exact ⟨r, by rw [if_pos same]; exact eval_mono _ _ _ _ _ _ built, rest⟩
    · contradiction

theorem Program.means_unique (p : Program) (args d e : List (Datum α))
    (hd : p.Means args d) (he : p.Means args e) : d = e := by
  obtain ⟨m, g, built, hd⟩ := hd
  obtain ⟨n, g', built', he⟩ := he
  have a := p.graph_mono m (max m n) (Nat.le_max_left _ _) _ _ _ built
  have b := p.graph_mono n (max m n) (Nat.le_max_right _ _) _ _ _ built'
  obtain rfl := Option.some.inj (a.symm.trans b)
  exact Option.some.inj (hd.symm.trans he)

/-! ## The check of a graph

The checker builds the graph of the program by the definition and looks for each of its
nodes in the given one. So the given graph can have a node once where the program has it
twice, or the other way round, and other nodes that the program does not use. But each
node of the program must be there, as it is written, and in particular each contribution
to a gradient and each of their sums. The results have to be the same nodes in the same
order, so two results of equal shape cannot be swapped. -/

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

-- The nodes of the program, one after the other, with the place of each of them. Places
-- after the last name stand for no node.
def places (names : List Node) : List Nat → List Node → Option (List Nat)
  | found, [] => some found
  | found, n :: ns => do
    -- Written before the search, so that it is computed once.
    let name := n.rename fun a => found.getD a names.length
    let i ← names.findIdx? (· == name)
    places names (found ++ [i]) ns

-- Far more than a program of 256 nodes needs.
def depth : Nat := 4096

-- Nodes that the program does not use must have a shape and a type too.
def checkSource (g : Graph) (p : Program) : Bool :=
  let names := g.names
  g.ordered && (g.shapes.all Option.isSome && g.precisions.all Option.isSome) && decide (names = g.nodes.map (Node.rename (first names))) &&
    match p.graph depth g.element g.inputs with
    | some q => q.roots.all (fun r => q.shapes[r]?.join.isSome) &&
        (places names [] q.nodes).any fun found =>
          q.roots.map (found[·]?) == g.roots.map fun r => some (first names r)
    | none => false

-- The value of a renamed node in another graph, if its operands have their values there.
private theorem rename_value (args : List (Datum α)) (env env' : List (Option (Datum α))) (f : Nat → Nat)
    (n : Node) (same : ∀ a ∈ n.operands, env[f a]?.join = env'[a]?.join) :
    (n.rename f).value args env = n.value args env' := by
  cases n with
  | binary op a b =>
    simp only [Node.rename, Node.value, same a (by simp [Node.operands]),
      same b (by simp [Node.operands])]
  | unary op a => simp only [Node.rename, Node.value, same a (by simp [Node.operands])]
  | _ => rfl

theorem ordered_operands (i : Nat) (ns : List Node) (h : orderedFrom i ns = true)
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
private theorem first_value (g : Graph) (args : List (Datum α)) (names : List Node)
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
          rw [g.value_step args ordered m k hm, rename_value args _ (g.values args) (first names) m]
          intro a ha
          have := ordered_operands 0 g.nodes ordered k m hm a ha
          exact ih a (by omega)
        exact (step r le atr).trans (step i (Nat.le_refl i) at_).symm
    · rfl

private theorem named_value (g : Graph) (args : List (Datum α)) (names : List Node)
    (ordered : g.ordered = true) (named : names = g.nodes.map (Node.rename (first names)))
    (n : Node) (r : Nat) (h : names.findIdx? (· == n) = some r) :
    (g.values args)[r]?.join = n.value args (g.values args) := by
  obtain ⟨atr, _⟩ := findIdx_eq names n r h
  rw [named, List.getElem?_map] at atr
  simp only [Option.map_eq_some_iff] at atr
  obtain ⟨m, hm, rfl⟩ := atr
  rw [g.value_step args ordered m r hm, rename_value args _ (g.values args) (first names) m]
  exact fun a _ => first_value g args names ordered named a

-- Each node of the program has its value at its place.
private theorem places_value (g : Graph) (args : List (Datum α)) (names : List Node)
    (ordered : g.ordered = true) (named : names = g.nodes.map (Node.rename (first names)))
    (ns : List Node) (found all : List Nat) (env : List (Option (Datum α)))
    (same : found.map (fun i => (g.values args)[i]?.join) = env) (h : places names found ns = some all) :
    all.map (fun i => (g.values args)[i]?.join) = scan (Node.value args) env ns := by
  induction ns generalizing found env with
  | nil =>
    obtain rfl := Option.some.inj h
    exact same
  | cons n ns ih =>
    simp only [places, Option.bind_eq_bind, Option.bind_eq_some_iff] at h
    obtain ⟨i, at_, h⟩ := h
    refine ih (found ++ [i]) _ ?_ h
    rw [List.map_append, same, List.map_singleton, named_value g args names ordered named _ i at_]
    refine congrArg (env ++ [·]) (rename_value args _ env _ n fun a _ => ?_)
    rw [← same, List.getElem?_map, List.getD_eq_getElem?_getD]
    cases found[a]? with
    | some j => rfl
    | none =>
      have length : (g.values args).length = names.length := by
        rw [named]; simp [Graph.values, scan_length]
      simp [List.getElem?_eq_none (Nat.le_of_eq length)]

private theorem mapM_same {f : β → Option δ} {g : γ → Option δ} {F : β → ε} {G : γ → ε}
    (same : ∀ a b, F a = G b → f a = g b) :
    ∀ (as : List β) (bs : List γ), as.map F = bs.map G → as.mapM f = bs.mapM g
  | [], [], _ => rfl
  | [], _ :: _, h => by simp at h
  | _ :: _, [], h => by simp at h
  | a :: as, b :: bs, h => by
    simp only [List.map_cons, List.cons.injEq] at h
    rw [List.mapM_cons, List.mapM_cons, same a b h.1, mapM_same same as bs h.2]

private theorem mapM_some {f : β → Option γ} (as : List β) (h : ∀ a ∈ as, (f a).isSome = true) :
    ∃ bs, as.mapM f = some bs := by
  induction as with
  | nil => exact ⟨[], rfl⟩
  | cons a as ih =>
    obtain ⟨b, hb⟩ := Option.isSome_iff_exists.mp (h a (by simp))
    obtain ⟨bs, hbs⟩ := ih fun a mem => h a (by simp [mem])
    exact ⟨b :: bs, by rw [List.mapM_cons, hb, hbs]; rfl⟩

-- Every accepted program has its values, and the graph has the same ones in the same order.
theorem source_sound (g : Graph) (p : Program) (h : checkSource g p = true)
    (args : List (Datum α)) (accepts : g.Accepts args) :
    ∃ ds, p.Means args ds ∧ g.eval args = some ds := by
  simp only [checkSource, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨⟨ordered, _⟩, named⟩, h⟩ := h
  generalize g.names = names at named h
  split at h
  · rename_i q built
    simp only [Bool.and_eq_true, Option.any_eq_true, beq_iff_eq, List.all_eq_true] at h
    obtain ⟨shaped, found, h, roots⟩ := h
    have accepts' : q.Accepts args := by
      simp only [Program.graph, Option.map_eq_some_iff] at built
      obtain ⟨_, _, rfl⟩ := built
      exact accepts
    obtain ⟨ds, value⟩ := mapM_some (f := fun r => (q.values args)[r]?.join) q.roots fun r mem => by
      have := shaped r mem
      rwa [q.shapes_sound args accepts' r, Option.isSome_map] at this
    refine ⟨ds, ⟨depth, q, by rw [accepts.1, accepts.2]; exact built, value⟩, ?_⟩
    have same := places_value g args names ordered named q.nodes [] found [] rfl h
    rw [← value, Graph.eval]
    refine (mapM_same (fun r r' eq => ?_) _ _ roots).symm
    have at_ : (found.map fun i => (g.values args)[i]?.join)[r]? = (q.values args)[r]? := by
      rw [same]; rfl
    rw [List.getElem?_map, eq, Option.map_some, first_value g args names ordered named] at at_
    rw [← at_, Option.join_some]
  · contradiction

end Scone
