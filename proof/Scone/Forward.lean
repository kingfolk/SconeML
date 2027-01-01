import Scone.Source

/- The graph that a program describes. The value of a program does not tell whether two
of its parts are one node or two with the same value, and the order of the nodes does
not matter for it either. A gradient depends on both, since it adds the contributions
of the users of a node, from the last to the first. So this file defines the graph itself:
each operation in the text is a node, in the order in which they are evaluated, and a
name that is bound stands for the node of its value. -/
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

def build (e : Element) (inputs : List Shape) : Domain Build Nat where
  constant t k := if t = e then push e inputs (.constant k) else failure
  binary op a b := push e inputs (.binary op a b)
  unary f a := fun t => do
    let ops ← f.resolve (← t.shapes[a]?.join)
    ops.foldlM (fun a op => push e inputs (.unary op a)) a t

-- The inputs are the first nodes.
def start (inputs : List Shape) : Tape := inputs.zipIdx.map fun (s, i) => (.input i, s)

def Program.build (p : Program) (depth : Nat) (e : Element) (inputs : List Shape) : Option (Nat × Tape) :=
  if p.params.length = inputs.length ∧ distinct p.params then
    p.body.eval (Scone.build e inputs) depth (values p.params (List.range inputs.length)) (start inputs)
  else none

def Program.graph (p : Program) (depth : Nat) (e : Element) (inputs : List Shape) : Option Graph :=
  (p.build depth e inputs).map fun (root, t) => ⟨e, inputs, root, t.nodes⟩

/-! ## The value of the graph -/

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

-- A computation on the tape and one on data: both fail, or node and value fit together.
def Agree (args : List (Datum α)) (R : Tape → β → γ → Prop) (t : Tape) :
    Option (β × Tape) → Option γ → Prop
  | none, none => True
  | some (b, u), some c => t.Before u ∧ u.Valued args ∧ R u b c
  | _, _ => False

private def Holds (args : List (Datum α)) (t : Tape) (i : Nat) (d : Datum α) : Prop :=
  (t.values args)[i]?.join = some d

theorem push_agrees (e : Element) (args : List (Datum α)) (is : Element.of α = e) (t : Tape)
    (valued : t.Valued args) (n : Node) :
    Agree args (Holds args) t (push e (args.map Datum.shape) n t) (n.value args (t.values args)) := by
  have shape := shape_agrees args (t.values args) n
  rw [valued, is] at shape
  unfold push
  rw [← shape]
  cases h : n.value args (t.values args) with
  | none => trivial
  | some d =>
    refine ⟨⟨_, rfl⟩, ?_, ?_⟩
    · rw [Tape.Valued, Tape.values_push, List.map_append, valued, h]
      simp [Tape.shapes]
    · rw [Holds, Tape.values_push, List.getElem?_append_right (by simp [Tape.values_length]), h]
      simp [Tape.values_length]

theorem Agree.bind {args : List (Datum α)} {R : Tape → β → γ → Prop} {S : Tape → β' → γ' → Prop} {t : Tape}
    {x : Build β} {y : Option γ} {f : β → Build β'} {g : γ → Option γ'} (h : Agree args R t (x t) y)
    (next : ∀ u b c, t.Before u → u.Valued args → R u b c → Agree args S u (f b u) (g c)) :
    Agree args S t ((x >>= f) t) (y >>= g) := by
  have run : (x >>= f) t = (x t).bind fun r => f r.1 r.2 := rfl
  rw [run]
  generalize x t = z at h
  match z, y, h with
  | none, none, _ => trivial
  | some (b, u), some c, ⟨before, valued, r⟩ =>
    have := next u b c before valued r
    simp only [Option.bind_some, Option.bind_eq_bind]
    revert this
    cases f b u <;> cases g c <;> simp only [Agree, imp_self]
    exact fun ⟨b, rest⟩ => ⟨before.trans b, rest⟩

private theorem holds_before {t u : Tape} (h : t.Before u) (args : List (Datum α)) (i : Nat) (d : Datum α) :
    Holds args t i d → Holds args u i d := Tape.values_before h args i d

theorem All.mono {R S : β → γ → Prop} (h : ∀ b c, R b c → S b c) : All R bs cs → All S bs cs := by
  intro all
  induction all with
  | nil => exact .nil
  | cons r _ ih => exact .cons (h _ _ r) ih

theorem Related.mono {R S : β → γ → Prop} (h : ∀ b c, R b c → S b c) : Related R env env' → Related S env env' := by
  intro rel
  induction rel with
  | nil => exact .nil
  | value x r _ ih => exact .value x (h _ _ r) ih
  | function f params body _ ih => exact .function f params body ih

-- What two scopes have for a name.
private def Found (R : β → γ → Prop) : Option (Meaning β × Scope β) → Option (Meaning γ × Scope γ) → Prop
  | none, none => True
  | some (.value b, _), some (.value c, _) => R b c
  | some (.function params body, rest), some (.function params' body', rest') =>
    params = params' ∧ body = body' ∧ Related R rest rest'
  | _, _ => False

private theorem find_related {R : β → γ → Prop} (rel : Related R env env') (x : String) :
    Found R (find x env) (find x env') := by
  induction rel with
  | nil => trivial
  | value y r _ ih =>
    unfold find
    split
    · exact r
    · exact ih
  | function f params body rel ih =>
    unfold find
    split
    · exact ⟨rfl, rfl, rel⟩
    · exact ih

private theorem mapM_agrees {args : List (Datum α)} {f : δ → Build Nat} {g : δ → Option (Datum α)} (t : Tape)
    (valued : t.Valued args)
    (h : ∀ x u, t.Before u → u.Valued args → Agree args (Holds args) u (f x u) (g x)) (xs : List δ) :
    Agree args (fun u => All (Holds args u)) t (xs.mapM f t) (xs.mapM g) := by
  induction xs generalizing t with
  | nil => exact ⟨.refl t, valued, .nil⟩
  | cons x xs ih =>
    rw [List.mapM_cons, List.mapM_cons]
    refine Agree.bind (h x t (.refl t) valued) fun u b c before valued r => ?_
    refine Agree.bind (ih u valued fun x v later => h x v (before.trans later)) fun v bs cs later valued rs => ?_
    exact ⟨.refl v, valued, .cons (holds_before later args _ _ r) rs⟩

private theorem unary_agrees (e : Element) (args : List (Datum α)) (is : Element.of α = e) (ops : List Unary)
    (t : Tape) (valued : t.Valued args) (a : Nat) (x : Datum α) (h : Holds args t a x) :
    Agree args (Holds args) t (ops.foldlM (fun a op => push e (args.map Datum.shape) (.unary op a)) a t)
      (ops.foldlM (fun x op => x.unary op) x) := by
  induction ops generalizing t a x with
  | nil => exact ⟨.refl t, valued, h⟩
  | cons op ops ih =>
    rw [List.foldlM_cons, List.foldlM_cons]
    have step := push_agrees e args is t valued (.unary op a)
    have value : Node.value args (t.values args) (.unary op a) = x.unary op := by
      simp only [Holds] at h
      simp only [Node.value, h, Option.bind_some]
    exact Agree.bind (value ▸ step) fun u b c _ valued r => ih u valued b c r

theorem eval_agrees (e : Element) (args : List (Datum α)) (is : Element.of α = e) (n : Nat) (env : Scope Nat)
    (env' : Scope (Datum α)) (t : Tape) (valued : t.Valued args) (rel : Related (Holds args t) env env') (p : Term) :
    Agree args (Holds args) t (p.eval (build e (args.map Datum.shape)) n env t) (p.eval data n env') := by
  induction n generalizing env env' t p with
  | zero => trivial
  | succ n ih =>
    have later {u : Tape} (before : t.Before u) : Related (Holds args u) env env' :=
      rel.mono fun _ _ => holds_before before args _ _
    cases p with
    | var x =>
      have found := find_related rel x
      unfold Term.eval
      dsimp only
      generalize find x env = a at found
      generalize find x env' = b at found
      match a, b, found with
      | none, none, _ => trivial
      | some (.value i, _), some (.value d, _), r => exact ⟨.refl t, valued, r⟩
      | some (.function .., _), some (.function .., _), _ => trivial
    | number k bits =>
      simp only [Term.eval, build, data, is]
      split
      · exact push_agrees e args is t valued (.constant bits)
      · trivial
    | binary op a b =>
      unfold Term.eval
      dsimp only
      refine Agree.bind (ih env env' t valued rel a) fun u i x before valued r => ?_
      refine Agree.bind (ih env env' u valued (later before) b) fun v j y before' valued r' => ?_
      have step := push_agrees e args is v valued (.binary op i j)
      have r := holds_before before' args _ _ r
      simp only [Holds] at r r'
      simpa only [Node.value, r, r'] using step
    | unary f a =>
      unfold Term.eval
      dsimp only
      refine Agree.bind (ih env env' t valued rel a) fun u i x _ valued r => ?_
      have shape : u.shapes[i]?.join = some x.shape := by
        rw [← valued, List.getElem?_map]
        simp only [Holds] at r
        cases h : (u.values args)[i]? with
        | none => simp [h] at r
        | some d => simp only [h, Option.join_some] at r; simp [r]
      simp only [build, data, shape, Option.bind_eq_bind, Option.bind_some]
      cases f.resolve x.shape with
      | none => trivial
      | some ops => exact unary_agrees e args is ops u valued i x r
    | bind bs body =>
      unfold Term.eval
      dsimp only
      split
      · refine Agree.bind (mapM_agrees t valued (fun b u before valued => ih env env' u valued (later before) b.2) bs)
          fun u is ds before valued rs => ?_
        exact ih _ _ u valued (related_values _ rs (later before)) body
      · trivial
    | define f params body rest => exact ih _ _ t valued (.function f params body rel) rest
    | call f as =>
      have found := find_related rel f
      unfold Term.eval
      dsimp only
      generalize find f env = a at found
      generalize find f env' = b at found
      match a, b, found with
      | none, none, _ => trivial
      | some (.value _, _), some (.value _, _), _ => trivial
      | some (.function params body, scope), some (.function _ _, scope'), ⟨rfl, rfl, inner⟩ =>
        dsimp only
        split
        · refine Agree.bind (mapM_agrees t valued (fun b u before valued => ih env env' u valued (later before) b) as)
            fun u is ds before valued rs => ?_
          exact ih _ _ u valued (related_values _ rs (inner.mono fun _ _ => holds_before before args _ _)) _
        · trivial

private theorem start_length (inputs : List Shape) : (start inputs).length = inputs.length := by simp [start]

private theorem start_values (args : List (Datum α)) :
    (start (args.map Datum.shape)).values args = args.map some := by
  suffices h : ∀ n ≤ args.length, scan (Node.value args) []
      ((start (args.map Datum.shape)).nodes.take n) = (args.take n).map some by
    have := h args.length (Nat.le_refl _)
    rwa [List.take_of_length_le (by simp [Tape.nodes, start]), List.take_length] at this
  intro n
  induction n with
  | zero => intro _; rfl
  | succ n ih =>
    intro le
    have at_ : (start (args.map Datum.shape)).nodes[n]? = some (.input n) := by
      simp [Tape.nodes, start, List.getElem?_eq_getElem (show n < args.length by omega)]
    have inside : n < args.length := by omega
    rw [List.take_succ, at_, Option.toList_some, scan_append, ih (by omega),
      List.take_succ_eq_append_getElem inside, List.map_append]
    simp only [Node.value, List.getElem?_eq_getElem inside, List.map_cons, List.map_nil]

-- The graph of a program has the value of the program, and there is a graph whenever
-- there is a value.
theorem Program.graph_eval (p : Program) (depth : Nat) (args : List (Datum α)) :
    (p.graph depth (Element.of α) (args.map Datum.shape)).bind (·.eval args) = p.eval depth args := by
  unfold Program.graph Program.build Program.eval
  rw [List.length_map]
  split
  · have valued : (start (args.map Datum.shape)).Valued args := by
      rw [Tape.Valued, start_values]
      apply List.ext_getElem?
      intro i
      simp only [List.getElem?_map, Tape.shapes, start]
      cases h : args[i]? <;> simp [h]
    have inputs : All (Holds args (start (args.map Datum.shape))) (List.range args.length) args := by
      have h : ∀ i, Holds args (start (args.map Datum.shape)) i = fun d => args[i]? = some d := by
        intro i; funext d; rw [Holds, start_values, List.getElem?_map]; cases args[i]? <;> simp
      have go : ∀ (k : Nat) (xs : List (Datum α)), (∀ i, args[k+i]? = xs[i]?) →
          All (Holds args (start (args.map Datum.shape))) (List.range' k xs.length) xs := by
        intro k xs
        induction xs generalizing k with
        | nil => intro _; exact .nil
        | cons x xs ih =>
          intro same
          refine .cons (by rw [h]; simpa using same 0) (ih (k+1) fun i => ?_)
          simpa [Nat.add_assoc, Nat.add_comm 1 i] using same (i+1)
      rw [List.range_eq_range']
      exact go 0 args (by simp)
    have agree := eval_agrees (Element.of α) args rfl depth _ _ _ valued
      (by simpa using related_values p.params inputs .nil) p.body
    revert agree
    generalize p.body.eval data depth (Scone.values p.params args) = y
    generalize p.body.eval (Scone.build (Element.of α) (args.map Datum.shape)) depth _ _ = x
    match x, y with
    | none, none => exact fun _ => rfl
    | some (i, t), some d => exact fun ⟨_, _, r⟩ => r
    | none, some _ | some _, none => exact False.elim
  · rfl

end Scone
