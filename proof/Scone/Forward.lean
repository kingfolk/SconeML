import Scone.Source
import Scone.Gradient

/- The graph that a program describes. The value of a program does not tell whether two
of its parts are one node or two with the same value, and the order of the nodes does
not matter for it either. A gradient depends on both, since it adds the contributions
of the users of a node, from the last to the first. So this file defines the graph itself:
each operation in the text is a node, in the order in which they are evaluated, and a
name that is bound stands for the node of its value. -/
namespace Scone

def build (e : Element) (inputs : List Shape) : Domain Build Nat where
  constant t k := if t = e then push e inputs (.constant k) else failure
  binary op a b := push e inputs (.binary op a b)
  unary f a := fun t => do
    let ops ← f.resolve e (← t.precisions[a]?.join) (← t.shapes[a]?.join)
    ops.foldlM (fun a op => push e inputs (.unary op a)) a t
  gradient := Scone.gradient e inputs

-- The inputs are the first nodes. They have the type of the graph.
def start (inputs : List Shape) : Tape := inputs.zipIdx.map fun (s, i) => (.input i, s, .full)

def Program.build (p : Program) (depth : Nat) (e : Element) (inputs : List Shape) : Option (List Nat × Tape) :=
  if p.params.length = inputs.length ∧ distinct p.params then
    p.body.eval (Scone.build e inputs) depth (values p.params (List.range inputs.length)) (start inputs)
  else none

def Program.graph (p : Program) (depth : Nat) (e : Element) (inputs : List Shape) : Option Graph :=
  (p.build depth e inputs).map fun (roots, t) => ⟨e, inputs, roots, t.nodes⟩

/-! ## The value of the graph -/

variable {α : Type} [Arithmetic α]

mutual
-- No gradient is written in this text.
def Term.direct : Term → Bool
  | .var _ | .number .. => true
  | .binary _ a b => a.direct && b.direct
  | .unary _ a => a.direct
  | .bind bs body => bindingsDirect bs && body.direct
  | .define _ _ body rest => body.direct && rest.direct
  | .call _ args => argumentsDirect args
  | .tuple ts => argumentsDirect ts
  | .split _ a body => a.direct && body.direct
  | .grad .. => false
def bindingsDirect : List (String × Term) → Bool
  | [] => true
  | (_, a) :: bs => a.direct && bindingsDirect bs
def argumentsDirect : List Term → Bool
  | [] => true
  | a :: rest => a.direct && argumentsDirect rest
end

private theorem bindings_direct (bs : List (String × Term)) (h : bindingsDirect bs = true) :
    ∀ b ∈ bs, b.2.direct = true := by
  induction bs with
  | nil => simp
  | cons b bs ih =>
    simp only [bindingsDirect, Bool.and_eq_true] at h
    simpa using ⟨h.1, fun x t mem => ih h.2 (x, t) mem⟩

private theorem arguments_direct (as : List Term) (h : argumentsDirect as = true) :
    ∀ a ∈ as, a.direct = true := by
  induction as with
  | nil => simp
  | cons a as ih =>
    simp only [argumentsDirect, Bool.and_eq_true] at h
    simpa using ⟨h.1, ih h.2⟩

-- The functions in scope.
private def Direct (env : Scope β) : Prop :=
  ∀ f params body, (f, Meaning.function params body) ∈ env → body.direct = true

private theorem direct_values (names : List String) (vs : List β) {env : Scope β} (h : Direct env) :
    Direct (values names vs ++ env) := by
  intro f params body mem
  rcases List.mem_append.mp mem with mem | mem
  · simp [values] at mem
  · exact h f params body mem

private theorem direct_find {env : Scope β} (h : Direct env) (f : String) (params : List String) (body : Term)
    (rest : Scope β) (found : find f env = some (.function params body, rest)) :
    body.direct = true ∧ Direct rest := by
  induction env with
  | nil => simp [find] at found
  | cons entry env ih =>
    obtain ⟨g, meaning⟩ := entry
    rw [find] at found
    split at found
    · simp only [Option.some.injEq, Prod.mk.injEq] at found
      obtain ⟨rfl, rfl⟩ := found
      exact ⟨h g params body (by simp), fun f params body mem => h f params body (by simp [mem])⟩
    · exact ih (fun f params body mem => h f params body (by simp [mem])) found

-- A computation on the tape and one on data: both fail, or node and value fit together.
def Agree (args : List (Datum α)) (R : Tape → β → γ → Prop) (t : Tape) :
    Option (β × Tape) → Option γ → Prop
  | none, none => True
  | some (b, u), some c => t.Before u ∧ u.Valued args ∧ R u b c
  | _, _ => False

def Holds (args : List (Datum α)) (t : Tape) (i : Nat) (d : Typed α) : Prop :=
  (t.values args)[i]?.join = some d.2 ∧ t.precisions[i]?.join = some d.1

theorem push_agrees (e : Element) (args : List (Datum α)) (is : Element.of α = e) (t : Tape)
    (valued : t.Valued args) (n : Node) :
    Agree args (Holds args) t (push e (args.map Datum.shape) n t)
      (do return (← n.precision e t.precisions, ← n.value args (t.values args))) := by
  have shape := shape_agrees args (t.values args) n
  rw [valued, is] at shape
  unfold push
  rw [← shape]
  cases n.precision e t.precisions with
  | none => trivial
  | some p =>
    cases h : n.value args (t.values args) with
    | none => trivial
    | some d =>
      refine ⟨⟨_, rfl⟩, ?_, ?_, ?_⟩
      · rw [Tape.Valued, Tape.values_push, List.map_append, valued, h]
        simp [Tape.shapes]
      · rw [Tape.values_push, List.getElem?_append_right (by simp [Tape.values_length]), h]
        simp [Tape.values_length]
      · simp [Tape.precisions]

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

private theorem holds_before {t u : Tape} (h : t.Before u) (args : List (Datum α)) (i : Nat) (d : Typed α) :
    Holds args t i d → Holds args u i d :=
  fun ⟨value, type⟩ => ⟨Tape.values_before h args i d.2 value, Tape.precisions_before h i d.1 type⟩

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

private theorem mapM_agrees {args : List (Datum α)} {f : δ → Build Nat} {g : δ → Option (Typed α)} (t : Tape)
    (valued : t.Valued args)
    (xs : List δ)
    (h : ∀ x ∈ xs, ∀ u, t.Before u → u.Valued args → Agree args (Holds args) u (f x u) (g x)) :
    Agree args (fun u => All (Holds args u)) t (xs.mapM f t) (xs.mapM g) := by
  induction xs generalizing t with
  | nil => exact ⟨.refl t, valued, .nil⟩
  | cons x xs ih =>
    rw [List.mapM_cons, List.mapM_cons]
    refine Agree.bind (h x (by simp) t (.refl t) valued) fun u b c before valued r => ?_
    refine Agree.bind (ih u valued fun x mem v later => h x (by simp [mem]) v (before.trans later)) fun v bs cs later valued rs => ?_
    exact ⟨.refl v, valued, .cons (holds_before later args _ _ r) rs⟩

theorem unary_agrees (e : Element) (args : List (Datum α)) (is : Element.of α = e) (ops : List Unary)
    (t : Tape) (valued : t.Valued args) (a : Nat) (x : Typed α) (h : Holds args t a x) :
    Agree args (Holds args) t (ops.foldlM (fun a op => push e (args.map Datum.shape) (.unary op a)) a t)
      (ops.foldlM Typed.unary x) := by
  induction ops generalizing t a x with
  | nil => exact ⟨.refl t, valued, h⟩
  | cons op ops ih =>
    rw [List.foldlM_cons, List.foldlM_cons]
    have step := push_agrees e args is t valued (.unary op a)
    have value : (do return (← Node.precision e t.precisions (.unary op a),
        ← Node.value args (t.values args) (.unary op a)) : Option (Typed α)) = x.unary op := by
      simp only [Node.value, Node.precision, h.1, h.2, Option.bind_some, Typed.unary, is]
    exact Agree.bind (value ▸ step) fun u b c _ valued r => ih u valued b c r

-- One value of both, and a list with this one value.
theorem single_agrees {args : List (Datum α)} {t : Tape} {x : Build (List Nat)} {y : Option (List (Typed α))}
    (h : Agree args (fun u => All (Holds args u)) t (x t) y) : Agree args (Holds args) t (single x t) (single y) := by
  refine Agree.bind h fun u is ds before valued all => ?_
  cases all with
  | nil => trivial
  | cons r rest =>
    cases rest with
    | nil => exact ⟨.refl u, valued, r⟩
    | cons _ _ => trivial

theorem list_agrees {args : List (Datum α)} {t : Tape} {x : Build Nat} {y : Option (Typed α)}
    (h : Agree args (Holds args) t (x t) y) :
    Agree args (fun u => All (Holds args u)) t ((do return [← x] : Build (List Nat)) t) (do return [← y]) :=
  Agree.bind h fun u _ _ _ valued r => ⟨.refl u, valued, .cons r .nil⟩

theorem eval_agrees (e : Element) (args : List (Datum α)) (is : Element.of α = e) (n : Nat) (env : Scope Nat)
    (env' : Scope (Typed α)) (t : Tape) (valued : t.Valued args) (rel : Related (Holds args t) env env')
    (scope : Direct env) (p : Term) (direct : p.direct = true) :
    Agree args (fun u => All (Holds args u)) t (p.eval (build e (args.map Datum.shape)) n env t) (p.eval data n env') := by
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
      unfold valueOf
      generalize find x env = a at found
      generalize find x env' = b at found
      match a, b, found with
      | none, none, _ => trivial
      | some (.value i, _), some (.value d, _), r => exact ⟨.refl t, valued, .cons r .nil⟩
      | some (.function .., _), some (.function .., _), _ => trivial
    | number k bits =>
      unfold Term.eval
      refine list_agrees ?_
      simp only [build, data, is]
      split
      · exact push_agrees e args is t valued (.constant bits)
      · trivial
    | binary op a b =>
      simp only [Term.direct, Bool.and_eq_true] at direct
      unfold Term.eval
      dsimp only
      refine Agree.bind (single_agrees (ih env env' t valued rel scope a direct.1)) fun u i x before valued r => ?_
      refine Agree.bind (single_agrees (ih env env' u valued (later before) scope b direct.2)) fun v j y before' valued r' => ?_
      refine list_agrees ?_
      have step := push_agrees e args is v valued (.binary op i j)
      have r := holds_before before' args _ _ r
      simp only [Node.value, Node.precision, r.1, r.2, r'.1, r'.2, Option.some.injEq] at step
      simp only [build, data]
      split
      · rename_i full
        rw [if_pos full] at step
        cases h : x.2.binary op y.2 <;> simpa only [h] using step
      · rename_i mixed
        rw [if_neg mixed] at step
        exact step
    | unary f a =>
      unfold Term.eval
      dsimp only
      refine Agree.bind (single_agrees (ih env env' t valued rel scope a direct)) fun u i x _ valued r => ?_
      refine list_agrees ?_
      have shape : u.shapes[i]?.join = some x.2.shape := by
        rw [← valued, List.getElem?_map]
        have r := r.1
        cases h : (u.values args)[i]? with
        | none => simp [h] at r
        | some d => simp only [h, Option.join_some] at r; simp [r]
      simp only [build, data, shape, r.2, is, Option.bind_eq_bind, Option.bind_some]
      cases f.resolve e x.1 x.2.shape with
      | none => trivial
      | some ops => exact unary_agrees e args is ops u valued i x r
    | bind bs body =>
      simp only [Term.direct, Bool.and_eq_true] at direct
      unfold Term.eval
      dsimp only
      split
      · refine Agree.bind (mapM_agrees t valued bs fun b mem u before valued =>
            single_agrees (ih env env' u valued (later before) scope b.2 (bindings_direct bs direct.1 b mem)))
          fun u is ds before valued rs => ?_
        exact ih _ _ u valued (related_values _ rs (later before)) (direct_values _ _ scope) body direct.2
      · trivial
    | define f params body rest =>
      simp only [Term.direct, Bool.and_eq_true] at direct
      refine ih _ _ t valued (.function f params body rel) (fun g params' body' mem => ?_) rest direct.2
      rcases List.mem_cons.mp mem with same | mem
      · simp only [Prod.mk.injEq, Meaning.function.injEq] at same
        rw [same.2.2, direct.1]
      · exact scope g params' body' mem
    | call f as =>
      have found := find_related rel f
      have functions := direct_find scope f
      unfold Term.eval
      dsimp only
      generalize find f env = a at found functions
      generalize find f env' = b at found
      match a, b, found with
      | none, none, _ => trivial
      | some (.value _, _), some (.value _, _), _ => trivial
      | some (.function params body, outside), some (.function _ _, _), ⟨rfl, rfl, inner⟩ =>
        obtain ⟨simple, outside⟩ := functions params body outside rfl
        dsimp only
        split
        · refine Agree.bind (mapM_agrees t valued as fun b mem u before valued =>
              single_agrees (ih env env' u valued (later before) scope b (arguments_direct as direct b mem)))
            fun u is ds before valued rs => ?_
          exact ih _ _ u valued (related_values _ rs (inner.mono fun _ _ => holds_before before args _ _))
            (direct_values _ _ outside) _ simple
        · trivial
    | tuple ts =>
      exact mapM_agrees t valued ts fun b mem u before valued =>
        single_agrees (ih env env' u valued (later before) scope b (arguments_direct ts direct b mem))
    | split ys a body =>
      simp only [Term.direct, Bool.and_eq_true] at direct
      unfold Term.eval
      dsimp only
      refine Agree.bind (ih env env' t valued rel scope a direct.1) fun u is ds before valued rs => ?_
      dsimp only
      rw [rs.length]
      split
      · exact ih _ _ u valued (related_values _ rs (later before)) (direct_values _ _ scope) body direct.2
      · trivial
    | grad loss xs => simp [Term.direct] at direct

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

-- Without gradients, the graph of a program has the value of the program, and there is a
-- graph whenever there is a value.
theorem Program.graph_eval (p : Program) (direct : p.body.direct = true) (depth : Nat) (args : List (Datum α)) :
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
    have inputs : All (Holds args (start (args.map Datum.shape))) (List.range args.length)
        (args.map (.full, ·)) := by
      have h : ∀ i d, args[i]? = some d → Holds args (start (args.map Datum.shape)) i (.full, d) := by
        intro i d at_
        refine ⟨by rw [start_values, List.getElem?_map, at_]; rfl, ?_⟩
        simp [Tape.precisions, start, at_]
      have go : ∀ (k : Nat) (xs : List (Datum α)), (∀ i, args[k+i]? = xs[i]?) →
          All (Holds args (start (args.map Datum.shape))) (List.range' k xs.length) (xs.map (.full, ·)) := by
        intro k xs
        induction xs generalizing k with
        | nil => intro _; exact .nil
        | cons x xs ih =>
          intro same
          refine .cons (h _ _ (by simpa using same 0)) (ih (k+1) fun i => ?_)
          simpa [Nat.add_assoc, Nat.add_comm 1 i] using same (i+1)
      rw [List.range_eq_range']
      exact go 0 args (by simp)
    have agree := eval_agrees (Element.of α) args rfl depth _ _ _ valued
      (by simpa using related_values p.params inputs .nil)
      (by simpa using direct_values p.params (List.range args.length) (env := []) (by intro _ _ _ h; cases h)) p.body direct
    revert agree
    generalize p.body.eval data depth (Scone.values p.params (args.map (.full, ·))) = y
    generalize p.body.eval (Scone.build (Element.of α) (args.map Datum.shape)) depth _ _ = x
    match x, y with
    | none, none => exact fun _ => rfl
    | some (is, t), some ds => exact fun ⟨_, _, r⟩ => r.mapM (g := Prod.snd) fun _ _ h => h.1
    | none, some _ | some _, none => exact False.elim
  · rfl

end Scone
