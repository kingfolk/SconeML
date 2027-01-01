import Scone.Columns

/- The nodes of Gradient.lean compute the derivatives of the loss if nothing is rounded.
Let the elements of an input move, each at a rate of its own. Then the loss changes at a
rate that follows from the rules for sums and products, without any gradient. The theorem
says that this rate is the sum of the elements of the gradient times the rates of the
elements, for all inputs and all rates. So the gradient has the derivative for each
element, since all rates but one can be zero. -/
namespace Scone

/-! ## The statement -/

-- The inputs xs while input w moves with the rates v, and the others stand still.
def towards (xs : List (Datum Rat)) (w : Nat) (v : Datum Rat) : List (Datum Moving) :=
  xs.mapIdx fun i x => ⟨x.shape,
    x.elements.mapIdx fun k a => ⟨a, if i = w then readZero v.elements k else 0⟩, by simp [x.sized]⟩

-- Only element k moves, at the rate 1.
def alone (s : Shape) (k : Nat) : Datum Rat := ⟨s, List.ofFn fun i : Fin (size s) => if i.val = k then 1 else 0, by simp⟩

def Datum.dot (x y : Datum Rat) : Rat := upTo (size x.shape) fun i => readZero x.elements i * readZero y.elements i

/-! ## Shapes that fit -/

private theorem meet_self (s : List Nat) : meet s s = some s := by
  induction s with
  | nil => rfl
  | cons n s ih => simp [meet, ih]

-- What fits with one operand fits with the result.
private theorem meet_left (s t u : List Nat) (h : meet s t = some u) : meet u s = some u ∧ s.length ≤ u.length := by
  induction s generalizing t u with
  | nil => exact ⟨by cases u <;> rfl, by simp⟩
  | cons m s ih =>
    cases t with
    | nil =>
      obtain rfl : m :: s = u := by simpa [meet] using h
      exact ⟨meet_self _, Nat.le_refl _⟩
    | cons n t =>
      rw [meet] at h
      split at h
      · simp only [Option.map_eq_some_iff] at h
        obtain ⟨r, hr, rfl⟩ := h
        obtain ⟨fits, le⟩ := ih t r hr
        exact ⟨by rw [meet, if_pos (.inl rfl), fits]; rfl, by simpa using le⟩
      · split at h
        · simp only [Option.map_eq_some_iff] at h
          obtain ⟨r, hr, rfl⟩ := h
          rename_i _ one
          obtain ⟨fits, le⟩ := ih t r hr
          exact ⟨by rw [meet, if_pos (.inr one), fits]; rfl, by simpa using le⟩
        · contradiction

private theorem meet_right (s t u : List Nat) (h : meet s t = some u) : meet u t = some u ∧ t.length ≤ u.length := by
  induction s generalizing t u with
  | nil =>
    obtain rfl : t = u := by simpa [meet] using h
    exact ⟨meet_self _, Nat.le_refl _⟩
  | cons m s ih =>
    cases t with
    | nil => exact ⟨by cases u <;> rfl, by simp⟩
    | cons n t =>
      rw [meet] at h
      split at h
      · simp only [Option.map_eq_some_iff] at h
        obtain ⟨r, hr, rfl⟩ := h
        rename_i c
        obtain ⟨fits, le⟩ := ih t r hr
        exact ⟨by rw [meet, if_pos c, fits]; rfl, by simpa using le⟩
      · split at h
        · simp only [Option.map_eq_some_iff] at h
          obtain ⟨r, hr, rfl⟩ := h
          obtain ⟨fits, le⟩ := ih t r hr
          exact ⟨by rw [meet, if_pos (.inl rfl), fits]; rfl, by simpa using le⟩
        · contradiction

private theorem broadcast_self (s : Shape) : broadcast s s = some s := by simp [broadcast, meet_self]

private theorem broadcast_scalar (s : Shape) : broadcast s [] = some s := by
  have all : ∀ r : List Nat, meet r [] = some r := fun r => by cases r <;> rfl
  simp [broadcast, all]

private theorem broadcast_left {s t u : Shape} (h : broadcast s t = some u) :
    broadcast u s = some u ∧ s.length ≤ u.length := by
  simp only [broadcast, Option.map_eq_some_iff] at h
  obtain ⟨r, hr, rfl⟩ := h
  obtain ⟨fits, le⟩ := meet_left _ _ _ hr
  exact ⟨by simp [broadcast, fits], by simpa using le⟩

private theorem broadcast_right {s t u : Shape} (h : broadcast s t = some u) :
    broadcast u t = some u ∧ t.length ≤ u.length := by
  simp only [broadcast, Option.map_eq_some_iff] at h
  obtain ⟨r, hr, rfl⟩ := h
  obtain ⟨fits, le⟩ := meet_right _ _ _ hr
  exact ⟨by simp [broadcast, fits], by simpa using le⟩

/-! ## Values of nodes -/

private theorem scan_more {γ : Type} (f : List γ → Node → γ) (env : List γ) (ns : List Node) :
    ∃ more, scan f env ns = env ++ more := by
  induction ns generalizing env with
  | nil => exact ⟨[], by simp [scan]⟩
  | cons n ns ih =>
    obtain ⟨more, h⟩ := ih (env ++ [f env n])
    exact ⟨f env n :: more, by rw [scan, h]; simp⟩

private theorem scan_at {γ : Type} (f : List γ → Node → γ) (env : List γ) (ns : List Node) (j : Nat) :
    (scan f env ns)[env.length + j]? = ns[j]?.map (f ((scan f env ns).take (env.length + j))) := by
  induction ns generalizing env j with
  | nil => simp [scan]
  | cons n ns ih =>
    cases j with
    | zero =>
      obtain ⟨more, h⟩ := scan_more f (env ++ [f env n]) ns
      rw [scan, h]
      simp
    | succ j =>
      have := ih (env ++ [f env n]) j
      rw [List.length_append, List.length_singleton, Nat.add_assoc, Nat.add_comm 1 j] at this
      rw [scan, this]
      simp

private theorem take_join {γ : Type} {vs : List (Option γ)} {j a : Nat} {x : γ}
    (h : (vs.take j)[a]?.join = some x) : a < j ∧ vs[a]?.join = some x := by
  rw [List.getElem?_take] at h
  split at h
  · rename_i lt; exact ⟨lt, h⟩
  · simp at h

-- What the nodes before node j say about its value.
private theorem node_value [Arithmetic α] (t : Tape) (args : List (Datum α)) (j : Nat) (n : Node)
    (at_ : t.nodes[j]? = some n) : (t.values args)[j]?.join = n.value args ((t.values args).take j) := by
  have := scan_at (Node.value args) [] t.nodes j
  simp only [List.length_nil, Nat.zero_add, at_, Option.map_some] at this
  rw [Tape.values, this]
  rfl

private theorem binary_node [Arithmetic α] {t : Tape} {args : List (Datum α)} {j a b : Nat} {op : Binary} {d : Datum α}
    (at_ : t.nodes[j]? = some (.binary op a b)) (value : (t.values args)[j]?.join = some d) :
    ∃ x y, a < j ∧ b < j ∧ (t.values args)[a]?.join = some x ∧ (t.values args)[b]?.join = some y ∧
      x.binary op y = some d := by
  rw [node_value t args j _ at_, Node.value] at value
  split at value
  · rename_i x y hx hy
    exact ⟨x, y, (take_join hx).1, (take_join hy).1, (take_join hx).2, (take_join hy).2, value⟩
  · contradiction

private theorem unary_node [Arithmetic α] {t : Tape} {args : List (Datum α)} {j a : Nat} {op : Unary} {d : Datum α}
    (at_ : t.nodes[j]? = some (.unary op a)) (value : (t.values args)[j]?.join = some d) :
    ∃ x, a < j ∧ (t.values args)[a]?.join = some x ∧ x.unary op = some d := by
  rw [node_value t args j _ at_, Node.value, Option.bind_eq_some_iff] at value
  obtain ⟨x, hx, value⟩ := value
  exact ⟨x, (take_join hx).1, (take_join hx).2, value⟩

private theorem valued_get [Arithmetic α] {t : Tape} {args : List (Datum α)} (valued : t.Valued args) (j : Nat) :
    t.shapes[j]?.join = (t.values args)[j]?.join.map Datum.shape := by
  rw [← valued, List.getElem?_map]
  cases (t.values args)[j]? <;> rfl

private theorem before_shapes {t u : Tape} (h : t.Before u) {j : Nat} (inside : j < t.length) :
    u.shapes[j]? = t.shapes[j]? := by
  obtain ⟨more, rfl⟩ := h
  rw [Tape.shapes, List.map_append, List.getElem?_append_left (by simpa using inside)]
  rfl

private theorem before_nodes {t u : Tape} (h : t.Before u) {j : Nat} (inside : j < t.length) :
    u.nodes[j]? = t.nodes[j]? := by
  obtain ⟨more, rfl⟩ := h
  rw [Tape.nodes, List.map_append, List.getElem?_append_left (by simpa using inside)]
  rfl

private theorem value_inside [Arithmetic α] {t : Tape} {args : List (Datum α)} {j : Nat} {d : Datum α}
    (value : (t.values args)[j]?.join = some d) : j < t.length := by
  rcases Nat.lt_or_ge j (t.values args).length with lt | ge
  · rwa [Tape.values_length] at lt
  · simp [List.getElem?_eq_none ge] at value

private theorem push_value [Arithmetic α] {args : List (Datum α)} {u z : Tape} {c : Nat} {n : Node} {e : Element}
    (is : Element.of α = e) (valued : u.Valued args) (h : push e (args.map Datum.shape) n u = some (c, z)) :
    u.Before z ∧ z.Valued args ∧ ∃ d, n.value args (u.values args) = some d ∧ (z.values args)[c]?.join = some d := by
  have := push_agrees e args is u valued n
  rw [h] at this
  cases value : n.value args (u.values args) with
  | none => rw [value] at this; exact this.elim
  | some d => rw [value] at this; exact ⟨this.1, this.2.1, d, rfl, this.2.2⟩

/-! ## Elements of the results -/

private theorem each_elements [Arithmetic α] {op : Arith} {x y d : Datum α} (h : x.binary (.each op) y = some d) :
    broadcast x.shape y.shape = some d.shape ∧ ∀ i < size d.shape,
      readZero d.elements i = op.apply (x.at (align x.shape (coordinates d.shape i)))
        (y.at (align y.shape (coordinates d.shape i))) := by
  simp only [Datum.binary, Binary.shape, Option.map_eq_some_iff] at h
  obtain ⟨s, hs, rfl⟩ := h
  exact ⟨hs, fun i hi => tabulate_read s _ i hi⟩

private theorem read_self [Arithmetic α] (x : Datum α) (i : Nat) (h : i < size x.shape) :
    x.at (align x.shape (coordinates x.shape i)) = readZero x.elements i := by
  rw [Datum.at, align_self _ _ h]

private theorem matmul_elements [Arithmetic α] {x y d : Datum α} (h : x.binary .matmul y = some d) :
    ∃ m k n, x.shape = [m, k] ∧ y.shape = [k, n] ∧ d.shape = [m, n] ∧ ∀ i < m, ∀ j < n,
      readZero d.elements (i*n+j) = Arith.add.apply (fold k fun l =>
        Arith.mul.apply (readZero x.elements (i*k+l)) (readZero y.elements (l*n+j))) zero := by
  obtain ⟨s, xs, hx⟩ := x
  obtain ⟨t, ys, hy⟩ := y
  simp only [Datum.binary, Option.map_eq_some_iff] at h
  obtain ⟨r, hr, rfl⟩ := h
  simp only [Binary.shape] at hr
  split at hr
  next => contradiction
  next m k k' n _ =>
    split at hr
    · rename_i same
      obtain ⟨_, rfl⟩ := same
      obtain rfl := Option.some.inj hr
      refine ⟨m, _, n, rfl, rfl, rfl, fun i hi j hj => ?_⟩
      have inside : i*n+j < size [m, n] := by
        simp only [size, Nat.mul_one]
        calc i*n+j < i*n+n := by omega
          _ = (i+1)*n := by rw [Nat.succ_mul]
          _ ≤ m*n := Nat.mul_le_mul_right _ hi
      rw [show readZero (tabulate [m, n] _).elements (i*n+j) = _ from tabulate_read _ _ _ inside]
      have row : (i*n+j)/n = i := by
        rw [Nat.mul_comm, Nat.mul_add_div (by omega), Nat.div_eq_of_lt hj, Nat.add_zero]
      have column : (i*n+j)%n = j := by rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hj]
      simp [Binary.at, Datum.at, coordinates, position, size, row, column]
    · contradiction
  next => contradiction

private theorem transpose_elements [Arithmetic α] {x d : Datum α} {m n : Nat} (shape : x.shape = [m, n])
    (h : x.unary (.transpose [1, 0]) = some d) : d.shape = [n, m] ∧ ∀ i < n, ∀ j < m,
      readZero d.elements (i*m+j) = readZero x.elements (j*n+i) := by
  obtain ⟨s, xs, hx⟩ := x
  cases shape
  simp only [Datum.unary, Option.map_eq_some_iff] at h
  obtain ⟨r, hr, rfl⟩ := h
  simp only [Unary.shape] at hr
  split at hr
  · obtain rfl := Option.some.inj hr
    refine ⟨by simp [tabulate], fun i hi j hj => ?_⟩
    have inside : i*m+j < size [n, m] := by
      simp only [size, Nat.mul_one]
      calc i*m+j < i*m+m := by omega
        _ = (i+1)*m := by rw [Nat.succ_mul]
        _ ≤ n*m := Nat.mul_le_mul_right _ hi
    have row : (i*m+j)/m = i := by
      rw [Nat.mul_comm, Nat.mul_add_div (by omega), Nat.div_eq_of_lt hj, Nat.add_zero]
    have column : (i*m+j)%m = j := by rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt hj]
    have read := tabulate_read [n, m] (fun cs => Unary.at (α := α) ⟨[m, n], xs, hx⟩ [n, m] cs (.transpose [1, 0])) _ inside
    simp only [List.map_cons, List.map_nil, List.getD_cons_zero, List.getD_cons_succ] at read ⊢
    rw [read]
    simp [Unary.at, Datum.at, coordinates, position, size, row, column, List.range_succ, List.idxOf, List.findIdx,
      List.findIdx.go]
  · contradiction

private theorem repeat_elements [Arithmetic α] {x d : Datum α} {s : Shape} (shape : x.shape = [])
    (h : x.unary (.broadcast s) = some d) :
    d.shape = s ∧ ∀ i < size s, readZero d.elements i = readZero x.elements 0 := by
  simp only [Datum.unary, Unary.shape, Option.map_eq_some_iff] at h
  obtain ⟨r, hr, rfl⟩ := h
  split at hr
  · obtain rfl := Option.some.inj hr
    refine ⟨rfl, fun i hi => ?_⟩
    rw [show readZero (tabulate s _).elements i = _ from tabulate_read _ _ _ hi, Unary.at, Datum.at, shape]
    rfl
  · contradiction

/-! ## Inputs that move -/

-- Values have the shapes of the nodes for one kind of numbers if they do for another.
theorem valued_iff [Arithmetic α] (t : Tape) (args : List (Datum α)) :
    t.Valued args ↔ scan (Node.shape (Element.of α) (args.map Datum.shape)) [] t.nodes = t.shapes := by
  have := scan_map (Node.value args) (Node.shape (Element.of α) (args.map Datum.shape)) (Option.map Datum.shape)
    (fun env n => shape_agrees args env n) [] t.nodes
  rw [Tape.Valued, Tape.values, this]
  rfl

section
variable (xs : List (Datum Rat)) (w : Nat) (v : Datum Rat)

private theorem towards_get (i : Nat) : (towards xs w v)[i]? = xs[i]?.map fun x => ⟨x.shape,
    x.elements.mapIdx fun k a => ⟨a, if i = w then readZero v.elements k else 0⟩, by simp [x.sized]⟩ := by
  simp [towards, List.getElem?_mapIdx]

theorem towards_shapes : (towards xs w v).map Datum.shape = xs.map Datum.shape := by
  apply List.ext_getElem?
  intro i
  rw [List.getElem?_map, towards_get, List.getElem?_map, Option.map_map]
  rfl

private theorem towards_value (i : Nat) : xs[i]? = (towards xs w v)[i]?.map (Datum.map Moving.value) := by
  rw [towards_get, Option.map_map]
  cases xs[i]? with
  | none => rfl
  | some x =>
    refine congrArg some (Datum.ext' _ _ rfl ?_)
    apply List.ext_getElem <;> simp [Datum.map]

private theorem towards_still (i : Nat) (h : i ≠ w) :
    (towards xs w v)[i]? = xs[i]?.map (Datum.map still) := by
  rw [towards_get]
  cases xs[i]? with
  | none => rfl
  | some x =>
    refine congrArg some (Datum.ext' _ _ rfl ?_)
    apply List.ext_getElem <;> simp [Datum.map, still, h]

theorem towards_valued (t : Tape) : t.Valued (towards xs w v) ↔ t.Valued xs := by
  rw [valued_iff, valued_iff, towards_shapes]
  exact Iff.rfl

-- Where the numbers are does not depend on how fast they change.
theorem towards_values (t : Tape) :
    t.values xs = (t.values (towards xs w v)).map (Option.map (Datum.map Moving.value)) := by
  refine (scan_map (Node.value (towards xs w v)) (Node.value xs) _ (fun env n => ?_) [] t.nodes).symm
  refine (preserves_value.value _ env _ n (fun a _ => ?_) _ fun i _ => towards_value xs w v i).symm
  rw [List.getElem?_map]
  cases env[a]? <;> rfl

private theorem towards_read {t : Tape} {j : Nat} {d : Datum Moving}
    (h : (t.values (towards xs w v))[j]?.join = some d) : (t.values xs)[j]?.join = some (d.map Moving.value) := by
  rw [towards_values xs w v, List.getElem?_map]
  cases e : (t.values (towards xs w v))[j]? with
  | none => simp [e] at h
  | some o =>
    simp only [e, Option.join_some] at h
    simp [h]

-- A node that does not use input w stands still.
private theorem inactive (t : Tape) (last j : Nat) (le : j ≤ last)
    (h : (depends w (t.nodes.take (last+1))).getD j false = false) :
    (t.values (towards xs w v))[j]?.join = (t.values xs)[j]?.join.map (Datum.map still) := by
  induction j using Nat.strongRecOn with
  | ind j ih =>
    cases at_ : t.nodes[j]? with
    | none =>
      have outside : t.length ≤ j := by simpa [Tape.nodes] using at_
      rw [List.getElem?_eq_none (by rwa [Tape.values_length]), List.getElem?_eq_none (by rwa [Tape.values_length])]
      rfl
    | some n =>
      have step := scan_at (fun before n => n == .input w || n.operands.any fun a => before.getD a false) []
        (t.nodes.take (last+1)) j
      simp only [List.length_nil, Nat.zero_add] at step
      rw [List.getElem?_take_of_lt (by omega), at_, Option.map_some] at step
      rw [List.getD_eq_getElem?_getD, depends, step] at h
      simp only [Option.getD_some, Bool.or_eq_false_iff, beq_eq_false_iff_ne, ne_eq, List.any_eq_false,
        Bool.not_eq_true] at h
      rw [node_value t _ j n at_, node_value t xs j n at_]
      refine preserves_still.value _ _ _ n (fun a mem => ?_) _ fun i same => ?_
      · rw [List.getElem?_take, List.getElem?_take]
        split
        · rename_i lt
          refine ih a lt (by omega) ?_
          have := h.2 a mem
          rwa [List.getD_eq_getElem?_getD, List.getElem?_take_of_lt lt, ← List.getD_eq_getElem?_getD] at this
        · rfl
      · refine towards_still xs w v i fun eq => h.1 ?_
        rw [same, eq]
end

/-! ## One step back -/

-- The gradient g of a node times the rates of its elements.
private def pair (g : Datum Rat) (x : Datum Moving) : Rat :=
  upTo (size x.shape) fun i => readZero g.elements i * (readZero x.elements i).rate

private def Still (x : Datum Moving) : Prop := ∀ i, (readZero x.elements i).rate = 0

private theorem still_map (x : Datum Rat) : Still (x.map still) := fun i => by
  rw [Datum.map, preserves_still.read]
  rfl

private theorem pair_still (g : Datum Rat) {x : Datum Moving} (h : Still x) : pair g x = 0 := by
  rw [pair, upTo_congr (g := fun _ => 0) fun i _ => by rw [h i, Rat.mul_zero], upTo_zero]

-- What the rates of an operand that is aligned with the shape s add, each with a factor.
private def share (s : Shape) (f : Nat → Rat) (x : Datum Moving) : Rat :=
  upTo (size s) fun i => f i * (x.at (align x.shape (coordinates s i))).rate

private theorem share_still (s : Shape) (f : Nat → Rat) {x : Datum Moving} (h : Still x) : share s f x = 0 := by
  rw [share, upTo_congr (g := fun _ => 0) fun i _ => by rw [Datum.at, h, Rat.mul_zero], upTo_zero]

private theorem share_same {s : Shape} {f : Nat → Rat} {x : Datum Moving} (c : Datum Rat) (shape : x.shape = s)
    (h : ∀ i < size s, readZero c.elements i = f i) : share s f x = pair c x := by
  subst shape
  exact upTo_congr fun i hi => by rw [read_self x i hi, h i hi]

private theorem share_congr (s : Shape) (x : Datum Moving) {f g : Nat → Rat} (h : ∀ i < size s, f i = g i) :
    share s f x = share s g x := upTo_congr fun i hi => by rw [h i hi]

private theorem whole_pair {c : Datum Rat} {x : Datum Moving} (same : c.shape = x.shape) :
    x.shape.length ≤ c.shape.length ∧ share c.shape (readZero c.elements) x = pair c x :=
  ⟨by rw [same]; exact Nat.le_refl _, share_same c same.symm fun _ _ => rfl⟩

-- Adding the columns of a contribution does not change what it gives: each element of x
-- has one rate, whichever row it was used in.
private theorem reduced_pair {c d : Datum Rat} {x : Datum Moving} {ops : List Unary}
    (h : reduced c.shape x.shape = some ops) (le : x.shape.length ≤ c.shape.length)
    (run : ops.foldlM (fun x op => x.unary op) c = some d) :
    d.shape = x.shape ∧ pair d x = share c.shape (readZero c.elements) x := by
  obtain ⟨shape, rows, whole, elements⟩ := reduced_elements h run
  refine ⟨shape, ?_⟩
  have read : share c.shape (readZero c.elements) x = upTo rows fun p => upTo (size x.shape) fun q =>
      readZero c.elements (p * size x.shape + q) * (readZero x.elements q).rate := by
    rw [share, upTo_congr (g := fun i => readZero c.elements i * (readZero x.elements (i % size x.shape)).rate)
      fun i hi => by rw [Datum.at, reduced_align h le i hi], whole, upTo_rows]
    refine upTo_congr fun p _ => upTo_congr fun q hq => ?_
    rw [Nat.mul_comm p, Nat.mul_add_mod, Nat.mod_eq_of_lt hq]
  rw [read, upTo_swap, pair]
  refine upTo_congr fun q hq => ?_
  have column : readZero d.elements q = upTo rows fun p => readZero c.elements (p * size x.shape + q) := by
    rw [elements q hq]
    split
    · rename_i one
      rw [one, upTo, upTo, Nat.zero_mul, Nat.zero_add]
      grind
    · exact additive_id.total ..
  rw [column, Rat.mul_comm, ← upTo_mul]
  exact upTo_congr fun p _ => Rat.mul_comm ..

private theorem value_at (x : Datum Moving) (cs : List Nat) : (x.map Moving.value).at cs = (x.at cs).value := by
  rw [Datum.at, Datum.map, preserves_value.read]
  rfl

private theorem add_rule {x y d : Datum Moving} (h : x.binary (.each .add) y = some d) (g : Datum Rat) :
    pair g d = share d.shape (readZero g.elements) x + share d.shape (readZero g.elements) y := by
  rw [pair, share, share, ← upTo_add]
  refine upTo_congr fun i hi => ?_
  rw [(each_elements h).2 i hi]
  exact Rat.mul_add ..

private theorem sub_rule {x y d : Datum Moving} (h : x.binary (.each .sub) y = some d) (g : Datum Rat) :
    pair g d = share d.shape (readZero g.elements) x + share d.shape (fun i => readZero g.elements i * -1) y := by
  rw [pair, share, share, ← upTo_add]
  refine upTo_congr fun i hi => ?_
  rw [(each_elements h).2 i hi]
  show _ * (_ - _ : Rat) = _
  grind

private theorem mul_rule {x y d : Datum Moving} (h : x.binary (.each .mul) y = some d) (g : Datum Rat) :
    pair g d =
      share d.shape (fun i => readZero g.elements i *
        (y.map Moving.value).at (align y.shape (coordinates d.shape i))) x +
      share d.shape (fun i => readZero g.elements i *
        (x.map Moving.value).at (align x.shape (coordinates d.shape i))) y := by
  rw [pair, share, share, ← upTo_add]
  refine upTo_congr fun i hi => ?_
  rw [(each_elements h).2 i hi, value_at, value_at]
  show _ * (_ * _ + _ * _ : Rat) = _
  grind

-- g * y has the shape of g and its elements are products.
private theorem mul_part {g y c : Datum Rat} (h : g.binary (.each .mul) y = some c) (shape : c.shape = g.shape) :
    ∀ i < size g.shape, readZero c.elements i =
      readZero g.elements i * y.at (align y.shape (coordinates g.shape i)) := by
  intro i hi
  rw [(each_elements h).2 i (by rwa [shape]), shape, read_self g i hi]
  rfl

private theorem matmul_rule {x y d : Datum Moving} {g : Datum Rat} (h : x.binary .matmul y = some d)
    (shape : g.shape = d.shape) {x' y' cx cy : Datum Rat}
    (hy : (y.map Moving.value).unary (.transpose [1, 0]) = some y') (hcx : g.binary .matmul y' = some cx)
    (hx : (x.map Moving.value).unary (.transpose [1, 0]) = some x') (hcy : x'.binary .matmul g = some cy) :
    pair g d = pair cx x + pair cy y := by
  obtain ⟨m, k, n, sx, sy, sd, elements⟩ := matmul_elements h
  have dy : ∀ i j, readZero (y.map Moving.value).elements (i*n+j) = (readZero y.elements (i*n+j)).value :=
    fun i j => preserves_value.read _ _
  have dx : ∀ i j, readZero (x.map Moving.value).elements (i*k+j) = (readZero x.elements (i*k+j)).value :=
    fun i j => preserves_value.read _ _
  obtain ⟨sy', ey⟩ := transpose_elements (x := y.map Moving.value) sy hy
  obtain ⟨sx', ex⟩ := transpose_elements (x := x.map Moving.value) sx hx
  obtain ⟨m', n', k', s1, s2, _, ecx⟩ := matmul_elements hcx
  obtain ⟨k'', m'', n'', s4, s5, _, ecy⟩ := matmul_elements hcy
  rw [shape, sd] at s1 s5
  rw [sy'] at s2
  rw [sx'] at s4
  simp only [List.cons.injEq, and_true] at s1 s2 s4 s5
  obtain ⟨rfl, rfl⟩ := s1
  obtain ⟨_, rfl⟩ := s2
  obtain ⟨rfl, rfl⟩ := s4
  obtain ⟨_, rfl⟩ := s5
  have out : ∀ (r : Rat), (Arith.add.apply r zero : Rat) = r := fun r => by
    show r + _ = r
    rw [show (zero : Rat) = 0 from exact_zero]; grind
  have left : pair cx x = upTo m fun i => upTo k fun l => upTo n fun j =>
      readZero g.elements (i*n+j) * ((readZero x.elements (i*k+l)).rate * (readZero y.elements (l*n+j)).value) := by
    rw [pair, sx, size, size, size, Nat.mul_one, upTo_rows]
    refine upTo_congr fun i hi => upTo_congr fun l hl => ?_
    rw [ecx i hi l hl, out, additive_id.fold, Rat.mul_comm, ← upTo_mul]
    refine upTo_congr fun j hj => ?_
    rw [ey j hj l hl, dy]
    show _ * (_ * _ : Rat) = _
    grind
  have right : pair cy y = upTo k fun l => upTo n fun j => upTo m fun i =>
      readZero g.elements (i*n+j) * ((readZero x.elements (i*k+l)).value * (readZero y.elements (l*n+j)).rate) := by
    rw [pair, sy, size, size, size, Nat.mul_one, upTo_rows]
    refine upTo_congr fun l hl => upTo_congr fun j hj => ?_
    rw [ecy l hl j hj, out, additive_id.fold, Rat.mul_comm, ← upTo_mul]
    refine upTo_congr fun i hi => ?_
    rw [ex l hl i hi, dx]
    show _ * (_ * _ : Rat) = _
    grind
  have whole : pair g d = upTo m fun i => upTo n fun j => upTo k fun l =>
      readZero g.elements (i*n+j) * ((readZero x.elements (i*k+l)).rate * (readZero y.elements (l*n+j)).value) +
      readZero g.elements (i*n+j) * ((readZero x.elements (i*k+l)).value * (readZero y.elements (l*n+j)).rate) := by
    rw [pair, sd, size, size, size, Nat.mul_one, upTo_rows]
    refine upTo_congr fun i hi => upTo_congr fun j hj => ?_
    rw [elements i hi j hj, additive_rate.add, additive_rate.zero, additive_rate.fold, Rat.add_zero, ← upTo_mul]
    refine upTo_congr fun l _ => ?_
    show _ * (_ * _ + _ * _ : Rat) = _
    grind
  rw [whole, left, right]
  simp only [upTo_add]
  congr 1
  · exact upTo_congr fun i _ => upTo_swap ..
  · rw [upTo_congr fun i _ => upTo_swap .., upTo_swap]
    exact upTo_congr fun l _ => upTo_swap ..

private theorem transpose_exists [Arithmetic α] {x : Datum α} {m n : Nat} (shape : x.shape = [m, n]) :
    ∃ d, x.unary (.transpose [1, 0]) = some d ∧ d.shape = [n, m] := by
  have axes : [1, 0].Perm (List.range [m, n].length) := by
    rw [show List.range [m, n].length = [0, 1] from rfl]
    exact .swap ..
  exact ⟨_, by rw [Datum.unary, shape, Unary.shape, if_pos axes]; rfl, rfl⟩

private theorem matmul_exists {x y : Datum Rat} {m k n : Nat} (sx : x.shape = [m, k]) (sy : y.shape = [k, n]) :
    ∃ d, x.binary .matmul y = some d ∧ d.shape = [m, n] :=
  ⟨_, by rw [Datum.binary, sx, sy, Binary.shape, if_pos ⟨rfl, rfl⟩]; rfl, rfl⟩

private theorem sum_rule {x d : Datum Moving} {g c : Datum Rat} (h : x.unary .sum = some d)
    (shape : g.shape = d.shape) (hc : g.unary (.broadcast x.shape) = some c) : pair g d = pair c x := by
  obtain ⟨sd, element⟩ := sum_elements h
  obtain ⟨_, same⟩ := repeat_elements (shape.trans sd) hc
  rw [pair, sd, size, upTo, upTo, element, additive_rate.total, Rat.zero_add, ← upTo_mul, pair]
  exact upTo_congr fun i hi => by rw [same i hi]

/-! ## The nodes that are added -/

private theorem run_bind {f : β → Build γ} {x : Build β} {t : Tape} {r : γ × Tape} (h : (x >>= f) t = some r) :
    ∃ b u, x t = some (b, u) ∧ f b u = some r := by
  have run : (x >>= f) t = (x t).bind fun r => f r.1 r.2 := rfl
  rw [run, Option.bind_eq_some_iff] at h
  obtain ⟨⟨b, u⟩, first, rest⟩ := h
  exact ⟨b, u, first, rest⟩

private theorem run_pure {a b : β} {t u : Tape} (h : (pure a : Build β) t = some (b, u)) : a = b ∧ t = u := by
  have run : (pure a : Build β) t = some (a, t) := rfl
  rw [run] at h
  simpa using h

private theorem run_get {f : Tape → Build γ} {t : Tape} : ((get : Build Tape) >>= f) t = f t t := rfl

section
variable (xs : List (Datum Rat))

-- On any later tape the part is a node, and its elements times the rates of those of x
-- that they belong to are S. If x was repeated, several belong to the same one.
private def Gives (t : Tape) (part : Build Nat) (x : Datum Moving) (S : Rat) : Prop :=
  ∀ u c z, t.Before u → u.Valued xs → part u = some (c, z) →
    u.Before z ∧ z.Valued xs ∧ ∃ C, (z.values xs)[c]?.join = some C ∧ x.shape.length ≤ C.shape.length ∧
      share C.shape (readZero C.elements) x = S

variable {xs}

private theorem Gives.later {t u : Tape} {part : Build Nat} {x : Datum Moving} {S : Rat} (h : Gives xs t part x S)
    (before : t.Before u) : Gives xs u part x S :=
  fun z c z' more => h z c z' (before.trans more)

private theorem push_step {u z : Tape} {c : Nat} {n : Node} (valued : u.Valued xs)
    (h : push .f32 (xs.map Datum.shape) n u = some (c, z)) :
    u.Before z ∧ z.Valued xs ∧ ∃ d, n.value xs (u.values xs) = some d ∧ (z.values xs)[c]?.join = some d :=
  push_value (α := Rat) rfl valued h

private theorem gives_pure {t : Tape} {g : Nat} {G : Datum Rat} {x : Datum Moving} {S : Rat}
    (at_ : (t.values xs)[g]?.join = some G) (le : x.shape.length ≤ G.shape.length)
    (same : share G.shape (readZero G.elements) x = S) :
    Gives xs t (pure g) x S := by
  intro u c z before valued h
  obtain ⟨rfl, rfl⟩ := run_pure h
  exact ⟨.refl u, valued, G, Tape.values_before before xs _ _ at_, le, same⟩

private theorem gives_binary {t : Tape} {op : Binary} {a b : Nat} {A B : Datum Rat} {x : Datum Moving} {S : Rat}
    (ha : (t.values xs)[a]?.join = some A) (hb : (t.values xs)[b]?.join = some B)
    (same : ∀ C, A.binary op B = some C → x.shape.length ≤ C.shape.length ∧
      share C.shape (readZero C.elements) x = S) :
    Gives xs t (push .f32 (xs.map Datum.shape) (.binary op a b)) x S := by
  intro u c z before valued h
  obtain ⟨more, valued, C, value, at_⟩ := push_step valued h
  simp only [Node.value, Tape.values_before before xs _ _ ha, Tape.values_before before xs _ _ hb] at value
  exact ⟨more, valued, C, at_, same C value⟩

-- The contributions of one node, which add up to S. The operands come before node i.
private def Fits (D : List (Option (Datum Moving))) (active : List Bool) (i : Nat) (t : Tape) :
    List (Nat × Build Nat) → Rat → Prop
  | [], S => S = 0
  | (a, part) :: rest, S => ∃ x A B, a < i ∧ D[a]?.join = some x ∧ Gives xs t part x A ∧
      (active.getD a false = false → A = 0) ∧ Fits D active i t rest B ∧ S = A + B

private theorem Fits.later {D : List (Option (Datum Moving))} {active : List Bool} {i : Nat} {t u : Tape}
    (before : t.Before u) {parts : List (Nat × Build Nat)} {S : Rat} (h : Fits (xs := xs) D active i t parts S) :
    Fits (xs := xs) D active i u parts S := by
  induction parts generalizing S with
  | nil => exact h
  | cons p rest ih =>
    obtain ⟨x, A, B, lt, at_, gives, still, more, rfl⟩ := h
    exact ⟨x, A, B, lt, at_, gives.later before, still, ih more, rfl⟩

private theorem fits_two {D : List (Option (Datum Moving))} {active : List Bool} {i a b : Nat} {t : Tape}
    {p q : Build Nat} {x y : Datum Moving} {A B S : Rat} (la : a < i) (lb : b < i)
    (ha : D[a]?.join = some x) (hb : D[b]?.join = some y)
    (ga : Gives xs t p x A) (gb : Gives xs t q y B) (sa : Still x → A = 0) (sb : Still y → B = 0)
    (still : ∀ a < i, ∀ x, D[a]?.join = some x → active.getD a false = false → Still x) (sum : S = A + B) :
    Fits (xs := xs) D active i t [(a, p), (b, q)] S :=
  ⟨x, A, B, la, ha, ga, fun h => sa (still a la x ha h),
    ⟨y, B, 0, lb, hb, gb, fun h => sb (still b lb y hb h), rfl, by grind⟩, sum⟩

-- The contributions of a node add up to what the node itself gives.
private theorem contributions_fit {w : Nat} {v : Datum Rat} {active : List Bool} {t u : Tape} {i g : Nat} {n : Node}
    {d : Datum Moving} {G : Datum Rat} {parts : List (Nat × Build Nat)} (before : t.Before u)
    (valued : t.Valued xs) (at_ : t.nodes[i]? = some n)
    (value : (t.values (towards xs w v))[i]?.join = some d)
    (still : ∀ a < i, ∀ x, (t.values (towards xs w v))[a]?.join = some x → active.getD a false = false → Still x)
    (grad : (u.values xs)[g]?.join = some G) (shape : G.shape = d.shape)
    (rule : contributions .f32 (xs.map Datum.shape) u.shapes g n = some parts) :
    Fits (xs := xs) (t.values (towards xs w v)) active i u parts (pair G d) := by
  have number {j : Nat} {x : Datum Moving} (h : (t.values (towards xs w v))[j]?.join = some x) :
      (u.values xs)[j]?.join = some (x.map Moving.value) :=
    Tape.values_before before xs _ _ (towards_read xs w v h)
  unfold contributions at rule
  split at rule
  · obtain rfl := Option.some.inj rule
    rw [node_value t _ i _ at_] at value
    obtain rfl := Option.some.inj value
    refine pair_still _ fun k => ?_
    cases k <;> rfl
  · obtain rfl := Option.some.inj rule
    obtain ⟨x, y, la, lb, hx, hy, op⟩ := binary_node at_ value
    have fits := (each_elements op).1
    exact fits_two la lb hx hy (gives_pure grad (shape ▸ (broadcast_left fits).2) (shape ▸ rfl))
      (gives_pure grad (shape ▸ (broadcast_right fits).2) (shape ▸ rfl))
      (share_still _ _) (share_still _ _) still (add_rule op G)
  · obtain rfl := Option.some.inj rule
    obtain ⟨x, y, la, lb, hx, hy, op⟩ := binary_node at_ value
    have fits := (each_elements op).1
    refine fits_two la lb hx hy (gives_pure grad (shape ▸ (broadcast_left fits).2) (shape ▸ rfl)) ?_
      (share_still _ _) (share_still _ _) still (sub_rule op G)
    · intro z c z' later valued h
      obtain ⟨k, z1, first, second⟩ := run_bind h
      obtain ⟨b1, valued, K, hk, hk'⟩ := push_step valued first
      obtain rfl := Option.some.inj hk
      obtain ⟨b2, valued, C, hc, hc'⟩ := push_step valued second
      simp only [Node.value, Tape.values_before (later.trans b1) xs _ _ grad, hk'] at hc
      have wide : C.shape = G.shape := by
        have := (each_elements hc).1
        rw [show (scalar (Arithmetic.word minusOne : Rat)).shape = [] from rfl, broadcast_scalar] at this
        exact (Option.some.inj this).symm
      refine ⟨b1.trans b2, valued, C, hc', by rw [wide, shape]; exact (broadcast_right fits).2, ?_⟩
      rw [wide, shape]
      refine share_congr _ _ fun j hj => ?_
      rw [mul_part hc wide j (by rwa [shape])]
      exact congrArg _ exact_minusOne
  · obtain rfl := Option.some.inj rule
    obtain ⟨x, y, la, lb, hx, hy, op⟩ := binary_node at_ value
    have fits := (each_elements op).1
    refine fits_two la lb hx hy (gives_binary grad (number hy) fun C hc => ?_)
      (gives_binary grad (number hx) fun C hc => ?_)
      (share_still _ _) (share_still _ _) still (mul_rule op G)
    · have wide : C.shape = d.shape := by
        have := (each_elements hc).1
        rw [shape, show (y.map Moving.value).shape = y.shape from rfl, (broadcast_right fits).1] at this
        exact (Option.some.inj this).symm
      refine ⟨by rw [wide]; exact (broadcast_left fits).2, ?_⟩
      rw [wide]
      refine share_congr _ _ fun j hj => ?_
      rw [mul_part hc (by rw [wide, shape]) j (by rwa [shape]), shape]
      rfl
    · have wide : C.shape = d.shape := by
        have := (each_elements hc).1
        rw [shape, show (x.map Moving.value).shape = x.shape from rfl, (broadcast_left fits).1] at this
        exact (Option.some.inj this).symm
      refine ⟨by rw [wide]; exact (broadcast_right fits).2, ?_⟩
      rw [wide]
      refine share_congr _ _ fun j hj => ?_
      rw [mul_part hc (by rw [wide, shape]) j (by rwa [shape]), shape]
      rfl
  · obtain rfl := Option.some.inj rule
    obtain ⟨x, y, la, lb, hx, hy, op⟩ := binary_node at_ value
    obtain ⟨m, k, n, sx, sy, sd, _⟩ := matmul_elements op
    obtain ⟨y', hy', sy'⟩ := transpose_exists (x := y.map Moving.value) sy
    obtain ⟨x', hx', sx'⟩ := transpose_exists (x := x.map Moving.value) sx
    obtain ⟨cx, hcx, scx⟩ := matmul_exists (shape.trans sd) sy'
    obtain ⟨cy, hcy, scy⟩ := matmul_exists sx' (shape.trans sd)
    refine fits_two la lb hx hy ?_ ?_ (pair_still _) (pair_still _) still
      (matmul_rule op shape hy' hcx hx' hcy)
    · intro z c z' later valued h
      obtain ⟨j, z1, first, second⟩ := run_bind h
      obtain ⟨b1, valued, K, hk, hk'⟩ := push_step valued first
      simp only [Node.value, Tape.values_before later xs _ _ (number hy), Option.bind_some, hy',
        Option.some.injEq] at hk
      subst hk
      obtain ⟨b2, valued, C, hc, hc'⟩ := push_step valued second
      simp only [Node.value, Tape.values_before (later.trans b1) xs _ _ grad, hk', hcx, Option.some.injEq] at hc
      subst hc
      exact ⟨b1.trans b2, valued, _, hc', whole_pair (scx.trans sx.symm)⟩
    · intro z c z' later valued h
      obtain ⟨j, z1, first, second⟩ := run_bind h
      obtain ⟨b1, valued, K, hk, hk'⟩ := push_step valued first
      simp only [Node.value, Tape.values_before later xs _ _ (number hx), Option.bind_some, hx',
        Option.some.injEq] at hk
      subst hk
      obtain ⟨b2, valued, C, hc, hc'⟩ := push_step valued second
      simp only [Node.value, Tape.values_before (later.trans b1) xs _ _ grad, hk', hcy, Option.some.injEq] at hc
      subst hc
      exact ⟨b1.trans b2, valued, _, hc', whole_pair (scy.trans sy.symm)⟩
  · rename_i a
    obtain ⟨x, la, hx, op⟩ := unary_node at_ value
    have inside : a < t.length := value_inside hx
    have known : u.shapes[a]?.join = some x.shape := by
      rw [before_shapes before inside, valued_get valued, towards_read xs w v hx]
      rfl
    rw [known, Option.map_some] at rule
    obtain rfl := Option.some.inj rule
    refine ⟨x, pair G d, 0, la, hx, ?_, fun h => ?_, rfl, by grind⟩
    · intro z c z' later valued h
      obtain ⟨more, valued, C, hc, hc'⟩ := push_step valued h
      simp only [Node.value, Tape.values_before later xs _ _ grad, Option.bind_some] at hc
      have same : C.shape = x.shape := (repeat_elements (shape.trans (sum_elements op).1) hc).1
      exact ⟨more, valued, C, hc', sum_rule op shape hc ▸ whole_pair same⟩
    · have rest := still a la x hx h
      obtain ⟨sd, element⟩ := sum_elements op
      rw [pair, sd, size, upTo, upTo, element, additive_rate.total,
        upTo_congr (g := fun _ => 0) fun i _ => rest i, upTo_zero]
      grind
  · contradiction

/-! ## The pass -/

-- What the gradient of node j adds to the rate of the loss.
private def amount (V : List (Option (Datum Rat))) (D : List (Option (Datum Moving))) (known : Gradients) (j : Nat) :
    Rat :=
  match (known j).bind fun g => V[g]?.join, D[j]?.join with
  | some G, some x => pair G x
  | _, _ => 0

-- Each gradient has a value, with the shape of its node.
private def Good (V : List (Option (Datum Rat))) (D : List (Option (Datum Moving))) (known : Gradients) : Prop :=
  ∀ j g, known j = some g → ∃ G x, V[g]?.join = some G ∧ D[j]?.join = some x ∧ G.shape = x.shape

private theorem amount_known {V : List (Option (Datum Rat))} {D : List (Option (Datum Moving))} {known : Gradients}
    {j g : Nat} {G : Datum Rat} {x : Datum Moving} (h : known j = some g) (hG : V[g]?.join = some G)
    (hx : D[j]?.join = some x) : amount V D known j = pair G x := by
  simp only [amount, h, Option.bind_some, hG, hx]

private theorem amount_none {V : List (Option (Datum Rat))} {D : List (Option (Datum Moving))} {known : Gradients}
    {j : Nat} (h : known j = none) : amount V D known j = 0 := by
  simp only [amount, h, Option.bind_none]

private theorem Good.later {D : List (Option (Datum Moving))} {known : Gradients} {u z : Tape}
    (h : Good (u.values xs) D known) (before : u.Before z) : Good (z.values xs) D known := by
  intro j g k
  obtain ⟨G, x, hG, rest⟩ := h j g k
  exact ⟨G, x, Tape.values_before before xs _ _ hG, rest⟩

private theorem amount_later {D : List (Option (Datum Moving))} {known : Gradients} {u z : Tape}
    (h : Good (u.values xs) D known) (before : u.Before z) (j : Nat) :
    amount (z.values xs) D known j = amount (u.values xs) D known j := by
  cases k : known j with
  | none => rw [amount_none k, amount_none k]
  | some g =>
    obtain ⟨G, x, hG, hx, _⟩ := h j g k
    rw [amount_known k hG hx, amount_known k (Tape.values_before before xs _ _ hG) hx]

private theorem pair_add {g c s : Datum Rat} {x : Datum Moving} (hg : g.shape = x.shape) (hc : c.shape = x.shape)
    (h : g.binary (.each .add) c = some s) : s.shape = x.shape ∧ pair s x = pair g x + pair c x := by
  obtain ⟨shape, elements⟩ := each_elements h
  rw [hg, hc, broadcast_self, Option.some.injEq] at shape
  refine ⟨shape.symm, ?_⟩
  rw [pair, pair, pair, ← upTo_add]
  refine upTo_congr fun i hi => ?_
  rw [elements i (by rwa [← shape]), ← shape]
  have eg := read_self g i (by rwa [hg])
  have ec := read_self c i (by rwa [hc])
  rw [hg] at eg ⊢
  rw [hc] at ec ⊢
  rw [eg, ec]
  exact Rat.add_mul ..

private theorem contribute_step {w : Nat} {v : Datum Rat} {active : List Bool} {t u z : Tape}
    {known known' : Gradients} {a : Nat} {part : Build Nat} {x : Datum Moving} {S : Rat} (before : t.Before u)
    (valued : t.Valued xs) (valued' : u.Valued xs) (good : Good (u.values xs) (t.values (towards xs w v)) known)
    (hx : (t.values (towards xs w v))[a]?.join = some x) (gives : Gives xs u part x S)
    (still : active.getD a false = false → S = 0)
    (run : contribute .f32 (xs.map Datum.shape) active known a part u = some (known', z)) :
    u.Before z ∧ z.Valued xs ∧ Good (z.values xs) (t.values (towards xs w v)) known' ∧
      ∀ k, a < k → upTo k (amount (z.values xs) (t.values (towards xs w v)) known') =
        upTo k (amount (u.values xs) (t.values (towards xs w v)) known) + S := by
  unfold contribute at run
  split at run
  · obtain ⟨c, u1, first, run⟩ := run_bind run
    obtain ⟨b0, v0, W, hW, le, whole⟩ := gives u c u1 (.refl u) valued' first
    rw [run_get] at run
    have sW : u1.shapes[c]?.join = some W.shape := by rw [valued_get v0, hW]; rfl
    have sx : u1.shapes[a]?.join = some x.shape := by
      rw [before_shapes (before.trans b0) (value_inside hx), valued_get valued, towards_read xs w v hx]
      rfl
    dsimp only at run
    rw [sW, sx] at run
    dsimp only at run
    cases columns : reduced W.shape x.shape with
    | none => rw [columns] at run; contradiction
    | some ops =>
    rw [columns] at run
    dsimp only at run
    have agree := unary_agrees .f32 xs rfl ops u1 v0 c W hW
    obtain ⟨c, u2, middle, run⟩ := run_bind run
    rw [middle] at agree
    obtain ⟨C, adds, b0', v1, hC⟩ : ∃ C, ops.foldlM (fun x op => x.unary op) W = some C ∧ u1.Before u2 ∧
        u2.Valued xs ∧ (u2.values xs)[c]?.join = some C := by
      generalize ops.foldlM (fun x op => x.unary op) W = y at agree
      cases y with
      | none => exact agree.elim
      | some C => exact ⟨C, rfl, agree⟩
    obtain ⟨shape, same⟩ := reduced_pair columns le adds
    rw [whole] at same
    have b1 := b0.trans b0'
    have good1 := good.later b1
    -- The new gradient of a, whether there was one before or not.
    have new : ∃ s, known' = (fun i => if i = a then some s else known i) ∧ u2.Before z ∧ z.Valued xs ∧
        ∃ N, (z.values xs)[s]?.join = some N ∧ N.shape = x.shape ∧
        pair N x = amount (u.values xs) (t.values (towards xs w v)) known a + S := by
      cases k : known a with
      | none =>
        rw [k] at run
        obtain ⟨s, u2, second, run⟩ := run_bind run
        obtain ⟨rfl, rfl⟩ := run_pure second
        obtain ⟨rfl, rfl⟩ := run_pure run
        exact ⟨c, rfl, .refl _, v1, C, hC, shape, by rw [amount_none k, same]; grind⟩
      | some g =>
        rw [k] at run
        obtain ⟨s, u2, second, run⟩ := run_bind run
        obtain ⟨rfl, rfl⟩ := run_pure run
        obtain ⟨b2, v2, N, value, hN⟩ := push_step v1 second
        obtain ⟨G, x', hG, hx', sG⟩ := good a g k
        rw [hx] at hx'
        obtain rfl := Option.some.inj hx'
        simp only [Node.value, Tape.values_before b1 xs _ _ hG, hC] at value
        obtain ⟨sN, sum⟩ := pair_add sG shape value
        exact ⟨s, rfl, b2, v2, N, hN, sN, by rw [amount_known k hG hx, sum, same]⟩
    obtain ⟨s, rfl, b2, v2, N, hN, sN, sum⟩ := new
    refine ⟨b1.trans b2, v2, ?_, fun k lt => ?_⟩
    · intro j g h
      dsimp only at h
      split at h
      · rename_i eq
        subst eq
        obtain rfl := Option.some.inj h
        exact ⟨N, x, hN, hx, sN⟩
      · exact (good1.later b2) j g h
    · rw [upTo_congr (g := fun j => if j = a then pair N x else
          amount (u.values xs) (t.values (towards xs w v)) known j) fun j _ => ?_, upTo_change k a lt, sum]
      · grind
      · dsimp only
        split
        · rename_i eq
          subst eq
          exact amount_known (by simp) hN hx
        · rename_i ne
          rw [← amount_later good (b1.trans b2) j]
          simp only [amount, if_neg ne]
  · rename_i off
    obtain ⟨rfl, rfl⟩ := run_pure run
    refine ⟨.refl _, valued', good, fun k _ => ?_⟩
    rw [still (by simpa using off)]
    grind

private theorem parts_step {w : Nat} {v : Datum Rat} {active : List Bool} {t z : Tape} {i : Nat} {known' : Gradients}
    (valued : t.Valued xs) (parts : List (Nat × Build Nat)) (u : Tape) (known : Gradients) (S : Rat)
    (before : t.Before u) (valued' : u.Valued xs) (good : Good (u.values xs) (t.values (towards xs w v)) known)
    (fits : Fits (xs := xs) (t.values (towards xs w v)) active i u parts S)
    (run : (parts.foldlM (fun known (a, part) => contribute .f32 (xs.map Datum.shape) active known a part) known :
      Build Gradients) u = some (known', z)) :
    u.Before z ∧ z.Valued xs ∧ Good (z.values xs) (t.values (towards xs w v)) known' ∧
      upTo i (amount (z.values xs) (t.values (towards xs w v)) known') =
        upTo i (amount (u.values xs) (t.values (towards xs w v)) known) + S := by
  induction parts generalizing u known S with
  | nil =>
    obtain ⟨rfl, rfl⟩ := run_pure run
    obtain rfl : S = 0 := fits
    exact ⟨.refl _, valued', good, by grind⟩
  | cons p rest ih =>
    rw [List.foldlM_cons] at run
    obtain ⟨k1, u1, first, run⟩ := run_bind run
    obtain ⟨x, A, B, lt, hx, gives, still, more, rfl⟩ := fits
    obtain ⟨b1, v1, good1, sum⟩ := contribute_step before valued valued' good hx gives still first
    obtain ⟨b2, v2, good2, sum'⟩ := ih u1 k1 B (before.trans b1) v1 good1 (more.later b1) run
    exact ⟨b1.trans b2, v2, good2, by rw [sum', sum i lt]; grind⟩

private theorem visit_run (e : Element) (inputs : List Shape) (active : List Bool) (known : Gradients) (i : Nat)
    (u : Tape) : visit e inputs active known i u =
      match known i, active.getD i false, u.nodes[i]? with
      | some g, true, some n =>
        match contributions e inputs u.shapes g n with
        | some parts => (parts.foldlM (fun known (a, part) => contribute e inputs active known a part) known :
            Build Gradients) u
        | none => none
      | _, _, _ => some (known, u) := by
  unfold visit
  rw [run_get]
  cases known i <;> cases active.getD i false <;> cases u.nodes[i]? <;> try rfl
  dsimp only
  rw [run_get]
  cases contributions e inputs u.shapes _ _ <;> rfl

-- The turn of node i: what it has goes to the nodes before it.
private theorem visit_step {w last i : Nat} {v : Datum Rat} {t u z : Tape} {known known' : Gradients}
    (le : i ≤ last) (before : t.Before u) (valued : t.Valued xs) (valued' : u.Valued xs)
    (good : Good (u.values xs) (t.values (towards xs w v)) known)
    (run : visit .f32 (xs.map Datum.shape) (depends w (t.nodes.take (last+1))) known i u = some (known', z)) :
    u.Before z ∧ z.Valued xs ∧ Good (z.values xs) (t.values (towards xs w v)) known' ∧
      upTo i (amount (z.values xs) (t.values (towards xs w v)) known') =
        upTo (i+1) (amount (u.values xs) (t.values (towards xs w v)) known) := by
  have still : ∀ a ≤ last, ∀ x, (t.values (towards xs w v))[a]?.join = some x →
      (depends w (t.nodes.take (last+1))).getD a false = false → Still x := by
    intro a la x hx off
    rw [inactive xs w v t last a la off, Option.map_eq_some_iff] at hx
    obtain ⟨y, _, rfl⟩ := hx
    exact still_map y
  rw [upTo]
  rw [visit_run] at run
  split at run
  · rename_i g n hg on hn
    obtain ⟨G, d, hG, hd, shape⟩ := good i g hg
    rw [before_nodes before (value_inside hd)] at hn
    split at run
    · rename_i parts rule
      rw [amount_known hg hG hd]
      exact parts_step valued parts u known _ before valued' good
        (contributions_fit before valued hn hd (fun a lt => still a (by omega)) hG shape rule) run
    · contradiction
  · rename_i other
    obtain ⟨rfl, rfl⟩ : known = known' ∧ u = z := by simpa using run
    refine ⟨.refl _, valued', good, ?_⟩
    have none_ : amount (u.values xs) (t.values (towards xs w v)) known i = 0 := by
      cases k : known i with
      | none => exact amount_none k
      | some g =>
        obtain ⟨G, d, hG, hd, _⟩ := good i g k
        rw [amount_known k hG hd]
        refine pair_still _ (still i le d hd ?_)
        cases on : (depends w (t.nodes.take (last+1))).getD i false with
        | false => rfl
        | true =>
          have inside : i < u.nodes.length := by
            have := value_inside (Tape.values_before before _ _ _ hd)
            simpa [Tape.nodes] using this
          exact absurd (List.getElem?_eq_getElem inside) (other _ _ k on)
    rw [none_]
    grind

private theorem turns_step {w last p : Nat} {v : Datum Rat} {t z : Tape} {known' : Gradients}
    (valued : t.Valued xs) (n : Nat) (le : n = 0 ∨ p + n ≤ last + 1) (u : Tape) (known : Gradients)
    (before : t.Before u) (valued' : u.Valued xs)
    (good : Good (u.values xs) (t.values (towards xs w v)) known)
    (run : (List.range' p n).reverse.foldlM
      (visit .f32 (xs.map Datum.shape) (depends w (t.nodes.take (last+1)))) known u = some (known', z)) :
    u.Before z ∧ z.Valued xs ∧ Good (z.values xs) (t.values (towards xs w v)) known' ∧
      upTo p (amount (z.values xs) (t.values (towards xs w v)) known') =
        upTo (p+n) (amount (u.values xs) (t.values (towards xs w v)) known) := by
  induction n generalizing u known with
  | zero =>
    obtain ⟨rfl, rfl⟩ := run_pure run
    exact ⟨.refl _, valued', good, rfl⟩
  | succ n ih =>
    rw [List.range'_1_concat, List.reverse_append, List.reverse_cons, List.reverse_nil, List.nil_append,
      List.singleton_append, List.foldlM_cons] at run
    obtain ⟨k1, u1, first, run⟩ := run_bind run
    obtain ⟨b1, v1, good1, sum⟩ := visit_step (by omega) before valued valued' good first
    obtain ⟨b2, v2, good2, sum'⟩ := ih (by omega) u1 k1 (before.trans b1) v1 good1 run
    exact ⟨b1.trans b2, v2, good2, by rw [sum', sum]; rfl⟩
end

/-! ## The gradient -/

private theorem upTo_one {n a : Nat} {f : Nat → Rat} (h : a < n) (others : ∀ i < n, i ≠ a → f i = 0) :
    upTo n f = f a := by
  rw [upTo_congr (g := fun i => if i = a then f a else 0) fun i hi => ?_, upTo_change n a h (fun _ => 0), upTo_zero]
  · grind
  · dsimp only
    split
    · rename_i eq; rw [eq]
    · rename_i ne; exact others i hi ne

private theorem scalar_of [Arithmetic α] (d : Datum α) (h : d.shape = []) : d = scalar (readZero d.elements 0) := by
  obtain ⟨s, xs, sized⟩ := d
  subst h
  match xs, sized with
  | [x], _ => rfl

private theorem input_value [Arithmetic α] {t : Tape} {inputs : List Shape} (begins : (start inputs).Before t)
    (args : List (Datum α)) (i : Nat) (h : i < inputs.length) : (t.values args)[i]?.join = args[i]? := by
  refine node_value t args i (.input i) ?_
  rw [before_nodes begins (by simpa [start] using h)]
  simp [Tape.nodes, start, List.getElem?_eq_getElem h]

-- The gradient of a loss is the one of calculus, if nothing is rounded. Whatever the
-- rates v of the elements of input w are, the loss changes at the sum of the products of
-- the gradient and v. The pass only adds nodes, so the loss has its value as before.
theorem gradient_exact (xs : List (Datum Rat)) (loss w : Nat) (t u : Tape) (g : Nat)
    (begins : (start (xs.map Datum.shape)).Before t) (valued : t.Valued xs)
    (built : gradient .f32 (xs.map Datum.shape) loss w t = some (g, u)) :
    t.Before u ∧ u.Valued xs ∧ ∃ x G, xs[w]? = some x ∧ (u.values xs)[g]?.join = some G ∧ G.shape = x.shape ∧
      ∀ v : Datum Rat, v.shape = x.shape →
        ∃ l, (t.values (towards xs w v))[loss]?.join = some (scalar l) ∧ l.rate = G.dot v := by
  -- The nodes do not depend on the rates, but the invariant does.
  suffices h : ∀ v : Datum Rat, t.Before u ∧ u.Valued xs ∧ ∃ x G, xs[w]? = some x ∧
      (u.values xs)[g]?.join = some G ∧ G.shape = x.shape ∧
      ∃ l, (t.values (towards xs w v))[loss]?.join = some (scalar l) ∧ l.rate = G.dot v by
    obtain ⟨before, valued', x, G, hx, hG, shape, _⟩ := h (scalar 0)
    refine ⟨before, valued', x, G, hx, hG, shape, fun v _ => ?_⟩
    obtain ⟨_, _, _, G', _, hG', _, rest⟩ := h v
    rw [hG] at hG'
    obtain rfl := Option.some.inj hG'
    exact rest
  intro v
  unfold gradient at built
  rw [run_get] at built
  dsimp only at built
  obtain ⟨s, hs⟩ : ∃ s, t.shapes[w]?.join = some s := by
    cases hs : t.shapes[w]?.join with
    | none => rw [hs] at built; contradiction
    | some s => exact ⟨s, rfl⟩
  rw [hs] at built
  dsimp only at built
  split at built
  case isFalse => contradiction
  rename_i fits
  obtain ⟨_, inside, hl⟩ := fits
  rw [List.length_map] at inside
  rw [run_get] at built
  obtain ⟨first, u1, h1, built⟩ := run_bind built
  obtain ⟨known, u2, h2, built⟩ := run_bind built
  obtain ⟨b1, v1, O, hO, hO'⟩ := push_step valued h1
  obtain rfl := Option.some.inj hO
  -- The loss.
  obtain ⟨d, hd, sd⟩ : ∃ d, (t.values (towards xs w v))[loss]?.join = some d ∧ d.shape = [] := by
    rw [valued_get ((towards_valued xs w v t).mpr valued), Option.map_eq_some_iff] at hl
    exact hl
  have good : Good (u1.values xs) (t.values (towards xs w v)) fun i => if i = loss then some first else none := by
    intro j g h
    dsimp only at h
    split at h
    · rename_i eq
      subst eq
      obtain rfl := Option.some.inj h
      exact ⟨_, d, hO', hd, sd.symm⟩
    · contradiction
  have begin_ : ∀ k, loss < k → upTo k (amount (u1.values xs) (t.values (towards xs w v))
      fun i => if i = loss then some first else none) = (readZero d.elements 0).rate := by
    intro k lt
    rw [upTo_one lt fun i _ ne => amount_none (by simp [ne]), amount_known (by simp) hO' hd, pair, sd, size, upTo, upTo]
    rw [show readZero (scalar (Arithmetic.word one : Rat)).elements 0 = 1 from exact_one]
    grind
  have turns : ((List.range (loss+1)).drop (xs.map Datum.shape).length).reverse =
      (List.range' xs.length (loss+1-xs.length)).reverse := by
    rw [List.range_eq_range', List.drop_range', List.length_map]
    simp
  rw [turns] at h2
  obtain ⟨b2, v2, good2, sum⟩ := turns_step (v := v) valued _ (by omega) u1 _ b1 v1 good h2
  rw [begin_ _ (by omega)] at sum
  -- The input w, which is the only one that moves.
  have hx : xs[w]? = some xs[w] := List.getElem?_eq_getElem inside
  have hm : (t.values (towards xs w v))[w]?.join = (towards xs w v)[w]? :=
    input_value begins (towards xs w v) w (by simpa using inside)
  have hs' : s = xs[w].shape := by
    rw [valued_get valued, input_value begins xs w (by simpa using inside), hx] at hs
    exact (Option.some.inj hs).symm
  rw [towards_get, hx, Option.map_some] at hm
  have others : ∀ i < xs.length, i ≠ w → amount (u2.values xs) (t.values (towards xs w v)) known i = 0 := by
    intro i hi ne
    cases k : known i with
    | none => exact amount_none k
    | some g =>
      obtain ⟨G, y, hG, hy, _⟩ := good2 i g k
      rw [amount_known k hG hy]
      rw [input_value begins (towards xs w v) i (by simpa using hi), towards_still xs w v i ne,
        Option.map_eq_some_iff] at hy
      obtain ⟨z, _, rfl⟩ := hy
      exact pair_still _ (still_map z)
  rw [upTo_one inside others] at sum
  have loss_ : (t.values (towards xs w v))[loss]?.join = some (scalar (readZero d.elements 0)) := by
    rw [hd, ← scalar_of d sd]
  cases k : known w with
  | some g' =>
    rw [k] at built
    obtain ⟨rfl, rfl⟩ := run_pure built
    obtain ⟨G, y, hG, hy, shape⟩ := good2 w g' k
    rw [hm] at hy
    obtain rfl := Option.some.inj hy
    refine ⟨b1.trans b2, v2, xs[w], G, hx, hG, shape, _, loss_, ?_⟩
    rw [← sum, amount_known k hG hm, pair, Datum.dot, shape]
    refine upTo_congr fun i hi => ?_
    have at_ : i < xs[w].elements.length := by rw [xs[w].sized]; exact hi
    simp [readZero, List.getElem?_mapIdx, List.getElem?_eq_getElem at_]
  | none =>
    rw [k] at built
    rw [amount_none k] at sum
    obtain ⟨z, u3, h3, built⟩ := run_bind built
    obtain ⟨b3, v3, Z, hZ, hZ'⟩ := push_step v2 h3
    obtain rfl := Option.some.inj hZ
    have before : t.Before u3 := (b1.trans b2).trans b3
    have nothing : ∀ G : Datum Rat, (∀ i < size G.shape, readZero G.elements i = 0) →
        (readZero d.elements 0).rate = G.dot v := by
      intro G h
      rw [← sum, Datum.dot, upTo_congr (g := fun _ => 0) fun i hi => by rw [h i hi, Rat.zero_mul], upTo_zero]
    split at built
    · rename_i none_
      obtain ⟨rfl, rfl⟩ := run_pure built
      refine ⟨before, v3, xs[w], _, hx, hZ', by rw [← hs', none_]; rfl, _, loss_, nothing _ fun i hi => ?_⟩
      obtain rfl : i = 0 := by
        have : i < 1 := hi
        omega
      exact exact_zero
    · obtain ⟨b4, v4, G, hG, hG'⟩ := push_step v3 built
      simp only [Node.value, hZ', Option.bind_some] at hG
      obtain ⟨shape, same⟩ := repeat_elements rfl hG
      refine ⟨before.trans b4, v4, xs[w], G, hx, hG', by rw [shape, hs'], _, loss_, nothing _ fun i hi => ?_⟩
      rw [same i (by rwa [← shape])]
      exact exact_zero

-- So each element of the gradient is the derivative with respect to this element: it is the
-- rate of the loss when this element moves at the rate 1 and no other moves.
theorem gradient_element (xs : List (Datum Rat)) (loss w : Nat) (t u : Tape) (g : Nat)
    (begins : (start (xs.map Datum.shape)).Before t) (valued : t.Valued xs)
    (built : gradient .f32 (xs.map Datum.shape) loss w t = some (g, u)) :
    ∃ x G, xs[w]? = some x ∧ (u.values xs)[g]?.join = some G ∧ G.shape = x.shape ∧ ∀ k < size x.shape,
      ∃ l, (t.values (towards xs w (alone x.shape k)))[loss]?.join = some (scalar l) ∧
        l.rate = readZero G.elements k := by
  obtain ⟨_, _, x, G, hx, hG, shape, rates⟩ := gradient_exact xs loss w t u g begins valued built
  refine ⟨x, G, hx, hG, shape, fun k hk => ?_⟩
  obtain ⟨l, hl, rate⟩ := rates (alone x.shape k) rfl
  refine ⟨l, hl, ?_⟩
  rw [rate, Datum.dot, upTo_one (a := k) (by rwa [shape]) fun i hi ne => ?_]
  · simp [alone, readZero, hk]
  · rw [shape] at hi
    simp [alone, readZero, hi, ne]

-- With any numbers of f32, rounded or not, the gradient has a value with the shape of the
-- input. The value is that of its nodes, so the rules for f32 fix each bit.
theorem gradient_value [Arithmetic α] (is : Element.of α = .f32) (args : List (Datum α)) (loss w : Nat) (t u : Tape)
    (g : Nat) (begins : (start (args.map Datum.shape)).Before t) (valued : t.Valued args)
    (built : gradient .f32 (args.map Datum.shape) loss w t = some (g, u)) :
    t.Before u ∧ u.Valued args ∧ ∃ x G, args[w]? = some x ∧ (u.values args)[g]?.join = some G ∧ G.shape = x.shape := by
  let xs : List (Datum Rat) := args.map fun x => tabulate x.shape fun _ => 0
  have shapes : xs.map Datum.shape = args.map Datum.shape := by
    simp only [xs, List.map_map]
    exact List.map_congr_left fun _ _ => rfl
  have same : ∀ t : Tape, t.Valued xs ↔ t.Valued args := fun t => by
    rw [valued_iff, valued_iff, shapes, is]
    exact Iff.rfl
  rw [← shapes] at begins built
  obtain ⟨before, valued', x, G, hx, hG, shape, _⟩ := gradient_exact xs loss w t u g begins ((same t).mpr valued) built
  have valued'' := (same u).mp valued'
  have at_ : u.shapes[g]?.join = some x.shape := by rw [valued_get valued', hG, ← shape]; rfl
  rw [valued_get valued'', Option.map_eq_some_iff] at at_
  obtain ⟨G', hG', shape'⟩ := at_
  simp only [xs, List.getElem?_map, Option.map_eq_some_iff] at hx
  obtain ⟨y, hy, rfl⟩ := hx
  exact ⟨before, valued'', y, G', hy, hG', shape'⟩

end Scone
