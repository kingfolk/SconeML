import Scone.Semantics

/- Views without copies. A stage computes elements of its output, and the index
of the element that it reads is an expression over the index of the thread. A
transpose or a repeated axis changes this expression and moves no data. -/
namespace Scone

inductive Index where
  | thread
  | number (n : Nat)
  | plus (a b : Index)
  | times (a : Index) (n : Nat)
  | quotient (a : Index) (n : Nat)
  | remainder (a : Index) (n : Nat)
  deriving DecidableEq, Repr

def Index.eval (i : Nat) : Index → Nat
  | .thread => i
  | .number n => n
  | .plus a b => a.eval i + b.eval i
  | .times a n => a.eval i * n
  | .quotient a n => a.eval i / n
  | .remainder a n => a.eval i % n

/-! ## Bounds -/

-- No thread below the limit gets a larger value.
def Index.last (limit : Nat) : Index → Nat
  | .thread => limit - 1
  | .number n => n
  | .plus a b => a.last limit + b.last limit
  | .times a n => a.last limit * n
  | .quotient a n => a.last limit / n
  | .remainder a n => min (a.last limit) (n - 1)

-- No part of the expression needs more than 32 bits, and there is no division
-- by zero.
def Index.fits (limit : Nat) (e : Index) : Bool :=
  decide (e.last limit < 2^32) && match e with
  | .thread | .number _ => true
  | .plus a b => a.fits limit && b.fits limit
  | .times a n => a.fits limit && decide (n < 2^32)
  | .quotient a n | .remainder a n => a.fits limit && decide (0 < n ∧ n < 2^32)

-- All threads below the limit get a value below m.
def Index.within (limit m : Nat) (e : Index) : Bool :=
  limit == 0 || (e.fits limit && decide (e.last limit < m))

theorem Index.eval_le (limit i : Nat) (active : i < limit) (e : Index)
    (fits : e.fits limit = true) : e.eval i ≤ e.last limit := by
  induction e with
  | thread => simp only [eval, last]; omega
  | number n => exact Nat.le_refl n
  | plus a b ha hb =>
    simp only [Index.fits, Bool.and_eq_true] at fits
    exact Nat.add_le_add (ha fits.2.1) (hb fits.2.2)
  | times a n ha =>
    simp only [Index.fits, Bool.and_eq_true] at fits
    exact Nat.mul_le_mul_right n (ha fits.2.1)
  | quotient a n ha =>
    simp only [Index.fits, Bool.and_eq_true] at fits
    exact Nat.div_le_div_right (ha fits.2.1)
  | remainder a n ha =>
    simp only [Index.fits, Bool.and_eq_true, decide_eq_true_eq] at fits
    have := ha fits.2.1
    have := Nat.mod_le (a.eval i) n
    have := Nat.mod_lt (a.eval i) fits.2.2.1
    simp only [eval, last]
    omega

theorem Index.eval_small (limit i : Nat) (active : i < limit) (e : Index)
    (fits : e.fits limit = true) : e.eval i < 2^32 := by
  have le := e.eval_le limit i active fits
  unfold Index.fits at fits
  simp only [Bool.and_eq_true, decide_eq_true_eq] at fits
  omega

theorem Index.within_sound (limit m i : Nat) (active : i < limit) (e : Index)
    (within : e.within limit m = true) : e.eval i < m := by
  simp only [Index.within, Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq,
    decide_eq_true_eq] at within
  rcases within with none_ | ⟨fits, below⟩
  · omega
  · exact Nat.lt_of_le_of_lt (e.eval_le limit i active fits) below

/-! ## Strides -/

def dot : List Nat → List Nat → Nat
  | c :: cs, t :: ts => c * t + dot cs ts
  | _, _ => 0

def strides : Shape → List Nat
  | [] => []
  | _ :: s => size s :: strides s

theorem position_dot (s : Shape) (cs : List Nat) : position s cs = dot cs (strides s) := by
  induction s generalizing cs with
  | nil => cases cs <;> rfl
  | cons n s ih => cases cs <;> simp [position, dot, strides, ih]

-- One axis of the result: what it adds to the index of thread i is
-- i / divide % extent * stride.
structure Axis where
  divide : Nat
  extent : Nat
  stride : Nat

def Axis.eval (x : Axis) (i : Nat) : Nat := i / x.divide % x.extent * x.stride

def axes : Shape → List Nat → List Axis
  | n :: s, t :: ts => ⟨size s, n, t⟩ :: axes s ts
  | _, _ => []

def total (xs : List Axis) (i : Nat) : Nat := (xs.map (·.eval i)).sum

theorem axes_total (s : Shape) (ts : List Nat) (i : Nat) :
    total (axes s ts) i = dot (coordinates s (i % size s)) ts := by
  induction s generalizing ts i with
  | nil => cases ts <;> rfl
  | cons n s ih =>
    cases ts with
    | nil => rfl
    | cons t ts =>
      have := ih ts i
      simp only [total] at this
      simp only [axes, total, List.map_cons, List.sum_cons, this, coordinates, dot, size,
        Nat.mod_mul_left_div_self, Nat.mod_mul_left_mod]
      rfl

-- An axis that adds nothing disappears. Two neighbors that are contiguous in
-- the operand become one.
def merge (x : Axis) : List Axis → List Axis
  | y :: rest =>
    if x.divide = y.extent * y.divide ∧ x.stride = y.extent * y.stride then
      ⟨y.divide, x.extent * y.extent, y.stride⟩ :: rest
    else x :: y :: rest
  | [] => [x]

def compact : List Axis → List Axis
  | [] => []
  | x :: rest => if x.extent = 1 ∨ x.stride = 0 then compact rest else merge x (compact rest)

private theorem merge_total (x : Axis) (xs : List Axis) (i : Nat) :
    total (merge x xs) i = x.eval i + total xs i := by
  cases xs with
  | nil => rfl
  | cons y rest =>
    simp only [merge]
    split
    · rename_i same
      have split_ : i / y.divide % (x.extent * y.extent) * y.stride =
          i / x.divide % x.extent * x.stride + i / y.divide % y.extent * y.stride := by
        rw [same.1, same.2, Nat.mul_comm x.extent, Nat.mod_mul, Nat.mul_comm y.extent y.divide,
          ← Nat.div_div_eq_div_mul, Nat.add_mul, Nat.add_comm, Nat.mul_assoc, Nat.mul_left_comm]
      simp only [total, List.map_cons, List.sum_cons, Axis.eval, split_, Nat.add_assoc]
    · rfl

theorem compact_total (xs : List Axis) (i : Nat) : total (compact xs) i = total xs i := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [compact]
    split
    · rename_i nothing
      have : x.eval i = 0 := by
        rcases nothing with h | h <;> simp [Axis.eval, h, Nat.mod_one]
      rw [ih]
      simp only [total, List.map_cons, List.sum_cons, this, Nat.zero_add]
    · rw [merge_total, ih]
      rfl

-- The remainder is not needed if the quotient is always below the extent.
def Axis.index (limit : Nat) (e : Index) (x : Axis) : Index :=
  let a := if x.divide = 1 then e else .quotient e x.divide
  let b := if limit ≤ x.divide * x.extent then a else .remainder a x.extent
  if x.stride = 1 then b else .times b x.stride

private theorem axis_index (limit : Nat) (e : Index) (x : Axis) (i : Nat)
    (inside : e.eval i < limit) : (x.index limit e).eval i = x.eval (e.eval i) := by
  have quotient : (if x.divide = 1 then e else .quotient e x.divide).eval i =
      e.eval i / x.divide := by
    split
    · rename_i one; rw [one, Nat.div_one]
    · rfl
  have remainder : (if limit ≤ x.divide * x.extent then
      if x.divide = 1 then e else .quotient e x.divide
      else .remainder (if x.divide = 1 then e else .quotient e x.divide) x.extent).eval i =
      e.eval i / x.divide % x.extent := by
    split
    · rename_i covered
      rw [quotient, Nat.mod_eq_of_lt]
      exact Nat.div_lt_of_lt_mul (Nat.lt_of_lt_of_le inside covered)
    · simp only [Index.eval, quotient]
  simp only [Axis.index, Axis.eval]
  split
  · rename_i one; rw [remainder, one, Nat.mul_one]
  · simp only [Index.eval, remainder]

def add : List Index → Index
  | [] => .number 0
  | [e] => e
  | e :: rest => .plus e (add rest)

private theorem add_eval (es : List Index) (i : Nat) :
    (add es).eval i = (es.map (·.eval i)).sum := by
  induction es with
  | nil => rfl
  | cons e es ih =>
    cases es with
    | nil => simp [add]
    | cons f fs => simp only [add, Index.eval, ih, List.map_cons, List.sum_cons]

-- The element whose coordinates have these strides, for the element e of a
-- tensor of shape s. An empty tensor has no elements, and no thread asks.
def strided (s : Shape) (ts : List Nat) (e : Index) : Index :=
  if size s = 0 then .number 0 else add ((compact (axes s ts)).map (Axis.index (size s) e))

theorem strided_sound (s : Shape) (ts : List Nat) (e : Index) (i : Nat)
    (inside : e.eval i < size s) :
    (strided s ts e).eval i = dot (coordinates s (e.eval i)) ts := by
  rw [strided, if_neg (by omega), add_eval, List.map_map]
  have : (compact (axes s ts)).map ((fun x : Index => x.eval i) ∘ Axis.index (size s) e) =
      (compact (axes s ts)).map (·.eval (e.eval i)) :=
    List.map_congr_left fun x _ => axis_index (size s) e x i inside
  rw [this]
  have := (compact_total (axes s ts) (e.eval i)).trans (axes_total s ts (e.eval i))
  rwa [Nat.mod_eq_of_lt inside] at this

/-! ## Views -/

-- The strides of a tensor of shape s that is repeated to a shape with r axes.
def spread (s : Shape) (r : Nat) : List Nat :=
  List.replicate (r - s.length) 0 ++
    List.zipWith (fun n t => if n = 1 then 0 else t) s (strides s)

private theorem dot_skip (cs ts : List Nat) (k : Nat) :
    dot cs (List.replicate k 0 ++ ts) = dot (cs.drop k) ts := by
  induction k generalizing cs with
  | zero => rfl
  | succ k ih =>
    cases cs with
    | nil => simp [dot]
    | cons c cs => simp [List.replicate_succ, dot, ih]

private theorem dot_ones (s : Shape) (cs ts : List Nat) :
    dot (List.zipWith (fun n c => if n = 1 then 0 else c) s cs) ts =
    dot cs (List.zipWith (fun n t => if n = 1 then 0 else t) s ts) := by
  induction s generalizing cs ts with
  | nil => cases cs <;> cases ts <;> rfl
  | cons n s ih =>
    cases cs with
    | nil => cases ts <;> rfl
    | cons c cs =>
      cases ts with
      | nil => rfl
      | cons t ts => simp only [List.zipWith_cons_cons, dot, ih]; split <;> simp

theorem align_dot (s : Shape) (cs : List Nat) (r : Nat) (h : cs.length = r) :
    position s (align s cs) = dot cs (spread s r) := by
  rw [position_dot, align, dot_ones, spread, dot_skip, h]

def permuted (s : Shape) (axes : List Nat) : List Nat := axes.map fun a => (strides s).getD a 0

private theorem strides_length (s : Shape) : (strides s).length = s.length := by
  induction s with
  | nil => rfl
  | cons n s ih => simp [strides, ih]

private theorem dot_get (cs ts : List Nat) (n : Nat) (hc : cs.length = n) (ht : ts.length = n) :
    dot cs ts = ((List.range n).map fun k => cs.getD k 0 * ts.getD k 0).sum := by
  induction n generalizing cs ts with
  | zero => cases cs <;> simp_all [dot]
  | succ n ih =>
    cases cs with
    | nil => simp at hc
    | cons c cs =>
      cases ts with
      | nil => simp at ht
      | cons t ts =>
        rw [dot, ih cs ts (by simpa using hc) (by simpa using ht), List.range_succ_eq_map]
        simp [Function.comp_def]

private theorem index_of (xs : List Nat) (nodup : xs.Nodup) (k : Nat) (h : k < xs.length) :
    xs.idxOf xs[k] = k := by
  induction xs generalizing k with
  | nil => simp at h
  | cons x xs ih =>
    cases k with
    | zero => simp
    | succ k =>
      simp only [List.nodup_cons] at nodup
      have h : k < xs.length := by simpa using h
      have ne : x ≠ xs[k] := fun e => nodup.1 (e ▸ List.getElem_mem h)
      simp only [List.getElem_cons_succ]
      rw [List.idxOf_cons, beq_false_of_ne ne, cond_false, ih nodup.2 k h]

theorem permuted_dot (s : Shape) (axes : List Nat) (perm : axes.Perm (List.range s.length))
    (cs : List Nat) (h : cs.length = axes.length) :
    position s ((List.range axes.length).map fun a => cs.getD (axes.idxOf a) 0) =
    dot cs (permuted s axes) := by
  have rank : axes.length = s.length := by simpa using perm.length_eq
  have nodup : axes.Nodup := perm.symm.nodup List.nodup_range
  rw [position_dot, dot_get _ _ s.length (by simp [rank]) (strides_length s),
    dot_get cs _ axes.length h (by simp [permuted])]
  have left : (List.range s.length).map (fun k =>
      ((List.range axes.length).map fun a => cs.getD (axes.idxOf a) 0).getD k 0 *
        (strides s).getD k 0) =
      (List.range s.length).map fun a => cs.getD (axes.idxOf a) 0 * (strides s).getD a 0 := by
    apply List.map_congr_left
    intro k hk
    have hk : k < axes.length := by rw [rank]; exact List.mem_range.mp hk
    simp [List.getD_eq_getElem?_getD, hk]
  rw [left, ← (perm.map _).sum_nat]
  congr 1
  apply List.ext_getElem (by simp)
  intro k hk _
  have hk : k < axes.length := by simpa using hk
  simp [permuted, List.getD_eq_getElem?_getD, hk, index_of axes nodup k hk]

-- Which element of an operand is repeated as element e of a result of shape s.
def repeated (operand s : Shape) (e : Index) : Index := strided s (spread operand s.length) e

-- The same for the operations on one tensor. A sum is no view.
def Unary.index (operand s : Shape) (e : Index) : Unary → Option Index
  | .sum => none
  | .transpose axes => some (strided s (permuted operand axes) e)
  | .reshape _ => some e
  | .broadcast _ => some (repeated operand s e)

theorem repeated_sound (x : Datum) (s : Shape) (e : Index) (i : Nat)
    (inside : e.eval i < size s) :
    readZero x.elements ((repeated x.shape s e).eval i) =
      x.at (align x.shape (coordinates s (e.eval i))) := by
  rw [repeated, strided_sound _ _ _ _ inside, Datum.at, align_dot _ _ _ (coordinates_length s _)]

theorem unary_index (op : Unary) (x d : Datum) (h : x.unary op = some d) (e e' : Index)
    (index : op.index x.shape d.shape e = some e') (i : Nat) (inside : e.eval i < size d.shape) :
    readZero x.elements (e'.eval i) = readZero d.elements (e.eval i) := by
  simp only [Datum.unary, Option.map_eq_some_iff] at h
  obtain ⟨s, shape, rfl⟩ := h
  have low : e.eval i < size s := inside
  rw [tabulate_read _ _ _ low]
  cases op with
  | sum => simp [Unary.index] at index
  | transpose axes =>
    simp only [Unary.index, Option.some.injEq] at index
    subst index
    simp only [Unary.shape] at shape
    split at shape
    · rename_i perm
      simp only [Option.some.injEq] at shape
      subst shape
      simp only [tabulate, Unary.element, Datum.at]
      rw [strided_sound _ _ _ _ low, permuted_dot _ _ perm _ (by simp [coordinates_length])]
    · contradiction
  | reshape t =>
    simp only [Unary.index, Option.some.injEq] at index
    subst index
    simp only [Unary.element, position_coordinates _ _ low]
  | broadcast t =>
    simp only [Unary.index, Option.some.injEq] at index
    subst index
    exact repeated_sound x s e i low

end Scone
