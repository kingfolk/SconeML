import Scone.Semantics

/- Views without copies. A stage computes elements of its output, and the index
of the element that it reads is an expression over the index of the thread. A
transpose or a repeated axis changes this expression and moves no data. -/
namespace Scone

-- What a stage computes a number for: the thread, and the position in its sum.
structure Point where
  thread : Nat
  term : Nat

def Point.Below (p limit : Point) : Prop := p.thread < limit.thread ∧ p.term < limit.term

inductive Index where
  | thread
  | term
  | number (n : Nat)
  | plus (a b : Index)
  | times (a : Index) (n : Nat)
  | quotient (a : Index) (n : Nat)
  | remainder (a : Index) (n : Nat)
  deriving DecidableEq, Repr

def Index.eval (p : Point) : Index → Nat
  | .thread => p.thread
  | .term => p.term
  | .number n => n
  | .plus a b => a.eval p + b.eval p
  | .times a n => a.eval p * n
  | .quotient a n => a.eval p / n
  | .remainder a n => a.eval p % n

-- Whether the value depends on the position in a sum.
def Index.counts : Index → Bool
  | .term => true
  | .thread | .number _ => false
  | .plus a b => a.counts || b.counts
  | .times a _ | .quotient a _ | .remainder a _ => a.counts

/-! ## Bounds -/

-- No point below the limit gets a larger value.
def Index.last (limit : Point) : Index → Nat
  | .thread => limit.thread - 1
  | .term => limit.term - 1
  | .number n => n
  | .plus a b => a.last limit + b.last limit
  | .times a n => a.last limit * n
  | .quotient a n => a.last limit / n
  | .remainder a n => min (a.last limit) (n - 1)

-- No part of the expression needs more than 32 bits, and there is no division
-- by zero.
def Index.fits (limit : Point) (e : Index) : Bool :=
  decide (e.last limit < 2^32) && match e with
  | .thread | .term | .number _ => true
  | .plus a b => a.fits limit && b.fits limit
  | .times a n => a.fits limit && decide (n < 2^32)
  | .quotient a n | .remainder a n => a.fits limit && decide (0 < n ∧ n < 2^32)

-- All points below the limit get a value below m.
def Index.within (limit : Point) (m : Nat) (e : Index) : Bool :=
  limit.thread == 0 || limit.term == 0 || (e.fits limit && decide (e.last limit < m))

theorem Index.eval_le (limit p : Point) (active : p.Below limit) (e : Index)
    (fits : e.fits limit = true) : e.eval p ≤ e.last limit := by
  induction e with
  | thread => have := active.1; simp only [eval, last]; omega
  | term => have := active.2; simp only [eval, last]; omega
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
    have := Nat.mod_le (a.eval p) n
    have := Nat.mod_lt (a.eval p) fits.2.2.1
    simp only [eval, last]
    omega

theorem Index.eval_small (limit p : Point) (active : p.Below limit) (e : Index)
    (fits : e.fits limit = true) : e.eval p < 2^32 := by
  have le := e.eval_le limit p active fits
  unfold Index.fits at fits
  simp only [Bool.and_eq_true, decide_eq_true_eq] at fits
  omega

theorem Index.within_sound (limit p : Point) (m : Nat) (active : p.Below limit) (e : Index)
    (within : e.within limit m = true) : e.eval p < m := by
  simp only [Index.within, Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq,
    decide_eq_true_eq] at within
  obtain ⟨thread, term⟩ := active
  rcases within with (none_ | none_) | ⟨fits, below⟩
  · omega
  · omega
  · exact Nat.lt_of_le_of_lt (e.eval_le limit p ⟨thread, term⟩ fits) below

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

def offset (xs : List Axis) (i : Nat) : Nat := (xs.map (·.eval i)).sum

theorem axes_offset (s : Shape) (ts : List Nat) (i : Nat) :
    offset (axes s ts) i = dot (coordinates s (i % size s)) ts := by
  induction s generalizing ts i with
  | nil => cases ts <;> rfl
  | cons n s ih =>
    cases ts with
    | nil => rfl
    | cons t ts =>
      have := ih ts i
      simp only [offset] at this
      simp only [axes, offset, List.map_cons, List.sum_cons, this, coordinates, dot, size,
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

private theorem merge_offset (x : Axis) (xs : List Axis) (i : Nat) :
    offset (merge x xs) i = x.eval i + offset xs i := by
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
      simp only [offset, List.map_cons, List.sum_cons, Axis.eval, split_, Nat.add_assoc]
    · rfl

theorem compact_offset (xs : List Axis) (i : Nat) : offset (compact xs) i = offset xs i := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [compact]
    split
    · rename_i nothing
      have : x.eval i = 0 := by
        rcases nothing with h | h <;> simp [Axis.eval, h, Nat.mod_one]
      rw [ih]
      simp only [offset, List.map_cons, List.sum_cons, this, Nat.zero_add]
    · rw [merge_offset, ih]
      rfl

-- The remainder is not needed if the quotient is always below the extent.
def Axis.index (limit : Nat) (e : Index) (x : Axis) : Index :=
  let a := if x.divide = 1 then e else .quotient e x.divide
  let b := if limit ≤ x.divide * x.extent then a else .remainder a x.extent
  if x.stride = 1 then b else .times b x.stride

private theorem axis_index (limit : Nat) (e : Index) (x : Axis) (p : Point)
    (inside : e.eval p < limit) : (x.index limit e).eval p = x.eval (e.eval p) := by
  have quotient : (if x.divide = 1 then e else .quotient e x.divide).eval p =
      e.eval p / x.divide := by
    split
    · rename_i one; rw [one, Nat.div_one]
    · rfl
  have remainder : (if limit ≤ x.divide * x.extent then
      if x.divide = 1 then e else .quotient e x.divide
      else .remainder (if x.divide = 1 then e else .quotient e x.divide) x.extent).eval p =
      e.eval p / x.divide % x.extent := by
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

private theorem add_eval (es : List Index) (p : Point) :
    (add es).eval p = (es.map (·.eval p)).sum := by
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

theorem strided_sound (s : Shape) (ts : List Nat) (e : Index) (p : Point)
    (inside : e.eval p < size s) :
    (strided s ts e).eval p = dot (coordinates s (e.eval p)) ts := by
  rw [strided, if_neg (by omega), add_eval, List.map_map]
  have : (compact (axes s ts)).map ((fun x : Index => x.eval p) ∘ Axis.index (size s) e) =
      (compact (axes s ts)).map (·.eval (e.eval p)) :=
    List.map_congr_left fun x _ => axis_index (size s) e x p inside
  rw [this]
  have := (compact_offset (axes s ts) (e.eval p)).trans (axes_offset s ts (e.eval p))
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

-- The same for the operations on one tensor. A sum is no view, and a conversion computes.
def Unary.index (operand s : Shape) (e : Index) : Unary → Option Index
  | .sum | .sumAxis _ | .cast _ => none
  | .transpose axes => some (strided s (permuted operand axes) e)
  | .reshape _ => some e
  | .broadcast _ => some (repeated operand s e)

variable {α : Type} [Arithmetic α]

theorem repeated_sound (x : Datum α) (s : Shape) (e : Index) (p : Point)
    (inside : e.eval p < size s) :
    readZero x.elements ((repeated x.shape s e).eval p) =
      x.at (align x.shape (coordinates s (e.eval p))) := by
  rw [repeated, strided_sound _ _ _ _ inside, Datum.at, align_dot _ _ _ (coordinates_length s _)]

-- The term with this number of element e of a sum along an axis.
def along (operand : Shape) (axis : Nat) (e k : Index) : Index :=
  let first := strided (operand.eraseIdx axis) ((strides operand).eraseIdx axis) e
  let step := (strides operand).getD axis 0
  let rest := if step = 1 then k else .times k step
  if first = .number 0 then rest else .plus first rest

private theorem dot_insert (cs ts : List Nat) (axis k : Nat) (h : axis < ts.length)
    (rank : cs.length + 1 = ts.length) :
    dot (cs.insertIdx axis k) ts = dot cs (ts.eraseIdx axis) + k * ts.getD axis 0 := by
  induction axis generalizing cs ts with
  | zero =>
    cases ts with
    | nil => simp at h
    | cons t ts => simp [dot, Nat.add_comm]
  | succ axis ih =>
    cases ts with
    | nil => simp at h
    | cons t ts =>
      cases cs with
      | nil => simp only [List.length_cons, List.length_nil] at rank h; omega
      | cons c cs =>
        simp only [List.insertIdx_succ_cons, List.eraseIdx_cons_succ, dot, List.getD_cons_succ]
        rw [ih cs ts (by simpa using h) (by simpa using rank)]
        omega

theorem along_sound (x : Datum α) (axis : Nat) (inside : axis < x.shape.length) (e k : Index)
    (p : Point) (low : e.eval p < size (x.shape.eraseIdx axis)) :
    readZero x.elements ((along x.shape axis e k).eval p) =
      x.at ((coordinates (x.shape.eraseIdx axis) (e.eval p)).insertIdx axis (k.eval p)) := by
  have first := strided_sound (x.shape.eraseIdx axis) ((strides x.shape).eraseIdx axis) e p low
  have rest : (if (strides x.shape).getD axis 0 = 1 then k
      else .times k ((strides x.shape).getD axis 0)).eval p =
        k.eval p * (strides x.shape).getD axis 0 := by
    split
    · rename_i one; rw [one, Nat.mul_one]
    · rfl
  rw [Datum.at, position_dot, dot_insert _ _ _ _ (by rwa [strides_length])
    (by rw [coordinates_length, strides_length, List.length_eraseIdx, if_pos inside]; omega),
    ← first, ← rest, along]
  split
  · rename_i zero; rw [zero]; simp [Index.eval]
  · rfl

-- What term k of element e of a matrix product reads in the left matrix, which
-- has shape [m, k], and in the right one, which has shape [k, n].
def leftIndex (m k n : Nat) (e : Index) : Index := along [m, k] 1 (strided [m, n] [1, 0] e) .term
def rightIndex (m k n : Nat) (e : Index) : Index := along [k, n] 0 (strided [m, n] [0, 1] e) .term

theorem left_sound (x : Datum α) (m k n : Nat) (shape : x.shape = [m, k]) (e : Index) (p : Point)
    (low : e.eval p < size [m, n]) :
    readZero x.elements ((leftIndex m k n e).eval p) =
      x.at [(coordinates [m, n] (e.eval p)).getD 0 0, p.term] := by
  have row : (strided [m, n] [1, 0] e).eval p = e.eval p / n := by
    simp [strided_sound _ _ _ _ low, coordinates, dot, size]
  have below : e.eval p / n < m := Nat.div_lt_of_lt_mul (by simpa [size, Nat.mul_comm] using low)
  have := along_sound x 1 (by simp [shape]) (strided [m, n] [1, 0] e) .term p
    (by simpa [shape, size, row] using below)
  rw [shape] at this
  rw [leftIndex, this, row]
  simp [coordinates, size, Index.eval]

theorem right_sound (x : Datum α) (m k n : Nat) (shape : x.shape = [k, n]) (e : Index) (p : Point)
    (low : e.eval p < size [m, n]) :
    readZero x.elements ((rightIndex m k n e).eval p) =
      x.at [p.term, (coordinates [m, n] (e.eval p)).getD 1 0] := by
  have column : (strided [m, n] [0, 1] e).eval p = e.eval p % n := by
    simp [strided_sound _ _ _ _ low, coordinates, dot, size]
  have some_ : 0 < n := by
    apply Nat.pos_of_ne_zero
    rintro rfl
    simp [size] at low
  have := along_sound x 0 (by simp [shape]) (strided [m, n] [0, 1] e) .term p
    (by simpa [shape, size, column] using Nat.mod_lt _ some_)
  rw [shape] at this
  rw [rightIndex, this, column]
  simp [coordinates, size, Index.eval]

-- The terms of all sums along an axis in one tensor: first term 0 of each of
-- them, then term 1 of each. This is what thread i reads.
def arranged (s : Shape) (axis : Nat) : Index :=
  let width := size (s.eraseIdx axis)
  if width ≤ 1 then along s axis (.number 0) .thread
  else along s axis (.remainder .thread width) (.quotient .thread width)

theorem arranged_sound (x : Datum α) (axis : Nat) (inside : axis < x.shape.length) (k e t : Nat)
    (low : e < size (x.shape.eraseIdx axis)) :
    readZero x.elements ((arranged x.shape axis).eval ⟨k * size (x.shape.eraseIdx axis) + e, t⟩) =
      x.at ((coordinates (x.shape.eraseIdx axis) e).insertIdx axis k) := by
  unfold arranged
  generalize wide : size (x.shape.eraseIdx axis) = width at low
  simp only
  split
  · have one : width = 1 := by omega
    have none_ : e = 0 := by omega
    subst none_
    rw [along_sound x axis inside _ _ _ (by rw [wide]; exact low)]
    simp [Index.eval, one]
  · have rest : (k * width + e) % width = e := by
      rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt low]
    have number : (k * width + e) / width = k := by
      rw [Nat.mul_comm, Nat.mul_add_div (by omega), Nat.div_eq_of_lt low, Nat.add_zero]
    rw [along_sound x axis inside _ _ _ (by simpa only [Index.eval, rest, wide] using low)]
    simp only [Index.eval, rest, number]

theorem unary_index (op : Unary) (x d : Datum α) (h : x.unary op = some d) (e e' : Index)
    (index : op.index x.shape d.shape e = some e') (p : Point) (inside : e.eval p < size d.shape) :
    readZero x.elements (e'.eval p) = readZero d.elements (e.eval p) := by
  simp only [Datum.unary, Option.map_eq_some_iff] at h
  obtain ⟨s, shape, rfl⟩ := h
  have low : e.eval p < size s := inside
  rw [tabulate_read _ _ _ low]
  cases op with
  | sum | sumAxis _ | cast _ => simp [Unary.index] at index
  | transpose axes =>
    simp only [Unary.index, Option.some.injEq] at index
    subst index
    simp only [Unary.shape] at shape
    split at shape
    · rename_i perm
      simp only [Option.some.injEq] at shape
      subst shape
      simp only [tabulate, Unary.at, Datum.at]
      rw [strided_sound _ _ _ _ low, permuted_dot _ _ perm _ (by simp [coordinates_length])]
    · contradiction
  | reshape t =>
    simp only [Unary.index, Option.some.injEq] at index
    subst index
    simp only [Unary.at, position_coordinates _ _ low]
  | broadcast t =>
    simp only [Unary.index, Option.some.injEq] at index
    subst index
    exact repeated_sound x s e p low

theorem cast_elements (to : Precision) (x d : Datum α) (h : x.unary (.cast to) = some d) (i : Nat)
    (inside : i < size d.shape) : readZero d.elements i = to.round (readZero x.elements i) := by
  simp only [Datum.unary, Unary.shape, Option.map_some, Option.some.injEq] at h
  subst h
  have low : i < size x.shape := inside
  rw [tabulate_read _ _ _ low, Unary.at, position_coordinates _ _ low]

end Scone
