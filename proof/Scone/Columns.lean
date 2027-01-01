import Scone.Exact

/- The gradient of an operand that was repeated, such as a bias that all rows share. Each of
its elements was used once in each row, so its gradient is the sum of a column. This file
says so for any numbers, and for those of f32 also in which order they are added. -/
namespace Scone

variable {α : Type} [Arithmetic α]

/-! ## Where a repeated operand is read -/

theorem size_append (s t : Shape) : size (s ++ t) = size s * size t := by
  induction s with
  | nil => simp [size]
  | cons n s ih => simp [size, ih, Nat.mul_assoc]

private theorem coordinates_append (s t : Shape) (i : Nat) (h : i < size (s ++ t)) :
    coordinates (s ++ t) i = coordinates s (i / size t) ++ coordinates t (i % size t) := by
  induction s generalizing i with
  | nil => rw [Nat.mod_eq_of_lt (by exact h)]; rfl
  | cons n s ih =>
    have some_ : 0 < size (s ++ t) := Nat.pos_of_mul_pos_left (Nat.zero_lt_of_lt h)
    simp only [List.cons_append, coordinates, ih _ (Nat.mod_lt _ some_), List.cons.injEq]
    rw [size_append]
    refine ⟨by rw [Nat.mul_comm, Nat.div_div_eq_div_mul], ?_⟩
    rw [Nat.mul_comm, Nat.mod_mul_right_div_self, Nat.mod_mul_right_mod]

-- A tensor that already has the shape is read where it is.
theorem align_self (s : Shape) (i : Nat) (h : i < size s) : position s (align s (coordinates s i)) = i := by
  rw [align, coordinates_length, Nat.sub_self, List.drop_zero]
  induction s generalizing i with
  | nil => simp [size] at h; simp [position, h]
  | cons n s ih =>
    have some_ : 0 < size s := Nat.pos_of_mul_pos_left (Nat.zero_lt_of_lt h)
    rw [coordinates, List.zipWith_cons_cons, position, ih _ (Nat.mod_lt _ some_)]
    split
    · rename_i one
      subst one
      have small : i < size s := by simpa [size] using h
      rw [Nat.zero_mul, Nat.zero_add, Nat.mod_eq_of_lt small]
    · rw [Nat.mul_comm, Nat.div_add_mod]

-- Leading extents of one change nothing.
private theorem align_ones (t : Shape) (cs : List Nat) (le : t.length ≤ cs.length) :
    position t (align t cs) =
      position (t.dropWhile (· == 1)) (align (t.dropWhile (· == 1)) cs) := by
  induction t with
  | nil => rfl
  | cons n t ih =>
    rw [List.dropWhile_cons]
    split
    · rename_i one
      obtain rfl : n = 1 := by simpa using one
      rw [List.length_cons] at le
      rw [← ih (by omega), align, List.length_cons,
        List.drop_eq_getElem_cons (show cs.length - (t.length+1) < cs.length by omega),
        List.zipWith_cons_cons, if_pos rfl, position, Nat.zero_mul, Nat.zero_add, align,
        show cs.length - (t.length+1) + 1 = cs.length - t.length by omega]
    · rfl

private theorem size_ones (t : Shape) : size (t.dropWhile (· == 1)) = size t := by
  induction t with
  | nil => rfl
  | cons n t ih =>
    rw [List.dropWhile_cons]
    split
    · rename_i one
      obtain rfl : n = 1 := by simpa using one
      rw [ih, size, Nat.one_mul]
    · rfl

private theorem length_ones (t : Shape) : (t.dropWhile (· == 1)).length ≤ t.length :=
  (List.dropWhile_suffix _).length_le

/-! ## What the operations do -/

private theorem total_congr (n : Nat) {f g : Nat → α} (h : ∀ i < n, f i = g i) : total n f = total n g := by
  have step : ∀ k, neighbours n f k = neighbours n g k := fun k => by
    have read : ∀ j, (if j < n then f j else zero) = if j < n then g j else zero := fun j => by
      split
      · rename_i lt; exact h j lt
      · rfl
    simp only [neighbours, read]
  rw [total, total.eq_1 n g, step, funext step]

private theorem reshape_elements {x d : Datum α} {t : Shape} (h : x.unary (.reshape t) = some d) :
    d.shape = t ∧ size t = size x.shape ∧ ∀ i < size t, readZero d.elements i = readZero x.elements i := by
  simp only [Datum.unary, Unary.shape, Option.map_eq_some_iff] at h
  obtain ⟨r, hr, rfl⟩ := h
  split at hr
  · rename_i same
    obtain rfl := Option.some.inj hr
    refine ⟨rfl, same, fun i hi => ?_⟩
    rw [show readZero (tabulate t _).elements i = _ from tabulate_read _ _ _ hi, Unary.at, position_coordinates _ _ hi]
  · contradiction

theorem sum_elements {x d : Datum α} (h : x.unary .sum = some d) :
    d.shape = [] ∧ readZero d.elements 0 = total (size x.shape) (readZero x.elements) := by
  simp only [Datum.unary, Unary.shape, Option.map_eq_some_iff] at h
  obtain ⟨r, hr, rfl⟩ := h
  split at hr
  · obtain rfl := Option.some.inj hr
    exact ⟨rfl, tabulate_read [] _ 0 (by decide)⟩
  · contradiction

private theorem columns_elements {x d : Datum α} {m n : Nat} (shape : x.shape = [m, n])
    (h : x.unary (.sumAxis 0) = some d) :
    d.shape = [n] ∧ ∀ q < n, readZero d.elements q = total m fun p => readZero x.elements (p*n+q) := by
  simp only [Datum.unary, Unary.shape, shape, Option.map_eq_some_iff] at h
  obtain ⟨r, hr, rfl⟩ := h
  obtain rfl : [n] = r := by simpa using hr
  refine ⟨rfl, fun q hq => ?_⟩
  rw [show readZero (tabulate [n] _).elements q = _ from tabulate_read _ _ _ (by simpa [size] using hq)]
  simp [Unary.at, shape, Datum.at, coordinates, position, size]

-- The parts of a shape in which an operand of another shape was repeated.
private theorem reduced_parts {s t : Shape} {ops : List Unary} (h : reduced s t = some ops) (other : s ≠ t) :
    ∃ lead row, s = lead ++ row ∧ t.dropWhile (· == 1) = row ∧ size row = size t ∧
      ops = if size lead = 1 then [.reshape t] else
        (if s = (if row = [] then [size lead] else [size lead, size row]) then []
          else [.reshape (if row = [] then [size lead] else [size lead, size row])]) ++
        (if row = [] then .sum else .sumAxis 0) ::
        (if (if row = [] then [size lead] else [size lead, size row]).tail = t then [] else [.reshape t]) := by
  simp only [reduced, if_neg other] at h
  split at h
  · contradiction
  · rename_i same
    refine ⟨s.take (s.length - (t.dropWhile (· == 1)).length), _, ?_, rfl, size_ones t, ?_⟩
    · have := List.take_append_drop (s.length - (t.dropWhile (· == 1)).length) s
      rw [Classical.not_not.mp same] at this
      exact this.symm
    · split at h
      · rename_i one
        rw [if_pos one]
        exact (Option.some.inj h).symm
      · rename_i more
        rw [if_neg more]
        exact (Option.some.inj h).symm

private theorem reshape_run {x d : Datum α} {t : Shape}
    (run : (if x.shape = t then [] else [Unary.reshape t]).foldlM (fun x op => x.unary op) x = some d) :
    d.shape = t ∧ size t = size x.shape ∧ ∀ i < size t, readZero d.elements i = readZero x.elements i := by
  split at run
  · rename_i same
    obtain rfl := Option.some.inj run
    exact ⟨same, by rw [same], fun _ _ => rfl⟩
  · simp only [List.foldlM_cons, List.foldlM_nil, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def,
      Option.some.injEq] at run
    obtain ⟨_, h, rfl⟩ := run
    exact reshape_elements h

-- The columns of a contribution of any numbers. With f32 numbers each column is added like
-- any other sum: neighbours first, and then zero. One row is only given another shape.
theorem reduced_elements {x d : Datum α} {t : Shape} {ops : List Unary} (h : reduced x.shape t = some ops)
    (run : ops.foldlM (fun x op => x.unary op) x = some d) :
    d.shape = t ∧ ∃ rows, size x.shape = rows * size t ∧ ∀ q < size t,
      readZero d.elements q = if rows = 1 then readZero x.elements q
        else total rows fun p => readZero x.elements (p * size t + q) := by
  by_cases same : x.shape = t
  · simp only [reduced, if_pos same] at h
    obtain rfl := Option.some.inj h
    obtain rfl := Option.some.inj run
    exact ⟨same, 1, by rw [same, Nat.one_mul], fun _ _ => by rw [if_pos rfl]⟩
  · obtain ⟨lead, row, parts, _, sizes, rfl⟩ := reduced_parts h same
    have whole : size x.shape = size lead * size t := by rw [parts, size_append, sizes]
    split at run
    · rename_i one
      simp only [List.foldlM_cons, List.foldlM_nil, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.pure_def,
        Option.some.injEq] at run
      obtain ⟨_, h, rfl⟩ := run
      obtain ⟨shape, _, elements⟩ := reshape_elements h
      exact ⟨shape, 1, by rw [whole, one], fun q hq => by rw [if_pos rfl, elements q hq]⟩
    · rename_i more
      rw [List.foldlM_append] at run
      simp only [Option.bind_eq_bind, Option.bind_eq_some_iff, List.foldlM_cons] at run
      obtain ⟨y, first, z, second, third⟩ := run
      obtain ⟨sy, size_, ey⟩ := reshape_run first
      suffices h : z.shape = (if row = [] then [size lead] else [size lead, size row]).tail ∧
          ∀ q < size t, readZero z.elements q = total (size lead) fun p => readZero y.elements (p * size t + q) by
        rw [← h.1] at third
        obtain ⟨shape, _, elements⟩ := reshape_run third
        refine ⟨shape, _, whole, fun q hq => ?_⟩
        rw [if_neg more, elements q hq, h.2 q hq]
        refine total_congr _ fun p hp => ey _ ?_
        rw [size_, whole]
        calc p * size t + q < p * size t + size t := by omega
          _ = (p+1) * size t := by rw [Nat.succ_mul]
          _ ≤ size lead * size t := Nat.mul_le_mul_right _ hp
      split at second
      · rename_i none_
        rw [if_pos none_] at sy ⊢
        obtain ⟨sz, ez⟩ := sum_elements second
        have one : size t = 1 := by rw [← sizes, none_]; rfl
        refine ⟨sz, fun q hq => ?_⟩
        obtain rfl : q = 0 := by omega
        rw [ez, sy, one]
        simp [size]
      · rename_i some_
        rw [if_neg some_] at sy ⊢
        obtain ⟨sz, ez⟩ := columns_elements sy second
        rw [sizes] at ez
        exact ⟨sz, ez⟩

private theorem align_behind (row a b : List Nat) (h : b.length = row.length) : align row (a ++ b) = align row b := by
  rw [align, align, List.length_append, h, Nat.add_sub_cancel, Nat.sub_self, List.drop_left' rfl, List.drop_zero]

-- The element of an operand that is read for element i: the one in its column.
theorem reduced_align {s t : Shape} {ops : List Unary} (h : reduced s t = some ops) (le : t.length ≤ s.length)
    (i : Nat) (hi : i < size s) : position t (align t (coordinates s i)) = i % size t := by
  by_cases same : s = t
  · subst same
    rw [align_self _ _ hi, Nat.mod_eq_of_lt hi]
  · obtain ⟨lead, row, rfl, ones, sizes, _⟩ := reduced_parts h same
    have some_ : 0 < size row := by
      rw [size_append] at hi
      exact Nat.pos_of_mul_pos_left (Nat.zero_lt_of_lt hi)
    rw [align_ones t _ (by rwa [coordinates_length]), ones, coordinates_append _ _ _ hi,
      align_behind _ _ _ (coordinates_length ..), align_self _ _ (Nat.mod_lt _ some_), sizes]

end Scone
