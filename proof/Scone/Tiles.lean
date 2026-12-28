import Scone.Index

/- A matrix in tiles. Threads that run at the same time then read the same few
rows and columns of the operands, and each thread computes several elements. A
group of 32 threads has a tile of 16 x 16 elements, in 4 rows of 8 threads, and
each thread has 4 rows of 2 elements. The groups go from left to right. -/
namespace Scone

-- The same index, but for the element in this row and column of a result with n
-- columns.
def Index.place (e row column : Index) (n : Nat) : Index := match e with
  | .thread => .plus (.times row n) column
  | .term => .term
  | .number k => .number k
  | .plus a b => .plus (a.place row column n) (b.place row column n)
  | .times a k => .times (a.place row column n) k
  | .quotient a k => if a = .thread ∧ k = n then row else .quotient (a.place row column n) k
  | .remainder a k => if a = .thread ∧ k = n then column else .remainder (a.place row column n) k

theorem Index.place_eval (e row column : Index) (n : Nat) (p : Point) (inside : column.eval p < n) :
    (e.place row column n).eval p = e.eval ⟨row.eval p * n + column.eval p, p.term⟩ := by
  have positive : 0 < n := by omega
  induction e with
  | thread | term | number => rfl
  | plus a b ha hb => simp only [place, eval, ha, hb]
  | times a k ha => simp only [place, eval, ha]
  | quotient a k ha =>
    simp only [place]
    split
    · rename_i same
      rw [same.1, same.2]
      simp only [eval]
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ positive, Nat.div_eq_of_lt inside, Nat.zero_add]
    · simp only [eval, ha]
  | remainder a k ha =>
    simp only [place]
    split
    · rename_i same
      rw [same.1, same.2]
      simp only [eval]
      rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt inside]
    · simp only [eval, ha]

-- Only the terms of a sum change an index that counts.
theorem Index.eval_term (e : Index) (i k j : Nat) (h : e.counts = false) :
    e.eval ⟨i, k⟩ = e.eval ⟨i, j⟩ := by
  induction e with
  | term => contradiction
  | thread | number => rfl
  | plus a b ha hb =>
    simp only [counts, Bool.or_eq_false_iff] at h
    simp only [eval, ha h.1, hb h.2]
  | times a n ha | quotient a n ha | remainder a n ha => simp only [eval, ha h]

theorem Index.fits_term (e : Index) (i k j : Nat) (h : e.counts = false) :
    e.last ⟨i, k⟩ = e.last ⟨i, j⟩ ∧ e.fits ⟨i, k⟩ = e.fits ⟨i, j⟩ := by
  induction e with
  | term => contradiction
  | thread | number => exact ⟨rfl, rfl⟩
  | plus a b ha hb =>
    simp only [counts, Bool.or_eq_false_iff] at h
    simp [last, fits, ha h.1, hb h.2]
  | times a n ha | quotient a n ha | remainder a n ha => simp [last, fits, ha h]

-- How many tiles cover so many rows or columns.
def tiles (n : Nat) : Nat := (n + 15) / 16

-- The row r of the 4 rows of a thread, and the column c of its 2 columns, in a
-- result with n columns.
def tileRow (n r : Nat) : Index :=
  .plus (.plus (.times (.quotient .thread (32 * tiles n)) 16)
    (.times (.quotient (.remainder .thread 32) 8) 4)) (.number r)
def tileColumn (n c : Nat) : Index :=
  .plus (.plus (.times (.remainder (.quotient .thread 32) (tiles n)) 16)
    (.times (.remainder .thread 8) 2)) (.number c)

-- The thread that has the element e.
def tileOwner (n e : Nat) : Nat :=
  let row := e / n
  let column := e % n
  (row / 16 * tiles n + column / 16) * 32 + (row % 16 / 4 * 8 + column % 16 / 2)

theorem tile_own (n r c : Nat) (hr : r < 4) (hc : c < 2) (p : Point)
    (inside : (tileColumn n c).eval p < n) :
    tileOwner n ((tileRow n r).eval p * n + (tileColumn n c).eval p) = p.thread := by
  have row : ((tileRow n r).eval p * n + (tileColumn n c).eval p) / n = (tileRow n r).eval p := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt inside, Nat.zero_add]
  have column : ((tileRow n r).eval p * n + (tileColumn n c).eval p) % n = (tileColumn n c).eval p := by
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt inside]
  simp only [tileOwner, row, column]
  simp only [tileRow, tileColumn, Index.eval]
  have whole := Nat.div_add_mod' (p.thread / 32) (tiles n)
  rw [Nat.div_div_eq_div_mul] at whole
  have above : (p.thread / (32 * tiles n) * 16 + p.thread % 32 / 8 * 4 + r) / 16 =
      p.thread / (32 * tiles n) := by omega
  have left : (p.thread / 32 % tiles n * 16 + p.thread % 8 * 2 + c) / 16 =
      p.thread / 32 % tiles n := by omega
  rw [above, left, whole]
  omega

theorem tile_covered (m n e : Nat) (inside : e < m * n) :
    let id := tileOwner n e
    id < tiles m * tiles n * 32 ∧
      (tileRow n (e / n % 4)).eval ⟨id, 0⟩ = e / n ∧ (tileColumn n (e % n % 2)).eval ⟨id, 0⟩ = e % n := by
  have positive : 0 < n := by
    apply Nat.pos_of_ne_zero
    rintro rfl
    simp at inside
  have low : e / n < m := Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])
  have side : e % n < n := Nat.mod_lt _ positive
  simp only [tileOwner, tileRow, tileColumn, Index.eval]
  generalize e / n = row at *
  generalize e % n = column at *
  have left : column / 16 < tiles n := by unfold tiles; omega
  have above : row / 16 < tiles m := by unfold tiles; omega
  have last : (row / 16 + 1) * tiles n ≤ tiles m * tiles n := Nat.mul_le_mul_right _ above
  rw [Nat.add_mul, Nat.one_mul] at last
  generalize same : row / 16 * tiles n + column / 16 = group at *
  have first : (group * 32 + (row % 16 / 4 * 8 + column % 16 / 2)) / 32 = group := by omega
  have quotient : group / tiles n = row / 16 := by
    rw [← same, Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt left,
      Nat.zero_add]
  have remainder : group % tiles n = column / 16 := by
    rw [← same, Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt left]
  rw [← Nat.div_div_eq_div_mul, first, quotient, remainder]
  omega

end Scone
