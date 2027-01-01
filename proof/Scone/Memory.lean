import Scone.Semantics
import Scone.Threads

/- How the numbers of tensors lie in memory. A buffer can hold f16 numbers after it held f32
numbers, or the other way round, so an address stands for 2 bytes. An f16 number has one of
them, and every other number has two. A load that does not find the whole number that one
store left there has no meaning. So the proofs show that no stage reads what was written
with another type, or a half of something that is not there any more. -/
namespace Scone

inductive Cell (α : Type) where
  | half (x : α)                     -- an f16 number
  | word (second : Bool) (x : α)     -- the first or the second half of another number

def Precision.cells : Precision → Nat
  | .full => 2
  | .half => 1

theorem Precision.cells_pos (p : Precision) : 0 < p.cells := by cases p <;> decide

-- The numbers i and j of an array share no address, and the number i is inside of the array.
theorem Precision.disjoint (p : Precision) (start : Nat) {i j a : Nat} (ne : i ≠ j) (low : start + i * p.cells ≤ a)
    (high : a < start + i * p.cells + p.cells) : a < start + j * p.cells ∨ start + j * p.cells + p.cells ≤ a := by
  cases p <;> simp only [Precision.cells] at * <;> omega

theorem Precision.inside (p : Precision) {i n : Nat} (h : i < n) : i * p.cells + p.cells ≤ n * p.cells := by
  cases p <;> simp only [Precision.cells] <;> omega

variable {α : Type} [Arithmetic α] [DecidableEq α]

def Cell.join : Cell α → Cell α → Option α
  | .word false x, .word true y => if x = y then some x else none
  | _, _ => none

def Cell.single : Cell α → Option α
  | .half x => some x
  | .word .. => none

-- The number of type p at an address.
def Flat.element (m : Flat (Cell α)) : Precision → Nat → Option α
  | .full, a => (m a).join (m (a+1))
  | .half, a => (m a).single

-- Two bytes can hold f16 numbers only. A store of any other number would not keep it, and the
-- proofs about a run show that there is none.
def Flat.put (m : Flat (Cell α)) : Precision → Nat → α → Flat (Cell α)
  | .full, a, x => (m.set a (.word false x)).set (a+1) (.word true x)
  | .half, a, x => m.set a (.half (Arithmetic.half x))

omit [Arithmetic α] in
theorem Flat.element_congr (m m' : Flat (Cell α)) (p : Precision) (a : Nat)
    (same : ∀ b, a ≤ b → b < a + p.cells → m b = m' b) : m.element p a = m'.element p a := by
  cases p with
  | full => simp only [Flat.element, same a (Nat.le_refl a) (by simp [Precision.cells]),
      same (a+1) (by omega) (by simp [Precision.cells])]
  | half => simp only [Flat.element, same a (Nat.le_refl a) (by simp [Precision.cells])]

-- The same data at another place.
omit [Arithmetic α] in
theorem Flat.element_moved (m m' : Flat (Cell α)) (p : Precision) (a b : Nat)
    (same : ∀ i < p.cells, m (a + i) = m' (b + i)) : m.element p a = m'.element p b := by
  have first := same 0 p.cells_pos
  cases p with
  | full => simp only [Flat.element, same 1 (by decide), show m a = m' b from first]
  | half => simp only [Flat.element, show m a = m' b from first]

theorem Flat.element_put (m : Flat (Cell α)) (p : Precision) (a : Nat) (x : α) :
    (m.put p a x).element p a = some (p.round x) := by
  cases p <;> simp [Flat.element, Flat.put, Flat.set, Cell.join, Cell.single, Precision.round]

omit [DecidableEq α] in
theorem Flat.put_rest (m : Flat (Cell α)) (p : Precision) (a b : Nat) (x : α)
    (outside : b < a ∨ a + p.cells ≤ b) : m.put p a x b = m b := by
  cases p with
  | full =>
    simp only [Precision.cells] at outside
    simp only [Flat.put, Flat.set]
    rw [if_neg (by omega), if_neg (by omega)]
  | half =>
    simp only [Precision.cells] at outside
    simp only [Flat.put, Flat.set]
    rw [if_neg (by omega)]

/-! ## A number in a thread

Other threads can access the memory between the two halves of a number. -/

def Precision.load (p : Precision) (a : Nat) (next : α → Thread (Cell α)) : Thread (Cell α) :=
  let whole : Option α → Thread (Cell α)
    | some x => next x
    | none => .undefined
  match p with
  | .full => .load a fun c => .load (a+1) fun d => whole (c.join d)
  | .half => .load a fun c => whole c.single

def Precision.store (p : Precision) (a : Nat) (x : α) (next : Thread (Cell α)) : Thread (Cell α) :=
  match p with
  | .full => .store a (.word false x) (.store (a+1) (.word true x) next)
  | .half => .store a (.half (Arithmetic.half x)) next

omit [Arithmetic α] in
theorem load_alone {R W : Nat → Prop} (p : Precision) (a : Nat) (next : α → Thread (Cell α)) (m : Flat (Cell α))
    (x : α) (there : m.element p a = some x) (mine : ∀ b, a ≤ b → b < a + p.cells → R b)
    (within : (next x).Within R W m) :
    (p.load a next).Within R W m ∧ (p.load a next).alone m = (next x).alone m := by
  cases p with
  | full =>
    simp only [Flat.element] at there
    simp only [Precision.cells] at mine
    simp only [Precision.load, Thread.Within, Thread.alone, there]
    exact ⟨⟨mine a (by omega) (by omega), mine (a+1) (by omega) (by omega), within⟩, trivial⟩
  | half =>
    simp only [Flat.element] at there
    simp only [Precision.cells] at mine
    simp only [Precision.load, Thread.Within, Thread.alone, there]
    exact ⟨⟨mine a (by omega) (by omega), within⟩, trivial⟩

omit [DecidableEq α] in
theorem store_alone {R W : Nat → Prop} (p : Precision) (a : Nat) (x : α) (next : Thread (Cell α)) (m : Flat (Cell α))
    (mine : ∀ b, a ≤ b → b < a + p.cells → W b) (within : next.Within R W (m.put p a x)) :
    (p.store a x next).Within R W m ∧ (p.store a x next).alone m = next.alone (m.put p a x) := by
  cases p with
  | full =>
    simp only [Precision.cells] at mine
    exact ⟨⟨mine a (by omega) (by omega), mine (a+1) (by omega) (by omega), within⟩, rfl⟩
  | half =>
    simp only [Precision.cells] at mine
    exact ⟨⟨mine a (by omega) (by omega), within⟩, rfl⟩

omit [Arithmetic α] in
theorem load_ends (p : Precision) (a : Nat) (next : α → Thread (Cell α)) (n : Nat) (h : ∀ x, (next x).Ends n) :
    (p.load a next).Ends (2 + n) := by
  rw [Nat.add_comm]
  have whole : ∀ (x : Option α) (k : Nat), n ≤ k → Thread.Ends k (match x with
      | some x => next x
      | none => .undefined) := by
    intro x k le
    cases x with
    | none => cases k <;> trivial
    | some x => exact (h x).more le
  cases p with
  | full => exact fun c d => whole (c.join d) n (Nat.le_refl n)
  | half => exact fun c => whole c.single (n+1) (by omega)

omit [DecidableEq α] in
theorem store_ends (p : Precision) (a : Nat) (x : α) (next : Thread (Cell α)) (n : Nat) (h : next.Ends n) :
    (p.store a x next).Ends (2 + n) := by
  rw [Nat.add_comm]
  cases p with
  | full => exact h
  | half => exact h.more (by omega)

/-! ## Arrays -/

def Flat.fill (m : Flat (Cell α)) (p : Precision) (a : Nat) : List α → Flat (Cell α)
  | [] => m
  | x :: xs => (m.put p a x).fill p (a + p.cells) xs

omit [DecidableEq α] in
theorem Flat.fill_rest (m : Flat (Cell α)) (p : Precision) (a : Nat) (xs : List α) (b : Nat)
    (outside : b < a ∨ a + xs.length * p.cells ≤ b) : m.fill p a xs b = m b := by
  induction xs generalizing m a with
  | nil => rfl
  | cons x xs ih =>
    rw [List.length_cons, Nat.succ_mul] at outside
    rw [fill, ih _ _ (by omega), put_rest _ _ _ _ _ (by omega)]

theorem Flat.element_fill (m : Flat (Cell α)) (p : Precision) (a : Nat) (xs : List α) (i : Nat) (x : α)
    (there : xs[i]? = some x) : (m.fill p a xs).element p (a + i * p.cells) = some (p.round x) := by
  induction xs generalizing m a i with
  | nil => simp at there
  | cons y ys ih =>
    cases i with
    | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq] at there
      rw [Nat.zero_mul, Nat.add_zero, fill, element_congr _ (m.put p a y) p a
        fun b low high => fill_rest _ _ _ _ _ (.inl high), element_put, there]
    | succ i =>
      rw [Nat.succ_mul, Nat.add_comm (i * p.cells), ← Nat.add_assoc]
      exact ih _ _ i (by simpa using there)

end Scone
