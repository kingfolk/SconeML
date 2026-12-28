/- Printed numbers can be read back, also in front of other text. -/
namespace Scone

private def value (ds : List Char) : Nat := ds.foldl (fun a c => 10*a + (c.toNat - 48)) 0

private theorem digit (d : Nat) (h : d < 10) :
    (Nat.digitChar d).isDigit = true ∧ (Nat.digitChar d).toNat - 48 = d := by
  have : ∀ d : Fin 10, (Nat.digitChar d.val).isDigit = true ∧
      (Nat.digitChar d.val).toNat - 48 = d.val := by decide
  exact this ⟨d, h⟩

private theorem digits_core (fuel n : Nat) (ds : List Char) (h : n < fuel) :
    ∃ front, Nat.toDigitsCore 10 fuel n ds = front ++ ds ∧ front ≠ [] ∧
      (∀ c ∈ front, c.isDigit = true) ∧ value front = n := by
  induction fuel generalizing n ds with
  | zero => omega
  | succ fuel ih =>
    have last := digit (n % 10) (Nat.mod_lt _ (by decide))
    rw [Nat.toDigitsCore]
    split
    · rename_i small
      refine ⟨[Nat.digitChar (n % 10)], rfl, by simp, by simpa using last.1, ?_⟩
      simp only [value, List.foldl_cons, List.foldl_nil, last.2]
      omega
    · obtain ⟨front, text, _, digits, number⟩ :=
        ih (n / 10) (Nat.digitChar (n % 10) :: ds) (by omega)
      refine ⟨front ++ [Nat.digitChar (n % 10)], by simp [text], by simp, ?_, ?_⟩
      · intro c hc
        rcases List.mem_append.mp hc with hc | hc
        · exact digits c hc
        · simp only [List.mem_singleton] at hc
          exact hc ▸ last.1
      · unfold value at number ⊢
        rw [List.foldl_append, number]
        simp only [List.foldl_cons, List.foldl_nil, last.2]
        omega

theorem nat_digits (n : Nat) : ∃ ds, (toString n).data = ds ∧ ds ≠ [] ∧
    (∀ c ∈ ds, c.isDigit = true) ∧ value ds = n := by
  obtain ⟨front, text, rest⟩ := digits_core (n+1) n [] (Nat.lt_succ_self n)
  exact ⟨front, by simpa [toString, Nat.repr, Nat.toDigits] using text, rest⟩

-- The next character ends the number.
def Ends : List Char → Prop
  | [] => True
  | c :: _ => c.isDigit = false

private theorem split_digits (a b r s : List Char) (ha : ∀ c ∈ a, c.isDigit = true)
    (hb : ∀ c ∈ b, c.isDigit = true) (hr : Ends r) (hs : Ends s) (h : a ++ r = b ++ s) :
    a = b ∧ r = s := by
  induction a generalizing b with
  | nil =>
    cases b with
    | nil => exact ⟨rfl, h⟩
    | cons d b =>
      subst h
      have := hb d (by simp)
      simp_all [Ends]
  | cons c a ih =>
    cases b with
    | nil =>
      have := ha c (by simp)
      subst h
      simp_all [Ends]
    | cons d b =>
      simp only [List.cons_append, List.cons.injEq] at h
      obtain ⟨rfl, h⟩ := h
      obtain ⟨rfl, rest⟩ := ih b (fun x hx => ha x (by simp [hx])) (fun x hx => hb x (by simp [hx])) h
      exact ⟨rfl, rest⟩

theorem nat_unique (m n : Nat) (r s : List Char) (hr : Ends r) (hs : Ends s)
    (h : (toString m).data ++ r = (toString n).data ++ s) : m = n ∧ r = s := by
  obtain ⟨a, ea, _, da, va⟩ := nat_digits m
  obtain ⟨b, eb, _, db, vb⟩ := nat_digits n
  rw [ea, eb] at h
  obtain ⟨rfl, rest⟩ := split_digits a b r s da db hr hs h
  exact ⟨va.symm.trans vb, rest⟩

private theorem negative (n : Nat) (m : Nat) (r s : List Char) :
    '-' :: (toString (n+1)).data ++ r ≠ (toString m).data ++ s := by
  obtain ⟨b, eb, some, db, _⟩ := nat_digits m
  rw [eb]
  cases b with
  | nil => contradiction
  | cons d b =>
    intro h
    simp only [List.cons_append, List.cons.injEq] at h
    have := db d (by simp)
    rw [← h.1] at this
    exact absurd this (by decide)

-- The text of an integer in Lean, OCaml and C. The library defines the same
-- text by a function that proofs cannot look into.
def decimal : Int → String
  | .ofNat m => toString m
  | .negSucc m => "-" ++ toString (m+1)

private theorem int_text (n : Int) : (decimal n).data = match n with
    | .ofNat m => (toString m).data
    | .negSucc m => '-' :: (toString (m+1)).data := by
  cases n <;> simp [decimal]

theorem int_unique (m n : Int) (r s : List Char) (hr : Ends r) (hs : Ends s)
    (h : (decimal m).data ++ r = (decimal n).data ++ s) : m = n ∧ r = s := by
  rw [int_text, int_text] at h
  cases m <;> cases n
  · obtain ⟨rfl, rest⟩ := nat_unique _ _ r s hr hs h
    exact ⟨rfl, rest⟩
  · exact absurd h.symm (negative _ _ _ _)
  · exact absurd h (negative _ _ _ _)
  · simp only [List.cons_append, List.cons.injEq, true_and] at h
    obtain ⟨eq, rest⟩ := nat_unique _ _ r s hr hs h
    exact ⟨by rw [Nat.succ.inj eq], rest⟩

/-! ## Hexadecimal digits -/

def hexDigit (bits : BitVec 32) (i : Nat) : Char := Nat.digitChar (bits.toNat / 16^i % 16)

-- Always eight digits.
def hex (bits : BitVec 32) : String := ⟨[7, 6, 5, 4, 3, 2, 1, 0].map (hexDigit bits)⟩

private theorem hex_digit (a b : BitVec 32) (i : Nat) (h : hexDigit a i = hexDigit b i) :
    a.toNat / 16^i % 16 = b.toNat / 16^i % 16 := by
  have : ∀ x y : Fin 16, Nat.digitChar x.val = Nat.digitChar y.val → x = y := by decide
  exact congrArg Fin.val (this ⟨_, Nat.mod_lt _ (by decide)⟩ ⟨_, Nat.mod_lt _ (by decide)⟩ h)

theorem hex_unique (a b : BitVec 32) (r s : List Char)
    (h : (hex a).data ++ r = (hex b).data ++ s) : a = b ∧ r = s := by
  obtain ⟨same, rest⟩ := List.append_inj h rfl
  refine ⟨BitVec.eq_of_toNat_eq ?_, rest⟩
  simp only [hex, List.map_cons, List.map_nil, List.cons.injEq, and_true] at same
  obtain ⟨h7, h6, h5, h4, h3, h2, h1, h0⟩ := same
  have h7 := hex_digit a b 7 h7
  have h6 := hex_digit a b 6 h6
  have h5 := hex_digit a b 5 h5
  have h4 := hex_digit a b 4 h4
  have h3 := hex_digit a b 3 h3
  have h2 := hex_digit a b 2 h2
  have h1 := hex_digit a b 1 h1
  have h0 := hex_digit a b 0 h0
  have := a.isLt
  have := b.isLt
  omega

end Scone
