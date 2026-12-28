import Scone.Plan

/- Arithmetic and scheduling lemmas. A combine can include rounding, FTZ
and NaN classification. No algebraic law about it is required. -/
namespace Scone.Parallel
variable {α β : Type}

def tree (combine : α → α → α) (leaf : Nat → α) : Nat → Nat → α
  | 0, i => leaf i
  | d+1, i => combine (tree combine leaf d i) (tree combine leaf d (i + 2^d))

-- Each round reads the snapshot after the previous barrier. Thread i writes
-- only scratch[i]. Threads not divisible by twice the stride do nothing.
def scratch (combine : α → α → α) (leaf : Nat → α) : Nat → Nat → α
  | 0, i => leaf i
  | d+1, i =>
    let prev := scratch combine leaf d
    if i % (2 * 2^d) = 0 then combine (prev i) (prev (i + 2^d)) else prev i

theorem fixed_tree (combine : α → α → α) (leaf : Nat → α) (d k : Nat) :
    scratch combine leaf d (k * 2^d) = tree combine leaf d (k * 2^d) := by
  induction d generalizing k with
  | zero => rfl
  | succ d ih =>
    rw [scratch, tree, Nat.pow_succ', if_pos (Nat.mul_mod_left _ _)]
    rw [← Nat.mul_assoc, ← Nat.succ_mul, ih, ih]

-- After the barrier every read is from the live prefix. The two source
-- addresses belong to disjoint pairs in this round.
theorem pair_addresses (stride i j n : Nat) (hs : 0 < stride)
    (hj : j * (2*stride) + 2*stride ≤ n) (h : i < j) :
    i * (2*stride) + stride < j * (2*stride) ∧ j * (2*stride) + stride < n := by
  have := Nat.mul_le_mul_right (2 * stride) (Nat.succ_le_of_lt h)
  rw [Nat.succ_mul] at this
  omega

-- One loader for each shared position of a 16 by 16 tile.
theorem tile_address (r c s t : Nat) (hr : r < 16) (hc : c < 16) (ht : t < 16) :
    r*16+c < 256 ∧ (r*16+c = s*16+t ↔ r = s ∧ c = t) := by omega

def tiled (step : α → β → α) : Nat → α → List β → α
  | 0, acc, _ => acc
  | tiles+1, acc, xs => tiled step tiles ((xs.take 16).foldl step acc) (xs.drop 16)

-- Partial last tiles include only the valid terms. Each step may round twice.
theorem tiled_order (step : α → β → α) (tiles : Nat) (acc : α) (xs : List β)
    (h : xs.length ≤ tiles * 16) : tiled step tiles acc xs = xs.foldl step acc := by
  induction tiles generalizing xs acc with
  | zero =>
    have : xs = [] := by simp_all
    simp [this, tiled]
  | succ tiles ih =>
    rw [tiled, ih _ _ (by rw [List.length_drop]; omega),
      ← List.foldl_append, List.take_append_drop]

-- If a significand product is near the normal boundary, the sign bit of
-- its low word detects which side of the boundary it is on. The two
-- boundaries are 2^46 and 2^47 depending on the exponent sum.
theorem low_word (p : Nat) (near :
    (2^46 ≤ p + 2^31 ∧ p < 2^46 + 2^31) ∨
    (2^47 ≤ p + 2^31 ∧ p < 2^47 + 2^31)) :
    2^31 ≤ p % 2^32 ↔ (p < 2^46 ∨ (2^46 + 2^31 ≤ p ∧ p < 2^47)) := by
  omega

end Scone.Parallel

namespace Scone

variable {α : Type} [Arithmetic α]

omit [Arithmetic α] in
private theorem tree_pass (combine : α → α → α) (leaf : Nat → α) (d i : Nat) :
    Parallel.tree combine (fun k => combine (leaf (2*k)) (leaf (2*k+1))) d i =
      Parallel.tree combine leaf (d+1) (2*i) := by
  induction d generalizing i with
  | zero => rfl
  | succ d ih =>
    rw [Parallel.tree, ih, ih, Nat.mul_add, ← Nat.pow_succ']
    rfl

-- The passes of a sum, the fixed tree with zero for the missing leaves, and the
-- strided rounds with barriers of M59 agree without reassociation. They need
-- only that zero and zero are zero.
theorem total_tree (zeros : Arith.add.apply (zero : α) zero = zero) (n : Nat) (term : Nat → α) :
    let leaf (k : Nat) := if k < n then term k else zero
    ∃ d, n ≤ 2^d ∧
      total n term = Arith.add.apply (Parallel.tree Arith.add.apply leaf d 0) zero ∧
      total n term = Arith.add.apply (Parallel.scratch Arith.add.apply leaf d 0) zero := by
  have same : ∀ (leaf : Nat → α) (d : Nat),
      Parallel.scratch Arith.add.apply leaf d 0 = Parallel.tree Arith.add.apply leaf d 0 := by
    intro leaf d
    simpa using Parallel.fixed_tree Arith.add.apply leaf d 0
  simp only [same, and_self]
  induction n using Nat.strongRecOn generalizing term with
  | ind n ih =>
    rw [total]
    split
    · rename_i small
      exact ⟨1, small, rfl⟩
    · obtain ⟨d, enough, tree⟩ := ih (half n) (by unfold half; omega) (neighbours n term)
      refine ⟨d+1, by rw [Nat.pow_succ]; unfold half at enough; omega, ?_⟩
      have leaves : (fun k => if k < half n then neighbours n term k else zero) = fun k =>
          Arith.add.apply (if 2*k < n then term (2*k) else zero)
            (if 2*k+1 < n then term (2*k+1) else zero) := by
        funext k
        split
        · rfl
        · have : half n ≤ k := by omega
          unfold half at this
          rw [if_neg (by omega), if_neg (by omega), zeros]
      rw [tree, leaves, tree_pass Arith.add.apply (fun k => if k < n then term k else zero)]

end Scone
