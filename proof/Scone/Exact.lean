import Scone.Forward
import Scone.Float

/- Programs of f32 without rounding, and how their values change with their inputs. A
derivative is about these numbers: rounding has steps, and no derivative. -/
namespace Scone

set_option exponentiation.threshold 1200

/-! ## Exact numbers -/

-- Each finite number of f32 is a fraction. The others have no counterpart.
def Real.exact : Real → Rat
  | .finite negative n => ((signed negative n : Int) : Rat) / ((2^1074 : Nat) : Rat)
  | _ => 0

instance : Arithmetic Rat where
  element := .f32
  word bits := (decode bits).exact
  apply
    | .add, x, y => x + y
    | .sub, x, y => x - y
    | .mul, x, y => x * y
    | .minimum, x, y => if y < x then y else x
    | .maximum, x, y => if x < y then y else x
  half x := x                        -- nothing rounds here
  assoc := nofun
  zeros := nofun

-- A number that moves: where it is, and how fast it changes. The rules for the rate are
-- those of calculus for sums and products. The least of two numbers changes like the
-- one that is chosen.
structure Moving where
  value : Rat
  rate : Rat

instance : Arithmetic Moving where
  element := .f32
  word bits := ⟨Arithmetic.word bits, 0⟩
  apply
    | .add, x, y => ⟨x.value + y.value, x.rate + y.rate⟩
    | .sub, x, y => ⟨x.value - y.value, x.rate - y.rate⟩
    | .mul, x, y => ⟨x.value * y.value, x.rate * y.value + x.value * y.rate⟩
    | .minimum, x, y => if y.value < x.value then y else x
    | .maximum, x, y => if x.value < y.value then y else x
  half x := x
  assoc := nofun
  zeros := nofun

theorem exact_zero : (Arithmetic.word 0 : Rat) = 0 := by
  have bits : decode 0 = .finite false 0 := by decide +kernel
  show (decode 0).exact = 0
  rw [bits]
  show ((0 : Int) : Rat) / _ = 0
  rw [show ((0 : Int) : Rat) = 0 from rfl, Rat.div_def, Rat.zero_mul]

private theorem exact_sign (negative : Bool) (k : Word) (bits : decode k = .finite negative (2^1074)) :
    (Arithmetic.word k : Rat) = if negative then -1 else 1 := by
  show (decode k).exact = _
  rw [bits, Real.exact]
  have positive : 0 < 2^1074 := Nat.pow_pos (by decide)
  generalize 2^1074 = n at positive
  have some_ : ((n : Nat) : Rat) ≠ 0 := by
    intro h
    have : n = 0 := Rat.natCast_inj.mp h
    omega
  have same : ((n : Int) : Rat) = (n : Rat) := rfl
  cases negative
  · simp only [signed, Bool.false_eq_true, if_false, same]
    grind
  · simp only [signed, if_true, Rat.intCast_neg, same]
    grind

theorem exact_one : (Arithmetic.word one : Rat) = 1 := exact_sign false one (by decide +kernel)
theorem exact_minusOne : (Arithmetic.word minusOne : Rat) = -1 := exact_sign true minusOne (by decide +kernel)

/-! ## Sums -/

-- The sum of f i for all i < n.
def upTo : Nat → (Nat → Rat) → Rat
  | 0, _ => 0
  | n+1, f => upTo n f + f n

theorem upTo_congr {n : Nat} {f g : Nat → Rat} (h : ∀ i < n, f i = g i) : upTo n f = upTo n g := by
  induction n with
  | zero => rfl
  | succ n ih => rw [upTo, upTo, ih fun i hi => h i (by omega), h n (by omega)]

theorem upTo_zero (n : Nat) : upTo n (fun _ => 0) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => rw [upTo, ih]; grind

theorem upTo_add (n : Nat) (f g : Nat → Rat) : upTo n (fun i => f i + g i) = upTo n f + upTo n g := by
  induction n with
  | zero => simp only [upTo]; grind
  | succ n ih => simp only [upTo, ih]; grind

theorem upTo_mul (n : Nat) (c : Rat) (f : Nat → Rat) : upTo n (fun i => c * f i) = c * upTo n f := by
  induction n with
  | zero => simp only [upTo]; grind
  | succ n ih => simp only [upTo, ih]; grind

theorem upTo_swap (m n : Nat) (f : Nat → Nat → Rat) :
    upTo m (fun i => upTo n (fun j => f i j)) = upTo n (fun j => upTo m (fun i => f i j)) := by
  induction m with
  | zero => simp only [upTo, upTo_zero]
  | succ m ih => simp only [upTo, ih, upTo_add]

theorem upTo_append (m n : Nat) (f : Nat → Rat) : upTo (m+n) f = upTo m f + upTo n fun i => f (m+i) := by
  induction n with
  | zero => simp only [upTo, Nat.add_zero]; grind
  | succ n ih => rw [← Nat.add_assoc, upTo, ih, upTo]; grind

-- Row after row.
theorem upTo_rows (m n : Nat) (f : Nat → Rat) :
    upTo (m*n) f = upTo m fun i => upTo n fun j => f (i*n+j) := by
  induction m with
  | zero => simp only [Nat.zero_mul, upTo]
  | succ m ih => rw [Nat.succ_mul, upTo_append, ih, upTo]

theorem upTo_change (n a : Nat) (h : a < n) (f : Nat → Rat) (y : Rat) :
    upTo n (fun i => if i = a then y else f i) = upTo n f + (y - f a) := by
  induction n with
  | zero => omega
  | succ n ih =>
    rw [upTo, upTo]
    by_cases last : a = n
    · subst last
      rw [if_pos rfl, upTo_congr (g := f) fun i hi => if_neg (by omega)]
      grind
    · rw [ih (by omega), if_neg (Ne.symm last)]
      grind

section
variable {α : Type} [Arithmetic α]

-- What keeps sums of two numbers and zero keeps all sums, in whichever order they are added.
structure Additive (φ : α → Rat) : Prop where
  zero : φ zero = 0
  add : ∀ x y, φ (Arith.add.apply x y) = φ x + φ y

theorem Additive.fold {φ : α → Rat} (h : Additive φ) (n : Nat) (f : Nat → α) :
    φ (fold n f) = upTo n fun i => φ (f i) := by
  induction n with
  | zero => exact h.zero
  | succ n ih => rw [upTo, ← ih, ← h.add]; simp [Scone.fold, List.range_succ]

private theorem upTo_pairs (k : Nat) (f : Nat → Rat) :
    upTo k (fun i => f (2*i) + f (2*i+1)) = upTo (2*k) f := by
  induction k with
  | zero => rfl
  | succ k ih => rw [upTo, ih, show 2*(k+1) = 2*k+1+1 from by omega, upTo, upTo]; grind

theorem Additive.total {φ : α → Rat} (h : Additive φ) (n : Nat) (f : Nat → α) :
    φ (total n f) = upTo n fun i => φ (f i) := by
  have pass : ∀ (n : Nat) (f : Nat → α),
      upTo (half n) (fun i => φ (neighbours n f i)) = upTo n fun i => φ (f i) := by
    intro n f
    simp only [neighbours, h.add]
    rw [upTo_pairs (half n) fun j => φ (if j < n then f j else Scone.zero),
      show 2 * half n = n + (2 * half n - n) from by unfold half; omega, upTo_append]
    have inside : upTo n (fun i => φ (if i < n then f i else Scone.zero)) = upTo n fun i => φ (f i) :=
      upTo_congr fun i hi => by rw [if_pos hi]
    have outside : upTo (2 * half n - n) (fun i => φ (if n+i < n then f (n+i) else Scone.zero)) = 0 := by
      rw [upTo_congr (g := fun _ => 0) fun i _ => by rw [if_neg (by omega), h.zero], upTo_zero]
    rw [inside, outside]
    grind
  induction n using Nat.strongRecOn generalizing f with
  | ind n ih =>
    rw [Scone.total]
    split
    · rename_i small
      have one : half n = 1 := by unfold half; omega
      have := pass n f
      rw [one, upTo, upTo] at this
      rw [h.add, h.zero, ← this]
      grind
    · rw [ih (half n) (by unfold half; omega), pass]
end

theorem additive_id : Additive (fun x : Rat => x) := ⟨exact_zero, fun _ _ => rfl⟩
theorem additive_rate : Additive Moving.rate := ⟨rfl, fun _ _ => rfl⟩

/-! ## Other numbers in the same program -/

variable {α β : Type} [Arithmetic α] [Arithmetic β]

-- A function that commutes with all operations on numbers commutes with programs.
structure Preserves (φ : α → β) : Prop where
  element : Element.of α = Element.of β
  word : ∀ k, φ (Arithmetic.word k) = Arithmetic.word k
  apply : ∀ (op : Arith) x y, φ (op.apply x y) = op.apply (φ x) (φ y)
  rounded : ∀ x, φ (Arithmetic.half x) = Arithmetic.half (φ x)

def Datum.map {α β : Type} (φ : α → β) (x : Datum α) : Datum β := ⟨x.shape, x.elements.map φ, by simp [x.sized]⟩

theorem Datum.ext' {α : Type} (x y : Datum α) (shape : x.shape = y.shape) (elements : x.elements = y.elements) : x = y := by
  obtain ⟨s, xs, hx⟩ := x
  obtain ⟨t, ys, hy⟩ := y
  cases shape
  cases elements
  rfl

theorem Datum.map_tabulate {α β : Type} (φ : α → β) (s : Shape) (f : List Nat → α) :
    (tabulate s f).map φ = tabulate s fun cs => φ (f cs) := by
  apply Datum.ext'
  · rfl
  · apply List.ext_getElem <;> simp [Datum.map, tabulate]

section
variable {φ : α → β} (h : Preserves φ)
include h

theorem Preserves.read (xs : List α) (i : Nat) : readZero (xs.map φ) i = φ (readZero xs i) := by
  simp only [readZero, List.getElem?_map]
  cases xs[i]? with
  | none => exact (h.word 0).symm
  | some x => rfl

theorem Preserves.fold (n : Nat) (f : Nat → α) : φ (fold n f) = fold n fun i => φ (f i) := by
  induction n with
  | zero => exact h.word 0
  | succ n ih =>
    simp only [Scone.fold, List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil] at ih ⊢
    rw [h.apply, ih]

theorem Preserves.total (n : Nat) (f : Nat → α) : φ (total n f) = total n fun i => φ (f i) := by
  have step : ∀ (n : Nat) (f : Nat → α) k, φ (neighbours n f k) = neighbours n (fun i => φ (f i)) k := by
    intro n f k
    have read : ∀ j, φ (if j < n then f j else zero) = if j < n then φ (f j) else zero := by
      intro j
      split
      · rfl
      · exact h.word 0
    simp only [neighbours, h.apply, read]
  induction n using Nat.strongRecOn generalizing f with
  | ind n ih =>
    rw [Scone.total, Scone.total.eq_1 n fun i => φ (f i)]
    split
    · rw [h.apply, step]; exact congrArg _ (h.word 0)
    · rw [ih (half n) (by unfold half; omega)]
      exact congrArg _ (funext (step n f))

theorem Preserves.round (p : Precision) (x : α) : φ (p.round x) = p.round (φ x) := by
  cases p with
  | full => rfl
  | half => exact h.rounded x

theorem Preserves.binary (op : Binary) (x y : Datum α) :
    (x.map φ).binary op (y.map φ) = (x.binary op y).map (Datum.map φ) := by
  have at_ : ∀ cs, op.at (x.map φ) (y.map φ) cs = φ (op.at x y cs) := by
    intro cs
    have zero_ : (zero : β) = φ zero := (h.word 0).symm
    cases op with
    | each op => simp only [Binary.at, Datum.at, Datum.map, h.read, h.apply]
    | matmul => simp only [Binary.at, Datum.at, Datum.map, h.read, h.apply, h.fold, h.round, zero_]
  have shapes : (x.map φ).shape = x.shape ∧ (y.map φ).shape = y.shape := ⟨rfl, rfl⟩
  simp only [Datum.binary, ← h.element, shapes, at_, Option.map_map, Function.comp_def, Datum.map_tabulate]

theorem Preserves.unary (op : Unary) (x : Datum α) :
    (x.map φ).unary op = (x.unary op).map (Datum.map φ) := by
  have at_ : ∀ s cs, op.at (x.map φ) s cs = φ (op.at x s cs) := by
    intro s cs
    have read : ∀ xs : List α, readZero (xs.map φ) = fun i => φ (readZero xs i) := fun xs => funext (h.read xs)
    cases op <;> simp only [Unary.at, Datum.at, Datum.map, read, h.total, h.round]
  have shape : (x.map φ).shape = x.shape := rfl
  simp only [Datum.unary, shape, at_, Option.map_map, Function.comp_def, Datum.map_tabulate]

theorem Preserves.value (args : List (Datum α)) (env : List (Option (Datum α))) (env' : List (Option (Datum β)))
    (n : Node) (operands : ∀ a ∈ n.operands, env'[a]?.join = env[a]?.join.map (Datum.map φ)) (args' : List (Datum β))
    (inputs : ∀ i, n = .input i → args'[i]? = args[i]?.map (Datum.map φ)) :
    n.value args' env' = (n.value args env).map (Datum.map φ) := by
  cases n with
  | input i => exact inputs i rfl
  | constant k =>
    simp only [Node.value, Option.map_some, Option.some.injEq]
    exact Datum.ext' _ _ rfl (by simp [Datum.map, scalar, h.word])
  | binary op a b =>
    simp only [Node.value, operands a (by simp [Node.operands]), operands b (by simp [Node.operands])]
    cases env[a]?.join <;> cases env[b]?.join <;> simp [h.binary]
  | unary op a =>
    simp only [Node.value, operands a (by simp [Node.operands])]
    cases env[a]?.join <;> simp [h.unary]
end

theorem preserves_value : Preserves Moving.value := by
  refine ⟨rfl, fun _ => rfl, fun op x y => ?_, fun _ => rfl⟩
  cases op <;> first
    | rfl
    | (simp only [Arith.apply, Arithmetic.apply]; split <;> rfl)

-- A number that stands still.
def still (x : Rat) : Moving := ⟨x, 0⟩

theorem preserves_still : Preserves still := by
  refine ⟨rfl, fun _ => rfl, fun op x y => ?_, fun _ => rfl⟩
  cases op
  case add => exact congrArg (Moving.mk _) (show (0 : Rat) = 0 + 0 by grind)
  case sub => exact congrArg (Moving.mk _) (show (0 : Rat) = 0 - 0 by grind)
  case mul => exact congrArg (Moving.mk _) (show (0 : Rat) = 0 * y + x * 0 by grind)
  all_goals simp only [still, Arith.apply, Arithmetic.apply]; split <;> rfl

end Scone
