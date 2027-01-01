import Scone.Decimal
import Scone.Execution

/- The texts of everything that the checker gets, and proofs that no two values
have the same text. So an accepted text can only mean what the binding wrote. -/
namespace Scone

/-! ## Lists -/

def following (separator : Char) : List String → String
  | [] => ""
  | x :: xs => separator.toString ++ (x ++ following separator xs)

def joined (separator : Char) : List String → String
  | [] => ""
  | x :: xs => x ++ following separator xs

private theorem following_data (c : Char) (x : String) (xs : List String) :
    (following c (x :: xs)).data = c :: (x.data ++ (following c xs).data) := by
  simp only [following, String.data_append]; rfl

-- An item ends where the next one or the end of the list begins.
private def Next (c : Char) (Stop : List Char → Prop) (r : List Char) : Prop :=
  Stop r ∨ ∃ t, r = c :: t

private theorem next_following (c : Char) (Stop : List Char → Prop) (xs : List String)
    (r : List Char) (stop : Stop r) : Next c Stop ((following c xs).data ++ r) := by
  cases xs with
  | nil => exact .inl stop
  | cons x xs => exact .inr ⟨_, by rw [following_data]; rfl⟩

section
variable {α : Type} (text : α → String) (Good : α → Prop) (c : Char) (Stop : List Char → Prop)

private def Items : Prop := ∀ x y r s, Good x → Good y → Next c Stop r → Next c Stop s →
  (text x).data ++ r = (text y).data ++ s → x = y ∧ r = s

private theorem following_unique (items : Items text Good c Stop) (apart : ∀ t, ¬ Stop (c :: t))
    (xs ys : List α) (r s : List Char) (hx : ∀ x ∈ xs, Good x) (hy : ∀ y ∈ ys, Good y)
    (hr : Stop r) (hs : Stop s)
    (h : (following c (xs.map text)).data ++ r = (following c (ys.map text)).data ++ s) :
    xs = ys ∧ r = s := by
  induction xs generalizing ys with
  | nil =>
    cases ys with
    | nil => exact ⟨rfl, h⟩
    | cons y ys =>
      rw [List.map_cons, following_data] at h
      have : r = c :: _ := h
      exact absurd (this ▸ hr) (apart _)
  | cons x xs ih =>
    cases ys with
    | nil =>
      rw [List.map_cons, following_data] at h
      have : s = c :: _ := h.symm
      exact absurd (this ▸ hs) (apart _)
    | cons y ys =>
      simp only [List.map_cons, following_data, List.cons_append, List.cons.injEq, true_and,
        List.append_assoc] at h
      obtain ⟨rfl, more⟩ := items x y _ _ (hx x (by simp)) (hy y (by simp))
        (next_following c Stop _ r hr) (next_following c Stop _ s hs) h
      obtain ⟨rfl, last⟩ := ih ys (fun x h => hx x (by simp [h])) (fun y h => hy y (by simp [h])) more
      exact ⟨rfl, last⟩

private theorem joined_unique (items : Items text Good c Stop) (apart : ∀ t, ¬ Stop (c :: t))
    (begins : ∀ x t, Good x → ¬ Stop ((text x).data ++ t))
    (xs ys : List α) (r s : List Char) (hx : ∀ x ∈ xs, Good x) (hy : ∀ y ∈ ys, Good y)
    (hr : Stop r) (hs : Stop s)
    (h : (joined c (xs.map text)).data ++ r = (joined c (ys.map text)).data ++ s) :
    xs = ys ∧ r = s := by
  cases xs with
  | nil =>
    cases ys with
    | nil => exact ⟨rfl, h⟩
    | cons y ys =>
      simp only [List.map_cons, joined, String.data_append, List.append_assoc] at h
      have : r = _ := h
      exact absurd (this ▸ hr) (begins y _ (hy y (by simp)))
  | cons x xs =>
    cases ys with
    | nil =>
      simp only [List.map_cons, joined, String.data_append, List.append_assoc] at h
      have : s = _ := h.symm
      exact absurd (this ▸ hs) (begins x _ (hx x (by simp)))
    | cons y ys =>
      simp only [List.map_cons, joined, String.data_append, List.append_assoc] at h
      obtain ⟨rfl, more⟩ := items x y _ _ (hx x (by simp)) (hy y (by simp))
        (next_following c Stop _ r hr) (next_following c Stop _ s hs) h
      obtain ⟨rfl, last⟩ := following_unique text Good c Stop items apart xs ys r s
        (fun x h => hx x (by simp [h])) (fun y h => hy y (by simp [h])) hr hs more
      exact ⟨rfl, last⟩
end

/-! ## Numbers -/

def numbers (ns : List Nat) : String := joined ':' (ns.map toString)

private def NoNumber (sep : Char) : List Char → Prop
  | [] => True
  | c :: _ => c.isDigit = false ∧ c ≠ sep

private theorem number_items (sep : Char) (other : sep.isDigit = false) :
    Items (toString : Nat → String) (fun _ => True) sep (NoNumber sep) := by
  have ends : ∀ r, Next sep (NoNumber sep) r → Ends r := by
    rintro r (h | ⟨t, rfl⟩)
    · cases r with
      | nil => trivial
      | cons c r => exact h.1
    · exact other
  intro x y r s _ _ hr hs h
  exact nat_unique x y r s (ends r hr) (ends s hs) h

private theorem number_apart (sep : Char) (t : List Char) : ¬ NoNumber sep (sep :: t) :=
  fun h => h.2 rfl

private theorem number_head (n : Nat) : ∃ c cs, (toString n).data = c :: cs ∧ c.isDigit = true := by
  obtain ⟨ds, text, some, digits, _⟩ := nat_digits n
  cases ds with
  | nil => contradiction
  | cons c cs => exact ⟨c, cs, text, digits c (by simp)⟩

private theorem separated_unique (sep : Char) (other : sep.isDigit = false) (ns ms : List Nat)
    (r s : List Char) (hr : NoNumber sep r) (hs : NoNumber sep s)
    (h : (joined sep (ns.map toString)).data ++ r = (joined sep (ms.map toString)).data ++ s) :
    ns = ms ∧ r = s :=
  joined_unique toString (fun _ => True) sep (NoNumber sep) (number_items sep other)
    (number_apart sep) (fun n t _ stop => by
      obtain ⟨c, cs, text, digit⟩ := number_head n
      rw [text] at stop
      exact absurd (digit.symm.trans stop.1) (by decide))
    ns ms r s (fun _ _ => trivial) (fun _ _ => trivial) hr hs h

private theorem numbers_unique (ns ms : List Nat) (r s : List Char) (hr : NoNumber ':' r)
    (hs : NoNumber ':' s) (h : (numbers ns).data ++ r = (numbers ms).data ++ s) :
    ns = ms ∧ r = s := separated_unique ':' (by decide) ns ms r s hr hs h

private theorem numbers_same (ns ms : List Nat) (h : numbers ns = numbers ms) : ns = ms :=
  (numbers_unique ns ms [] [] trivial trivial (by rw [h])).1

private theorem numbers_head (n : Nat) (ns : List Nat) :
    ∃ c cs, (numbers (n :: ns)).data = c :: cs ∧ c.isDigit = true := by
  obtain ⟨c, cs, text, digit⟩ := number_head n
  exact ⟨c, _, by simp only [numbers, List.map_cons, joined, String.data_append, text]; rfl, digit⟩

def flat (ps : List (Nat × Nat)) : List Nat := ps.flatMap fun p => [p.1, p.2]

private theorem flat_unique : ∀ ps qs, flat ps = flat qs → ps = qs
  | [], [], _ => rfl
  | [], _ :: _, h => by simp [flat] at h
  | _ :: _, [], h => by simp [flat] at h
  | p :: ps, q :: qs, h => by
    simp only [flat, List.flatMap_cons, List.cons_append, List.nil_append, List.cons.injEq] at h
    rw [Prod.ext h.1 h.2.1, flat_unique ps qs h.2.2]

/-! ## Programs -/

-- A program is written as a tree with parentheses.
inductive Sexp where
  | atom (s : String)
  | list (xs : List Sexp)

mutual
def Sexp.text : Sexp → String
  | .atom s => s
  | .list xs => "(" ++ (Sexp.items xs ++ ")")
def Sexp.items : List Sexp → String
  | [] => ""
  | x :: xs => x.text ++ Sexp.rest xs
def Sexp.rest : List Sexp → String
  | [] => ""
  | x :: xs => " " ++ (x.text ++ Sexp.rest xs)
end

def plainChar (c : Char) : Bool := c != ' ' && c != '(' && c != ')'
def plainName (x : String) : Bool := !x.data.isEmpty && x.data.all plainChar

mutual
def Sexp.plain : Sexp → Bool
  | .atom s => plainName s
  | .list xs => Sexp.allPlain xs
def Sexp.allPlain : List Sexp → Bool
  | [] => true
  | x :: xs => x.plain && Sexp.allPlain xs
end

private def NoName : List Char → Prop
  | [] => True
  | c :: _ => plainChar c = false ∧ c ≠ '('

private theorem name_unique (a b r s : List Char) (ha : a.all plainChar = true)
    (hb : b.all plainChar = true) (hr : NoName r) (hs : NoName s) (h : a ++ r = b ++ s) :
    a = b ∧ r = s := by
  induction a generalizing b with
  | nil =>
    cases b with
    | nil => exact ⟨rfl, h⟩
    | cons d b =>
      have : r = d :: _ := h
      subst this
      simp_all [NoName]
  | cons c a ih =>
    cases b with
    | nil =>
      have : s = c :: _ := h.symm
      subst this
      simp_all [NoName]
    | cons d b =>
      simp only [List.cons_append, List.cons.injEq] at h
      obtain ⟨rfl, h⟩ := h
      simp only [List.all_cons, Bool.and_eq_true] at ha hb
      obtain ⟨rfl, rest⟩ := ih b ha.2 hb.2 h
      exact ⟨rfl, rest⟩

private theorem rest_data (x : Sexp) (xs : List Sexp) :
    (Sexp.rest (x :: xs)).data = ' ' :: (x.text.data ++ (Sexp.rest xs).data) := by
  simp only [Sexp.rest, String.data_append]; rfl

private theorem list_data (xs : List Sexp) :
    (Sexp.list xs).text.data = '(' :: ((Sexp.items xs).data ++ [')']) := by
  simp only [Sexp.text, String.data_append]; rfl

private theorem rest_no_name (xs : List Sexp) (r : List Char) :
    NoName ((Sexp.rest xs).data ++ ')' :: r) := by
  cases xs with
  | nil => exact ⟨by decide, by decide⟩
  | cons x xs => rw [rest_data]; exact ⟨by decide, by decide⟩

private theorem text_head (t : Sexp) (plain : t.plain = true) :
    ∃ c cs, t.text.data = c :: cs ∧ c ≠ ')' ∧ c ≠ ' ' := by
  cases t with
  | list xs => exact ⟨'(', _, list_data xs, by decide, by decide⟩
  | atom s =>
    simp only [Sexp.plain, plainName, Bool.and_eq_true, Bool.not_eq_true'] at plain
    simp only [Sexp.text]
    cases text : s.data with
    | nil => simp [text] at plain
    | cons c cs =>
      simp only [text, List.all_cons, Bool.and_eq_true, plainChar, bne_iff_ne] at plain
      exact ⟨c, cs, rfl, plain.2.1.2, plain.2.1.1.1⟩

mutual
theorem Sexp.unique (t u : Sexp) (r s : List Char) (ht : t.plain = true) (hu : u.plain = true)
    (hr : NoName r) (hs : NoName s) (h : t.text.data ++ r = u.text.data ++ s) :
    t = u ∧ r = s := by
  match t, u with
  | .atom a, .atom b =>
    simp only [Sexp.plain, plainName, Bool.and_eq_true] at ht hu
    obtain ⟨same, rest⟩ := name_unique _ _ r s ht.2 hu.2 hr hs h
    exact ⟨by rw [String.ext same], rest⟩
  | .atom a, .list ys =>
    simp only [Sexp.plain, plainName, Bool.and_eq_true, Bool.not_eq_true'] at ht
    rw [list_data] at h
    simp only [Sexp.text] at h
    cases text : a.data with
    | nil => simp [text] at ht
    | cons c cs =>
      rw [text] at h ht
      obtain rfl : c = '(' := (List.cons.inj h).1
      simp [plainChar] at ht
  | .list xs, .atom b =>
    simp only [Sexp.plain, plainName, Bool.and_eq_true, Bool.not_eq_true'] at hu
    rw [list_data] at h
    simp only [Sexp.text] at h
    cases text : b.data with
    | nil => simp [text] at hu
    | cons c cs =>
      rw [text] at h hu
      obtain rfl : '(' = c := (List.cons.inj h).1
      simp [plainChar] at hu
  | .list xs, .list ys =>
    simp only [Sexp.plain] at ht hu
    rw [list_data, list_data] at h
    simp only [List.cons_append, List.append_assoc, List.nil_append, List.cons.injEq,
      true_and] at h
    obtain ⟨rfl, rest⟩ := Sexp.items_unique xs ys r s ht hu h
    exact ⟨rfl, rest⟩
theorem Sexp.items_unique (xs ys : List Sexp) (r s : List Char) (hx : Sexp.allPlain xs = true)
    (hy : Sexp.allPlain ys = true)
    (h : (Sexp.items xs).data ++ ')' :: r = (Sexp.items ys).data ++ ')' :: s) :
    xs = ys ∧ r = s := by
  match xs, ys with
  | [], [] => exact ⟨rfl, (List.cons.inj h).2⟩
  | [], y :: ys =>
    simp only [Sexp.allPlain, Bool.and_eq_true] at hy
    obtain ⟨c, cs, text, close, _⟩ := text_head y hy.1
    simp only [Sexp.items, String.data_append, text] at h
    exact absurd (List.cons.inj h).1.symm close
  | x :: xs, [] =>
    simp only [Sexp.allPlain, Bool.and_eq_true] at hx
    obtain ⟨c, cs, text, close, _⟩ := text_head x hx.1
    simp only [Sexp.items, String.data_append, text] at h
    exact absurd (List.cons.inj h).1 close
  | x :: xs, y :: ys =>
    simp only [Sexp.allPlain, Bool.and_eq_true] at hx hy
    simp only [Sexp.items, String.data_append, List.append_assoc] at h
    obtain ⟨rfl, more⟩ := Sexp.unique x y _ _ hx.1 hy.1 (rest_no_name xs r) (rest_no_name ys s) h
    obtain ⟨rfl, last⟩ := Sexp.rest_unique xs ys r s hx.2 hy.2 more
    exact ⟨rfl, last⟩
theorem Sexp.rest_unique (xs ys : List Sexp) (r s : List Char) (hx : Sexp.allPlain xs = true)
    (hy : Sexp.allPlain ys = true)
    (h : (Sexp.rest xs).data ++ ')' :: r = (Sexp.rest ys).data ++ ')' :: s) :
    xs = ys ∧ r = s := by
  match xs, ys with
  | [], [] => exact ⟨rfl, (List.cons.inj h).2⟩
  | [], y :: ys =>
    rw [rest_data] at h
    exact absurd (List.cons.inj h).1 (by decide)
  | x :: xs, [] =>
    rw [rest_data] at h
    exact absurd (List.cons.inj h).1 (by decide)
  | x :: xs, y :: ys =>
    simp only [Sexp.allPlain, Bool.and_eq_true] at hx hy
    rw [rest_data, rest_data] at h
    simp only [List.cons_append, List.append_assoc, List.cons.injEq, true_and] at h
    obtain ⟨rfl, more⟩ := Sexp.unique x y _ _ hx.1 hy.1 (rest_no_name xs r) (rest_no_name ys s) h
    obtain ⟨rfl, last⟩ := Sexp.rest_unique xs ys r s hx.2 hy.2 more
    exact ⟨rfl, last⟩
end

def BinaryForm.name : BinaryForm → String
  | .each op => op.name
  | .matmul => "matmul"

def integers (ns : List Int) : Sexp := .list (ns.map fun n => .atom (decimal n))

def Form.sexps : Form → List Sexp
  | .sum axis keep => .atom "sum" :: (axis.toList.map fun a => integers [a]) ++
    if keep then [.atom "keep"] else []
  | .transpose axes => .atom "transpose" :: axes.toList.map integers
  | .reshape shape => [.atom "reshape", integers shape]
  | .broadcast shape => [.atom "broadcast", integers shape]
  | .cast to => [.atom "cast", .atom to.name]

mutual
def Term.sexp : Term → Sexp
  | .var x => .list [.atom "var", .atom x]
  | .number .i32 n => .list [.atom "int", .atom (decimal n.toInt)]
  | .number .f32 n => .list [.atom "f32", .atom (hex n)]
  | .binary op a b => .list [.atom op.name, a.sexp, b.sexp]
  | .unary f a => .list (f.sexps ++ [a.sexp])
  | .bind bs body => .list [.atom "let", .list (bindingSexps bs), body.sexp]
  | .define f params body rest =>
    .list [.atom "fun", .atom f, .list (params.map .atom), body.sexp, rest.sexp]
  | .call f args => .list (.atom "call" :: .atom f :: argumentSexps args)
  | .grad loss xs => .list (.atom "grad" :: loss.sexp :: xs.map .atom)
  | .tuple ts => .list (.atom "tuple" :: argumentSexps ts)
  | .split ys a body => .list [.atom "split", .list (ys.map .atom), a.sexp, body.sexp]
def bindingSexps : List (String × Term) → List Sexp
  | [] => []
  | (x, a) :: bs => .list [.atom x, a.sexp] :: bindingSexps bs
def argumentSexps : List Term → List Sexp
  | [] => []
  | a :: rest => a.sexp :: argumentSexps rest
end

private theorem atoms_unique : ∀ xs ys : List String, xs.map Sexp.atom = ys.map Sexp.atom → xs = ys
  | [], [], _ => rfl
  | [], _ :: _, h => by simp at h
  | _ :: _, [], h => by simp at h
  | x :: xs, y :: ys, h => by
    simp only [List.map_cons, List.cons.injEq, Sexp.atom.injEq] at h
    rw [h.1, atoms_unique xs ys h.2]

private theorem word_unique (m n : Word) (h : decimal m.toInt = decimal n.toInt) : m = n :=
  BitVec.eq_of_toInt_eq (int_unique _ _ [] [] trivial trivial (by rw [h])).1

private theorem name_op (op op' : BinaryForm) (h : op.name = op'.name) : op = op' := by
  rcases op with (_ | _ | _ | _ | _) | _ <;> rcases op' with (_ | _ | _) | _ <;> first | rfl | exact absurd h (by decide)

private theorem integers_unique (ms ns : List Int) (h : integers ms = integers ns) : ms = ns := by
  simp only [integers, Sexp.list.injEq] at h
  induction ms generalizing ns with
  | nil => cases ns with
    | nil => rfl
    | cons => simp at h
  | cons m ms ih => cases ns with
    | nil => simp at h
    | cons n ns =>
      simp only [List.map_cons, List.cons.injEq, Sexp.atom.injEq] at h
      rw [(int_unique m n [] [] trivial trivial (by rw [h.1])).1, ih ns h.2]

private theorem precision_name (p q : Precision) : p.name = q.name ↔ p = q := by
  cases p <;> cases q <;> decide

private theorem form_unique (f g : Form) (h : f.sexps = g.sexps) : f = g := by
  cases f <;> cases g <;> simp [Form.sexps] at h <;> try rfl
  case sum.sum a k b l =>
    have axis : a = b := by
      cases a <;> cases b <;> cases k <;> cases l <;> simp [integers] at h <;>
        first | rfl | exact congrArg some (int_unique _ _ [] [] trivial trivial (by rw [h])).1
    subst axis
    cases k <;> cases l <;> simp at h <;> rfl
  case transpose.transpose a b =>
    cases a <;> cases b <;> simp at h
    · rfl
    · rw [integers_unique _ _ h]
  case cast.cast p q => rw [(precision_name p q).mp h]
  all_goals rw [integers_unique _ _ h]

mutual
theorem Term.sexp_unique (t u : Term) (h : t.sexp = u.sexp) : t = u := by
  match t with
  | .var x =>
    cases u with
    | var y => simp only [Term.sexp, Sexp.list.injEq, List.cons.injEq, Sexp.atom.injEq] at h; simp [h]
    | binary op => rcases op with (_ | _ | _ | _ | _) | _ <;> simp [Term.sexp, BinaryForm.name, Arith.name] at h
    | unary f => cases f <;> simp [Term.sexp, Form.sexps] at h
    | number t => cases t <;> simp [Term.sexp] at h
    | _ => simp [Term.sexp] at h
  | .number .i32 m =>
    cases u with
    | number t n =>
      cases t with
      | i32 =>
        simp only [Term.sexp, Sexp.list.injEq, List.cons.injEq, Sexp.atom.injEq] at h
        rw [word_unique m n h.2.1]
      | f32 => simp [Term.sexp] at h
    | binary op => rcases op with (_ | _ | _ | _ | _) | _ <;> simp [Term.sexp, BinaryForm.name, Arith.name] at h
    | unary f => cases f <;> simp [Term.sexp, Form.sexps] at h
    | _ => simp [Term.sexp] at h
  | .number .f32 m =>
    cases u with
    | number t n =>
      cases t with
      | i32 => simp [Term.sexp] at h
      | f32 =>
        simp only [Term.sexp, Sexp.list.injEq, List.cons.injEq, Sexp.atom.injEq] at h
        rw [(hex_unique m n [] [] (by rw [h.2.1])).1]
    | binary op => rcases op with (_ | _ | _ | _ | _) | _ <;> simp [Term.sexp, BinaryForm.name, Arith.name] at h
    | unary f => cases f <;> simp [Term.sexp, Form.sexps] at h
    | _ => simp [Term.sexp] at h
  | .binary op a b =>
    cases u with
    | binary op' a' b' =>
      simp only [Term.sexp, Sexp.list.injEq, List.cons.injEq, Sexp.atom.injEq] at h
      rw [name_op op op' h.1, Term.sexp_unique a a' h.2.1, Term.sexp_unique b b' h.2.2.1]
    | unary f => rcases op with (_ | _ | _ | _ | _) | _ <;> cases f <;> simp [Term.sexp, Form.sexps, BinaryForm.name, Arith.name] at h
    | number t => cases t <;> rcases op with (_ | _ | _ | _ | _) | _ <;> simp [Term.sexp, BinaryForm.name, Arith.name] at h
    | _ => rcases op with (_ | _ | _ | _ | _) | _ <;> simp [Term.sexp, BinaryForm.name, Arith.name] at h
  | .unary f a =>
    cases u with
    | unary g b =>
      simp only [Term.sexp, Sexp.list.injEq] at h
      obtain ⟨form, operand⟩ := List.append_inj' h rfl
      rw [form_unique f g form, Term.sexp_unique a b (List.cons.inj operand).1]
    | binary op => rcases op with (_ | _ | _ | _ | _) | _ <;> cases f <;> simp [Term.sexp, Form.sexps, BinaryForm.name, Arith.name] at h
    | number t => cases t <;> cases f <;> simp [Term.sexp, Form.sexps] at h
    | _ => cases f <;> simp [Term.sexp, Form.sexps] at h
  | .bind bs body =>
    cases u with
    | bind cs body' =>
      simp only [Term.sexp, Sexp.list.injEq, List.cons.injEq] at h
      rw [bindingSexps_unique bs cs h.2.1, Term.sexp_unique body body' h.2.2.1]
    | binary op => rcases op with (_ | _ | _ | _ | _) | _ <;> simp [Term.sexp, BinaryForm.name, Arith.name] at h
    | unary f => cases f <;> simp [Term.sexp, Form.sexps] at h
    | number t => cases t <;> simp [Term.sexp] at h
    | _ => simp [Term.sexp] at h
  | .define f params body rest =>
    cases u with
    | define g params' body' rest' =>
      simp only [Term.sexp, Sexp.list.injEq, List.cons.injEq, Sexp.atom.injEq] at h
      rw [h.2.1, atoms_unique _ _ h.2.2.1, Term.sexp_unique body body' h.2.2.2.1,
        Term.sexp_unique rest rest' h.2.2.2.2.1]
    | binary op => rcases op with (_ | _ | _ | _ | _) | _ <;> simp [Term.sexp, BinaryForm.name, Arith.name] at h
    | unary f => cases f <;> simp [Term.sexp, Form.sexps] at h
    | number t => cases t <;> simp [Term.sexp] at h
    | _ => simp [Term.sexp] at h
  | .call f args =>
    cases u with
    | call g args' =>
      simp only [Term.sexp, Sexp.list.injEq, List.cons.injEq, Sexp.atom.injEq] at h
      rw [h.2.1, argumentSexps_unique args args' h.2.2]
    | binary op => rcases op with (_ | _ | _ | _ | _) | _ <;> simp [Term.sexp, BinaryForm.name, Arith.name] at h
    | unary f => cases f <;> simp [Term.sexp, Form.sexps] at h
    | number t => cases t <;> simp [Term.sexp] at h
    | _ => simp [Term.sexp] at h
  | .grad a xs =>
    cases u with
    | grad b ys =>
      simp only [Term.sexp, Sexp.list.injEq, List.cons.injEq, true_and] at h
      rw [Term.sexp_unique a b h.1, atoms_unique _ _ h.2]
    | binary op => rcases op with (_ | _ | _ | _ | _) | _ <;> simp [Term.sexp, BinaryForm.name, Arith.name] at h
    | unary f => cases f <;> simp [Term.sexp, Form.sexps] at h
    | number t => cases t <;> simp [Term.sexp] at h
    | _ => simp [Term.sexp] at h
  | .tuple ts =>
    cases u with
    | tuple ts' =>
      simp only [Term.sexp, Sexp.list.injEq, List.cons.injEq, true_and] at h
      rw [argumentSexps_unique ts ts' h]
    | binary op => rcases op with (_ | _ | _ | _ | _) | _ <;> simp [Term.sexp, BinaryForm.name, Arith.name] at h
    | unary f => cases f <;> simp [Term.sexp, Form.sexps] at h
    | number t => cases t <;> simp [Term.sexp] at h
    | _ => simp [Term.sexp] at h
  | .split ys a body =>
    cases u with
    | split ys' a' body' =>
      simp only [Term.sexp, Sexp.list.injEq, List.cons.injEq] at h
      rw [atoms_unique _ _ h.2.1, Term.sexp_unique a a' h.2.2.1, Term.sexp_unique body body' h.2.2.2.1]
    | binary op => rcases op with (_ | _ | _ | _ | _) | _ <;> simp [Term.sexp, BinaryForm.name, Arith.name] at h
    | unary f => cases f <;> simp [Term.sexp, Form.sexps] at h
    | number t => cases t <;> simp [Term.sexp] at h
    | _ => simp [Term.sexp] at h
theorem bindingSexps_unique (bs cs : List (String × Term)) (h : bindingSexps bs = bindingSexps cs) :
    bs = cs := by
  match bs, cs with
  | [], [] => rfl
  | [], (_, _) :: _ => simp [bindingSexps] at h
  | (_, _) :: _, [] => simp [bindingSexps] at h
  | (x, a) :: bs, (y, b) :: cs =>
    simp only [bindingSexps, List.cons.injEq, Sexp.list.injEq, Sexp.atom.injEq] at h
    rw [h.1.1, Term.sexp_unique a b h.1.2.1, bindingSexps_unique bs cs h.2]
theorem argumentSexps_unique (xs ys : List Term) (h : argumentSexps xs = argumentSexps ys) :
    xs = ys := by
  match xs, ys with
  | [], [] => rfl
  | [], _ :: _ => simp [argumentSexps] at h
  | _ :: _, [] => simp [argumentSexps] at h
  | x :: xs, y :: ys =>
    simp only [argumentSexps, List.cons.injEq] at h
    rw [Term.sexp_unique x y h.1, argumentSexps_unique xs ys h.2]
end

def Program.sexp (p : Program) : Sexp :=
  .list [.atom "program", .list (p.params.map .atom), p.body.sexp]
def Program.text (p : Program) : String := p.sexp.text

-- All names are without spaces and parentheses, as those of OCaml are.
def Program.plain (p : Program) : Bool := p.sexp.plain

theorem Program.text_unique (p q : Program) (hp : p.plain = true) (hq : q.plain = true)
    (h : p.text = q.text) : p = q := by
  have same := (Sexp.unique p.sexp q.sexp [] [] hp hq trivial trivial (by
    simp only [Program.text] at h; rw [h])).1
  simp only [Program.sexp, Sexp.list.injEq, List.cons.injEq] at same
  obtain ⟨params, body⟩ := p
  obtain ⟨params', body'⟩ := q
  rw [atoms_unique params params' same.2.1, Term.sexp_unique body body' same.2.2.1]

private theorem program_some (p : Program) : p.text ≠ "" := by
  intro h
  have := congrArg String.data h
  simp only [Program.text, Program.sexp, list_data] at this
  exact List.cons_ne_nil _ _ this

/-! ## Graphs, plans and events -/

def Shape.text : Shape → String
  | [] => "s"
  | s => joined 'x' (s.map toString)

-- The numbers that C ABI 1 gives to the types.
def Precision.code : Precision → Nat
  | .full => 1
  | .half => 2

def Node.code : Node → List Nat
  | .input i => [0, i]
  | .constant k => [1, k.toNat]
  | .binary (.each .add) a b => [2, a, b]
  | .binary (.each .sub) a b => [3, a, b]
  | .binary (.each .mul) a b => [4, a, b]
  | .binary (.matmul .full) a b => [5, a, b]
  | .binary (.matmul .half) a b => [5, a, b, Precision.half.code]
  | .binary (.each .minimum) a b => [8, a, b]
  | .binary (.each .maximum) a b => [9, a, b]
  | .unary .sum a => [6, a]
  | .unary (.sumAxis axis) a => [6, a, axis]
  | .unary (.transpose axes) a => 13 :: a :: axes
  | .unary (.reshape shape) a => 14 :: a :: shape
  | .unary (.broadcast shape) a => 25 :: a :: shape
  | .unary (.cast to) a => [27, a, to.code]
def Node.text (n : Node) : String := numbers n.code

def Graph.text (g : Graph) : String :=
  g.element.name ++ (";" ++ (joined ',' (g.inputs.map Shape.text) ++ (";" ++
    (joined ',' (g.roots.map toString) ++ (";" ++ joined ',' (g.nodes.map Node.text))))))

def Step.code (t : Step) : List Nat :=
  [match t.kind with | .map => 0 | .reduce => 1 | .fold => 2 | .arrange => 3, t.node, t.gpu.toNat, t.dst,
    t.count, t.guard, t.columns, t.groups] ++ flat t.srcs
def Step.text (t : Step) : String := numbers t.code

def Event.tag : Event → Char
  | .write .. => 'w'
  | .read .. => 'r'
  | .submit .. => 'g'
  | .complete _ => 'c'
  | .seal => 's'
  | .retire _ => 'd'
  | .block .. => 'm'
  | .take .. => 't'
  | .keep .. => 'k'
def Event.fields : Event → List Nat
  | .write slot n => [slot, n]
  | .read slot n writer => [slot, n, writer]
  | .submit ticket dst g srcs => [ticket, dst, g.gx, g.gy, g.gz, g.tx, g.ty, g.tz] ++ flat srcs
  | .complete ticket => [ticket]
  | .seal => []
  | .retire slot => [slot]
  | .block slot start bytes busy => [slot, start, bytes, busy]
  | .take slot number => [slot, number]
  | .keep slot number => [slot, number]
def Event.text (e : Event) : String := e.tag.toString ++ following ':' (e.fields.map toString)

def traceText (events : List Event) : String := joined ',' (events.map Event.text)

private theorem precision_code (p q : Precision) : p.code = q.code ↔ p = q := by
  cases p <;> cases q <;> decide

private theorem code_unique (n m : Node) (h : n.code = m.code) : n = m := by
  cases n with
  | constant k =>
    cases m with
    | constant k' =>
      simp only [Node.code, List.cons.injEq, and_true, true_and] at h
      rw [BitVec.eq_of_toNat_eq h]
    | binary op => rcases op with (_ | _ | _ | _ | _) | (_ | _) <;> simp [Node.code] at h
    | unary f => cases f <;> simp [Node.code] at h
    | _ => simp [Node.code] at h
  | binary op a b =>
    cases m with
    | binary op' a' b' => rcases op with (_ | _ | _ | _ | _) | (_ | _) <;> rcases op' with (_ | _ | _ | _ | _) | (_ | _) <;>
        simp [Node.code] at h <;> simp [h]
    | unary f => rcases op with (_ | _ | _ | _ | _) | (_ | _) <;> cases f <;> simp [Node.code] at h
    | _ => rcases op with (_ | _ | _ | _ | _) | (_ | _) <;> simp [Node.code] at h
  | unary f a =>
    cases m with
    | binary op => rcases op with (_ | _ | _ | _ | _) | (_ | _) <;> cases f <;> simp [Node.code] at h
    | unary g b => cases f <;> cases g <;> simp [Node.code, precision_code] at h <;> simp [h]
    | _ => cases f <;> simp [Node.code] at h
  | input i =>
    cases m with
    | binary op => rcases op with (_ | _ | _ | _ | _) | (_ | _) <;> simp [Node.code] at h
    | unary f => cases f <;> simp [Node.code] at h
    | _ => simp [Node.code] at h <;> simp [h]

private theorem step_unique (t u : Step) (h : t.text = u.text) : t = u := by
  have same := numbers_same _ _ h
  obtain ⟨kind, node, gpu, dst, count, guard, columns, groups, srcs⟩ := t
  obtain ⟨kind', node', gpu', dst', count', guard', columns', groups', srcs'⟩ := u
  simp only [Step.code, List.cons_append, List.nil_append, List.cons.injEq] at same
  obtain ⟨hk, rfl, hg, rfl, rfl, rfl, rfl, rfl, hs⟩ := same
  obtain rfl := flat_unique _ _ hs
  obtain rfl : gpu = gpu' := by cases gpu <;> cases gpu' <;> first | rfl | simp at hg
  cases kind <;> cases kind' <;> first | rfl | simp at hk

private theorem event_unique (d e : Event) (tag : d.tag = e.tag) (fields : d.fields = e.fields) :
    d = e := by
  cases d <;> cases e <;> simp only [Event.tag, Char.reduceEq] at tag <;>
    simp only [Event.fields, List.cons_append, List.nil_append, List.cons.injEq, and_true] at fields
  case submit.submit t dst g srcs t' dst' g' srcs' =>
    obtain ⟨gx, gy, gz, tx, ty, tz⟩ := g
    obtain ⟨gx', gy', gz', tx', ty', tz'⟩ := g'
    obtain ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, hs⟩ := fields
    rw [flat_unique _ _ hs]
  all_goals simp [fields]

private def EndOfList (r : List Char) : Prop := r = [] ∨ ∃ t, r = ';' :: t

private theorem list_apart (t : List Char) : ¬ EndOfList (',' :: t) := by
  rintro (h | ⟨u, h⟩)
  · exact List.cons_ne_nil _ _ h
  · exact absurd (List.cons.inj h).1 (by decide)

private theorem list_number (sep : Char) (h1 : ';' ≠ sep) (h2 : ',' ≠ sep) (r : List Char)
    (h : Next ',' EndOfList r) : NoNumber sep r := by
  rcases h with (rfl | ⟨t, rfl⟩) | ⟨t, rfl⟩
  · trivial
  · exact ⟨by decide, h1⟩
  · exact ⟨by decide, h2⟩

private theorem not_end (c : Char) (cs : List Char) (h : c ≠ ';') : ¬ EndOfList (c :: cs) := by
  rintro (h' | ⟨u, h'⟩)
  · exact List.cons_ne_nil _ _ h'
  · exact h (List.cons.inj h').1

private theorem digit_end (c : Char) (h : c.isDigit = true) : c ≠ ';' := by
  rintro rfl; exact absurd h (by decide)

private theorem shape_head (n : Nat) (ns : List Nat) :
    ∃ c cs, (Shape.text (n :: ns)).data = c :: cs ∧ c.isDigit = true := by
  obtain ⟨c, cs, text, digit⟩ := number_head n
  exact ⟨c, _, by simp only [Shape.text, List.map_cons, joined, String.data_append, text]; rfl,
    digit⟩

private theorem shapes_unique (xs ys : List Shape) (r s : List Char) (hr : EndOfList r)
    (hs : EndOfList s) (h : (joined ',' (xs.map Shape.text)).data ++ r =
      (joined ',' (ys.map Shape.text)).data ++ s) : xs = ys ∧ r = s := by
  refine joined_unique Shape.text (fun _ => True) ',' EndOfList ?_ list_apart ?_ xs ys r s
    (fun _ _ => trivial) (fun _ _ => trivial) hr hs h
  · intro x y r s _ _ hr hs h
    cases x with
    | nil =>
      cases y with
      | nil => exact ⟨rfl, (List.cons.inj h).2⟩
      | cons n ns =>
        obtain ⟨c, cs, text, digit⟩ := shape_head n ns
        rw [text] at h
        rw [← (List.cons.inj h).1] at digit
        exact absurd digit (by decide)
    | cons m ms =>
      cases y with
      | nil =>
        obtain ⟨c, cs, text, digit⟩ := shape_head m ms
        rw [text] at h
        rw [(List.cons.inj h).1] at digit
        exact absurd digit (by decide)
      | cons n ns =>
        exact separated_unique 'x' (by decide) (m :: ms) (n :: ns) r s
          (list_number 'x' (by decide) (by decide) r hr)
          (list_number 'x' (by decide) (by decide) s hs) h
  · intro x t _
    cases x with
    | nil => exact not_end 's' _ (by decide)
    | cons n ns =>
      obtain ⟨c, cs, text, digit⟩ := shape_head n ns
      rw [text]
      exact not_end c _ (digit_end c digit)

private theorem shape_unique (x y : Shape) (h : x.text = y.text) : x = y := by
  have := (shapes_unique [x] [y] [] [] (.inl rfl) (.inl rfl) (by
    simp only [List.map_cons, List.map_nil, h])).1
  exact (List.cons.inj this).1

private theorem slots_unique (xs ys : List Nat) (r s : List Char) (hr : EndOfList r) (hs : EndOfList s)
    (h : (joined ',' (xs.map toString)).data ++ r = (joined ',' (ys.map toString)).data ++ s) : xs = ys ∧ r = s := by
  have stop : ∀ r, EndOfList r → NoNumber ',' r := by
    rintro r (rfl | ⟨t, rfl⟩)
    · trivial
    · exact ⟨by decide, by decide⟩
  exact separated_unique ',' (by decide) xs ys r s (stop r hr) (stop s hs) h

private theorem nodes_unique (xs ys : List Node)
    (h : joined ',' (xs.map Node.text) = joined ',' (ys.map Node.text)) : xs = ys := by
  refine (joined_unique Node.text (fun _ => True) ',' EndOfList ?_ list_apart ?_ xs ys [] []
    (fun _ _ => trivial) (fun _ _ => trivial) (.inl rfl) (.inl rfl) (by rw [h])).1
  · intro x y r s _ _ hr hs h
    obtain ⟨same, rest⟩ := numbers_unique _ _ r s (list_number ':' (by decide) (by decide) r hr)
      (list_number ':' (by decide) (by decide) s hs) h
    exact ⟨code_unique x y same, rest⟩
  · intro x t _
    have some : ∃ n ns, x.code = n :: ns := by
      cases x with
      | binary op => rcases op with (_ | _ | _ | _ | _) | (_ | _) <;> exact ⟨_, _, rfl⟩
      | unary f => cases f <;> exact ⟨_, _, rfl⟩
      | _ => exact ⟨_, _, rfl⟩
    obtain ⟨n, ns, code⟩ := some
    obtain ⟨c, cs, text, digit⟩ := numbers_head n ns
    simp only [Node.text, code, text]
    exact not_end c _ (digit_end c digit)

private theorem graph_unique (g h : Graph) (same : g.text = h.text) : g = h := by
  have same := congrArg String.data same
  simp only [Graph.text, String.data_append] at same
  have element : g.element = h.element := by
    revert same
    cases g.element <;> cases h.element <;> intro same <;> first
      | rfl
      | exact absurd (List.cons.inj (same : 'i' :: _ = 'f' :: _)).1 (by decide)
      | exact absurd (List.cons.inj (same : 'f' :: _ = 'i' :: _)).1 (by decide)
  rw [element] at same
  have same := List.append_cancel_left (as := ";".data) (List.append_cancel_left same)
  obtain ⟨inputs, rest⟩ := shapes_unique _ _ _ _ (.inr ⟨_, rfl⟩) (.inr ⟨_, rfl⟩) same
  obtain ⟨roots, last⟩ := slots_unique _ _ _ _ (.inr ⟨_, rfl⟩) (.inr ⟨_, rfl⟩)
    (List.append_cancel_left (as := ";".data) rest)
  have nodes := nodes_unique _ _ (String.ext (List.append_cancel_left (as := ";".data) last))
  obtain ⟨t, i, r, n⟩ := g
  obtain ⟨t', i', r', n'⟩ := h
  simp only at element inputs roots nodes
  rw [element, inputs, roots, nodes]

theorem trace_unique (xs ys : List Event) (h : traceText xs = traceText ys) : xs = ys := by
  refine (joined_unique Event.text (fun _ => True) ',' EndOfList ?_ list_apart ?_ xs ys [] []
    (fun _ _ => trivial) (fun _ _ => trivial) (.inl rfl) (.inl rfl) (by
      simp only [traceText] at h; rw [h])).1
  · intro x y r s _ _ hr hs h
    simp only [Event.text, String.data_append, List.append_assoc] at h
    have h : x.tag :: _ = y.tag :: _ := h
    simp only [List.cons.injEq] at h
    obtain ⟨tag, h⟩ := h
    obtain ⟨fields, rest⟩ := following_unique toString (fun _ => True) ':' (NoNumber ':')
      (number_items ':' (by decide)) (number_apart ':') x.fields y.fields r s (fun _ _ => trivial) (fun _ _ => trivial)
      (list_number ':' (by decide) (by decide) r hr)
      (list_number ':' (by decide) (by decide) s hs) h
    exact ⟨event_unique x y tag fields, rest⟩
  · intro x t _
    simp only [Event.text, String.data_append, List.append_assoc]
    exact not_end x.tag _ (by cases x <;> simp [Event.tag])

/-! ## Evidence -/

-- Everything that the binding says about a plan. The code and the sources are
-- compared with texts that Lean derives, see `emit` and `Metal.source`.
structure Evidence where
  program : Option Program  -- none for a graph that was made in another way
  graph : Graph
  plan : Plan
  code : List String
  sources : List String

def Evidence.arguments (e : Evidence) : List String :=
  ["scone15", (e.program.map Program.text).getD "", e.graph.text,
    joined ',' (e.plan.results.map fun x => toString x.1),
    joined ',' (e.plan.results.map fun x => Shape.text x.2)] ++ (e.plan.steps.map Step.text ++ (e.code ++ e.sources))

def Evidence.plain (e : Evidence) : Bool :=
  e.program.all Program.plain && e.code.length == e.plan.steps.length &&
    e.sources.length == e.plan.steps.length

theorem Evidence.unique (e f : Evidence) (he : e.plain = true) (hf : f.plain = true)
    (h : e.arguments = f.arguments) : e = f := by
  obtain ⟨program, graph, ⟨steps, results⟩, code, sources⟩ := e
  obtain ⟨program', graph', ⟨steps', results'⟩, code', sources'⟩ := f
  simp only [Evidence.plain, Bool.and_eq_true, beq_iff_eq] at he hf
  simp only [Evidence.arguments, List.cons_append, List.nil_append, List.cons.injEq,
    true_and] at h
  obtain ⟨hprogram, hgraph, hslots, hshapes, h⟩ := h
  have lengths := congrArg List.length h
  simp only [List.length_append, List.length_map] at lengths
  obtain ⟨hsteps, h⟩ := List.append_inj h (by simp only [List.length_map]; omega)
  obtain ⟨rfl, rfl⟩ := List.append_inj h (by omega)
  have steps : ∀ xs ys : List Step, xs.map Step.text = ys.map Step.text → xs = ys := by
    intro xs
    induction xs with
    | nil => intro ys h; cases ys with
      | nil => rfl
      | cons => simp at h
    | cons x xs ih => intro ys h; cases ys with
      | nil => simp at h
      | cons y ys =>
        simp only [List.map_cons, List.cons.injEq] at h
        rw [step_unique x y h.1, ih ys h.2]
  obtain rfl := steps _ _ hsteps
  obtain rfl := graph_unique _ _ hgraph
  obtain rfl : results = results' := by
    have slots := (slots_unique (results.map Prod.fst) (results'.map Prod.fst) [] [] (.inl rfl) (.inl rfl) (by
      simp only [List.map_map]; exact congrArg (String.data · ++ []) hslots)).1
    have shapes := (shapes_unique (results.map Prod.snd) (results'.map Prod.snd) [] [] (.inl rfl) (.inl rfl) (by
      simp only [List.map_map]; exact congrArg (String.data · ++ []) hshapes)).1
    rw [← List.zip_unzip results, ← List.zip_unzip results', List.unzip_eq_map, List.unzip_eq_map]
    exact congr (congrArg List.zip slots) shapes
  have : program = program' := by
    cases program <;> cases program' <;> simp only [Option.map_some, Option.map_none,
      Option.getD_some, Option.getD_none, Option.all_some] at hprogram he hf
    · rfl
    · exact absurd hprogram.symm (program_some _)
    · exact absurd hprogram (program_some _)
    · rw [Program.text_unique _ _ he.1.1 hf.1.1 hprogram]
  rw [this]

/-! ## Runs one after another -/

-- The places of the state among the inputs and among the results, the numbers of the state
-- before the first run, and the events of all runs.
def sequenceText (feed : Feed) (before : List Nat) (runs : List (List Event)) (rest : List String) : List String :=
  ["steps", joined ',' (feed.map fun x => toString x.1), joined ',' (feed.map fun x => toString x.2),
    joined ',' (before.map toString), toString runs.length] ++ (runs.map traceText ++ rest)

theorem sequence_unique (feed feed' : Feed) (before before' : List Nat) (runs runs' : List (List Event))
    (rest rest' : List String) (h : sequenceText feed before runs rest = sequenceText feed' before' runs' rest') :
    feed = feed' ∧ before = before' ∧ runs = runs' ∧ rest = rest' := by
  have numbers (xs ys : List Nat) (h : joined ',' (xs.map toString) = joined ',' (ys.map toString)) : xs = ys :=
    (slots_unique xs ys [] [] (.inl rfl) (.inl rfl) (by rw [h])).1
  simp only [sequenceText, List.cons_append, List.nil_append, List.cons.injEq, true_and] at h
  obtain ⟨inputs, results, old, count, h⟩ := h
  have inputs := numbers (feed.map Prod.fst) (feed'.map Prod.fst) (by simpa only [List.map_map] using inputs)
  have results := numbers (feed.map Prod.snd) (feed'.map Prod.snd) (by simpa only [List.map_map] using results)
  have count : runs.length = runs'.length := (List.cons.inj (numbers [runs.length] [runs'.length] (by simpa [joined, following] using count))).1
  obtain ⟨traces, rest⟩ := List.append_inj h (by simpa using count)
  refine ⟨?_, numbers _ _ old, ?_, rest⟩
  · rw [← List.zip_unzip feed, ← List.zip_unzip feed', List.unzip_eq_map, List.unzip_eq_map]
    exact congr (congrArg List.zip inputs) results
  · exact List.map_inj_right (fun x y h => trace_unique x y h) |>.mp traces

end Scone
