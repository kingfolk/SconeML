import Scone
open Scone

-- Views become the shortest index: no division by one, no remainder for the
-- outermost axis, and axes that stay together are one axis.
private def turned (s : Shape) (axes : List Nat) : Option String :=
  (Unary.transpose axes).shape s |>.bind fun t => (Unary.transpose axes).index s t .thread
    |>.map Index.text
#guard turned [2, 3] [0, 1] == some "(global_id 0)"
#guard turned [2, 3] [1, 0] ==
  some "(add (div (global_id 0) (u32 2)) (mul (rem (global_id 0) (u32 2)) (u32 3)))"
#guard turned [2, 3, 4] [2, 0, 1] ==
  some "(add (div (global_id 0) (u32 6)) (mul (rem (global_id 0) (u32 6)) (u32 4)))"
#guard turned [5, 1] [1, 0] == some "(global_id 0)"
#guard turned [5, 0] [1, 0] == some "(u32 0)"

private def read (operand s : Shape) : String := (repeated operand s .thread).text
#guard read [2, 3] [2, 3] == "(global_id 0)"
#guard read [] [2, 3] == "(u32 0)"
#guard read [1, 1] [2, 3] == "(u32 0)"
#guard read [3] [2, 3] == "(rem (global_id 0) (u32 3))"
#guard read [2, 1] [2, 3] == "(div (global_id 0) (u32 3))"
#guard read [2, 1, 4] [2, 3, 4] ==
  "(add (mul (div (global_id 0) (u32 12)) (u32 4)) (rem (global_id 0) (u32 4)))"

-- The terms of a sum along an axis. The first index is that of the result.
private def terms (s : Shape) (axis : Nat) : String := (along s axis .thread .term).text
#guard terms [2, 3] 1 == "(add (mul (global_id 0) (u32 3)) term)"
#guard terms [2, 3] 0 == "(add (global_id 0) (mul term (u32 3)))"
#guard terms [2, 3, 4] 1 == "(add (add (mul (div (global_id 0) (u32 4)) (u32 12)) " ++
  "(rem (global_id 0) (u32 4))) (mul term (u32 4)))"
#guard terms [3] 0 == "term"
#guard terms [1, 3, 1] 1 == "term"
#guard terms [0, 3] 1 == "term"

-- The terms of all these sums in the order of a pass: term 0 of each, then
-- term 1 of each. The first axis has this order.
private def order (s : Shape) (axis : Nat) : List Nat :=
  (List.range (size s)).map fun i => (arranged s axis).eval ⟨i, 0⟩
#guard (arranged [2, 3] 1).text ==
  "(add (mul (rem (global_id 0) (u32 2)) (u32 3)) (div (global_id 0) (u32 2)))"
#guard order [2, 3] 1 == [0, 3, 1, 4, 2, 5]
#guard order [2, 3] 0 == [0, 1, 2, 3, 4, 5]
#guard order [2, 2, 2] 1 == [0, 1, 4, 5, 2, 3, 6, 7]
#guard (arranged [1, 3, 1] 1).text == "(global_id 0)"

-- The same for a product of matrices with the shapes [m, k] and [k, n].
private def factors (m k n : Nat) : String × String :=
  ((leftIndex m k n .thread).text, (rightIndex m k n .thread).text)
#guard factors 2 3 4 == ("(add (mul (div (global_id 0) (u32 4)) (u32 3)) term)",
  "(add (rem (global_id 0) (u32 4)) (mul term (u32 4)))")
#guard factors 1 3 4 == ("term", "(add (global_id 0) (mul term (u32 4)))")
#guard factors 2 3 1 == ("(add (mul (global_id 0) (u32 3)) term)", "term")
#guard factors 2 1 4 == ("(add (div (global_id 0) (u32 4)) term)",
  "(add (rem (global_id 0) (u32 4)) (mul term (u32 4)))")

-- All bounds are for 32-bit words, also inside of an index.
#guard (Index.times .thread 2).fits ⟨2^31, 1⟩
#guard !(Index.times .thread 2).fits ⟨2^31 + 1, 1⟩
#guard !(Index.quotient (.times .thread 4) 4).fits ⟨2^31, 1⟩
#guard !(Index.quotient .thread 0).fits ⟨1, 1⟩
#guard (Index.remainder .thread 3).within ⟨100, 1⟩ 3
#guard !(Index.remainder .thread 3).within ⟨100, 1⟩ 2
#guard (Index.quotient .thread 0).within ⟨0, 1⟩ 0  -- no threads
#guard Index.term.within ⟨9, 5⟩ 5 && !Index.term.within ⟨9, 5⟩ 4
#guard Index.term.within ⟨9, 0⟩ 0  -- no terms

/-- info: 'Scone.unary_index' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms unary_index
