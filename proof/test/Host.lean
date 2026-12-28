import Scone
open Scone Scone.Host

-- The binding compiles exactly the text that the proofs are about.
#guard program == include_str "../../bindings/ocaml/lib/host_stage.ml"

private def run (e : Exp) (env : Env := []) := e.eval none none none env

-- Native integers do not wrap here, and indices must be inside.
#guard run (.plus (.int 2) (.int 3)) == some (.int 5)
#guard run (.times (.int (2^61)) (.int 2)) == none
-- Division has the same result as in OCaml only for these numbers.
#guard run (.quotient (.int 7) (.int 2)) == some (.int 3)
#guard run (.remainder (.int 7) (.int 2)) == some (.int 1)
#guard run (.quotient (.var "n") (.int 2)) [("n", .int (-7))] == none
#guard run (.remainder (.int 7) (.int 0)) == none
#guard run (.get (.var "a") (.int 1)) [("a", .array [7, 8])] == some (.word 8)
#guard run (.get (.var "a") (.int 2)) [("a", .array [7, 8])] == none
#guard run (.get (.var "a") (.var "i")) [("a", .array [7, 8]), ("i", .int (-1))] == none
#guard run (.cond (.less (.int 2) (.int 1)) (.get (.var "a") (.int 2)) .zero)
  [("a", .array [7, 8])] == some (.word 0)
#guard run (.word .add (.var "x") (.var "x")) [("x", .word 0x80000000)] == some (.word 0)
#guard run (.signed (.var "x")) [("x", .word 0xffffffff)] == some (.string "-1")
#guard run (.plus (.int 1) .zero) == none

-- (x + -5) * s, for two elements.
private def tree : Tree := .binary .mul (.binary .add (.load 0 .thread) (.constant 0xfffffffb))
  (.load 1 (.number 0))
#guard code 2 none tree ==
  some "host 2 (mul (add (load x0 (global_id 0)) (i32 -5)) (load x1 (u32 0)))"
#guard stage [[7, 8], [3]] 2 none tree == some [6, 9]
#guard stage [[7], [3]] 2 none tree == none
#guard stage [[7, 8]] 2 none tree == none
#guard stage [] (-1) none (.constant 0) == none
#guard stage [] 0 none tree == some []
#guard stage [[1, 2, 3]] 2 none (embed (.pair 3)) == some [3, 3]

-- The transpose of a matrix with two rows, and an index that is outside.
private def turned : Tree :=
  .load 0 (.sum (.quotient .thread 2) (.product (.remainder .thread 2) 3))
#guard code 6 none turned == some
  "host 6 (load x0 (add (div (global_id 0) (u32 2)) (mul (rem (global_id 0) (u32 2)) (u32 3))))"
#guard stage [[1, 2, 3, 4, 5, 6]] 6 none turned == some [1, 4, 2, 5, 3, 6]
#guard stage [[1, 2, 3, 4, 5]] 6 none turned == none
#guard stage [[1, 2]] 2 none (.load 0 (.quotient .thread 0)) == none

-- The sums of two rows, and those of three columns.
private def rows : Tree := .load 0 (.sum (.product .thread 3) .term)
private def columns : Tree := .load 0 (.sum .thread (.product .term 3))
#guard code 2 (some 3) rows ==
  some "host 2 sum 3 (load x0 (add (mul (global_id 0) (u32 3)) term))"
#guard stage [[1, 2, 3, 4, 5, 6]] 2 (some 3) rows == some [6, 15]
#guard stage [[1, 2, 3, 4, 5, 6]] 3 (some 2) columns == some [5, 7, 9]
#guard stage [[1, 2, 3, 4, 5]] 2 (some 3) rows == none
#guard stage [[]] 2 (some 0) rows == some [0, 0]
#guard stage [[]] 2 (some (-1)) rows == some [0, 0]
#guard stage [[0x7fffffff, 1]] 1 (some 2) (.load 0 .term) == some [0x80000000]
-- Without a sum the position is 0.
#guard stage [[4, 5]] 2 none (.load 0 .term) == some [4, 4]

/-- info: 'Scone.Host.stage_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Host.stage_sound
