import Scone
open Scone Scone.Host

-- The binding compiles exactly the text that the proofs are about.
#guard program == include_str "../../bindings/ocaml/lib/host_stage.ml"

private def run (e : Exp) (env : Env Word := []) := e.eval none none none env

-- Native integers do not wrap here, and indices must be inside.
#guard run (.plus (.int 2) (.int 3)) == some (.int 5)
#guard run (.times (.int (2^61)) (.int 2)) == none
-- Division has the same result as in OCaml only for these numbers.
#guard run (.quotient (.int 7) (.int 2)) == some (.int 3)
#guard run (.remainder (.int 7) (.int 2)) == some (.int 1)
#guard run (.quotient (.var "n") (.int 2)) [("n", .int (-7))] == none
#guard run (.remainder (.int 7) (.int 0)) == none
#guard run (.get (.var "a") (.int 1)) [("a", .array [7, 8])] == some (.number 8)
#guard run (.get (.var "a") (.int 2)) [("a", .array [7, 8])] == none
#guard run (.get (.var "a") (.var "i")) [("a", .array [7, 8]), ("i", .int (-1))] == none
#guard run (.cond (.less (.int 2) (.int 1)) (.get (.var "a") (.int 2)) (.constant .zero))
  [("a", .array [7, 8])] == some (.number 0)
#guard run (.arith .add (.var "x") (.var "x")) [("x", .number 0x80000000)] == some (.number 0)
#guard run (.arith .add .zero .zero) == none
#guard run (.signed (.var "x")) [("x", .word 0xffffffff)] == some (.string "-1")
#guard run (.hex (.var "x")) [("x", .word 0xabc)] == some (.string "00000abc")
#guard run (.plus (.int 1) .zero) == none

-- (x + -5) * s, for two elements.
private def tree : Tree := .binary .mul (.binary .add (.load 0 .thread) (.constant 0xfffffffb))
  (.load 1 (.number 0))
#guard code .i32 2 none tree ==
  some "host i32 2 (mul (add (load x0 (global_id 0)) (i32 -5)) (load x1 (u32 0)))"
#guard stage .i32 (α := Word) [[7, 8], [3]] 2 none tree == some [6, 9]
#guard stage .i32 (α := Word) [[7], [3]] 2 none tree == none
#guard stage .i32 (α := Word) [[7, 8]] 2 none tree == none
#guard stage .i32 (α := Word) [] (-1) none (.constant 0) == none
#guard stage .i32 (α := Word) [] 0 none tree == some []
#guard stage .i32 (α := Word) [[1, 2, 3]] 2 none (embed (.pair 3 1)) == some [3, 3]
-- Two sums of three terms each.
#guard stage .i32 (α := Word) [[1, 2, 3, 4, 5, 6]] 4 none (embed (.pair 3 2)) == some [4, 6, 5, 6]
#guard code .i32 1 none (embed (.pair 1 1)) ==
  some ("host i32 1 (add (select (lt (mul (global_id 0) (u32 2)) (u32 1)) (load x0 (mul (global_id 0) (u32 2))) (i32 0)) " ++
    "(select (lt (add (mul (global_id 0) (u32 2)) (u32 1)) (u32 1)) (load x0 (add (mul (global_id 0) (u32 2)) (u32 1))) (i32 0)))")
#guard (code .f32 1 none (.padded .thread 1)) ==
  some "host f32 1 (select (lt (global_id 0) (u32 1)) (load x0 (global_id 0)) (f32 0x00000000))"

-- The transpose of a matrix with two rows, and an index that is outside.
private def turned : Tree :=
  .load 0 (.sum (.quotient .thread 2) (.product (.remainder .thread 2) 3))
#guard code .i32 6 none turned == some
  "host i32 6 (load x0 (add (div (global_id 0) (u32 2)) (mul (rem (global_id 0) (u32 2)) (u32 3))))"
#guard stage .i32 (α := Word) [[1, 2, 3, 4, 5, 6]] 6 none turned == some [1, 4, 2, 5, 3, 6]
#guard stage .i32 (α := Word) [[1, 2, 3, 4, 5]] 6 none turned == none
#guard stage .i32 (α := Word) [[1, 2]] 2 none (.load 0 (.quotient .thread 0)) == none

-- The sums of two rows, and those of three columns.
private def rows : Tree := .load 0 (.sum (.product .thread 3) .term)
private def columns : Tree := .load 0 (.sum .thread (.product .term 3))
#guard code .i32 2 (some 3) rows ==
  some "host i32 2 sum 3 (load x0 (add (mul (global_id 0) (u32 3)) term))"
#guard stage .i32 (α := Word) [[1, 2, 3, 4, 5, 6]] 2 (some 3) rows == some [6, 15]
#guard stage .i32 (α := Word) [[1, 2, 3, 4, 5, 6]] 3 (some 2) columns == some [5, 7, 9]
#guard stage .i32 (α := Word) [[1, 2, 3, 4, 5]] 2 (some 3) rows == none
#guard stage .i32 (α := Word) [[]] 2 (some 0) rows == some [0, 0]
#guard stage .i32 (α := Word) [[]] 2 (some (-1)) rows == some [0, 0]
#guard stage .i32 (α := Word) [[0x7fffffff, 1]] 1 (some 2) (.load 0 .term) == some [0x80000000]
-- Without a sum the position is 0.
#guard stage .i32 (α := Word) [[4, 5]] 2 none (.load 0 .term) == some [4, 4]

-- The same tree for f32.
-- Numbers that are the text of their computation show the order of operations.
private def symbols : Floats := ⟨String, hex, fun op a b => s!"({a} {op.name} {b})"⟩
private instance : BEq (Element.f32.Number symbols) := inferInstanceAs (BEq String)
private def names : List (List (Element.f32.Number symbols)) := [["a", "b"], ["c"]]
#guard code .f32 2 none tree ==
  some "host f32 2 (mul (add (load x0 (global_id 0)) (f32 0xfffffffb)) (load x1 (u32 0)))"
#guard stage .f32 names 2 none tree ==
  some ["((a add fffffffb) mul c)", "((b add fffffffb) mul c)"]
#guard stage .f32 names 1 (some 2) (.load 0 .term) == some ["(((00000000 add a) add b) add 00000000)"]
#guard stage .f32 names 1 (some 2) (.binary .mul (.load 0 .term) (.load 1 (.number 0))) ==
  some ["(((00000000 add (a mul c)) add (b mul c)) add 00000000)"]
#guard stage .i32 names 2 none tree == none  -- the operations of another type

/-- info: 'Scone.Host.stage_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Host.stage_sound
