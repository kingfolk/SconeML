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
#guard run (.cell "a" (.int 1)) [("a", .array [7, 8])] == some (.number 8)
#guard run (.cell "a" (.int 2)) [("a", .array [7, 8])] == none
#guard run (.cell "a" (.var "i")) [("a", .array [7, 8]), ("i", .int (-1))] == none
#guard run (.cond (.less (.int 2) (.int 1)) (.cell "a" (.int 2)) (.constant .zero))
  [("a", .array [7, 8])] == some (.number 0)
#guard run (.arith .add (.var "x") (.var "x")) [("x", .number 0x80000000)] == some (.number 0)
#guard run (.arith .add .zero .zero) == none
#guard run (.signed (.var "x")) [("x", .word 0xffffffff)] == some (.string "-1")
#guard run (.hex (.var "x")) [("x", .word 0xabc)] == some (.string "00000abc")
#guard run (.plus (.int 1) .zero) == none

-- (x + -5) * s, for two elements.
private def tree : Tree := .binary .mul (.binary .add (.load 0 .thread) (.constant 0xfffffffb))
  (.load 1 (.number 0))
#guard code .i32 .full 2 none tree ==
  some "host i32 2 (mul (add (load x0 (global_id 0)) (i32 -5)) (load x1 (u32 0)))"
#guard stage .i32 (α := Word) [[7, 8], [3]] 2 none tree == some [6, 9]
#guard stage .i32 (α := Word) [[7], [3]] 2 none tree == none
#guard stage .i32 (α := Word) [[7, 8]] 2 none tree == none
#guard stage .i32 (α := Word) [] (-1) none (.constant 0) == none
#guard stage .i32 (α := Word) [] 0 none tree == some []
#guard stage .i32 (α := Word) [[1, 2, 3]] 2 none (embed (.pair 3 1)) == some [3, 3]
-- Two sums of three terms each.
#guard stage .i32 (α := Word) [[1, 2, 3, 4, 5, 6]] 4 none (embed (.pair 3 2)) == some [4, 6, 5, 6]
#guard code .i32 .full 1 none (embed (.pair 1 1)) ==
  some ("host i32 1 (add (select (lt (mul (global_id 0) (u32 2)) (u32 1)) (load x0 (mul (global_id 0) (u32 2))) (i32 0)) " ++
    "(select (lt (add (mul (global_id 0) (u32 2)) (u32 1)) (u32 1)) (load x0 (add (mul (global_id 0) (u32 2)) (u32 1))) (i32 0)))")
#guard (code .f32 .full 1 none (.padded .thread 1)) ==
  some "host f32 1 (select (lt (global_id 0) (u32 1)) (load x0 (global_id 0)) (f32 0x00000000))"

-- Stages with more than one block: 600 elements, and a sum of 600 terms. The last block has fewer.
private def many : List Word := (List.range 600).map (BitVec.ofNat 32)
#guard stage .i32 [many, [3]] 600 none tree == some (many.map fun x => (x - 5) * 3)
#guard stage .i32 [many] 2 (some 600) (.binary .mul (.load 0 .term) (.load 0 .thread)) == some [0, 179700]
#guard stage .i32 [many] 1 (some 601) (.load 0 .term) == none
#guard stage .i32 [many] 601 none (.padded .thread 600) == some (many ++ [0])
-- The right operand is in the next block of the memory, so this needs five of them.
private def deep : Tree := .binary .sub (.load 0 .thread) (.binary .mul (.load 0 (.number 2)) (.binary .add (.load 0 .thread)
  (.binary .maximum (.load 0 .thread) (.constant 300))))
#guard deep.depth == 5
#guard stage .i32 [many] 600 none deep == some (many.map fun x => x - 2 * (x + (if x < 300 then 300 else x)))

-- The transpose of a matrix with two rows, and an index that is outside.
private def turned : Tree :=
  .load 0 (.sum (.quotient .thread 2) (.product (.remainder .thread 2) 3))
#guard code .i32 .full 6 none turned == some
  "host i32 6 (load x0 (add (div (global_id 0) (u32 2)) (mul (rem (global_id 0) (u32 2)) (u32 3))))"
#guard stage .i32 (α := Word) [[1, 2, 3, 4, 5, 6]] 6 none turned == some [1, 4, 2, 5, 3, 6]
#guard stage .i32 (α := Word) [[1, 2, 3, 4, 5]] 6 none turned == none
#guard stage .i32 (α := Word) [[1, 2]] 2 none (.load 0 (.quotient .thread 0)) == none

-- How the index grows in a block of `count` threads from `i` on, or of terms. A negative number
-- says that it does not grow by the same number everywhere.
private def grows (i count : Nat) (e : Place) (sum := false) : Option (Value Word) :=
  stepOf (([i, 0, if sum then 0 else 1, if sum then 1 else 0, count].map fun (n : Nat) => .int n)) e
#guard grows 0 256 .thread == some (.int 1)
#guard grows 0 256 .thread (sum := true) == some (.int 0)
#guard grows 0 256 (.sum (.product .term 10) .thread) (sum := true) == some (.int 10)
#guard grows 0 256 (.quotient .thread 256) == some (.int 0)
#guard grows 1 256 (.quotient .thread 256) == some (.int (-1))
#guard grows 0 256 (.remainder .thread 256) == some (.int 1)
#guard grows 1 256 (.remainder .thread 256) == some (.int (-1))
#guard grows 1 256 (.remainder (.product .thread 64) 32) == some (.int 0)
#guard grows 1 256 (.quotient (.product .thread 64) 32) == some (.int 2)
#guard grows 0 256 (.sum .thread (.quotient .thread 3)) == some (.int (-1))
-- The transpose of 20 rows with 30 elements each: no index grows by the same number everywhere.
#guard stage .i32 [many] 600 none (.load 0 (.sum (.quotient .thread 20) (.product (.remainder .thread 20) 30))) ==
  some ((List.range 600).map fun i => BitVec.ofNat 32 (i / 20 + i % 20 * 30))

-- The sums of two rows, and those of three columns.
private def rows : Tree := .load 0 (.sum (.product .thread 3) .term)
private def columns : Tree := .load 0 (.sum .thread (.product .term 3))
#guard code .i32 .full 2 (some 3) rows ==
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
private def Symbol := String
private instance : ToString Symbol := inferInstanceAs (ToString String)
private instance : Arithmetic Symbol := ⟨.f32, hex, fun op a b => s!"({a} {op.name} {b})", fun a => s!"(half {a})", nofun, nofun⟩
private instance : BEq Symbol := inferInstanceAs (BEq String)
private def names : List (List Symbol) := [["a", "b"], ["c"]]
#guard code .f32 .full 2 none tree ==
  some "host f32 2 (mul (add (load x0 (global_id 0)) (f32 0xfffffffb)) (load x1 (u32 0)))"
#guard stage .f32 names 2 none tree ==
  some ["((a add fffffffb) mul c)", "((b add fffffffb) mul c)"]
#guard stage .f32 names 1 (some 2) (.load 0 .term) == some ["(((00000000 add a) add b) add 00000000)"]
#guard stage .f32 names 1 (some 2) (.binary .mul (.load 0 .term) (.load 1 (.number 0))) ==
  some ["(((00000000 add (a mul c)) add (b mul c)) add 00000000)"]
#guard stage .i32 names 2 none tree == none  -- the operations of another type

-- The bits of f32 numbers. A stage without an operation keeps all of them, also those of a
-- NaN and of numbers below 2^-126. An operation takes these as zeros. In OCaml a float has no
-- bits of a NaN that this could rely on, so only stages without an operation keep them there.
private def odd : List Bits := [⟨1⟩, ⟨0x80000001⟩, ⟨0x7fa00001⟩, ⟨0xffc12345⟩]
#guard stage .f32 [odd] 4 none (.load 0 .thread) == some odd
#guard stage .f32 [odd] 4 none (.binary .add (.load 0 .thread) (.constant 0x80000000)) ==
  some [⟨0⟩, ⟨0x80000000⟩, ⟨quiet⟩, ⟨quiet⟩]
-- 2^24 + 1 + 1 in this order is 2^24.
#guard stage .f32 (α := Bits) [[⟨0x4b800000⟩, ⟨0x3f800000⟩, ⟨0x3f800000⟩]] 1 (some 3) (.load 0 .term) == some [⟨0x4b800000⟩]
#guard stage .f32 (α := Bits) [[⟨0x3f800000⟩, ⟨0x3f800000⟩, ⟨0x4b800000⟩]] 1 (some 3) (.load 0 .term) == some [⟨0x4b800001⟩]

-- Conversions are part of the tree, and only the type of the output is part of the first words.
private def converted : Tree := .cast .full (.cast .half (.binary .mul (.load 0 .thread) (.load 1 (.number 0))))
#guard code .f32 .full 2 none converted ==
  some "host f32 2 (convert f32 (convert f16 (mul (load x0 (global_id 0)) (load x1 (u32 0)))))"
#guard code .f32 .half 2 none (.cast .half (.load 0 .thread)) == some "host f16 2 (convert f16 (load x0 (global_id 0)))"
#guard stage .f32 names 2 none converted == some ["(half (a mul c))", "(half (b mul c))"]
-- 2049 is a tie that goes down, 2051 one that goes up, 65519 and 65520 are on both sides of the
-- limit, and 2^-24 and 2^-25 are the smallest number and a tie.
#guard stage .f32 (α := Bits) [[⟨0x45001000⟩, ⟨0x45003000⟩, ⟨0x477fef00⟩, ⟨0xc77ff000⟩, ⟨0x33800000⟩, ⟨0xb3000000⟩, ⟨0x7f800001⟩]]
  7 none (.cast .full (.cast .half (.load 0 .thread))) ==
  some [⟨0x45000000⟩, ⟨0x45004000⟩, ⟨0x477fe000⟩, ⟨0xff800000⟩, ⟨0x33800000⟩, ⟨0x80000000⟩, ⟨quiet⟩]
#guard [0x3f800000, 0x80000000, 0xff800000, 0x33800000, 0x477fe000].map narrow ==
  [some 0x3c00, some 0x8000, some 0xfc00, some 1, some 0x7bff]
#guard [0x3c00, 0x8000, 0xfc00, 1, 0x3ff, 0x7bff].map widen ==
  [some 0x3f800000, some 0x80000000, some 0xff800000, some 0x33800000, some 0x387fc000, some 0x477fe000]

/-- info: 'Scone.Host.stage_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Host.stage_sound
/-- info: 'Scone.Host.narrow_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Host.narrow_sound
/-- info: 'Scone.Host.widen_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Host.widen_sound
/-- info: 'Scone.Host.bits_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms Host.bits_sound
