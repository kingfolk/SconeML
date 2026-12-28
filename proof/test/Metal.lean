import Scone
open Scone Scone.Metal

-- Two buffers of three elements.
private def b : Buffers Word := ⟨fun _ => 3, fun k i => BitVec.ofNat 32 (10*k + i)⟩
private def exact : Floats := ⟨Unit, fun _ => (), fun _ _ _ => ()⟩  -- not used for i32
private def words (xs : Option (List (Element.i32.Number exact))) : Option (List Word) := xs
private def at_ (i : Nat) (e : Expr y) : Option (y.Value exact .i32) :=
  (e.reads (t := .i32) { thread := BitVec.ofNat 32 i, rows := 1 }).eval b

-- An int is signed, a uint is not, and as_type keeps the bits.
#guard at_ 0 (.bits (.number 0xffffffff)) == some (-1)
#guard at_ 0 (.number 0xffffffff) == some 0xffffffff
#guard at_ 0 (.arith .add (.bits (.number 0x7fffffff)) (.bits (.number 1))) == some (-2147483648)
#guard at_ 0 (.arith .mul (.bits (.number 0x10001)) (.bits (.number 0x10001))) == some 0x20001
#guard at_ 0 (.less (.number 1) (.number 0x80000000)) == some true

-- The helpers divide by something else than zero, and correct the result.
#guard at_ 7 (.quotient .thread (.number 2)) == some 3
#guard at_ 7 (.remainder .thread (.number 2)) == some 1
#guard at_ 0 (.quotient (.number 0xffffffff) (.number 1)) == some 0xffffffff
#guard at_ 7 (.quotient .thread (.number 0)) == some 0
#guard at_ 7 (.remainder .thread (.number 0)) == some 0

-- A load outside of a buffer has no value, unless its branch is not selected.
#guard at_ 2 (.load 1 .thread) == some 12
#guard at_ 3 (.load 1 .thread) == none
#guard at_ 3 (.arith .sub (.bits (.number 1)) (.load 1 .thread)) == none
#guard at_ 3 (.choose (.less .thread (.number 3)) (.load 1 .thread) (.bits (.number 7))) == some 7
#guard at_ 2 (.choose (.less .thread (.number 3)) (.load 1 .thread) (.bits (.number 7))) == some 12

-- The buffers of b are parts of one memory, and the output follows them. A thread
-- stores one element, or nothing past the guard. It has no result if the output is
-- too short.
private def memory : Flat Word := fun a => if a < 6 then BitVec.ofNat 32 (10*(a/3) + a%3) else 99
private def parts (k : Nat) : Range := ⟨3*k, 3⟩
private def add : Shader := ⟨2, 2, none, .arith .add (.load 0 .thread) (.load 1 .thread)⟩
private def out (id capacity : Nat) := words <|
  (Threads.run ⟨memory, 1, fun _ => add.thread (F := exact) (t := .i32) parts ⟨6, capacity⟩ 1 id⟩
    [0, 0, 0]).map (List.map · [6, 7, 8])
#guard out 1 2 == some [99, 12, 99]
#guard out 2 2 == some [99, 99, 99]
#guard out 1 1 == none
#guard add.value.text .i32 == "k_int(k_uint(a0[global_id.x]) + k_uint(a1[global_id.x]))"

-- A loop adds one load for each value of its counter. Without a loop there is none.
private def row (guard terms : Word) : Shader := ⟨1, guard, some terms, .load 0 .term⟩
private def sums (s : Shader) := words <|
  (s.run (F := exact) (t := .i32) parts ⟨6, 3⟩ ⟨1, 1, 1, 1, 1, 1⟩ (List.replicate s.accesses 0) memory).map
    (List.map · [6, 7])
#guard sums (row 1 3) == some [3, 99]
#guard sums (row 1 0) == some [0, 99]
#guard sums (row 1 4) == none
#guard sums (row 0 4) == some [99, 99]
#guard sums { row 1 3 with terms := none } == none
#guard (loop (F := exact) (t := .i32) { thread := 0, rows := 1 } (.bits (.number 0x7fffffff)) 2 1 0).eval b ==
  some (-1)

-- The same shader for f32. Each operation is one of the machine, in the order of the text.
-- Numbers that are the text of their computation show the order of operations.
private def symbols : Floats := ⟨String, hex, fun op a b => s!"({a} {op.name} {b})"⟩
private def names : Flat (Element.f32.Number symbols) := fun a =>
  if a < 6 then s!"{["a", "b"].getD (a/3) ""}{a%3}" else "old"
private instance : BEq (Element.f32.Number symbols) := inferInstanceAs (BEq String)
private def scaled : Shader :=
  ⟨2, 2, none, .arith .add (.arith .mul (.load 0 .thread) (constant .f32 0x3f000000)) (.load 1 .thread)⟩
#guard scaled.value.text .f32 ==
  "((a0[global_id.x] * as_type<float>((1056964608u + (group_count.y - 1u)))) + a1[global_id.x])"
private def one (s : Shader) (rows id : Nat) :=
  (Threads.run ⟨names, 1, fun _ => s.thread parts ⟨6, 3⟩ rows id⟩ [0, 0, 0]).map (List.map · [6, 7, 8])
#guard one scaled 1 1 == some ["old", "((a1 mul 3f000000) add b1)", "old"]
#guard one (row 1 2) 1 0 == some ["(((00000000 add a0) add a1) add 00000000)", "old", "old"]

-- The number is the one of the program only in a grid with one row of groups, as stages have.
#guard one scaled 2 1 == some ["old", "((a1 mul 3f000001) add b1)", "old"]
#guard (constant .i32 5).text .i32 == "as_type<int>(5u)"

/-- info: 'Scone.Metal.run_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms run_sound
