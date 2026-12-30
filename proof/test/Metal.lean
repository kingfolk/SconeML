import Scone
open Scone Scone.Metal

-- Two buffers of three elements.
private def b : Buffers Word := ⟨fun _ => 3, fun k i => BitVec.ofNat 32 (10*k + i)⟩
private def words (xs : Option (List Element.i32.Number)) : Option (List Word) := xs

-- A device with other operations on f32, which show their order. No proof is about it. A
-- device that follows the definition satisfies the hypothesis of the theorems.
private instance strange : Device :=
  ⟨fun o x y => .word (3 * x.1 + 5 * y.1 + match o with | .plus => 1 | .minus => 2 | .times => 3)⟩
example : @Rounds ⟨fun o => F32.apply o.arith⟩ .f32 :=
  @Rounds.mk ⟨fun o => F32.apply o.arith⟩ .f32 fun _ _ _ _ => rfl
private def at_ (i : Nat) (e : Expr y) : Option (y.Value .i32) :=
  (e.reads (t := .i32) { thread := BitVec.ofNat 32 i, rows := 1 }).eval b

-- An int is signed, a uint is not, and as_type keeps the bits.
#guard at_ 0 (.bits (.number 0xffffffff)) == some (-1)
#guard at_ 0 (.number 0xffffffff) == some 0xffffffff
#guard at_ 0 (.arith .add (.bits (.number 0x7fffffff)) (.bits (.number 1))) == some (-2147483648)
#guard at_ 0 (.arith .mul (.bits (.number 0x10001)) (.bits (.number 0x10001))) == some 0x20001
#guard at_ 0 (.less (.number 1) (.number 0x80000000)) == some true
#guard at_ 0 (.arith .minimum (.bits (.number 1)) (.bits (.number 0x80000000))) == some (-2147483648)
#guard at_ 0 (.arith .maximum (.bits (.number 1)) (.bits (.number 0x80000000))) == some 1
#guard Expr.text .i32 0 (.arith .minimum (.load 0 .thread) (.load 1 .thread)) == "k_min(a0[global_id.x], a1[global_id.x])"
#guard Expr.text .f32 0 (.arith .maximum (.load 0 .thread) (.load 1 .thread)) == "k_maximum(a0[global_id.x], a1[global_id.x])"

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
private def add : Shader := ⟨2, 2, .value (.arith .add (.load 0 .thread) (.load 1 .thread))⟩
private def out (id capacity : Nat) := words <|
  (Threads.run ⟨memory, 1, fun _ => add.thread (t := .i32) parts ⟨6, capacity⟩ 1 id⟩
    [0, 0, 0]).map (List.map · [6, 7, 8])
#guard out 1 2 == some [99, 12, 99]
#guard out 2 2 == some [99, 99, 99]
#guard out 1 1 == none
#guard Expr.text .i32 0 (.arith .add (.load 0 .thread) (.load 1 .thread)) == "k_int(k_uint(a0[global_id.x]) + k_uint(a1[global_id.x]))"

-- A loop adds one load for each value of its counter. Without a loop there is none.
private def row (guard terms : Word) : Shader := ⟨1, guard, .sums terms [⟨.load 0 .term, .thread, none⟩]⟩
private def sums (s : Shader) := words <|
  (s.run (t := .i32) parts ⟨6, 3⟩ ⟨1, 1, 1, 1, 1, 1⟩ (List.replicate s.accesses 0) memory).map
    (List.map · [6, 7])
#guard sums (row 1 3) == some [3, 99]
#guard sums (row 1 0) == some [0, 99]
#guard sums (row 1 4) == none
#guard sums (row 0 4) == some [99, 99]
#guard sums { row 1 3 with body := .value (.load 0 .term) } == none
#guard (loop (t := .i32) { thread := 0, rows := 1 } [.bits (.number 0x7fffffff), .load 0 .term] 2 [1, 5] 0).eval b ==
  some [-1, 6]

-- The same shader for f32. Each `+`, `-` and `*` is one of the device, in the order of the text.
private def a_ (i : Nat) : F32 := .word (1000 + BitVec.ofNat 32 i)
private def b_ (i : Nat) : F32 := .word (2000 + BitVec.ofNat 32 i)
private def old : F32 := .word 9
private def names : Flat F32 := fun a => if a < 3 then a_ a else if a < 6 then b_ (a-3) else old
private def add_ := strange.single .plus
private def mul_ := strange.single .times
private def scaled : Shader :=
  ⟨2, 2, .value (.arith .add (.arith .mul (.load 0 .thread) (constant .f32 0x3f000000)) (.load 1 .thread))⟩
#guard scaled.statements .f32 ==
  "    a2[global_id.x] = ((a0[global_id.x] * as_type<float>((1056964608u + (group_count.y - 1u)))) + a1[global_id.x]);\n"
private def one (s : Shader) (rows id : Nat) :=
  (Threads.run ⟨names, 1, fun _ => s.thread (t := .f32) parts ⟨6, 3⟩ rows id⟩ [0, 0, 0]).map (List.map · [6, 7, 8])
#guard one scaled 1 1 == some [old, add_ (mul_ (a_ 1) (.word 0x3f000000)) (b_ 1), old]
#guard one (row 1 2) 1 0 == some [add_ (add_ (add_ zero (a_ 0)) (a_ 1)) zero, old, old]

-- The number is the one of the program only in a grid with one row of groups, as stages have.
#guard one scaled 2 1 == some [old, add_ (mul_ (a_ 1) (.word 0x3f000001)) (b_ 1), old]
-- The helpers k_minimum and k_maximum need nothing of the device, and take a NaN of any bits.
private def extreme (op : Arith) (x y : Word) :=
  (one ⟨1, 1, .value (.arith op (constant .f32 x) (constant .f32 y))⟩ 1 0).map (·.map (·.1))
#guard extreme .minimum 0x80000000 0 == some [0x80000000, 9, 9]
#guard extreme .minimum 0 0x80000000 == some [0x80000000, 9, 9]
#guard extreme .maximum 0x80000000 0 == some [0, 9, 9]
#guard extreme .maximum 0xffc12345 0x3f800000 == some [quiet, 9, 9]
#guard extreme .maximum 0x80000001 0x80000000 == some [0x80000000, 9, 9]
#guard (constant .i32 5).text .i32 0 == "as_type<int>(5u)"

/-! ## A product in tiles -/

-- The product of a 5 x 2 and a 2 x 3 matrix, by one group of 32 threads. Only the first
-- two threads of the first two rows have elements, and the shader has 8 sums.
private def product (columns groups : Nat) : Stage :=
  ⟨⟨.fold, 2, true, 2, 2, 15, columns, groups, [(0, 0), (1, 0)]⟩,
    .binary .mul (.load 0 (.plus (.times (.quotient .thread 3) 2) .term))
      (.load 1 (.plus (.remainder .thread 3) (.times .term 3))), [10, 6]⟩
#guard (product 3 1).step.Divided && !(product 3 2).step.Divided && !(product 4 1).step.Divided
#guard (List.range 15).map (tileOwner 3) == [0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 8, 8, 9]
#guard ((product 3 1).step.lanes (product 3 1).formula).length == 8

-- `Threads.run`, with all threads in a table after each turn. So the interpreter does not go
-- through all earlier turns to find a thread.
private def quick (s : Threads α) (turns : List Nat) : Option (Flat α) := do
  let last ← turns.foldlM (fun s i => do
    let s ← s.step i
    let all := ((List.range s.count).map s.thread).toArray
    return { s with thread := fun j => all.getD j .undefined }) s
  Threads.run last []

private def factors : Flat Word := fun a => if a < 16 then BitVec.ofNat 32 (a*a + 1) else 77
private def multiplied (s : Shader) (order : List Nat) := words <|
  (quick ⟨factors, 32, s.thread (t := .i32) (fun k => ⟨10*k, 10 - 4*k⟩) ⟨16, 15⟩ 1⟩ order).map
    ((List.range 16).map fun i => · (16 + i))
private def tiled := shader .i32 (product 3 1)
private def expected : List Word :=
  (List.range 15).map (fun e => (List.range 2).foldl
    (fun sum k => sum + factors (e/3*2 + k) * factors (10 + e%3 + 3*k)) 0) ++ [77]
private def lanes := List.range 32
-- One thread after another, and all at the same time.
#guard multiplied tiled ((lanes.flatMap fun i => List.replicate tiled.accesses i)) == some expected
#guard multiplied tiled ((List.range tiled.accesses).flatMap fun _ => lanes.reverse) == some expected
#guard multiplied (shader .i32 (product 0 1)) ((List.range tiled.accesses).flatMap fun _ => lanes) == some expected

-- Without the tests at the edge there is no result: a thread stores past the output, or
-- into the row of another thread at the same time.
private def changed (f : Sum → Sum) (s : Shader := tiled) : Shader :=
  { s with body := match s.body with | .sums n xs => .sums n (xs.map f) | body => body }
#guard multiplied (changed fun x => { x with inside := none }) ((List.range 100).flatMap fun _ => lanes) == none
#guard multiplied (changed fun x => { x with element := .remainder x.element (.number 15) })
  ((List.range 100).flatMap fun _ => lanes) == some expected
#guard multiplied (changed fun x => ⟨x.term, .remainder x.element (.number 15), none⟩)
  ((List.range 100).flatMap fun _ => lanes) == none

/-- info: 'Scone.Metal.run_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms run_sound
