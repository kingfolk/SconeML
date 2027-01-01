import Scone
open Scone Scone.Metal

-- Two buffers of three elements.
private def b : Buffers Word := ⟨fun _ => 3, [.full, .full], fun k i => BitVec.ofNat 32 (10*k + i)⟩
private def words (xs : Option (List Element.i32.Number)) : Option (List Word) := xs

-- A device with other operations on f32, which show their order. No proof is about it. A
-- device that follows the definition satisfies the hypothesis of the theorems.
private instance strange : Device :=
  ⟨fun o x y => .word (3 * x.1 + 5 * y.1 + match o with | .plus => 1 | .minus => 2 | .times => 3),
    fun x => .word (x.1 + 7), fun x => .word (x.1 + 11), fun x => x.1 == 0x47800000⟩
private def ideal : Device := ⟨fun o => F32.apply o.arith, Arithmetic.half, id, fun x => beyond x.real⟩
example : @Rounds ideal .f32 :=
  @Rounds.mk ideal .f32 (fun _ _ _ _ => rfl) (fun _ _ _ => rfl) (fun _ _ => rfl) (fun _ _ => rfl)
-- So does one that leaves out the conversions of numbers beyond the range, which the shaders never use.
private def lazy : Device := { ideal with narrow := fun x => if beyond x.real then x else Arithmetic.half x }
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
#guard at_ 2 (y := .data .full) (.load 1 .thread) == some 12
#guard at_ 3 (y := .data .full) (.load 1 .thread) == none
#guard at_ 3 (.arith .sub (.bits (.number 1)) (.load 1 .thread)) == none
#guard at_ 3 (.choose (.less .thread (.number 3)) (.load 1 .thread) (.bits (.number 7))) == some 7
#guard at_ 2 (.choose (.less .thread (.number 3)) (.load 1 .thread) (.bits (.number 7))) == some 12

-- A load has the type of its buffer.
#guard at_ 2 (y := .data .half) (.load 1 .thread) == none

-- The buffers of b are parts of one memory, and the output follows them. Each number has two
-- addresses. A thread stores one element, or nothing past the guard. It has no result if the
-- output is too short.
private def memory : Flat (Cell Word) := fun a =>
  .word (a % 2 == 1) (if a < 12 then BitVec.ofNat 32 (10*(a/2/3) + a/2%3) else 99)
private def parts (k : Nat) : Range := ⟨6*k, 6⟩
private def both : List Precision := [.full, .full]
private def elements (m : Flat (Cell α)) [DecidableEq α] (places : List Nat) : Option (List α) :=
  places.mapM fun i => m.element .full (2*i)
-- One stage alone, where the turns say which thread goes on. After each turn all threads are in a table,
-- so that the interpreter does not go through all earlier turns to find one.
private def alone (m : Flat α) (count : Nat) (thread : Nat → Thread α) (turns : List Nat) : Option (Flat α) := do
  let last ← turns.foldlM (fun (s : Shared α) i => do
    let s ← s.step (fun _ _ _ _ => true) (0, i)
    return { s with stages := s.stages.map fun w =>
      let all := ((List.range w.count).map w.thread).toArray
      { w with thread := fun j => all.getD j .undefined } }) ⟨m, [⟨count, thread⟩]⟩
  if last.ended 0 then some last.memory else none
private def add : Shader := ⟨both, 2, .value (.arith .add (.load 0 .thread) (.load 1 .thread))⟩
private def out (id capacity : Nat) := words <|
  (alone memory 1 (fun _ => add.thread (t := .i32) parts ⟨12, capacity⟩ 1 id) (List.replicate 6 0)).bind (elements · [6, 7, 8])
#guard out 1 4 == some [99, 12, 99]
#guard out 2 4 == some [99, 99, 99]
#guard out 1 3 == none
#guard Expr.text .i32 0 (.arith .add (.load 0 .thread) (.load 1 .thread)) == "k_int(k_uint(a0[global_id.x]) + k_uint(a1[global_id.x]))"

-- A loop adds one load for each value of its counter. Without a loop there is none.
private def row (guard terms : Word) : Shader := ⟨[.full], guard, .sums .full terms [⟨.load 0 .term, .thread, none⟩]⟩
private def sums (s : Shader) := words <|
  let work := s.work (t := .i32) parts ⟨12, 6⟩ ⟨1, 1, 1, 1, 1, 1⟩
  (alone memory work.count work.thread (List.replicate s.accesses 0)).bind
    (elements · [6, 7])
#guard sums (row 1 3) == some [3, 99]
#guard sums (row 1 0) == some [0, 99]
#guard sums (row 1 4) == none
#guard sums (row 0 4) == some [99, 99]
#guard sums { row 1 3 with body := .value (p := .full) (.load 0 .term) } == none
#guard (loop (t := .i32) { thread := 0, rows := 1 } [.bits (.number 0x7fffffff), .load 0 .term] 2 [1, 5] 0).eval b ==
  some [-1, 6]

-- The same shader for f32. Each `+`, `-` and `*` is one of the device, in the order of the text.
private def a_ (i : Nat) : F32 := .word (1000 + BitVec.ofNat 32 i)
private def b_ (i : Nat) : F32 := .word (2000 + BitVec.ofNat 32 i)
private def old : F32 := .word 9
private def names : Flat (Cell F32) := fun a =>
  .word (a % 2 == 1) (if a < 6 then a_ (a/2) else if a < 12 then b_ (a/2-3) else old)
private def add_ := strange.single .plus
private def mul_ := strange.single .times
private def scaled : Shader :=
  ⟨both, 2, .value (.arith .add (.arith .mul (.load 0 .thread) (constant .f32 0x3f000000)) (.load 1 .thread))⟩
#guard scaled.statements .f32 ==
  "    a2[global_id.x] = ((a0[global_id.x] * as_type<float>((1056964608u + (group_count.y - 1u)))) + a1[global_id.x]);\n"
private def one (s : Shader) (rows id : Nat) :=
  (alone names 1 (fun _ => s.thread (t := .f32) parts ⟨12, 6⟩ rows id) (List.replicate 6 0)).bind (elements · [6, 7, 8])
#guard one scaled 1 1 == some [old, add_ (mul_ (a_ 1) (.word 0x3f000000)) (b_ 1), old]
#guard one (row 1 2) 1 0 == some [add_ (add_ (add_ zero (a_ 0)) (a_ 1)) zero, old, old]

-- The number is the one of the program only in a grid with one row of groups, as stages have.
#guard one scaled 2 1 == some [old, add_ (mul_ (a_ 1) (.word 0x3f000001)) (b_ 1), old]
-- The helpers k_minimum and k_maximum need nothing of the device, and take a NaN of any bits.
private def extreme (op : Arith) (x y : Word) :=
  (one ⟨[.full], 1, .value (.arith op (constant .f32 x) (constant .f32 y))⟩ 1 0).map (·.map (·.1))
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
      (.load 1 (.plus (.remainder .thread 3) (.times .term 3))), [10, 6], both, .full⟩
#guard (product 3 1).step.Divided && !(product 3 2).step.Divided && !(product 4 1).step.Divided
#guard (List.range 15).map (tileOwner 3) == [0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 8, 8, 9]
#guard ((product 3 1).step.lanes (product 3 1).formula).length == 8

private def factor (i : Nat) : Word := if i < 16 then BitVec.ofNat 32 (i*i + 1) else 77
private def factors : Flat (Cell Word) := fun a => .word (a % 2 == 1) (factor (a/2))
private def multiplied (s : Shader) (order : List Nat) := words <|
  (alone factors 32 (s.thread (t := .i32) (fun k => ⟨20*k, 20 - 8*k⟩) ⟨32, 30⟩ 1) order).bind
    (elements · ((List.range 16).map (16 + ·)))
private def tiled := shader .i32 (product 3 1)
private def expected : List Word :=
  (List.range 15).map (fun e => (List.range 2).foldl
    (fun sum k => sum + factor (e/3*2 + k) * factor (10 + e%3 + 3*k)) 0) ++ [77]
private def lanes := List.range 32
-- One thread after another, and all at the same time.
#guard multiplied tiled ((lanes.flatMap fun i => List.replicate tiled.accesses i)) == some expected
#guard multiplied tiled ((List.range tiled.accesses).flatMap fun _ => lanes.reverse) == some expected
#guard multiplied (shader .i32 (product 0 1)) ((List.range tiled.accesses).flatMap fun _ => lanes) == some expected

-- Without the tests at the edge there is no result: a thread stores past the output, or
-- into the row of another thread at the same time.
private def changed (f : Sum → Sum) (s : Shader := tiled) : Shader :=
  { s with body := match s.body with | .sums p n xs => .sums p n (xs.map f) | body => body }
#guard multiplied (changed fun x => { x with inside := none }) ((List.range 100).flatMap fun _ => lanes) == none
#guard multiplied (changed fun x => { x with element := .remainder x.element (.number 15) })
  ((List.range 100).flatMap fun _ => lanes) == some expected
#guard multiplied (changed fun x => ⟨x.term, .remainder x.element (.number 15), none⟩)
  ((List.range 100).flatMap fun _ => lanes) == none

/-! ## Conversions -/

-- x * y as an f16 number, and back to f32 in another shader. The f16 numbers have one address each.
private def product_ : Expr (.data .full) := .arith .mul (.load 0 .thread) (.load 1 .thread)
private def narrowed : Shader := ⟨both, 3, .value (.narrow product_)⟩
private def widened : Shader := ⟨[.half, .full], 3, .value (.arith .add (.widen (.load 0 .thread)) (.load 1 .thread))⟩
#guard narrowed.statements .f32 == "    a2[global_id.x] = k_to_half((a0[global_id.x] * a1[global_id.x]));\n"
#guard widened.statements .f32 == "    a2[global_id.x] = (float(a0[global_id.x]) + a1[global_id.x]);\n"
#guard narrowed.body.type == Precision.half && widened.body.type == Precision.full
-- 2049 and 2051 are ties, and 65520 becomes infinite, also if the compiler leaves out the conversion of it.
private def mixed : Flat (Cell F32) := fun a => .word (a % 2 == 1)
  (.word ([0x45001000, 0x45003000, 0x477ff000, 0x3f800000, 0xbf800000, 0x3f800000].getD (a/2) 0))
private def halves (device : Device) (length : Nat := 3) := (alone mixed 3 (fun id =>
  @Shader.thread .f32 device narrowed parts ⟨12, length⟩ 1 id) ((List.replicate 6 [2, 0, 1]).flatten))
#guard (halves ideal).bind (fun m => [12, 13, 14].mapM (m.element .half)) ==
  some [.word 0x45000000, .word 0xc5004000, .word 0x7f800000]
#guard (halves lazy).bind (fun m => [12, 13, 14].mapM (m.element .half)) ==
  some [.word 0x45000000, .word 0xc5004000, .word 0x7f800000]
#guard (halves ideal (length := 2)).isNone
-- A loop adds the products of f16 numbers as f32 numbers, and rounds their sum when it stores it.
-- 2048 + 1 - 2048 is 1, and 65504 + 65504 - 65504 is no overflow.
private def sum_ : Expr (.data .full) := .arith .mul (.widen (.load 0 .term)) (.widen (.load 1 .term))
private def summed : Shader := ⟨[.half, .half], 1, .sums .half 3 [⟨sum_, .thread, none⟩]⟩
private def half_ (xs : List Word) : Flat (Cell F32) := fun a => .half (.word (xs.getD a 0x3f800000))
private def total (device : Device) (xs : List Word) : Option F32 :=
  (alone (half_ xs) 1 (@Shader.thread .f32 device summed parts ⟨12, 1⟩ 1) (List.replicate summed.accesses 0)).bind
    (·.element .half 12)
#guard summed.body.type == Precision.half
#guard ((summed.statements .f32).splitOn "k_to_half(").length == 2
#guard [ideal, lazy].all fun device => total device [0x45000000, 0x3f800000, 0xc5000000] == some (.word 0x3f800000)
#guard [ideal, lazy].all fun device => total device [0x477fe000, 0x477fe000, 0xc77fe000] == some (.word 0x477fe000)
#guard [ideal, lazy].all fun device => total device [0x477fe000, 0x42000000, 0] == some (.word 0x7f800000)
-- Nothing else can load them, and the other shader takes no f32 numbers.
#guard (halves ideal).bind (·.element .full 12) == none
private def back (m : Flat (Cell F32)) (first : Nat) := (alone m 3 (fun id =>
  @Shader.thread .f32 ideal widened (fun k => if k = 0 then ⟨first, 3⟩ else ⟨0, 6⟩) ⟨16, 6⟩ 1 id)
    ((List.replicate 6 [0, 1, 2]).flatten)).bind (elements · [8, 9, 10])
#guard ((halves ideal).bind (back · 12)) == some [.word 0x45800800, .word 0xbf800000, .word 0x7f800000]
#guard ((halves ideal).bind (back · 6)) == none
#guard back mixed 12 == none

/-- info: 'Scone.Metal.work_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms work_sound
