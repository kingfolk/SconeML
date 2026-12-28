import Scone
open Scone Scone.Metal

-- Two buffers of three elements.
private def b : Buffers := ⟨fun _ => 3, fun k i => BitVec.ofNat 32 (10*k + i)⟩
private def at_ (i : Nat) (e : Expr t) : Option t.Value := e.eval b (BitVec.ofNat 32 i)

-- An int is signed, a uint is not, and as_type keeps the bits.
#guard at_ 0 (.signed 0xffffffff) == some (-1)
#guard at_ 0 (.number 0xffffffff) == some 0xffffffff
#guard at_ 0 (.wrap .add (.signed 0x7fffffff) (.signed 1)) == some (-2147483648)
#guard at_ 0 (.wrap .mul (.signed 0x10001) (.signed 0x10001)) == some 0x20001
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
#guard at_ 3 (.wrap .sub (.signed 1) (.load 1 .thread)) == none
#guard at_ 3 (.choose (.less .thread (.number 3)) (.load 1 .thread) (.signed 7)) == some 7
#guard at_ 2 (.choose (.less .thread (.number 3)) (.load 1 .thread) (.signed 7)) == some 12

-- A thread stores one element, or nothing past the guard. It has no result if
-- the output is too short.
private def add : Shader := ⟨2, 2, .wrap .add (.load 0 .thread) (.load 1 .thread)⟩
private def out (id capacity : Nat) := (add.thread b capacity (fun _ => 99) id).map (List.map · [0, 1, 2])
#guard out 1 2 == some [99, 12, 99]
#guard out 2 2 == some [99, 99, 99]
#guard out 1 1 == none
#guard add.value.text == "k_int(k_uint(a0[global_id.x]) + k_uint(a1[global_id.x]))"

/-- info: 'Scone.Metal.run_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms run_sound
