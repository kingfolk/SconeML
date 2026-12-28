import Scone
open Scone

-- y = x * 2 and then x + y, on the host.
private def double : Host.Tree := .binary .mul (.load 0 .thread) (.constant 2)
private def total : Host.Tree := .binary .add (.load 0 .thread) (.load 1 .thread)
private def stages : List Stage :=
  [⟨⟨.map, 0, false, 1, 3, 3, 0, 3, [(0, 0)]⟩, .binary .mul (.load 0 .thread) (.constant 2), [3]⟩,
   ⟨⟨.map, 0, false, 2, 3, 3, 0, 3, [(0, 0), (1, 1)]⟩, .binary .add (.load 0 .thread) (.load 1 .thread),
    [3, 3]⟩]
private def held (version : Nat) : Held := ⟨.i32, 3, none, if version = 1 then double else total⟩
private def exact : Floats := ⟨Unit, fun _ => (), fun _ _ _ => ()⟩  -- not used for i32
private def run (bs : List Block) (old : Word := 99) (success : Nat → Bool := fun _ => true) :
    Option (List Word) :=
  process (F := exact) (t := .i32) ⟨[], 2, [3]⟩ stages held (fun _ => []) (layout bs) success
    [tabulate [3] fun cs => 1 + BitVec.ofNat 32 (cs.getD 0 0)] (fun _ => old)

private def good : List Block := [⟨0, 16, 16, 0⟩, ⟨1, 0, 16, 0⟩, ⟨2, 32, 12, 0⟩]
#guard run good == some [3, 6, 9]
#guard run good (old := 0) == some [3, 6, 9]
#guard run good (success := (· != 1)) == none
-- Slot 1 overlaps the input, so that the second stage reads changed data.
#guard run [⟨0, 0, 16, 0⟩, ⟨1, 4, 16, 0⟩, ⟨2, 32, 12, 0⟩] == some [3, 6, 10]
-- An output or an input that is too short, and a slot without memory.
#guard run [⟨0, 16, 16, 0⟩, ⟨1, 0, 16, 0⟩, ⟨2, 32, 8, 0⟩] == none
#guard run [⟨0, 16, 8, 0⟩, ⟨1, 0, 16, 0⟩, ⟨2, 32, 12, 0⟩] == none
#guard run [⟨0, 16, 16, 0⟩, ⟨2, 32, 12, 0⟩] == none

private def graph : Graph := ⟨.i32, [[3]], 0, [.input 0]⟩
#guard decide (Placed graph stages good)
#guard !decide (Placed graph stages [⟨0, 0, 16, 0⟩, ⟨1, 4, 16, 0⟩, ⟨2, 32, 12, 0⟩])
#guard !decide (Placed graph stages [⟨0, 2, 14, 0⟩, ⟨1, 16, 16, 0⟩, ⟨2, 32, 12, 0⟩])
#guard !decide (Placed graph stages (good.take 2))

private def taken (es : List Event) : Bool := decide (Taken [] es)
#guard taken [.block 0 0 16 0, .write 0 12, .block 1 16 16 0, .submit 4 1 ⟨1, 1, 1, 32, 1, 1⟩ [(0, 0)],
  .complete 4, .read 1 12 4, .seal, .retire 0, .retire 1]
#guard taken [.write 0 0, .read 0 0 0, .seal, .retire 0]
#guard !taken [.write 0 12, .block 0 0 16 0]
#guard !taken [.block 0 0 16 7, .write 0 12]            -- still used by submission 7
#guard !taken [.block 0 0 16 0, .write 0 12, .block 0 16 16 0]
#guard !taken [.block 1 0 16 0, .submit 4 1 ⟨1, 1, 1, 32, 1, 1⟩ [(0, 0)]]
#guard !taken [.block 0 0 16 0, .seal, .retire 0, .block 1 16 16 0]

/-- info: 'Scone.execution_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms execution_sound
/-- info: 'Scone.program_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms program_sound
