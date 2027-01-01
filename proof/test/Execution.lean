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
private instance : Metal.Device := ⟨fun _ x _ => x⟩  -- not used for i32
private def run (bs : List Block) (old : Word := 99) (success : Nat → Bool := fun _ => true)
    (results : List Nat := [2]) : Option (List (List Word)) :=
  process (t := .i32) ⟨[], results.map fun slot => (slot, [3])⟩ stages held (fun _ => []) (layout bs) success
    [tabulate [3] fun cs => 1 + BitVec.ofNat 32 (cs.getD 0 0)] (fun _ => old)

private def good : List Block := [⟨0, 16, 16, 0⟩, ⟨1, 0, 16, 0⟩, ⟨2, 32, 12, 0⟩]
#guard run good == some [[3, 6, 9]]
#guard run good (old := 0) == some [[3, 6, 9]]
#guard run good (success := (· != 1)) == none
-- Several results, in the order of the plan. One failure takes all of them.
#guard run good (results := [1, 2, 0]) == some [[2, 4, 6], [3, 6, 9], [1, 2, 3]]
#guard run good (results := [1, 2]) (success := (· != 2)) == none
-- Slot 1 overlaps the input, so that the second stage reads changed data.
#guard run [⟨0, 0, 16, 0⟩, ⟨1, 4, 16, 0⟩, ⟨2, 32, 12, 0⟩] == some [[3, 6, 10]]
-- An output or an input that is too short, and a slot without memory.
#guard run [⟨0, 16, 16, 0⟩, ⟨1, 0, 16, 0⟩, ⟨2, 32, 8, 0⟩] == none
#guard run [⟨0, 16, 8, 0⟩, ⟨1, 0, 16, 0⟩, ⟨2, 32, 12, 0⟩] == none
#guard run [⟨0, 16, 16, 0⟩, ⟨2, 32, 12, 0⟩] == none

-- A slot of the state keeps the data that are there. What the host has for it does not matter.
private def resumed (bs : List Block) (given : List Nat) (results : List Nat := [2]) :
    Option (List Word × List (List Word)) :=
  (perform (t := .i32) stages held (fun _ => []) (layout bs) (fun _ => true) given (results.map fun slot => (slot, [3]))
    [tabulate [3] fun _ => (50 : Word)] (fun a => BitVec.ofNat 32 a)).map fun (m, out) =>
      ((List.range 3).map (m.view (layout bs) 1), out)
#guard resumed good [0] == some ([8, 10, 12], [[12, 15, 18]])
#guard resumed good [] == some ([100, 100, 100], [[150, 150, 150]])
-- The host reads no part of the new state.
#guard resumed good [0] (results := []) == some ([8, 10, 12], [])

-- The places of the state among the inputs and results.
private def feed : Feed := [(1, 2), (3, 0)]
#guard feed.pick ["a", "b", "c"] == ["c", "a"]
#guard feed.others ["a", "b", "c", "d"] == ["b", "d"]
#guard feed.place ["s", "t"] ["0", "1", "2", "3"] == ["0", "s", "2", "t"]
#guard feed.place [] ["0", "1", "2", "3"] == ["0", "1", "2", "3"]
#guard feed.numbers [.seal, .keep 4 7, .keep 5 8, .keep 1 2, .retire 0] == [7, 8]
private def fits (feed : Feed) (shapes : List Shape) : Bool :=
  decide (feed.Fits ⟨.i32, [[2], [3], [2]], [], []⟩ ⟨[], [4, 5, 4].zip shapes⟩)
#guard fits [(0, 0), (1, 1)] [[2], [3], [2]]
#guard fits [(0, 2), (2, 0)] [[2], [3], [2]] == false            -- two results in one slot
#guard fits [(1, 1), (0, 0)] [[2], [3], [2]] == false            -- not in the order of the inputs
#guard fits [(0, 0), (0, 1)] [[2], [2], [2]] == false
#guard fits [(0, 1)] [[2], [3], [2]] == false                    -- of another shape
#guard fits [(3, 0)] [[2], [3], [2]] == false
#guard fits [(0, 3)] [[2], [3], [2]] == false
#guard fits [(3, 3)] [[2], [3], [2]] == false

private def graph : Graph := ⟨.i32, [[3]], [0], [.input 0]⟩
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

-- sum (matmul x w) for f32, with each of its three stages on the host or on the device. All
-- plans return the bits of the definition. The factors have a subnormal number, and the
-- result depends on the order and on the rounding of each product and sum.
private def product : Graph :=
  ⟨.f32, [[2, 2], [2, 2]], [3], [.input 0, .input 1, .binary .matmul 0 1, .unary .sum 2]⟩
private def plan (a b c : Bool) : Plan :=
  let on (gpu : Bool) (guard : Nat) := if gpu then 1 else guard
  ⟨[⟨.fold, 2, a, 2, 2, 4, 0, on a 4, [(0, 0), (1, 0)]⟩, ⟨.reduce, 3, b, 3, 4, 2, 0, on b 2, [(2, 1)]⟩,
    ⟨.reduce, 3, c, 4, 2, 1, 0, on c 1, [(3, 2)]⟩], [(4, [])]⟩
private def matrix (xs : List Word) : Datum F32 := tabulate [2, 2] fun cs => .word (xs.getD (position [2, 2] cs) 0)
private def factors : List (Datum product.element.Number) :=
  [matrix [0x3f800001, 0x33800001, 0x00000001, 0xbf7fffff], matrix [0x3f800003, 0x7f000000, 0x3f800001, 0x3eaaaaab]]
private def computed (device : Metal.Device) (p : Plan) : Option (List (List Word)) := do
  let stages ← compile product p
  let result ← @process .f32 device p stages
    (fun v => (stages[v-1]?.map fun s =>
      ⟨.f32, s.step.guard, s.step.terms.map Int.ofNat, Host.embed s.formula⟩).getD ⟨.f32, 0, none, .constant 0⟩)
    (fun v => (stages[v-1]?.map fun s =>
      (List.range s.step.guard).flatMap (List.replicate (Metal.shader .f32 s).accesses)).getD [])
    (layout [⟨0, 0, 16, 0⟩, ⟨1, 16, 16, 0⟩, ⟨2, 32, 16, 0⟩, ⟨3, 48, 8, 0⟩, ⟨4, 56, 4, 0⟩]) (fun _ => true)
    factors fun _ => .word 0x7fc00000
  return result.map fun xs => xs.map fun x : F32 => x.1
private def expected : Option (List (List Word)) :=
  (product.eval factors).map fun ds => ds.map fun d => d.elements.map fun x : F32 => x.1
private def rounds : Metal.Device := ⟨fun o => F32.apply o.arith⟩
private def places := [false, true].flatMap fun a => [false, true].flatMap fun b => [false, true].map (plan a b)
#guard places.length == 8 && places.all fun p => computed rounds p == expected
#guard expected == some [[0x7f000001]]
-- A device with other products breaks the hypothesis `Rounds`, and a plan that uses them there
-- has another result.
private def wrong : Metal.Device := ⟨fun
  | .times, x, y => .word ((F32.apply .mul x y).1 - 1)
  | o, x, y => F32.apply o.arith x y⟩
#guard places.map (computed wrong · == expected) == [true, true, true, true, false, false, false, false]

/-- info: 'Scone.execution_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms execution_sound
/-- info: 'Scone.program_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms program_sound
