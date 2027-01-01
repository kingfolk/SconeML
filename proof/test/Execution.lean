import Scone
open Scone

-- y = x * 2 and then x + y, on the host.
private def double : Host.Tree := .binary .mul (.load 0 .thread) (.constant 2)
private def total : Host.Tree := .binary .add (.load 0 .thread) (.load 1 .thread)
private def stages : List Stage :=
  [⟨⟨.map, 0, false, 1, 3, 3, 0, 3, [(0, 0)]⟩, .binary .mul (.load 0 .thread) (.constant 2), [3], [.full], .full⟩,
   ⟨⟨.map, 0, false, 2, 3, 3, 0, 3, [(0, 0), (1, 1)]⟩, .binary .add (.load 0 .thread) (.load 1 .thread),
    [3, 3], [.full, .full], .full⟩]
private def held (version : Nat) : Held := ⟨.i32, .full, 3, none, if version = 1 then double else total⟩
private instance : Metal.Device := ⟨fun _ x _ => x, id, id, fun _ => false⟩  -- not used for i32
private def run (bs : List Block) (old : Word := 99) (success : Nat → Bool := fun _ => true)
    (results : List Nat := [2]) : Option (List (List Word)) :=
  process (t := .i32) ⟨[], results.map fun slot => (slot, [3])⟩ stages held (fun _ => []) (layout bs) success
    [tabulate [3] fun cs => 1 + BitVec.ofNat 32 (cs.getD 0 0)] (fun a => .word (a % 2 == 1) old)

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
    [tabulate [3] fun _ => (50 : Word)] (fun a => .word (a % 2 == 1) (BitVec.ofNat 32 (a/2)))).bind fun (m, out) =>
      (m.read (layout bs) .full 1 3).map (·, out)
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
  ⟨.f32, [[2, 2], [2, 2]], [3], [.input 0, .input 1, .binary (.matmul .full) 0 1, .unary .sum 2]⟩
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
      ⟨.f32, s.out, s.step.guard, s.step.terms.map Int.ofNat, Host.embed s.formula⟩).getD ⟨.f32, .full, 0, none, .constant 0⟩)
    (fun v => (stages[v-1]?.map fun s =>
      (List.range s.step.guard).flatMap (List.replicate (Metal.shader .f32 s).accesses)).getD [])
    (layout [⟨0, 0, 16, 0⟩, ⟨1, 16, 16, 0⟩, ⟨2, 32, 16, 0⟩, ⟨3, 48, 8, 0⟩, ⟨4, 56, 4, 0⟩]) (fun _ => true)
    factors fun _ => .half (.word 0x7fc00000)
  return result.map fun xs => xs.map fun x : F32 => x.1
private def expected : Option (List (List Word)) :=
  (product.eval factors).map fun ds => ds.map fun d => d.elements.map fun x : F32 => x.1
private def rounds : Metal.Device :=
  ⟨fun o => F32.apply o.arith, Arithmetic.half, id, fun x => Metal.beyond x.real⟩
private def places := [false, true].flatMap fun a => [false, true].flatMap fun b => [false, true].map (plan a b)
#guard places.length == 8 && places.all fun p => computed rounds p == expected
#guard expected == some [[0x7f000001]]
-- A device with other products breaks the hypothesis `Rounds`, and a plan that uses them there
-- has another result.
private def wrong : Metal.Device := { rounds with single := fun
  | .times, x, y => .word ((F32.apply .mul x y).1 - 1)
  | o, x, y => F32.apply o.arith x y }
#guard places.map (computed wrong · == expected) == [true, true, true, true, false, false, false, false]

-- matmul x w and sum (y * y), which do not need each other. Each of the four stages can be on the
-- host or on the device, and the product has four places among those of the sum.
private def branches : Graph :=
  ⟨.f32, [[2, 2], [2, 2], [3]], [3, 5], [.input 0, .input 1, .input 2, .binary (.matmul .full) 0 1,
    .binary (.each .mul) 2 2, .unary .sum 4]⟩
private def split (gpu : List Bool) (order : List Nat) (slots : List Nat := [3, 4, 5, 6])
    (results : List Nat := [0, 3]) : Plan :=
  let at_ (stage : Nat) := (slots.getD stage 0, order.idxOf stage + 1)
  let stage (k : Nat) : Step :=
    let g := gpu.getD k false
    let made (kind : Kind) (node count guard : Nat) (srcs : List (Nat × Nat)) : Step :=
      ⟨kind, node, g, slots.getD k 0, count, guard, 0, if g then 1 else guard, srcs⟩
    match k with
    | 0 => made .fold 3 2 4 [(0, 0), (1, 0)]
    | 1 => made .map 4 3 3 [(2, 0)]
    | 2 => made .reduce 5 3 2 [at_ 1]
    | _ => made .reduce 5 2 1 [at_ 2]
  ⟨order.map stage, results.map (slots.getD · 0) |>.zip [[2, 2], []]⟩
private def parted (p : Plan) : Option (List (List Word)) := do
  let stages ← compile branches p
  let result ← @process .f32 rounds p stages
    (fun v => (stages[v-1]?.map fun s =>
      ⟨.f32, s.out, s.step.guard, s.step.terms.map Int.ofNat, Host.embed s.formula⟩).getD ⟨.f32, .full, 0, none, .constant 0⟩)
    (fun v => (stages[v-1]?.map fun s =>
      (List.range s.step.guard).flatMap (List.replicate (Metal.shader .f32 s).accesses)).getD [])
    (layout [⟨0, 0, 16, 0⟩, ⟨1, 16, 16, 0⟩, ⟨2, 32, 12, 0⟩, ⟨3, 44, 16, 0⟩, ⟨4, 60, 12, 0⟩, ⟨5, 72, 8, 0⟩, ⟨6, 80, 4, 0⟩])
    (fun _ => true) (factors ++ [tabulate [3] fun cs => .word ([0x3f800001, 0x4b800000, 0xbeaaaaab].getD (cs.getD 0 0) 0)])
    fun _ => .half (.word 0x7fc00000)
  return result.map fun xs => xs.map fun x : F32 => x.1
private def separate : Option (List (List Word)) :=
  (branches.eval (factors ++ [tabulate [3] fun cs => .word ([0x3f800001, 0x4b800000, 0xbeaaaaab].getD (cs.getD 0 0) 0)])).map
    fun ds => ds.map fun d => d.elements.map fun x : F32 => x.1
private def sixteen := places.flatMap fun p => let on := p.steps.map Step.gpu; [false :: on, true :: on]
#guard sixteen.length == 16 && sixteen.all fun gpu => parted (split gpu [0, 1, 2, 3]) == separate
#guard [[0, 1, 2, 3], [1, 0, 2, 3], [1, 2, 0, 3], [1, 2, 3, 0]].all fun order => parted (split [true] order) == separate
#guard separate.isSome
private def allowed (p : Plan) : Bool := (compile branches p).isSome
-- A stage before the one that it reads, also if the version is that of the later stage.
#guard !allowed (split [true] [0, 2, 1, 3]) && !allowed (split [true] [0, 1, 3, 2]) && !allowed (split [true] [3, 0, 1, 2])
-- The last pass can write where y * y was, but not in the slot of the product, which is a result.
#guard allowed (split [true] [0, 1, 2, 3] (slots := [3, 4, 5, 4]))
#guard !allowed (split [true] [0, 1, 2, 3] (slots := [3, 4, 5, 3]))
#guard !allowed (split [true] [0, 1, 2, 3] (slots := [3, 3, 5, 6]))
-- If the product comes between them, it cannot have the slot that the next pass reads.
#guard !allowed (split [true] [1, 0, 2, 3] (slots := [4, 4, 5, 6]))
#guard allowed (split [true] [1, 2, 0, 3] (slots := [4, 4, 5, 6]))
-- The results change places, or one of them is not the whole sum.
#guard !allowed (split [true] [0, 1, 2, 3] (results := [3, 0])) && !allowed (split [true] [0, 1, 2, 3] (results := [0, 2]))

-- to_f32 (matmul (to_f16 x) (to_f16 w)). The sums are 2048 + x - 2048, where
-- the f16 number x is next to 1/3, and 65504 + 65504 - 65504. So the second partial sum must not
-- be rounded to f16.
private def narrow : Graph := ⟨.f32, [[2, 3], [3, 1]], [5], [.input 0, .input 1, .unary (.cast .half) 0, .unary (.cast .half) 1,
  .binary (.matmul .half) 2 3, .unary (.cast .full) 4]⟩
private def halves (a b c d : Bool) : Plan :=
  let on (gpu : Bool) (guard : Nat) := if gpu then 1 else guard
  ⟨[⟨.map, 2, a, 2, 6, 6, 0, on a 6, [(0, 0)]⟩, ⟨.map, 3, b, 3, 3, 3, 0, on b 3, [(1, 0)]⟩,
    ⟨.fold, 4, c, 4, 3, 2, 0, on c 2, [(2, 1), (3, 2)]⟩, ⟨.map, 5, d, 5, 2, 2, 0, on d 2, [(4, 3)]⟩], [(5, [2, 1])]⟩
private def exact : List (Datum narrow.element.Number) :=
  [([2, 3], [0x45000000, 0x3eaaaaab, 0xc5000000, 0x477fe000, 0x477fe000, 0xc77fe000]),
   ([3, 1], [0x3f800000, 0x3f800000, 0x3f800000])].map
    fun (s, xs) => tabulate s fun cs => .word (xs.getD (position s cs) 0)
private def halfRun (device : Metal.Device) (p : Plan) : Option (List (List Word)) := do
  let stages ← compile narrow p
  let result ← @process .f32 device p stages
    (fun v => (stages[v-1]?.map fun s =>
      ⟨.f32, s.out, s.step.guard, s.step.terms.map Int.ofNat, Host.embed s.formula⟩).getD ⟨.f32, .full, 0, none, .constant 0⟩)
    (fun v => (stages[v-1]?.map fun s =>
      (List.range s.step.guard).flatMap (List.replicate (Metal.shader .f32 s).accesses)).getD [])
    (layout [⟨0, 0, 24, 0⟩, ⟨1, 24, 12, 0⟩, ⟨2, 36, 12, 0⟩, ⟨3, 48, 8, 0⟩, ⟨4, 56, 4, 0⟩, ⟨5, 60, 8, 0⟩]) (fun _ => true)
    exact fun _ => .half (.word 0x7fc00000)
  return result.map fun xs => xs.map fun x : F32 => x.1
private def sums : Option (List (List Word)) :=
  (narrow.eval exact).map fun ds => ds.map fun d => d.elements.map fun x : F32 => x.1
#guard sums == some [[0x3eaaa000, 0x477fe000]]
private def each (f : Bool → List Plan) : List Plan := [false, true].flatMap f
#guard (each fun a => each fun b => each fun c => each fun d => [halves a b c d]).all (halfRun rounds · == sums)

-- a = to_f16 (x * y), b = to_f32 a + y, c = to_f16 b and to_f32 c * x: f16 and f32 numbers take
-- turns in two slots, and in each stage on the host or on the device.
private def mixed : Graph := ⟨.f32, [[3], [3]], [8], [.input 0, .input 1, .binary (.each .mul) 0 1, .unary (.cast .half) 2,
  .unary (.cast .full) 3, .binary (.each .add) 4 1, .unary (.cast .half) 5, .unary (.cast .full) 6, .binary (.each .mul) 7 0]⟩
private def turns (gpu : List Bool) : Plan :=
  let stage (k node dst : Nat) (srcs : List (Nat × Nat)) : Step :=
    let g := gpu.getD k false
    ⟨.map, node, g, dst, 3, 3, 0, if g then 1 else 3, srcs⟩
  ⟨[stage 0 3 2 [(0, 0), (1, 0)], stage 1 5 3 [(2, 1), (1, 0)], stage 2 6 2 [(3, 2)], stage 3 8 3 [(2, 3), (0, 0)]], [(3, [3])]⟩
private def thirds : List (Datum mixed.element.Number) :=
  [[0x45001000, 0x3dcccccd, 0xc77ff000], [0x3f800000, 0x40400000, 0x3f800000]].map fun xs => tabulate [3] fun cs => .word (xs.getD (cs.getD 0 0) 0)
private def mixedRun (device : Metal.Device) (p : Plan) (bs : List Block) : Option (List (List Word)) := do
  let stages ← compile mixed p
  let result ← @process .f32 device p stages
    (fun v => (stages[v-1]?.map fun s =>
      ⟨.f32, s.out, s.step.guard, none, Host.embed s.formula⟩).getD ⟨.f32, .full, 0, none, .constant 0⟩)
    (fun v => (stages[v-1]?.map fun s =>
      (List.range s.step.guard).flatMap (List.replicate (Metal.shader .f32 s).accesses)).getD []) (layout bs) (fun _ => true)
    thirds fun _ => .half (.word 0x7fc00000)
  return result.map fun xs => xs.map fun x : F32 => x.1
private def room : List Block := [⟨0, 0, 12, 0⟩, ⟨1, 12, 12, 0⟩, ⟨2, 24, 6, 0⟩, ⟨3, 32, 12, 0⟩]
private def expected_ : Option (List (List Word)) :=
  (mixed.eval thirds).map fun ds => ds.map fun d => d.elements.map fun x : F32 => x.1
#guard expected_ == some [[0x4a801000, 0x3ea90000, 0x7f800000]]
private def devices := [[], [true], [false, true], [true, true, true, true], [false, false, true, true]]
#guard devices.all fun gpu => mixedRun rounds (turns gpu) room == expected_
-- A device whose conversion gives the next number above.
#guard mixedRun { rounds with narrow := fun x => .word ((Arithmetic.half x).1 + 0x2000) } (turns [true]) room != expected_
-- The f16 numbers need 6 bytes, and the slots of f32 numbers 12. Blocks that overlap by one f16
-- number change what a later stage reads, or leave half of a number.
#guard mixedRun rounds (turns []) (room.set 2 ⟨2, 24, 4, 0⟩) == none
#guard mixedRun rounds (turns []) (room.set 3 ⟨3, 32, 10, 0⟩) == none
#guard mixedRun rounds (turns []) (room.set 2 ⟨2, 22, 6, 0⟩) == none
#guard mixedRun rounds (turns []) (room.set 3 ⟨3, 28, 12, 0⟩) == expected_  -- a and b are not needed together
#guard !decide (Placed mixed ((compile mixed (turns [])).getD []) (room.set 3 ⟨3, 28, 12, 0⟩))
#guard decide (Placed mixed ((compile mixed (turns [])).getD []) room)
#guard (compile mixed (turns [])).map (·.map fun s => (s.types, s.out)) == some [([.full, .full], .half), ([.half, .full], .full),
  ([.full], .half), ([.half, .full], .full)]

/-- info: 'Scone.execution_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms execution_sound
/-- info: 'Scone.program_sound' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms program_sound
