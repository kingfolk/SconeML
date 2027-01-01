import Scone
open Scone Scone.Metal

/-! ## Races -/

-- Nothing waits.
private def always : Rule := fun _ _ _ _ => true
private def numbers (m : Flat Nat) : List Nat := [0, 1, 2].map m
-- The threads of one stage.
private def run (threads : List (Thread Nat)) (turns : List Nat) : Option (List Nat) := do
  let s ← Shared.run always ⟨fun a => 10*a, [⟨threads.length, fun i => threads.getD i .done⟩]⟩ (turns.map (0, ·))
  if s.ended 0 then some (numbers s.memory) else none

-- mem[to] = mem[from] + 1
private def copy (a b : Nat) : Thread Nat := .load a fun x => .store b (x+1) .done

-- Two threads that only read the same address have one result for all orders.
#guard [[0, 0, 1, 1], [0, 1, 0, 1], [0, 1, 1, 0], [1, 0, 0, 1], [1, 0, 1, 0], [1, 1, 0, 0]].all
  (run [copy 0 1, copy 0 2] · == some [0, 1, 1])
-- A thread that has not ended, more turns than accesses, and turns of no thread.
#guard run [copy 0 1, copy 0 2] [0, 1, 1] == none
#guard run [copy 0 1, copy 0 2] [0, 7, 0, 0, 1, 1, 1] == some [0, 1, 1]
-- One thread can use what it has stored itself.
#guard run [.store 0 7 (copy 0 1)] [0, 0, 0] == some [7, 8, 20]

-- A thread that reads what the other one stores, and two stores to one address, also of
-- the same number. There are turns that do not show the first race.
#guard run [copy 0 1, copy 1 2] [0, 1, 0, 1] == none
#guard run [copy 0 1, copy 1 2] [1, 1, 0, 0] == some [0, 1, 11]
#guard run [copy 0 1, copy 0 1] [0, 1, 0, 1] == none
#guard run [.store 0 1 .done, .store 0 1 .done] [0, 1] == none
#guard run [.undefined] [0] == none

-- So the theorem has to exclude the first case with its hypothesis about addresses.
example : ¬ Area.Apart ⟨fun i a => a = i, fun i a => a = i+1⟩ 2 := by
  intro apart
  exact (apart 0 1 1 (by decide) (by decide) (by decide) rfl).1 rfl

/-! ## Stages that overlap -/

-- The memories that some order of all accesses leads to, and `none` if one of them has no
-- meaning or cannot go on.
private def outcomes (rule : Rule) (stages : List (List (Thread Nat))) : List (Option (List Nat)) :=
  let places := stages.zipIdx.flatMap fun (ts, k) => (List.range ts.length).map (k, ·)
  let start : Shared Nat := ⟨fun a => 10*a, stages.map fun ts => ⟨ts.length, fun i => ts.getD i .done⟩⟩
  let rec go : Nat → Shared Nat → List (Option (List Nat))
    | 0, s => [if s.stages.all Work.ended then some (numbers s.memory) else none]
    | n+1, s =>
      if s.stages.all Work.ended then [some (numbers s.memory)] else
      let ready := places.filter fun x => (s.thread x).any fun t => t.access.isSome && s.free rule x.1 t
      if ready.isEmpty then [none] else
        (ready.flatMap fun x => match s.step rule x with | some s => go n s | none => [none]).eraseDups
  go 12 start

-- Stage k waits for the stages in `before`.
private def waits (before : Nat → List Nat) : Rule := fun ended k _ _ => (before k).all ended

-- Two stages that read one address and store to others need not wait.
#guard outcomes always [[copy 0 1], [copy 0 2]] == [some [0, 1, 1]]
-- One that reads the result of the other has to, and then there is one result.
#guard outcomes always [[copy 0 1], [copy 1 2]] == [none, some [0, 1, 11]]
#guard outcomes (waits fun k => List.range k) [[copy 0 1], [copy 1 2]] == [some [0, 1, 2]]
-- A store to what an earlier stage reads, and to what it stores.
#guard outcomes always [[copy 0 1], [copy 2 0]] == [some [21, 1, 20], none]
#guard outcomes (waits fun k => List.range k) [[copy 0 1], [copy 2 0]] == [some [21, 1, 20]]
#guard outcomes (waits fun k => List.range k) [[copy 0 1], [copy 2 1]] == [some [0, 21, 20]]
-- Only the last of these three stages waits, and only for the first one. The second has two threads.
#guard outcomes (waits fun k => if k = 2 then [0] else []) [[copy 0 1], [.store 2 5 .done, copy 0 3], [copy 1 1]] ==
  [some [0, 2, 5]]
#guard (outcomes always [[copy 0 1], [.store 2 5 .done, copy 0 3], [copy 1 1]]).contains none
-- An access can wait although another one of the same thread did not have to: a stage can read
-- while the one before it reads too, and then waits to store there.
private def stores : Rule := fun ended k store _ => !store || (List.range k).all ended
#guard outcomes stores [[copy 0 1], [.load 0 fun x => .store 0 (x+7) .done]] == [some [7, 1, 20]]
#guard (outcomes always [[copy 0 1], [.load 0 fun x => .store 0 (x+7) .done]]).contains none
-- A rule that lets a stage wait for a later one is no such rule, and the run cannot end.
#guard outcomes (waits fun k => if k = 0 then [1] else [0]) [[copy 0 1], [copy 0 2]] == [none]

-- So the theorem needs a rule that keeps the stages apart.
example : ¬ always.Guards [⟨fun _ a => a = 0, fun _ a => a = 1⟩, ⟨fun _ a => a = 1, fun _ a => a = 2⟩] := by
  intro guards
  exact (guards (fun _ => false) 1 false 1 rfl ⟨_, _⟩ 0 rfl rfl 0 (by decide) rfl ⟨_, _⟩ rfl 0).1 rfl

/-! ## Stages -/

-- `Shared.run`, with all threads in a table after each turn. So the interpreter does not go
-- through all earlier turns to find a thread.
private def quick (w : Work α) (turns : List Nat) (m : Flat α) : Option (Flat α) := do
  let last ← turns.foldlM (fun (s : Shared α) i => do
    let s ← s.step always (0, i)
    return { s with stages := s.stages.map fun w =>
      let all := ((List.range w.count).map w.thread).toArray
      { w with thread := fun j => all.getD j .undefined } }) ⟨m, [w]⟩
  if last.ended 0 then some last.memory else none

-- 65 numbers in pairs, for two groups of 32 threads. The output follows the source.
private def stage : Stage :=
  ⟨⟨.reduce, 1, true, 2, 65, 33, 0, 2, [(1, 1)]⟩, .pair 65 1, [65], [.full], .full⟩
private instance : Device := ⟨fun _ x _ => x, id, id, fun _ => false⟩  -- not used for i32
-- Each number has two addresses, one for each half of it.
private def pairs (output : Range) (turns : List Nat) : Option (List Word) :=
  (quick ((shader .i32 stage).work (t := .i32) (fun _ => ⟨0, 130⟩) output stage.step.grid) turns
    fun a => .word (a % 2 == 1) (if a < 130 then 1 else 77 : Word)).bind fun m =>
      (List.range 34).mapM fun i => m.element .full (130 + 2*i)
private def result : List Word := List.replicate 32 2 ++ [1, 77]

private def ids := List.range 64
#guard (shader .i32 stage).accesses == 6
-- One thread after another, from both ends, and all threads at the same time.
#guard pairs ⟨130, 66⟩ (ids.flatMap fun i => List.replicate 6 i) == some result
#guard pairs ⟨130, 66⟩ (ids.reverse.flatMap fun i => List.replicate 6 i) == some result
#guard pairs ⟨130, 66⟩ (ids ++ ids.reverse ++ ids ++ ids ++ ids.reverse ++ ids) == some result
-- Without the last access of one thread, with a short output, and with an output in the
-- source, where the thread 0 stores what others still have to load.
#guard pairs ⟨130, 66⟩ (ids ++ ids ++ ids ++ ids ++ ids ++ ids.tail) == none
#guard pairs ⟨130, 65⟩ (ids ++ ids ++ ids ++ ids ++ ids ++ ids) == none
#guard pairs ⟨2, 66⟩ (ids ++ ids ++ ids ++ ids ++ ids ++ ids) == none

-- There are turns that satisfy the hypothesis about the host and the device, for all plans.
example (ss : List Stage) : ∃ turns, Fair ss turns := by
  have bound : ∃ b, ∀ s ∈ ss, s.threads < b := by
    induction ss with
    | nil => exact ⟨0, by simp⟩
    | cons s ss ih =>
      obtain ⟨b, h⟩ := ih
      refine ⟨max (s.threads + 1) b, fun x hx => ?_⟩
      rcases List.mem_cons.mp hx with rfl | hx
      · omega
      · have := h x hx; omega
  obtain ⟨b, h⟩ := bound
  -- Round after round, each with b turns for every stage.
  refine ⟨fun m => (m % (ss.length * b) / b, m % b), fun k s hs i hi n => ?_⟩
  have inside := (List.getElem?_eq_some_iff.mp hs).1
  have below := h s (List.mem_of_getElem? hs)
  have some_ : 0 < b := by omega
  have small : k * b + i < ss.length * b := by
    have := Nat.mul_le_mul_right b (Nat.succ_le_of_lt inside)
    rw [Nat.succ_mul] at this
    omega
  refine ⟨n * (ss.length * b) + (k * b + i), ?_, ?_⟩
  · have := Nat.le_mul_of_pos_right n (Nat.mul_pos (Nat.zero_lt_of_lt inside) some_)
    omega
  · have first : (n * (ss.length * b) + (k * b + i)) % (ss.length * b) = k * b + i := by
      rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt small]
    have second : (n * (ss.length * b) + (k * b + i)) % b = i := by
      rw [← Nat.mul_assoc, ← Nat.add_assoc, ← Nat.add_mul, Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt (by omega)]
    simp only [first, second]
    rw [Nat.mul_comm, Nat.mul_add_div some_, Nat.div_eq_of_lt (by omega), Nat.add_zero]

/-- info: 'Scone.race_free' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms race_free
/-- info: 'Scone.run_ends' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms run_ends
