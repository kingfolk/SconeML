import Scone
open Scone Scone.Metal

/-! ## Races -/

private def run (threads : List (Thread Nat)) (turns : List Nat) : Option (List Nat) :=
  (Threads.run ⟨fun a => 10*a, threads.length, fun i => threads.getD i .done⟩ turns).map
    (List.map · [0, 1, 2])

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
example : ¬ Scone.Apart 2 (fun i a => a = i) (fun i a => a = i+1) := by
  intro apart
  exact (apart 0 1 1 (by decide) (by decide) (by decide) rfl).1 rfl

/-! ## Stages -/

-- `Threads.run`, with all threads in a table after each turn. So the interpreter does not go
-- through all earlier turns to find a thread.
private def quick (s : Threads α) (turns : List Nat) : Option (Flat α) := do
  let last ← turns.foldlM (fun s i => do
    let s ← s.step i
    let all := ((List.range s.count).map s.thread).toArray
    return { s with thread := fun j => all.getD j .undefined }) s
  Threads.run last []

-- 65 numbers in pairs, for two groups of 32 threads. The output follows the source.
private def stage : Stage :=
  ⟨⟨.reduce, 1, true, 2, 65, 33, 0, 2, [(1, 1)]⟩, .pair 65 1, [65], [.full], .full⟩
private instance : Device := ⟨fun _ x _ => x, id, id, fun _ => false⟩  -- not used for i32
-- Each number has two addresses, one for each half of it.
private def pairs (output : Range) (turns : List Nat) : Option (List Word) :=
  (quick ⟨fun a => .word (a % 2 == 1) (if a < 130 then 1 else 77 : Word), 64,
    (shader .i32 stage).thread (t := .i32) (fun _ => ⟨0, 130⟩) output 1⟩ turns).bind fun m =>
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

-- There are turns that satisfy the hypothesis about the device, for all plans.
example (t : Element) (ss : List Stage) : ∃ turns, Complete t turns ss 1 := by
  suffices ∀ v, ∃ turns, Complete t turns ss v from this 1
  have later : ∀ (ss : List Stage) (turns turns' : Nat → List Nat) (v : Nat),
      (∀ w, v ≤ w → turns w = turns' w) → Complete t turns ss v → Complete t turns' ss v := by
    intro ss
    induction ss with
    | nil => intros; trivial
    | cons s ss ih =>
      intro turns turns' v same h
      exact ⟨by rw [← same v (Nat.le_refl v)]; exact h.1,
        ih turns turns' (v+1) (fun w hw => same w (by omega)) h.2⟩
  induction ss with
  | nil => exact fun _ => ⟨fun _ => [], trivial⟩
  | cons s ss ih =>
    intro v
    obtain ⟨turns, h⟩ := ih (v+1)
    let all := (List.range (s.step.grid.gx * s.step.grid.tx)).flatMap
      (List.replicate (shader t s).accesses)
    refine ⟨fun w => if w = v then all else turns w, fun _ id inside => ?_,
      later ss turns _ (v+1) (fun w hw => by rw [if_neg (by omega)]) h⟩
    obtain ⟨before, after, eq⟩ := List.append_of_mem (List.mem_range.mpr inside)
    simp only [if_true, all, eq, List.flatMap_append, List.flatMap_cons, List.count_append,
      List.count_replicate_self]
    omega

/-- info: 'Scone.race_free' depends on axioms: [propext, Quot.sound] -/
#guard_msgs in #print axioms race_free
