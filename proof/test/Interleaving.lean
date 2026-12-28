import Scone.Interleaving
open Scone

-- The padded grid can finish in reverse order, including the inactive
-- lanes of its second group. An omitted active lane leaves a stale word.
private def stage : Stage :=
  ⟨⟨.reduce, 1, true, 2, 65, 33, 2, [(1, 1)]⟩, .pair 65 1, [65]⟩
private def xs : List Word := List.replicate 65 1
private def runOrder (order : List Lane) :=
  stage.interleaved order (fun _ _ => 99) (fun _ => 77) [xs]

#guard runOrder stage.step.grid.lanes.reverse == List.replicate 32 2 ++ [1]
#guard runOrder stage.step.grid.lanes.tail == [77] ++ List.replicate 31 2 ++ [1]
#guard stores stage (backing stage [xs] (fun _ _ => 99)) stage.step.grid.lanes (fun _ => 77) 33 == 77

private def emptyPair : Stage :=
  ⟨⟨.reduce, 1, true, 2, 0, 1, 1, [(1, 1)]⟩, .pair 0 1, [0]⟩
#guard emptyPair.interleaved emptyPair.step.grid.lanes (fun _ _ => 99) (fun _ => 77) [[]] == [(0 : Word)]

-- The order assumption is inhabited independently of any concrete size.
example (ss : List Stage) : ∃ d : Schedule Word, d.Complete ss 1 := by
  suffices ∀ v, ∃ d : Schedule Word, d.Complete ss v from this 1
  induction ss with
  | nil => exact fun _ => ⟨⟨fun _ => [], fun _ _ _ => 0, fun _ _ => 0⟩, trivial⟩
  | cons s ss ih =>
    intro v
    obtain ⟨d, hd⟩ := ih (v+1)
    refine ⟨{ d with order := fun i => if i = v then s.step.grid.lanes.reverse else d.order i },
      by simp [List.reverse_perm], ?_⟩
    have : ∀ (ss : List Stage) (w : Nat), v < w → d.Complete ss w → Schedule.Complete
        { d with order := fun i => if i = v then s.step.grid.lanes.reverse else d.order i } ss w := by
      intro ss
      induction ss with
      | nil => intros; trivial
      | cons s ss ih =>
        intro w hw h
        exact ⟨by simpa [Nat.ne_of_gt hw] using h.1, ih (w+1) (by omega) h.2⟩
    exact this ss (v+1) (by omega) hd
