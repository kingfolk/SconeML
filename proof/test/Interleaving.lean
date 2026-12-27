import Scone.Interleaving
open Scone

-- The padded grid can finish in reverse order, including the inactive
-- lanes of its second group. An omitted active lane leaves a stale word.
private def step : Step := ⟨.pair, true, 1, 2, 1, 1, false, 65, 33, 0, 2⟩
private def xs : Vec := List.replicate 65 1
private def runOrder (order : List Lane) :=
  interleavedGrid step order (fun _ => 99) (fun _ => 77) xs

#guard runOrder step.grid.lanes.reverse == List.replicate 32 2 ++ [1]
#guard runOrder step.grid.lanes.tail == [77] ++ List.replicate 31 2 ++ [1]
#guard stores step (backing step xs (fun _ => 99)) step.grid.lanes (fun _ => 77) 33 == 77

private def emptyPair := { step with count := 0, guard := 1, groups := 1 }
#guard interleavedGrid emptyPair emptyPair.grid.lanes (fun _ => 99) (fun _ => 77) [] == [0]

-- The order assumption is inhabited independently of any concrete size.
example (ts : List Step) : Complete (fun t => t.grid.lanes.reverse) ts :=
  fun _ _ => List.reverse_perm _
