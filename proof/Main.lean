import Scone
open Scone

private def flag : Nat → Option Bool
  | 0 => some false
  | 1 => some true
  | _ => none

private def word (n : Nat) : Option Word :=
  if n < 2^32 then some (BitVec.ofNat 32 n) else none

private def step (arg : String) : Option Step := do
  let [op,a,b,gpu,src,dst,ver,wait,transfer,n,limit,offset,groups] ←
    (arg.splitOn ":").mapM String.toNat? | none
  let op ← match op, a, b with
    | 0, a, 0 => pure (Op.mul (← word a))
    | 1, 0, b => pure (Op.add (← word b))
    | 2, a, b => pure (Op.affine (← word a) (← word b))
    | 3, 0, 0 => pure Op.pair
    | _, _, _ => none
  return ⟨op, ← flag gpu, src, dst, ver, wait, ← flag transfer, n, limit, offset, groups⟩

private def parse (args : List String) : Option (Source × List Step) := do
  let "scone1" :: n :: a :: b :: reduce :: stages := args | none
  guard (stages.length ≤ 64)
  let s := Source.mk (← n.toNat?) (← word (← a.toNat?)) (← word (← b.toNat?))
    (← flag (← reduce.toNat?))
  return (s, ← stages.mapM step)

def main (args : List String) : IO UInt32 := do
  match parse args with
  | some (s, ts) =>
    if check s ts then
      IO.println "scone1 accepted"
      return 0
    IO.eprintln "inconsistent operations, launch geometry or data dependencies"
    return 3
  | none =>
    IO.eprintln "malformed scone1 plan"
    return 2
