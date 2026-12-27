import Scone.Interleaving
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

private def node (arg : String) : Option Node := do
  match ← (arg.splitOn ":").mapM String.toNat? with
  | [0,0] => return .input
  | [1,k] => return .constant (← word k)
  | [2,a,b] => return .add a b
  | [4,a,b] => return .mul a b
  | [6,a] => return .sum a
  | _ => none

private def graph (arg : String) : Option Graph := do
  let n :: root :: nodes := arg.splitOn "," | none
  guard (nodes.length ≤ 6)
  return ⟨← n.toNat?, ← root.toNat?, ← nodes.mapM node⟩

private def parse (args : List String) : Option (Graph × Source × List Step × List String) := do
  let "scone2" :: raw :: n :: a :: b :: reduce :: rest := args | none
  guard (rest.length ≤ 128 && rest.length % 2 == 0)
  let s := Source.mk (← n.toNat?) (← word (← a.toNat?)) (← word (← b.toNat?))
    (← flag (← reduce.toNat?))
  let (stages, code) := rest.splitAt (rest.length / 2)
  return (← graph raw, s, ← stages.mapM step, code)

private def event (arg : String) : Option Event := do
  let kind :: fields := arg.splitOn ":" | none
  match kind, ← fields.mapM String.toNat? with
  | "w", [slot,n] => return .write slot n
  | "r", [slot,n,writer] => return .read slot n writer
  | "g", [ticket,src,dst,writer,gx,gy,gz,tx,ty,tz] =>
    return .submit ticket src dst writer ⟨gx,gy,gz,tx,ty,tz⟩
  | "c", [ticket] => return .complete ticket
  | "s", [] => return .seal
  | "d", [slot] => return .retire slot
  | _, _ => none

private def traceEvents (arg : String) : Option (List Event) := do
  let events := arg.splitOn ","
  guard (events.length ≤ 196)
  events.mapM event

def main (args : List String) : IO UInt32 := do
  let (trace, plan) := match args with
    | "queue" :: raw :: rest => (some raw, rest)
    | _ => (none, args)
  match parse plan with
  | some (g, s, ts, code) =>
    if let some raw := trace then
      let some events := traceEvents raw | do
        IO.eprintln "malformed queue evidence"
        return 2
      if validateRun g s ts code events then
        IO.println "queue accepted"
        return 0
      IO.eprintln "inconsistent plan or queue trace"
      return 3
    if validate g s ts code then
      IO.println "scone2 accepted"
      return 0
    IO.eprintln "inconsistent graph, operations, launch geometry, data dependencies or emitted code"
    return 3
  | none =>
    IO.eprintln "malformed scone2 evidence"
    return 2
