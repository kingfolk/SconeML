import Scone
open Scone

def main (args : List String) : IO UInt32 := do
  -- The source of the host executor, for bindings/ocaml/lib/host_stage.ml.
  if args == ["executor"] then
    IO.print Host.program
    return 0
  match judge args with
  | .accepted =>
    IO.println s!"{args.headD ""} accepted"
    return 0
  | .malformed =>
    IO.eprintln "malformed evidence"
    return 2
  | .inconsistent =>
    IO.eprintln (if args.head? == some "queue" then "inconsistent plan or queue trace" else
      "inconsistent source, graph, stages, launch geometry, data dependencies or emitted code")
    return 3
