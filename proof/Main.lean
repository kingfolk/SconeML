import Scone
open Scone

-- The mode of the evidence and the verdict about it, the value of a graph, the graph of a
-- program, or the numbers after a conversion.
def answer (args : List String) : String × UInt32 :=
  if args.head? = some "value" then
    match valueText args.tail with
    | some text => (s!"value {text}", 0)
    | none => ("no value", 3)
  else if args.head? = some "graph" then
    match graphText args.tail with
    | some text => (s!"graph {text}", 0)
    | none => ("no graph", 3)
  else if args.head? = some "cast" then
    match castText args.tail with
    | some text => (s!"cast {text}", 0)
    | none => ("no cast", 3)
  else match judge args with
  | .accepted => (s!"{args.headD ""} accepted", 0)
  | .malformed => ("malformed evidence", 2)
  | .inconsistent =>
    (if args.head? == some "queue" || args.head? == some "steps" then "inconsistent plan or queue trace" else
      "inconsistent source, graph, stages, launch geometry, data dependencies or emitted code", 3)

def readExactly (input : IO.FS.Stream) (count : Nat) : IO ByteArray := do
  let mut bytes := ByteArray.emptyWithCapacity count
  while bytes.size < count do
    let more ← input.read (count - bytes.size).toUSize
    if more.isEmpty then throw (IO.userError "a request ended early")
    bytes := bytes ++ more
  return bytes

/- One request after the other, for a binding that checks each run. Starting a
process takes longer than most checks. A request is a line with its number and
the sizes of the arguments in bytes, and then the arguments. The answer is a line
with the number and the words that a single check prints. The end of the input
ends the process. -/
def serve (input output : IO.FS.Stream) : IO UInt32 := do
  repeat do
    let line ← input.getLine
    if line.isEmpty then break
    let some (number :: sizes) := (line.trimRight.splitOn " ").mapM String.toNat?
      | throw (IO.userError "a request without sizes")
    let mut args := []
    for size in sizes do
      let some arg := String.fromUTF8? (← readExactly input size)
        | throw (IO.userError "an argument is not UTF-8")
      args := arg :: args
    output.putStrLn s!"{number} {(answer args.reverse).1}"
    output.flush
  return 0

def main (args : List String) : IO UInt32 := do
  match args with
  -- The source of the host executor, for bindings/ocaml/lib/host_stage.ml.
  | ["executor"] =>
    IO.print Host.program
    return 0
  | ["serve"] => serve (← IO.getStdin) (← IO.getStdout)
  | _ =>
    let (text, status) := answer args
    if status = 0 then IO.println text else IO.eprintln text
    return status
