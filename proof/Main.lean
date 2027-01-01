import Scone
open Scone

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
with the number and the words that a single check prints. `reply` says what is
kept for later requests. The end of the input ends the process. -/
def serve (input output : IO.FS.Stream) : IO UInt32 := do
  let mut plans : Plans := []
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
    let (text, kept) := reply plans args.reverse
    plans := kept
    output.putStrLn s!"{number} {text}"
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
    let (text, status) := response args
    if status = 0 then IO.println text else IO.eprintln text
    return status
