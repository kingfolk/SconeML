import Scone
open Scone

private def flag : Nat → Option Bool
  | 0 => some false
  | 1 => some true
  | _ => none

private def word (n : Nat) : Option Word :=
  if n < 2^32 then some (BitVec.ofNat 32 n) else none

-- Lists are empty for an empty text, which splitOn does not give.
private def fields (separator text : String) : List String :=
  if text.isEmpty then [] else text.splitOn separator

private def shape : String → Option Shape
  | "s" => some .scalar
  | n => n.toNat?.map .vector

private def node (arg : String) : Option Node := do
  match ← (arg.splitOn ":").mapM String.toNat? with
  | [0, i] => return .input i
  | [1, k] => return .constant (← word k)
  | [2, a, b] => return .binary .add a b
  | [3, a, b] => return .binary .sub a b
  | [4, a, b] => return .binary .mul a b
  | [6, a] => return .sum a
  | _ => none

private def graph (arg : String) : Option Graph := do
  let [inputs, root, nodes] := arg.splitOn ";" | none
  let nodes := fields "," nodes
  guard (nodes.length ≤ 256)
  return ⟨← (fields "," inputs).mapM shape, ← root.toNat?, ← nodes.mapM node⟩

private def pairsOf : List Nat → Option (List (Nat × Nat))
  | [] => some []
  | a :: b :: rest => (pairsOf rest).map ((a, b) :: ·)
  | [_] => none

private def step (arg : String) : Option Step := do
  let kind :: node :: gpu :: dst :: count :: limit :: groups :: srcs ←
    (arg.splitOn ":").mapM String.toNat? | none
  let kind ← match kind with
    | 0 => some Kind.map
    | 1 => some Kind.reduce
    | _ => none
  return ⟨kind, node, ← flag gpu, dst, count, limit, groups, ← pairsOf srcs⟩

-- A program is written with parentheses, as in (program (x y) (add (var x) (var y))).
private inductive Tree where
  | atom (s : String)
  | list (xs : List Tree)

private def tree (text : String) : Option Tree := do
  let tokens := ((text.replace "(" " ( ").replace ")" " ) ").splitOn " "
  let step (stack : List (List Tree)) (token : String) := match token, stack with
    | "(", _ => some ([] :: stack)
    | ")", top :: below :: rest => some ((.list top.reverse :: below) :: rest)
    | ")", _ => none
    | a, top :: rest => some ((.atom a :: top) :: rest)
    | _, [] => none
  match ← (tokens.filter (!·.isEmpty)).foldlM step [[]] with
  | [[t]] => some t
  | _ => none

private def name : Tree → Option String
  | .atom s => some s
  | .list _ => none

private partial def term : Tree → Option Term
  | .list [.atom "var", .atom x] => some (.var x)
  | .list [.atom "int", .atom n] => do
    let n ← n.toInt?
    guard (-2^31 ≤ n ∧ n < 2^31)
    return .int (BitVec.ofInt 32 n)
  | .list [.atom "add", a, b] => return .binary .add (← term a) (← term b)
  | .list [.atom "sub", a, b] => return .binary .sub (← term a) (← term b)
  | .list [.atom "mul", a, b] => return .binary .mul (← term a) (← term b)
  | .list [.atom "sum", a] => return .sum (← term a)
  | .list [.atom "let", .list bindings, body] => do
    let bindings ← bindings.mapM fun
      | .list [.atom x, a] => return (x, ← term a)
      | _ => none
    return .bind bindings (← term body)
  | .list [.atom "fun", .atom f, .list params, body, rest] =>
    return .define f (← params.mapM name) (← term body) (← term rest)
  | .list (.atom "call" :: .atom f :: args) => return .call f (← args.mapM term)
  | _ => none

-- Empty if the plan comes from a graph without a source.
private def program (arg : String) : Option (Option Program) := do
  if arg.isEmpty then return none
  let .list [.atom "program", .list params, body] ← tree arg | none
  return some ⟨← params.mapM name, ← term body⟩

-- For each stage its description, its instructions and its Metal source.
private def parse (args : List String) :
    Option (Option Program × Graph × Plan × List String × List String) := do
  let "scone5" :: source :: raw :: slot :: result :: rest := args | none
  let count := rest.length / 3
  guard (count ≤ 128 && rest.length % 3 == 0)
  let (steps, texts) := rest.splitAt count
  let (code, sources) := texts.splitAt count
  return (← program source, ← graph raw, ⟨← steps.mapM step, ← slot.toNat?, ← shape result⟩, code, sources)

private def event (arg : String) : Option Event := do
  let kind :: fields := arg.splitOn ":" | none
  match kind, ← fields.mapM String.toNat? with
  | "w", [slot, n] => return .write slot n
  | "r", [slot, n, writer] => return .read slot n writer
  | "g", ticket :: dst :: gx :: gy :: gz :: tx :: ty :: tz :: srcs =>
    return .submit ticket dst ⟨gx, gy, gz, tx, ty, tz⟩ (← pairsOf srcs)
  | "c", [ticket] => return .complete ticket
  | "s", [] => return .seal
  | "d", [slot] => return .retire slot
  | "m", [slot, start, bytes, busy] => return .block slot start bytes busy
  | _, _ => none

private def traceEvents (arg : String) : Option (List Event) := do
  let events := arg.splitOn ","
  guard (events.length ≤ 2048)
  events.mapM event

def main (args : List String) : IO UInt32 := do
  -- The source of the host executor, for bindings/ocaml/lib/host_stage.ml.
  if args == ["executor"] then
    IO.print Host.program
    return 0
  let (trace, plan) := match args with
    | "queue" :: raw :: rest => (some raw, rest)
    | _ => (none, args)
  match parse plan with
  | some (q, g, p, code, sources) =>
    if let some raw := trace then
      let some events := traceEvents raw | do
        IO.eprintln "malformed queue evidence"
        return 2
      if checkRun q g p code sources events then
        IO.println "queue accepted"
        return 0
      IO.eprintln "inconsistent plan or queue trace"
      return 3
    if check q g p code sources then
      IO.println "scone5 accepted"
      return 0
    IO.eprintln "inconsistent source, graph, stages, launch geometry, data dependencies or emitted code"
    return 3
  | none =>
    IO.eprintln "malformed scone5 evidence"
    return 2
