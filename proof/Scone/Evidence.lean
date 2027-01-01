import Scone.Sequence
import Scone.Text
import Scone.Rounding

/- The verdict of the checker. It reads the arguments and accepts them only if
they are the text of what it read, so a mistake in a reader can reject evidence
but not change what the evidence says. -/
namespace Scone

/-! ## Readers -/

-- Lists are empty for an empty text, which splitOn does not give.
private def fields (separator text : String) : List String :=
  if text.isEmpty then [] else text.splitOn separator

private def readShape : String → Option Shape
  | "s" => some []
  | s => do
    let extents := s.splitOn "x"
    guard (extents.length ≤ 8)
    extents.mapM String.toNat?

private def readNode (arg : String) : Option Node := do
  match ← (arg.splitOn ":").mapM String.toNat? with
  | [0, i] => return .input i
  | [1, k] => if k < 2^32 then return .constant (BitVec.ofNat 32 k) else none
  | [2, a, b] => return .binary (.each .add) a b
  | [3, a, b] => return .binary (.each .sub) a b
  | [4, a, b] => return .binary (.each .mul) a b
  | [5, a, b] => return .binary (.matmul .full) a b
  | [5, a, b, 2] => return .binary (.matmul .half) a b
  | [8, a, b] => return .binary (.each .minimum) a b
  | [9, a, b] => return .binary (.each .maximum) a b
  | [6, a] => return .unary .sum a
  | [6, a, axis] => return .unary (.sumAxis axis) a
  | 13 :: a :: axes => return .unary (.transpose axes) a
  | 14 :: a :: shape => return .unary (.reshape shape) a
  | 25 :: a :: shape => return .unary (.broadcast shape) a
  | [27, a, 1] => return .unary (.cast .full) a
  | [27, a, 2] => return .unary (.cast .half) a
  | _ => none

private def readElement : String → Option Element
  | "i32" => some .i32
  | "f32" => some .f32
  | _ => none

private def readGraph (arg : String) : Option Graph := do
  let [element, inputs, roots, nodes] := arg.splitOn ";" | none
  let nodes := fields "," nodes
  guard (nodes.length ≤ 256)
  return ⟨← readElement element, ← (fields "," inputs).mapM readShape, ← (fields "," roots).mapM String.toNat?,
    ← nodes.mapM readNode⟩

private def readPairs : List Nat → Option (List (Nat × Nat))
  | [] => some []
  | a :: b :: rest => (readPairs rest).map ((a, b) :: ·)
  | [_] => none

private def readStep (arg : String) : Option Step := do
  let kind :: node :: gpu :: dst :: count :: limit :: columns :: groups :: srcs ←
    (arg.splitOn ":").mapM String.toNat? | none
  let kind ← match kind with
    | 0 => some Kind.map
    | 1 => some Kind.reduce
    | 2 => some Kind.fold
    | 3 => some Kind.arrange
    | _ => none
  return ⟨kind, node, gpu == 1, dst, count, limit, columns, groups, ← readPairs srcs⟩

private def readSexp (text : String) : Option Sexp := do
  let tokens := ((text.replace "(" " ( ").replace ")" " ) ").splitOn " "
  let step (stack : List (List Sexp)) (token : String) := match token, stack with
    | "(", _ => some ([] :: stack)
    | ")", top :: below :: rest => some ((.list top.reverse :: below) :: rest)
    | ")", _ => none
    | a, top :: rest => some ((.atom a :: top) :: rest)
    | _, [] => none
  match ← (tokens.filter (!·.isEmpty)).foldlM step [[]] with
  | [[t]] => some t
  | _ => none

private def readName : Sexp → Option String
  | .atom s => some s
  | .list _ => none

private def readHex (s : String) : Option Word := do
  let digit (c : Char) : Option Nat :=
    if c.isDigit then some (c.toNat - '0'.toNat)
    else if 'a' ≤ c ∧ c ≤ 'f' then some (c.toNat - 'a'.toNat + 10) else none
  guard (s.length = 8)
  return BitVec.ofNat 32 (← s.toList.foldlM (fun n c => return 16*n + (← digit c)) 0)

private def readIntegers (xs : List Sexp) : Option (List Int) :=
  xs.mapM fun x => do (← readName x).toInt?

private def readTerm : Nat → Sexp → Option Term
  | 0, _ => none
  | n+1, t => match t with
    | .list [.atom "var", .atom x] => some (.var x)
    | .list [.atom "int", .atom k] => do return .number .i32 (BitVec.ofInt 32 (← k.toInt?))
    | .list [.atom "f32", .atom k] => do return .number .f32 (← readHex k)
    | .list [.atom "add", a, b] => return .binary (.each .add) (← readTerm n a) (← readTerm n b)
    | .list [.atom "sub", a, b] => return .binary (.each .sub) (← readTerm n a) (← readTerm n b)
    | .list [.atom "mul", a, b] => return .binary (.each .mul) (← readTerm n a) (← readTerm n b)
    | .list [.atom "minimum", a, b] =>
      return .binary (.each .minimum) (← readTerm n a) (← readTerm n b)
    | .list [.atom "maximum", a, b] =>
      return .binary (.each .maximum) (← readTerm n a) (← readTerm n b)
    | .list [.atom "matmul", a, b] => return .binary .matmul (← readTerm n a) (← readTerm n b)
    | .list [.atom "sum", a] => return .unary (.sum none false) (← readTerm n a)
    | .list [.atom "sum", .atom "keep", a] => return .unary (.sum none true) (← readTerm n a)
    | .list [.atom "sum", .list [.atom axis], a] =>
      return .unary (.sum (← axis.toInt?) false) (← readTerm n a)
    | .list [.atom "sum", .list [.atom axis], .atom "keep", a] =>
      return .unary (.sum (← axis.toInt?) true) (← readTerm n a)
    | .list [.atom "transpose", a] => return .unary (.transpose none) (← readTerm n a)
    | .list [.atom "transpose", .list axes, a] =>
      return .unary (.transpose (some (← readIntegers axes))) (← readTerm n a)
    | .list [.atom "reshape", .list shape, a] =>
      return .unary (.reshape (← readIntegers shape)) (← readTerm n a)
    | .list [.atom "broadcast", .list shape, a] =>
      return .unary (.broadcast (← readIntegers shape)) (← readTerm n a)
    | .list [.atom "cast", .atom "f32", a] => return .unary (.cast .full) (← readTerm n a)
    | .list [.atom "cast", .atom "f16", a] => return .unary (.cast .half) (← readTerm n a)
    | .list [.atom "let", .list bindings, body] => do
      let bindings ← bindings.mapM fun
        | .list [.atom x, a] => return (x, ← readTerm n a)
        | _ => none
      return .bind bindings (← readTerm n body)
    | .list [.atom "fun", .atom f, .list params, body, rest] =>
      return .define f (← params.mapM readName) (← readTerm n body) (← readTerm n rest)
    | .list (.atom "call" :: .atom f :: args) => return .call f (← args.mapM (readTerm n))
    | .list (.atom "grad" :: loss :: xs) => return .grad (← readTerm n loss) (← xs.mapM readName)
    | .list (.atom "tuple" :: ts) => return .tuple (← ts.mapM (readTerm n))
    | .list [.atom "split", .list ys, a, body] =>
      return .split (← ys.mapM readName) (← readTerm n a) (← readTerm n body)
    | _ => none

private def readProgram (arg : String) : Option (Option Program) := do
  if arg.isEmpty then return none
  let .list [.atom "program", .list params, body] ← readSexp arg | none
  return some ⟨← params.mapM readName, ← readTerm depth body⟩

def readEvidence (args : List String) : Option Evidence := do
  let _ :: source :: graph :: slots :: shapes :: rest := args | none
  let count := rest.length / 3
  guard (count ≤ 128)
  let (steps, texts) := rest.splitAt count
  let (code, sources) := texts.splitAt count
  let slots ← (fields "," slots).mapM String.toNat?
  let shapes ← (fields "," shapes).mapM readShape
  return ⟨← readProgram source, ← readGraph graph, ⟨← steps.mapM readStep, slots.zip shapes⟩, code, sources⟩

private def readEvent (arg : String) : Option Event := do
  let kind :: fields := arg.splitOn ":" | none
  match kind, ← fields.mapM String.toNat? with
  | "w", [slot, n] => return .write slot n
  | "r", [slot, n, writer] => return .read slot n writer
  | "g", ticket :: dst :: gx :: gy :: gz :: tx :: ty :: tz :: srcs =>
    return .submit ticket dst ⟨gx, gy, gz, tx, ty, tz⟩ (← readPairs srcs)
  | "c", [ticket] => return .complete ticket
  | "s", [] => return .seal
  | "d", [slot] => return .retire slot
  | "m", [slot, start, bytes, busy] => return .block slot start bytes busy
  | "t", [slot, number] => return .take slot number
  | "k", [slot, number] => return .keep slot number
  | _, _ => none

def readTrace (arg : String) : Option (List Event) := do
  let events := arg.splitOn ","
  guard (events.length ≤ 2048)
  events.mapM readEvent

-- Which results are inputs of the next run, and the numbers of the state before the first one.
def readFeed (inputs results before : String) : Option (Feed × List Nat) := do
  let numbers (text : String) := (fields "," text).mapM String.toNat?
  return ((← numbers inputs).zip (← numbers results), ← numbers before)

def readSequence (args : List String) : Option (Feed × List Nat × List (List Event) × Evidence) := do
  let _ :: inputs :: results :: before :: count :: rest := args | none
  let (traces, rest) := rest.splitAt (← count.toNat?)
  let (feed, before) ← readFeed inputs results before
  return (feed, before, ← traces.mapM readTrace, ← readEvidence rest)

/-! ## Graphs

The graph of a program by the definition in Forward.lean. The binding builds one too, and
its tests compare both, node by node. -/

def graphText (args : List String) : Option String := do
  let [source, signature] := args | none
  let p ← (← readProgram source)
  guard (p.plain ∧ p.text = source)
  let [element, inputs] := signature.splitOn ";" | none
  let g ← p.graph depth (← readElement element) (← (fields "," inputs).mapM readShape)
  return g.text

/-! ## Values

Graph.eval for a graph in which the types fit together, and for inputs that are given as bits. It is the definition that the theorems
are about, so other programs can compare their results with it. -/

-- Eight digits for each element, or four of an f16 number.
private def readWords (text : String) (width : Nat := 8) : Option (List Word) :=
  let rec split : Nat → List Char → Option (List Word)
    | _, [] => some []
    | 0, _ => none
    | n+1, cs => do
      return (← readHex ⟨List.replicate (8-width) '0' ++ cs.take width⟩) :: (← split n (cs.drop width))
  split text.length text.toList

private def bits : {t : Element} → t.Number → Word
  | .i32, x => x
  | .f32, x => x.1

private def readDatum (t : Element) (s : Shape) (text : String) : Option (Datum (t.Number)) := do
  let xs ← readWords text
  if sized : (xs.map Arithmetic.word).length = size s then some ⟨s, xs.map Arithmetic.word, sized⟩ else none

def valueText (args : List String) : Option String := do
  let graph :: inputs := args | none
  let g ← readGraph graph
  guard (g.text = graph ∧ g.ordered ∧ g.precisions.all Option.isSome ∧ inputs.length = g.inputs.length)
  let inputs ← (g.inputs.zip inputs).mapM fun (s, text) => readDatum g.element s text
  return ",".intercalate ((← g.eval inputs).map fun d => "".intercalate (d.elements.map fun x => hex (bits x)))

-- The same for a conversion of each number: to f32, which takes f16 numbers, or to f16.
def castText (args : List String) : Option String := do
  let [element, text] := args | none
  match element with
  | "f32" => return "".intercalate ((← readWords text 4).map fun x => hex (F32.ofF16 (x.setWidth 16)).1)
  | "f16" => return "".intercalate ((← readWords text).map fun x => (hex ((F32.word x).toF16.setWidth 32)).drop 4)
  | _ => none

/-! ## The verdict -/

inductive Verdict where
  | malformed
  | inconsistent
  | accepted
  deriving DecidableEq

-- Of a plan before its pipelines exist, of a run if a trace comes first, or of runs one
-- after another that leave a state on the device.
def judge (args : List String) : Verdict :=
  match args with
  | "queue" :: trace :: rest =>
    match readEvidence rest, readTrace trace with
    | some e, some events =>
      if e.plain ∧ e.arguments = rest ∧ traceText events = trace then
        if checkRun e.program e.graph e.plan e.code e.sources events then .accepted
        else .inconsistent
      else .malformed
    | _, _ => .malformed
  | "steps" :: _ =>
    match readSequence args with
    | some (feed, before, runs, e) =>
      if runs ≠ [] ∧ e.plain ∧ sequenceText feed before runs e.arguments = args then
        if checkSequence e.program e.graph e.plan e.code e.sources feed before runs then .accepted
        else .inconsistent
      else .malformed
    | none => .malformed
  | _ =>
    match readEvidence args with
    | some e =>
      if e.plain ∧ e.arguments = args then
        if check e.program e.graph e.plan e.code e.sources then .accepted else .inconsistent
      else .malformed
    | none => .malformed

/-- An accepted command line is the text of evidence and events. By
`Evidence.unique` and `trace_unique` there are no others with this text. -/
theorem accepted_text (trace : String) (rest : List String)
    (accepted : judge ("queue" :: trace :: rest) = .accepted) :
    ∃ (e : Evidence) (events : List Event), e.plain = true ∧ e.arguments = rest ∧
      traceText events = trace ∧
      checkRun e.program e.graph e.plan e.code e.sources events = true := by
  simp only [judge] at accepted
  split at accepted
  · rename_i e events _ _
    split at accepted
    · rename_i same
      split at accepted
      · rename_i valid
        exact ⟨e, events, same.1, same.2.1, same.2.2, valid⟩
      · contradiction
    · contradiction
  · contradiction

/-- The theorem about the whole path. The binding has a program, a graph, a plan
with its code, and the events of a run, and gives their text to the checker. If
the checker accepts it, the program has its values for all inputs of the declared
shapes, and the results that such a run returns are these values, in the order of the
text: for every order of the loads and stores of all threads, whatever the memory held
before, and also if some stages may fail. The host is one of these threads. It goes on
while the device works, and waits only for what the trace says (`observed`).

The values are those of the definition in Semantics.lean and Float.lean, for i32 and f32
numbers. So for f32 the result has these bits, on the host and on the device and in a
plan that uses both. Only the bits of a NaN are open: all of them are one number here.
If the program has a gradient, its values are those of the nodes in Gradient.lean, of which
Derivative.lean proves that they compute the derivatives without rounding.

A program can convert numbers to f16 and back. Each such conversion rounds once, where the
program says so, also in a fused stage. The types of all nodes, buffers and accesses are
part of what is checked, and a load of a number that was stored with another type would have
no result.

The hypothesis `Rounds` is about the device: a single `+`, `-` or `*` of float, a conversion
and the comparison of `k_to_half` give what the definition says. For i32 it says nothing.
The host needs no such hypothesis, since its sequence of binary64 operations and its
conversions are proven to give these bits.

The hypothesis `Printed` says that the binding holds the trees that it printed. A run that
has not ended has no result. `Fair` says that the host and the device go on with each thread,
and then every run without a failed stage ends. What else is assumed is not visible here: see
docs/trusted-base.md. -/
theorem verified (program : Program) (e : Evidence) (events : List Event)
    [Metal.Device] [Metal.Rounds e.graph.element]
    (source : e.program = some program) (plain : e.plain = true)
    (accepted : judge ("queue" :: traceText events :: e.arguments) = .accepted) :
    ∃ stages, compile e.graph e.plan = some stages ∧
      ∀ inputs : List (Datum (e.graph.element.Number)),
        inputs.map Datum.shape = e.graph.inputs →
        ∃ values, program.Means inputs values ∧ values.map Datum.shape = e.plan.results.map Prod.snd ∧
          ∀ (held : Nat → Held) (success : Nat → Bool) (memory : Flat (Cell e.graph.element.Number)),
            Printed e.graph.element held stages 1 →
            let run (turns : List (Nat × Nat)) := process e.plan stages held turns (layout (blocks events))
              (observed stages inputs.length (accesses events)) success inputs memory
            (∀ turns vs, run turns = some vs → vs = values.map Datum.elements) ∧
            (succeeds success stages 1 = true → ∀ turns, Fair stages turns →
              ∃ n, run ((List.range n).map turns) = some (values.map Datum.elements)) := by
  obtain ⟨f, events', plain', text, trace, valid⟩ := accepted_text _ _ accepted
  obtain rfl := Evidence.unique f e plain' plain text
  obtain rfl := trace_unique events' events trace
  rw [source] at valid
  have compiled : ∃ stages, compile f.graph f.plan = some stages := by
    simp only [checkRun, Bool.and_eq_true] at valid
    obtain ⟨stages, compiled, _⟩ := validated_run _ _ _ _ _ _ valid.1.1.2
    exact ⟨stages, compiled⟩
  obtain ⟨stages, compiled⟩ := compiled
  refine ⟨stages, compiled, fun inputs shapes => ?_⟩
  obtain ⟨stages', d, compiled', means, shape, sound⟩ :=
    program_sound program f.graph f.plan f.code f.sources events' valid inputs
      ⟨shapes, element_of f.graph.element⟩
  obtain rfl := Option.some.inj (compiled.symm.trans compiled')
  have count : inputs.length = f.graph.inputs.length := by rw [← shapes, List.length_map]
  exact ⟨d, means, shape, by rw [count]; exact sound⟩

theorem accepted_sequence (args : List String) (accepted : judge ("steps" :: args) = .accepted) :
    ∃ (feed : Feed) (before : List Nat) (runs : List (List Event)) (e : Evidence), runs ≠ [] ∧ e.plain = true ∧
      sequenceText feed before runs e.arguments = "steps" :: args ∧
      checkSequence e.program e.graph e.plan e.code e.sources feed before runs = true := by
  unfold judge at accepted
  split at accepted
  · rename_i eq
    exact absurd (List.cons.inj eq).1 (by decide)
  · split at accepted
    · rename_i feed before runs e _
      split at accepted
      · rename_i same
        split at accepted
        · rename_i valid
          exact ⟨feed, before, runs, e, same.1, same.2.1, same.2.2, valid⟩
        · contradiction
      · contradiction
    · contradiction
  · rename_i other
    exact absurd rfl (other args)

/-- The same for runs one after another, with a part of the results as inputs of the next run.
The binding gives the texts of all these runs to the checker, or that of one run and the
numbers of the state before it. If the checker accepts them, each run returns the values of
the program for the inputs of the host and for the state that the run before it computed.
The new state has these values too, under the numbers that the recorder gave to it.

`Happened` is what is assumed about each run. Two parts of it, `taken` and `kept`, are about the
recorder: a number stands for the same data at the end of a run and at the start of
another. Nothing else is said about the time between them. So other runs can fail or be
rejected there. What they leave has no number of an accepted run. -/
theorem verified_steps (program : Program) (e : Evidence) (feed : Feed) (before : List Nat)
    [Metal.Device] [Metal.Rounds e.graph.element] (runs : List (Run e.graph.element))
    (source : e.program = some program) (plain : e.plain = true)
    (accepted : judge (sequenceText feed before (runs.map Run.events) e.arguments) = .accepted) :
    ∃ stages, compile e.graph e.plan = some stages ∧
      ∀ (contents : Nat → Flat (Cell e.graph.element.Number)) (state : List (Datum (e.graph.element.Number))),
        All (Kept contents) before state → feed.Shaped e.graph state →
        (∀ r ∈ runs, r.Happened e.plan stages feed contents ∧ r.host.map Datum.shape = e.graph.inputs) →
        ∃ values, program.Steps feed state (runs.map Run.host) values ∧
          All (fun (r : Run e.graph.element) ds => r.results = (feed.others ds).map Datum.elements ∧
            All (Kept contents) (feed.numbers r.events) (feed.pick ds)) runs values := by
  obtain ⟨feed', before', runs', f, some_, plain', text, valid⟩ := accepted_sequence _ accepted
  obtain ⟨rfl, rfl, rfl, rest⟩ := sequence_unique _ _ _ _ _ _ _ _ text
  obtain rfl := Evidence.unique f e plain' plain rest
  rw [source] at valid
  have compiled : ∃ stages, compile f.graph f.plan = some stages := by
    cases runs with
    | nil => exact absurd rfl some_
    | cons r runs =>
      simp only [List.map_cons, checkSequence, checkRun, Bool.and_eq_true] at valid
      obtain ⟨stages, compiled, _⟩ := validated_run _ _ _ _ _ _ valid.1.1.1.2
      exact ⟨stages, compiled⟩
  obtain ⟨stages, compiled⟩ := compiled
  exact ⟨stages, compiled, fun contents state old shaped happened =>
    sequence_sound program f.graph f.plan f.code f.sources feed' stages compiled contents before' runs valid
      (fun r hr => (happened r hr).1) (fun r hr => (happened r hr).2) state old shaped⟩

end Scone
