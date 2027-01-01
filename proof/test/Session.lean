import Scone
open Scone

-- x + 1 on the host, its events, and two steps of it.
private def evidence (number := "1") : List String :=
  ["scone16", s!"(program (x) (add (var x) (int {number})))", s!"i32;2;2;0:0,1:{number},2:0:1", "1", "2", "0:2:0:1:2:2:0:2:0:0",
    s!"host i32 2 (add (load x0 (global_id 0)) (i32 {number}))", ""]
private def trace := "m:0:0:8:0,w:0:8,r:0:8:0,m:1:8:8:0,w:1:8,r:1:8:0,s,d:0,d:1"
private def begins := "m:0:0:8:0,w:0:8,r:0:8:0,m:1:8:8:0,w:1:8,s,k:1:5,d:0"
private def goes := "m:0:8:8:0,t:0:5,r:0:8:0,m:1:0:8:0,w:1:8,s,k:1:6,k:0:5"
private def plan (name : String) (number := "1") := "plan" :: name :: evidence number

-- The answers to requests one after another.
private def answers (requests : List (List String)) : List String :=
  (requests.foldl (fun (texts, plans) request => let (text, plans) := reply plans request; (text :: texts, plans)) ([], [])).1.reverse
#guard answers [plan "a", ["with", "a", "queue", trace], ["with", "a", "queue", trace]] ==
  ["scone16 accepted", "queue accepted", "queue accepted"]
#guard answers [plan "a", ["with", "a", "steps", "0", "0", "", "1", begins], ["with", "a", "steps", "0", "0", "5", "1", goes],
  ["with", "a", "steps", "0", "0", "", "2", begins, goes]] ==
  ["scone16 accepted", "steps accepted", "steps accepted", "steps accepted"]
-- Nobody gave it this plan, it did not accept it, or the name is that of another one.
#guard answers [["with", "a", "queue", trace], plan "a", ["with", "b", "queue", trace], ["with", "", "queue", trace]] ==
  ["unknown plan", "scone16 accepted", "unknown plan", "unknown plan"]
#guard answers ["plan" :: "a" :: (evidence).set 1 "(program (x) (add (int 1) (var x)))", ["with", "a", "queue", trace]] ==
  ["inconsistent source, graph, stages, launch geometry, data dependencies or emitted code", "unknown plan"]
#guard answers ["plan" :: "a" :: "queue" :: trace :: evidence, ["with", "a", "queue", trace], ["plan", "a"], ["plan"]] ==
  ["queue accepted", "unknown plan", "malformed evidence", "malformed evidence"]
-- A rejected run, or any other request, changes nothing.
#guard answers [plan "a", ["with", "a", "queue", trace.replace "m:1:8:8" "m:1:4:8"], ["with", "a", "queue", trace.replace "d:0" "d:00"],
  "queue" :: trace :: evidence, ["with", "a", "queue", trace]] ==
  ["scone16 accepted", "inconsistent plan or queue trace", "malformed evidence", "queue accepted", "queue accepted"]
-- The events come alone, and nothing else can be asked about a plan.
#guard (answers (plan "a" :: [[], ["queue"], ["queue", trace, ""], "queue" :: trace :: evidence, ["steps"], evidence, ["value"], ["graph"]].map
  ("with" :: "a" :: ·))).tail.all (· == "malformed evidence")
#guard answers [["with"], ["with", "a"]] == ["malformed evidence", "unknown plan"]
-- A name that is used again is that of the later plan. The binding does not do this.
#guard answers [plan "a" "7", plan "a", ["with", "a", "queue", trace]] == ["scone16 accepted", "scone16 accepted", "queue accepted"]
#guard (Plans.after [] [plan "a" "7", plan "b", plan "a"]).map (fun x => (x.1, x.2.args == evidence)) == [("a", true), ("b", true)]

-- The oldest plans are forgotten.
private def many := (List.range (Plans.limit + 1)).map fun i => plan (toString i) (toString i)
#guard (Plans.after [] many).length == Plans.limit
#guard ["0", "1", toString Plans.limit].map (fun name => (reply (Plans.after [] many) ["with", name, "queue", trace]).1) ==
  ["unknown plan", "queue accepted", "queue accepted"]

-- The same verdict as for the complete list, whatever comes before the plan.
private def changes (text : String) : List String :=
  let events := text.splitOn ","
  text :: (List.range events.length).flatMap fun i =>
    [",".intercalate (events.eraseIdx i), ",".intercalate (events.take (i+1) ++ events.drop i), ",".intercalate (events.set i "s"),
      ",".intercalate (events.set i ((events.getD i "").replace "8" "4")), ",".intercalate (events.set i ((events.getD i "").replace "0" "1"))]
private def starts : List (List String) :=
  (changes trace).map (["queue", ·]) ++ (changes begins).map (["steps", "0", "0", "", "1", ·]) ++
  (changes goes).map (["steps", "0", "0", "", "2", begins, ·]) ++
  [["steps", "0", "0", "", "1", begins, goes], ["steps", "0", "0", "", "3", begins, goes], ["steps", "0", "0", "", "0"],
    ["steps", "0", "0", "", "x", begins], ["steps", "0", "0", "", "01", begins], ["steps", "1", "0", "", "1", begins],
    ["steps", "0", "0", "5,5", "1", goes], ["steps", "0,", "0", "", "1", begins]]
#guard (Known.of evidence).any fun k => starts.all fun start => k.judge start == judge (start ++ evidence)
#guard [Verdict.accepted, .inconsistent, .malformed].all fun verdict =>
  5 < (starts.filter fun start => judge (start ++ evidence) == verdict).length

/-- info: 'Scone.kept_plan' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms kept_plan
