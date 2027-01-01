import Scone
open Scone

-- Each form of a text, as the PPX and the binding write it.
private def q : Program := ⟨["x", "s"],
  .define "f" ["a", "b"] (.binary (.each .mul) (.var "a") (.var "b"))
    (.bind [("y", .call "f" [.var "x", .number .i32 0x80000000]), ("_", .unary (.sum none false) (.var "x"))]
      (.binary (.each .sub) (.binary (.each .add) (.var "y") (.var "s")) (.number .i32 7)))⟩
#guard q.text == "(program (x s) (fun f (a b) (mul (var a) (var b)) (let ((y (call f (var x) " ++
  "(int -2147483648))) (_ (sum (var x)))) (sub (add (var y) (var s)) (int 7)))))"
#guard Program.text ⟨["x"], .unary (.reshape [2, -1]) (.unary (.transpose none)
    (.unary (.transpose (some [-1, 0])) (.unary (.broadcast []) (.var "x"))))⟩ ==
  "(program (x) (reshape (2 -1) (transpose (transpose (-1 0) (broadcast () (var x))))))"
#guard Program.text ⟨["x"], .unary (.sum (some (-1)) true) (.unary (.sum none true)
    (.unary (.sum (some 2) false) (.var "x")))⟩ ==
  "(program (x) (sum (-1) keep (sum keep (sum (2) (var x)))))"
#guard Program.text ⟨["w", "b"], .split ["dw", "_"] (.grad (.grad (.var "w") ["b"]) ["w", "b"]) (.tuple [.var "dw", .var "w"])⟩ ==
  "(program (w b) (split (dw _) (grad (grad (var w) b) w b) (tuple (var dw) (var w))))"
#guard Graph.text ⟨.i32, [[2, 3]], [1], [.input 0, .unary (.sumAxis 1) 0]⟩ == "i32;2x3;1;0:0,6:0:1"
#guard Graph.text ⟨.i32, [[2, 3], [1]], [3], [.input 0, .unary (.transpose [1, 0]) 0,
  .unary (.reshape [6]) 1, .unary (.broadcast [4, 6]) 2, .unary (.reshape []) 9]⟩ ==
  "i32;2x3,1;3;0:0,13:0:1:0,14:1:6,25:2:4:6,14:9"
#guard Graph.text ⟨.i32, [[3], []], [4], [.input 0, .input 1, .constant 0xffffffff,
  .binary (.each .add) 0 1, .binary (.each .sub) 3 2, .binary (.each .mul) 0 0, .unary .sum 0]⟩ ==
  "i32;3,s;4;0:0,0:1,1:4294967295,2:0:1,3:3:2,4:0:0,6:0"
#guard Graph.text ⟨.i32, [], [0], [.constant 1]⟩ == "i32;;0;1:1"
#guard Step.text ⟨.reduce, 6, true, 2, 65, 33, 0, 2, [(1, 1), (0, 0)]⟩ == "1:6:1:2:65:33:0:2:1:1:0:0"
#guard Step.text ⟨.fold, 1, false, 1, 3, 2, 0, 2, [(0, 0)]⟩ == "2:1:0:1:3:2:0:2:0:0"
#guard Step.text ⟨.fold, 2, true, 2, 8, 4096, 64, 16, [(0, 0), (1, 0)]⟩ == "2:2:1:2:8:4096:64:16:0:0:1:0"
#guard traceText [.block 0 64 256 0, .write 0 12, .submit 5 1 ⟨1, 1, 1, 32, 1, 1⟩ [(0, 0)],
  .complete 5, .read 1 12 5, .seal, .retire 0] ==
  "m:0:64:256:0,w:0:12,g:5:1:1:1:1:32:1:1:0:0,c:5,r:1:12:5,s,d:0"
#guard traceText [.take 0 4, .seal, .keep 1 5] == "t:0:4,s,k:1:5"
#guard sequenceText [(2, 1), (3, 0)] [8, 9] [[.seal], [.seal, .retire 0]] ["rest"] ==
  ["steps", "2,3", "1,0", "8,9", "2", "s", "s,d:0", "rest"]

-- x + 1 on the host.
private def evidence (source : String) : List String :=
  ["scone15", source, "i32;2;2;0:0,1:1,2:0:1", "1", "2", "0:2:0:1:2:2:0:2:0:0",
    "host i32 2 (add (load x0 (global_id 0)) (i32 1))", ""]
private def text := "(program (x) (add (var x) (int 1)))"
private def trace := "m:0:0:8:0,w:0:8,r:0:8:0,m:1:8:8:0,w:1:8,r:1:8:0,s,d:0,d:1"
#guard judge (evidence text) == .accepted
#guard judge (evidence "") == .accepted
#guard judge ("queue" :: trace :: evidence text) == .accepted
#guard judge (evidence "(program (x) (add (int 1) (var x)))") == .inconsistent
#guard judge (evidence (text ++ " ")) == .malformed
#guard judge ("queue" :: trace.replace "m:1:8:8" "m:1:4:8" :: evidence text) == .inconsistent
#guard judge ("queue" :: trace.replace "d:0" "d:00" :: evidence text) == .malformed
#guard judge ("queue" :: evidence text) == .malformed
#guard judge [] == .malformed

-- Two results: a = x + 1, and a * 2 - x. Only the first is used after its stage.
private def pair (source : String) (roots := "2,5") (slots := "1,3") (shapes := "2,2") (last := "3") : List String :=
  ["scone15", source, "i32;2;" ++ roots ++ ";0:0,1:1,2:0:1,1:2,4:2:3,3:4:0", slots, shapes,
    "0:2:0:1:2:2:0:2:0:0", "0:4:0:2:2:2:0:2:1:1", "0:5:0:" ++ last ++ ":2:2:0:2:2:2:0:0",
    "host i32 2 (add (load x0 (global_id 0)) (i32 1))", "host i32 2 (mul (load x0 (global_id 0)) (i32 2))",
    "host i32 2 (sub (load x0 (global_id 0)) (load x1 (global_id 0)))", "", "", ""]
private def both := "(program (x) (let ((a (add (var x) (int 1)))) (tuple (var a) (sub (mul (var a) (int 2)) (var x)))))"
#guard judge (pair both) == .accepted
-- Equal shapes do not hide that the results are swapped, in the text, the graph or the plan.
#guard judge (pair both (roots := "5,2")) == .inconsistent
#guard judge (pair both (slots := "3,1")) == .inconsistent
#guard judge (pair both (roots := "5,2") (slots := "3,1")) == .inconsistent
#guard judge (pair "" (roots := "5,2") (slots := "3,1")) == .accepted
#guard judge (pair both (slots := "1,1")) == .inconsistent
-- The last stage does not read slot 1, but it has a result.
#guard judge (pair "" (roots := "5") (slots := "1") (shapes := "2") (last := "1")) == .accepted
#guard judge (pair both (last := "1")) == .inconsistent
#guard judge (pair both (last := "1") (slots := "1,1")) == .inconsistent
#guard judge (pair "" (last := "1")) == .inconsistent
-- An input is a result too, and one node can be there twice.
#guard judge (pair "" (roots := "0,5,2,5") (slots := "0,3,1,3") (shapes := "2,2,2,2")) == .accepted
#guard judge (pair both (shapes := "2,1")) == .inconsistent
#guard judge (pair both (shapes := "2")) == .malformed
#guard judge (pair both (slots := "1")) == .malformed
#guard judge (pair both (slots := "1,3,3")) == .malformed
#guard judge (pair both (slots := "1,03")) == .malformed
#guard judge (pair both (roots := "2")) == .inconsistent
#guard judge (pair both (roots := "2,6")) == .inconsistent
-- The host reads the results in their order, before the run is sealed.
private def reads (last := "r:1:8:0,r:3:8:0,") := "m:0:0:8:0,w:0:8,r:0:8:0,m:1:8:8:0,w:1:8,r:1:8:0,m:2:16:8:0,w:2:8," ++
  "r:2:8:0,r:0:8:0,m:3:24:8:0,w:3:8," ++ last ++ "s,d:0,d:1,d:2,d:3"
#guard judge ("queue" :: reads :: pair both) == .accepted
#guard judge ("queue" :: reads "r:3:8:0,r:1:8:0," :: pair both) == .inconsistent
#guard judge ("queue" :: reads "r:3:8:0," :: pair both) == .inconsistent
#guard judge ("queue" :: reads "r:1:8:0,r:3:8:0,r:3:8:0," :: pair both) == .inconsistent

-- Steps of n + 1. The result of each is the input of the next one, under the number that the
-- recorder gave to it. The second step changes the places of the two blocks.
private def begins := "m:0:0:8:0,w:0:8,r:0:8:0,m:1:8:8:0,w:1:8,s,k:1:5,d:0"
private def goes := "m:0:8:8:0,t:0:5,r:0:8:0,m:1:0:8:0,w:1:8,s,k:1:6,k:0:5"
private def steps (runs : List String) (before := "") (input := "0") (result := "0") (count := toString runs.length) :
    List String := ["steps", input, result, before, count] ++ (runs ++ evidence text)
#guard judge (steps [begins]) == .accepted
#guard judge (steps [begins, goes]) == .accepted
#guard judge (steps [goes] (before := "5")) == .accepted
#guard judge (steps [begins, goes, goes.replace ":5" ":6" |>.replace "k:1:6" "k:1:7"]) == .accepted
-- The state of another step, no state, or one that the host gives.
#guard judge (steps [goes] (before := "4")) == .inconsistent
#guard judge (steps [goes]) == .inconsistent
#guard judge (steps [begins, goes, goes]) == .inconsistent
#guard judge (steps [begins, begins]) == .inconsistent
#guard judge (steps [begins] (before := "5")) == .inconsistent
#guard judge (steps [goes] (before := "5,5")) == .inconsistent
-- A state that is lost, changed, read, or left before the end.
#guard judge (steps [begins.replace "k:1:5" "d:1"]) == .inconsistent
#guard judge (steps [begins.replace "k:1:5,d:0" "k:0:5,d:1"]) == .inconsistent
#guard judge (steps [begins.replace "k:1:5,d:0" "d:0,k:1:5"]) == .inconsistent
#guard judge (steps [begins.replace "s,k:1:5" "k:1:5,s"]) == .inconsistent
#guard judge (steps [begins.replace ",s," ",r:1:8:0,s,"]) == .inconsistent
#guard judge (steps [goes.replace "k:0:5" "k:0:7"] (before := "5")) == .inconsistent
#guard judge (steps [goes.replace "k:0:5" "d:0"] (before := "5")) == .inconsistent
#guard judge (steps [goes.replace "t:0:5" "t:0:5,t:0:5"] (before := "5")) == .inconsistent
#guard judge (steps [goes.replace "m:0:8:8:0,t:0:5" "t:0:5,m:0:8:8:0"] (before := "5")) == .inconsistent
#guard judge (steps [goes.replace "m:0:8:8:0" "m:0:8:8:3"] (before := "5")) == .inconsistent
-- A run on its own leaves nothing, and a step that leaves nothing has no state.
#guard judge ("queue" :: begins :: evidence text) == .inconsistent
#guard judge (steps [trace]) == .inconsistent
#guard judge (steps [trace] (input := "") (result := "")) == .accepted
-- The places of the state, and the number of steps.
#guard judge (steps [begins] (input := "1")) == .inconsistent
#guard judge (steps [begins] (result := "1")) == .inconsistent
#guard judge (steps [begins] (result := "")) == .malformed
#guard judge (steps [begins] (input := "00")) == .malformed
#guard judge (steps [begins] (count := "01")) == .malformed
#guard judge (steps [begins, goes] (count := "1")) == .malformed
#guard judge (steps []) == .malformed
#guard judge ["steps"] == .malformed
-- Two parts of the state: the results 1 and 0 of a + 1 and (a + 1) * 2 - a are both of shape 2, but the graph has
-- one input. So only one of them can go there, and the host reads the other one.
private def one := "m:0:0:8:0,w:0:8,r:0:8:0,m:1:8:8:0,w:1:8,r:1:8:0,m:2:16:8:0,w:2:8,r:2:8:0,r:0:8:0,m:3:24:8:0,w:3:8," ++
  "r:1:8:0,s,k:3:9,d:0,d:1,d:2"
#guard judge (["steps", "0", "1", "", "1", one] ++ pair both) == .accepted
#guard judge (["steps", "0", "0", "", "1", one] ++ pair both) == .inconsistent
#guard judge (["steps", "0,0", "0,1", "", "1", one] ++ pair both) == .inconsistent

-- A view is part of the program and of the graph, with the numbers as they are written.
private def turned (source : String) (node := "13:0:1:0") : List String :=
  ["scone15", source, "i32;2x3;1;0:0," ++ node, "1", "3x2", "0:1:0:1:6:6:0:6:0:0",
    "host i32 6 (load x0 (add (div (global_id 0) (u32 2)) (mul (rem (global_id 0) (u32 2)) (u32 3))))", ""]
#guard judge (turned "") == .accepted
#guard judge (turned "(program (x) (transpose (var x)))") == .accepted
#guard judge (turned "(program (x) (transpose (1 0) (var x)))") == .accepted
#guard judge (turned "(program (x) (transpose (-1 -2) (var x)))") == .accepted
#guard judge (turned "(program (x) (transpose (0 1) (var x)))") == .inconsistent
#guard judge (turned "(program (x) (reshape (3 2) (var x)))") == .inconsistent
#guard judge (turned "(program (x) (transpose (1 00) (var x)))") == .malformed
#guard judge (turned "" "14:0:3:2") == .inconsistent
#guard judge (turned "" "13:0:1:1") == .inconsistent

-- The sums of two rows. The number of terms is a part of the stage and of its text.
private def rows (source : String) (node := "6:0:1") (stage := "2:1:0:1:3:2:0:2:0:0") (n := "3") :
    List String :=
  ["scone15", source, "i32;2x3;1;0:0," ++ node, "1", "2", stage,
    "host i32 2 sum " ++ n ++ " (load x0 (add (mul (global_id 0) (u32 3)) term))", ""]
#guard judge (rows "") == .accepted
#guard judge (rows "(program (x) (sum (1) (var x)))") == .accepted
#guard judge (rows "(program (x) (sum (-1) (var x)))") == .accepted
#guard judge (rows "(program (x) (sum (0) (var x)))") == .inconsistent
#guard judge (rows "(program (x) (sum (1) keep (var x)))") == .inconsistent
#guard judge (rows "(program (x) (sum (var x)))") == .inconsistent
#guard judge (rows "(program (x) (sum 1 (var x)))") == .malformed
#guard judge (rows "(program (x) (sum (1) kept (var x)))") == .malformed
#guard judge (rows "" (node := "6:0:0")) == .inconsistent
#guard judge (rows "" (node := "6:0")) == .inconsistent
#guard judge (rows "" (stage := "2:1:0:1:2:2:0:2:0:0")) == .inconsistent
#guard judge (rows "" (stage := "0:1:0:1:3:2:0:2:0:0")) == .inconsistent
#guard judge (rows "" (stage := "3:1:0:1:3:2:0:2:0:0")) == .inconsistent
#guard judge (rows "" (stage := "4:1:0:1:3:2:2:0:0")) == .malformed
#guard judge (rows "" (n := "2")) == .inconsistent

-- x * 0.5 - y on the host, and what is different for f32.
private def halves (source : String) (graph := "f32;2,2;4;0:0,0:1,1:1056964608,4:0:2,3:3:1")
    (code := "host f32 2 (sub (mul (load x0 (global_id 0)) (f32 0x3f000000)) (load x1 (global_id 0)))") :
    List String :=
  ["scone15", source, graph, "2", "2", "0:4:0:2:2:2:0:2:0:0:1:0", code, ""]
private def scaled := "(program (x y) (sub (mul (var x) (f32 3f000000)) (var y)))"
#guard Program.text ⟨["x", "y"], .binary (.each .sub) (.binary (.each .mul) (.var "x") (.number .f32 0x3f000000)) (.var "y")⟩
  == scaled
#guard judge (halves scaled) == .accepted
#guard judge (halves (scaled.replace "3f000000" "3f000001")) == .inconsistent
#guard judge (halves (scaled.replace "3f000000" "3F000000")) == .malformed
#guard judge (halves (scaled.replace "3f000000" "3f00000")) == .malformed
#guard judge (halves (scaled.replace "f32 3f000000" "int 1056964608")) == .inconsistent
#guard judge (halves scaled (graph := "i32;2,2;4;0:0,0:1,1:1056964608,4:0:2,3:3:1")) == .inconsistent
#guard judge (halves scaled (graph := "f16;2,2;4;0:0,0:1,1:1056964608,4:0:2,3:3:1")) == .malformed
#guard judge (halves scaled (code := "host i32 2 (sub (mul (load x0 (global_id 0)) (i32 1056964608)) " ++
  "(load x1 (global_id 0)))")) == .inconsistent

-- x w + b in two stages, with x of two rows and w of two columns.
private def layer (source : String) (graph := "f32;2x3,3x2,2;4;0:0,0:1,0:2,5:0:1,2:3:2")
    (stage := "2:3:0:3:3:4:0:4:0:0:1:0") (last := "(load x1 (rem (global_id 0) (u32 2)))") :
    List String :=
  ["scone15", source, graph, "4", "2x2", stage, "0:4:0:4:4:4:0:4:3:1:2:0",
    "host f32 4 sum 3 (mul (load x0 (add (mul (div (global_id 0) (u32 2)) (u32 3)) term)) " ++
      "(load x1 (add (rem (global_id 0) (u32 2)) (mul term (u32 2)))))",
    "host f32 4 (add (load x0 (global_id 0)) " ++ last ++ ")", "", ""]
private def affine := "(program (x w b) (add (matmul (var x) (var w)) (var b)))"
#guard Program.text ⟨["x", "w", "b"], .binary (.each .add) (.binary .matmul (.var "x") (.var "w"))
  (.var "b")⟩ == affine
#guard judge (layer affine) == .accepted
#guard judge (layer (affine.replace "matmul" "mul")) == .inconsistent
#guard judge (layer (affine.replace "(var x) (var w)" "(var w) (var x)")) == .inconsistent
#guard judge (layer (affine.replace "(var b)" "(var x)")) == .inconsistent
#guard judge (layer affine (graph := "i32;2x3,3x2,2;4;0:0,0:1,0:2,5:0:1,2:3:2")) == .inconsistent
#guard judge (layer affine (graph := "f32;2x3,2x3,2;4;0:0,0:1,0:2,5:0:1,2:3:2")) == .inconsistent
#guard judge (layer affine (graph := "f32;2x3,3x2,2;4;0:0,0:1,0:2,4:0:1,2:3:2")) == .inconsistent
#guard judge (layer affine (stage := "2:3:0:3:2:4:0:4:0:0:1:0")) == .inconsistent
#guard judge (layer affine (stage := "2:3:0:3:3:4:0:4:1:0:0:0")) == .inconsistent
#guard judge (layer affine (last := "(load x1 (div (global_id 0) (u32 2)))")) == .inconsistent

-- Names that would make a text ambiguous.
#guard !(Program.plain ⟨["x) (y"], .var "x"⟩) && !(Program.plain ⟨[""], .number .i32 0⟩) &&
  !(Program.plain ⟨["x"], .call "f x" []⟩) && Program.plain ⟨["x'", "+", "_"], .var "x'"⟩

/-- info: 'Scone.verified' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms verified
