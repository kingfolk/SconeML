import Scone
open Scone

-- Each form of a text, as the PPX and the binding write it.
private def q : Program := ⟨["x", "s"],
  .define "f" ["a", "b"] (.binary .mul (.var "a") (.var "b"))
    (.bind [("y", .call "f" [.var "x", .int 0x80000000]), ("_", .unary (.sum none false) (.var "x"))]
      (.binary .sub (.binary .add (.var "y") (.var "s")) (.int 7)))⟩
#guard q.text == "(program (x s) (fun f (a b) (mul (var a) (var b)) (let ((y (call f (var x) " ++
  "(int -2147483648))) (_ (sum (var x)))) (sub (add (var y) (var s)) (int 7)))))"
#guard Program.text ⟨["x"], .unary (.reshape [2, -1]) (.unary (.transpose none)
    (.unary (.transpose (some [-1, 0])) (.unary (.broadcast []) (.var "x"))))⟩ ==
  "(program (x) (reshape (2 -1) (transpose (transpose (-1 0) (broadcast () (var x))))))"
#guard Program.text ⟨["x"], .unary (.sum (some (-1)) true) (.unary (.sum none true)
    (.unary (.sum (some 2) false) (.var "x")))⟩ ==
  "(program (x) (sum (-1) keep (sum keep (sum (2) (var x)))))"
#guard Graph.text ⟨[[2, 3]], 1, [.input 0, .unary (.sumAxis 1) 0]⟩ == "2x3;1;0:0,6:0:1"
#guard Graph.text ⟨[[2, 3], [1]], 3, [.input 0, .unary (.transpose [1, 0]) 0,
  .unary (.reshape [6]) 1, .unary (.broadcast [4, 6]) 2, .unary (.reshape []) 9]⟩ ==
  "2x3,1;3;0:0,13:0:1:0,14:1:6,25:2:4:6,14:9"
#guard Graph.text ⟨[[3], []], 4, [.input 0, .input 1, .constant 0xffffffff,
  .binary .add 0 1, .binary .sub 3 2, .binary .mul 0 0, .unary .sum 0]⟩ ==
  "3,s;4;0:0,0:1,1:4294967295,2:0:1,3:3:2,4:0:0,6:0"
#guard Graph.text ⟨[], 0, [.constant 1]⟩ == ";0;1:1"
#guard Step.text ⟨.reduce, 6, true, 2, 65, 33, 2, [(1, 1), (0, 0)]⟩ == "1:6:1:2:65:33:2:1:1:0:0"
#guard Step.text ⟨.fold, 1, false, 1, 3, 2, 2, [(0, 0)]⟩ == "2:1:0:1:3:2:2:0:0"
#guard traceText [.block 0 64 256 0, .write 0 12, .submit 5 1 ⟨1, 1, 1, 32, 1, 1⟩ [(0, 0)],
  .complete 5, .read 1 12 5, .seal, .retire 0] ==
  "m:0:64:256:0,w:0:12,g:5:1:1:1:1:32:1:1:0:0,c:5,r:1:12:5,s,d:0"

-- x + 1 on the host.
private def evidence (source : String) : List String :=
  ["scone7", source, "2;2;0:0,1:1,2:0:1", "1", "2", "0:2:0:1:2:2:2:0:0",
    "host 2 (add (load x0 (global_id 0)) (i32 1))", ""]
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

-- A view is part of the program and of the graph, with the numbers as they are written.
private def turned (source : String) (node := "13:0:1:0") : List String :=
  ["scone7", source, "2x3;1;0:0," ++ node, "1", "3x2", "0:1:0:1:6:6:6:0:0",
    "host 6 (load x0 (add (div (global_id 0) (u32 2)) (mul (rem (global_id 0) (u32 2)) (u32 3))))", ""]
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
private def rows (source : String) (node := "6:0:1") (stage := "2:1:0:1:3:2:2:0:0") (n := "3") :
    List String :=
  ["scone7", source, "2x3;1;0:0," ++ node, "1", "2", stage,
    "host 2 sum " ++ n ++ " (load x0 (add (mul (global_id 0) (u32 3)) term))", ""]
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
#guard judge (rows "" (stage := "2:1:0:1:2:2:2:0:0")) == .inconsistent
#guard judge (rows "" (stage := "0:1:0:1:3:2:2:0:0")) == .inconsistent
#guard judge (rows "" (stage := "3:1:0:1:3:2:2:0:0")) == .malformed
#guard judge (rows "" (n := "2")) == .inconsistent

-- Names that would make a text ambiguous.
#guard !(Program.plain ⟨["x) (y"], .var "x"⟩) && !(Program.plain ⟨[""], .int 0⟩) &&
  !(Program.plain ⟨["x"], .call "f x" []⟩) && Program.plain ⟨["x'", "+", "_"], .var "x'"⟩

/-- info: 'Scone.verified' depends on axioms: [propext, Classical.choice, Quot.sound] -/
#guard_msgs in #print axioms verified
