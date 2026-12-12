(* @test
version: 1
input: source
runs:
  - name: plan
    pipeline: program-f32-plan
    profile: f32-composed-materialized-v1
    arguments:
      - name: x
        dtype: f32
        shape: [2,3]
        values: [1,2,3,4,5,6]
      - name: w
        dtype: f32
        shape: [3,4]
        values: [1,2,3,4,5,6,7,8,9,10,11,12]
      - name: b
        dtype: f32
        shape: [4]
        values: [1,2,3,4]
*)
(* @assert:plan:text-equal
%0 = input : f32[2,3] name=x
%1 = input : f32[3,4] name=w
%2 = input : f32[4] name=b
%3 = matmul : f32[2,4] %0 %1
%4 = add : f32[2,4] %3 %2
%5 = sum : f32[2] %4 axis=1
return %5
*)
let y=matmul(x,w)+b in sum(y,axis=1)
