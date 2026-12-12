#!/usr/bin/env python3
"""Independent composed expectations; never import the compiler or its output."""
import sys
sys.dont_write_bytecode = True
import argparse
import runpy
from itertools import product
from math import prod
from pathlib import Path
HERE=Path(__file__).resolve().parent
M7=runpy.run_path(str(HERE/'generate_matmul.py'))
SUM=runpy.run_path(str(HERE/'generate_sum.py'))
F=M7['REF']
require=F['require']


def value(shape,bits): return (list(shape),list(bits))
def numbers(shape,values): return value(shape,M7['numbers'](values))
def binary(a,b,op,f32=True):
    rank=max(len(a[0]),len(b[0]))
    sa=[1]*(rank-len(a[0]))+a[0]; sb=[1]*(rank-len(b[0]))+b[0]
    shape=[]
    for x,y in zip(sa,sb):
        require(x==y or x==1 or y==1,'oracle incompatible broadcast')
        shape.append(y if x==1 else x)
    def at(v,s,coord):
        index=0
        for d,c in zip(s,coord): index=index*d+(0 if d==1 else c)
        return v[1][index]
    out=[]
    for coord in product(*(range(d) for d in shape)):
        x,y=at(a,sa,coord),at(b,sb,coord)
        out.append(F['arithmetic'](op,x,y) if f32 else {'add':lambda:(x+y)&0xffffffff,'sub':lambda:(x-y)&0xffffffff,'mul':lambda:(x*y)&0xffffffff}[op]())
    return value(shape,out)
def matmul(a,b): return value([a[0][0],b[0][1]],M7['expected'](a[0],a[1],b[0],b[1]))
def reduce(a,axis=None,f32=True): return SUM['sums'](a[0],a[1],axis,f32)
def emit(name,source,args,expected,f32=True):
    modes=('cpu','metal','tiled-metal') if f32 else ('cpu','metal')
    kind='f32' if f32 else 'i32'
    text=f'(* @case {name} *)\n(* @test\nversion: 1\ninput: source\nruns:\n'
    for mode in modes:
        text+=f'  - name: {mode}\n    pipeline: program-{kind}-{mode}\n'
        if f32: text+='    profile: f32-composed-materialized-v1\n'
        text+='    arguments:\n'
        for key,(shape,values) in args:
            text+=f'      - name: {key}\n        dtype: {kind}\n        shape: {shape}\n        values: {SUM["array"](values,f32)}\n'
    text+='*)\n'
    for mode in modes:
        text+=f'(* @assert:{mode}:result\n{SUM["array"](expected[1],f32)}\n*)\n(* @assert:{mode}:shape\n{expected[0]}\n*)\n'
    return text+source+'\n\n'


def fixtures():
    out=''
    state=0x5c0e0011
    for m,k,n in ((2,3,4),(1,17,3),(3,16,17),(17,3,2),(2,33,5),(2,1,257),(0,3,4),(3,0,5),(2,3,0)):
        vals=[]
        for _ in range(m*k+k*n+n):
            state=(1664525*state+1013904223)&0xffffffff
            vals.append((state&0x807fffff)|((104+(state>>24)%35)<<23))
        a=value([m,k],vals[:m*k]);b=value([k,n],vals[m*k:m*k+k*n]);bias=value([n],vals[m*k+k*n:])
        mapped=binary(matmul(a,b),bias,'add')
        for axis in (0,1,None):
            expr='let y=matmul(x,w)+b in sum(y'+(')' if axis is None else f',axis={axis})')
            out+=emit(f'composed-{m}-{k}-{n}-axis-{axis}',expr,[('b',bias),('w',b),('x',a)],reduce(mapped,axis))
    a=value([1],[0x3f800001]);b=value([1],[0x3f7ffffe]);c=numbers([1],[-1])
    expected=binary(binary(a,b,'mul'),c,'add')
    require(expected[1]==[0],'materialized no-FMA anchor')
    out+=emit('map-no-contraction','a*b+c',[('a',a),('b',b),('c',c)],expected)
    a=value([1,4],[0x4b800000,0x3f800000,0x3f800000,0xcb800000])
    y=reduce(a,1); expected=binary(binary(y,y,'mul'),y,'add')
    require(expected[1]==M7['numbers']([2]),'tree order differs from ascending matmul')
    out+=emit('tree-then-shared-map','let y=sum(a,axis=1) in y*y+y',[('a',a)],expected)
    a=value([2,3],[1,0x80000001,0x00800000,0x7f800000,0xff800000,0x7f800001]);b=numbers([3],[1,0,2])
    y=binary(a,b,'mul');out+=emit('exceptional-shared','let y=a*b in sum(y+y,axis=1)',[('a',a),('b',b)],reduce(binary(y,y,'add'),1))
    a=numbers([2,3],range(1,7));b=numbers([3,2],range(1,7));y=matmul(a,b)
    out+=emit('shared-matmul-consumers','let y=matmul(a,b) in sum(y*y+y,axis=0)',[('a',a),('b',b)],reduce(binary(binary(y,y,'mul'),y,'add'),0))
    a=numbers([2,2],[1,2,3,4]);out+=emit('same-matmul-operand','matmul(a,a)',[('a',a)],matmul(a,a))
    a=value([2],[1,0x80000001]);out+=emit('direct-input-bits','a',[('a',a)],a)
    a=numbers([4],[1,2,3,4]);out+=emit('scalar-broadcast','sum(a)+0.5',[('a',a)],binary(reduce(a),numbers([], [0.5]),'add'))
    a=value([2,2],[0x7fffffff,1,0x80000000,0xffffffff]);b=value([2],[2,3]);y=binary(a,b,'add',False)
    out+=emit('i32-wrap-tree','let y=a+b in sum(y*y,axis=1)',[('a',a),('b',b)],reduce(binary(y,y,'mul',False),1,False),False)
    a=value([0,3],[]);out+=emit('i32-empty','sum(a,axis=0)',[('a',a)],reduce(a,0,False),False)
    return out



def invalid():
    out=''
    for name,source,message in (
        ('forward-reference','let y=y in y','unknown value'),
        ('unknown','sum(z)','unknown value'),
        ('negative-axis','sum(a,axis=-1)','outside input rank'),
        ('axis-rank','sum(a,axis=2)','outside input rank'),
        ('scalar-sum','sum(sum(a))','input rank'),
        ('matmul-rank','matmul(sum(a),a)','input rank'),
        ('broadcast','sum(a,axis=1)+a','broadcast'),
        ('missing-in','let y=a y','expected in'),
        ('trailing','a garbage','trailing syntax'),
        ('unsupported-layout','matmul(a,a,transpose=true)','expected )'),
    ):
        out+=f'(* @case {name} *)\n(* @test\nversion: 1\ninput: source\nruns:\n'
        for mode in ('cpu','metal','tiled-metal'):
            out+=f'  - name: {mode}\n    pipeline: program-f32-{mode}\n    profile: f32-composed-materialized-v1\n    arguments:\n      - name: a\n        dtype: f32\n        shape: [2,3]\n        values: [1,2,3,4,5,6]\n'
        out+='*)\n'
        for mode in ('cpu','metal','tiled-metal'):
            out+=f'(* @assert:{mode}:error\nstage: frontend\nmessage: "{message}"\n*)\n'
        out+=source+'\n\n'
    return out

def structure():
    return """(* @test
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
"""

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--check',action='store_true');args=p.parse_args()
    M7['anchors'](); SUM['anchors']()
    outputs={'numerics.ml':fixtures(),'invalid.ml':invalid(),'structure.ml':structure()}
    folder=HERE.parent/'acceptance_m11'
    if args.check: require({p.name for p in folder.glob('*.ml')}==set(outputs),'M11 file set differs')
    else: folder.mkdir(exist_ok=True)
    for name,text in outputs.items():
        text=text.rstrip()+'\n';path=folder/name
        if args.check: require(path.read_text()==text,'M11 fixture differs: '+name)
        else: path.write_text(text)
    print('M11 independent materialization, sharing and numerical anchors verified')
if __name__=='__main__': main()
