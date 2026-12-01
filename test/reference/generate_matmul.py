#!/usr/bin/env python3
"""Independent rational binary32, ascending-k matmul source fixtures."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import argparse
import runpy
from math import prod
HERE=Path(__file__).resolve().parent
REF=runpy.run_path(str(HERE/'generate_m4.py'))
ROOT=HERE.parent
PROFILE='f32-matmul-korder-ftz'

def canonical(v):
    return 0 if (v&0x7fffffff)<0x00800000 else v

def dot(a,b):
    total=0
    for x,y in zip(a,b):
        product=REF['arithmetic']('mul',x,y)
        total=canonical(REF['arithmetic']('add',total,product))
    return total

def expected(shape_a,a,shape_b,b):
    m,k=shape_a;_,n=shape_b
    return [dot(a[i*k:(i+1)*k],[b[t*n+j] for t in range(k)]) for i in range(m) for j in range(n)]

def bits(vs):return '['+', '.join(f'0x{x:08x}' for x in vs)+']'
def numbers(vs):return [REF['literal'](str(x)) for x in vs]

def emit(name,sa,a,sb,b,pipelines=('cpu',),reverse_bindings=False):
    data=[('a',sa,a),('b',sb,b)]
    if reverse_bindings:data.reverse()
    out=f'(* @case {name} *)\n(* @test\nversion: 1\ninput: source\nruns:\n'
    for run in pipelines:
        out+=f'  - name: {run}\n    pipeline: matmul-f32-{run}\n    profile: {PROFILE}\n    arguments:\n'
        for key,shape,values in data:out+=f'      - name: {key}\n        dtype: f32\n        shape: {shape}\n        values: {bits(values)}\n'
    out+='*)\n'
    result=expected(sa,a,sb,b)
    for run in pipelines:
        out+=f'(* @assert:{run}:result\n{bits(result)}\n*)\n(* @assert:{run}:shape\n{[sa[0],sb[1]]}\n*)\n'
    return out+'matmul(a,b)\n\n'

def basic(pipelines=('cpu',)):
    out=''
    for m,k,n in [(2,3,2),(1,1,1),(3,2,5),(0,2,3),(2,0,3),(2,3,0),(0,0,0)]:
        a=numbers([i%7-3 for i in range(m*k)]);b=numbers([i%5-2 for i in range(k*n)])
        out+=emit(f'shape-{m}-{k}-{n}',[m,k],a,[k,n],b,pipelines)
    out+=emit('binding-order',[2,3],numbers(range(1,7)),[3,2],numbers(range(1,7)),pipelines,True)
    for name,a,b in [
        ('sequential-cancellation',[0x4b800000,0x3f800000,0x3f800000,0xcb800000],[0x3f800000]*4),
        ('no-fma',[0xbf800000,0x3f800001],[0x3f800000,0x3f7ffffe]),
        ('pre-round-tiny-product',[0x00800000],[0x3f7fffff]),
        ('tiny-and-signed-zero',[1,0x80000001,0x80000000,0],[0x3f800000]*4),
        ('exceptional',[0x7f800000,0xff800000],[0x3f800000]*2),
        ('overflow',[0x7f7fffff]*2,[0x40000000]*2),
    ]:out+=emit(name,[1,len(a)],a,[len(a),1],b,pipelines)
    return out

def invalid(pipelines=('cpu',)):
    out=''
    base=[('a',[0,2],[]),('b',[2,3],numbers(range(6)))]
    for name,source,args,message in [
        ('unknown','matmul(a,c)',base,'unknown matmul operand'),
        ('nested','matmul(a * a,b)',base,'requires matmul(name, name)'),
        ('transpose','matmul(a,b, transpose=true)',base,'requires matmul(name, name)'),
        ('trailing','matmul(a,b) + a',base,'requires matmul(name, name)'),
        ('duplicate-operands','matmul(a,a)',base,'two distinct operand'),
        ('missing-binding','matmul(a,b)',base[:1],'exactly two argument'),
        ('duplicate-binding','matmul(a,b)',[base[0],base[0]],'duplicate matmul argument'),
        ('rank','matmul(a,b)',[('a',[0],[]),base[1]],'input rank must be 2'),
        ('storage','matmul(a,b)',[('a',[0,2],[0]),base[1]],'storage count'),
        ('contracting','matmul(a,b)',[base[0],('b',[3,2],numbers(range(6)))],'contracting dimensions'),
    ]:
        out+=f'(* @case {name} *)\n(* @test\nversion: 1\ninput: source\nruns:\n'
        for run in pipelines:
            out+=f'  - name: {run}\n    pipeline: matmul-f32-{run}\n    profile: {PROFILE}\n    arguments:\n'
            for key,shape,values in args:out+=f'      - name: {key}\n        dtype: f32\n        shape: {shape}\n        values: {bits(values)}\n'
        out+='*)\n'
        for run in pipelines:out+=f'(* @assert:{run}:error\nstage: frontend\nmessage: "{message}"\n*)\n'
        out+=source+'\n\n'
    return out

def files():
    structure=f'''(* @test
version: 1
input: source
runs:
  - name: ir
    pipeline: matmul-f32-ir
    profile: {PROFILE}
    arguments:
      - name: a
        dtype: f32
        shape: [1,2]
        values: [1,2]
      - name: b
        dtype: f32
        shape: [2,1]
        values: [3,4]
*)
(* @assert:ir:ir-check
CHECK: sconeml.float_profile = "{PROFILE}"
CHECK: linalg.fill
CHECK: iterator_types = ["parallel", "parallel", "reduction"]
CHECK: arith.mulf
CHECK: arith.addf
*)
matmul(a,b)
'''
    return {'matmul_cpu/semantics.ml':basic(),'matmul_cpu/invalid.ml':invalid(),'matmul_cpu/structure.ml':structure, 'matmul_gpu/semantics.ml':basic(('cpu','metal')), 'matmul_gpu/invalid.ml':invalid(('metal',))}

def anchors():
    require=REF['require']
    require(expected([2,2],numbers([1,2,3,4]),[2,2],numbers([1,2,3,4]))==numbers([7,10,15,22]),'hand matmul anchor')
    require(dot([0x4b800000,0x3f800000,0x3f800000,0xcb800000],[0x3f800000]*4)==0,'ascending-k must differ from tree')
    require(dot([0xbf800000,0x3f800001],[0x3f800000,0x3f7ffffe])==0,'non-FMA anchor')
    require(dot([0x00800000],[0x3f7fffff])==0,'pre-round product FTZ anchor')

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check',action='store_true');args=parser.parse_args()
    anchors();outputs={name:text.rstrip()+'\n' for name,text in files().items()}
    if args.check:
        actual={str(p.relative_to(ROOT)) for folder in {Path(p).parts[0] for p in outputs} for p in (ROOT/folder).glob('*.ml')}
        REF['require'](actual==set(outputs),'matmul fixture file set differs')
    for name,text in outputs.items():
        path=ROOT/name
        if args.check:REF['require'](path.read_text()==text,'matmul fixture differs: '+name)
        else:path.parent.mkdir(exist_ok=True);path.write_text(text)
    print('Matmul independent sequential rational anchors and',len(outputs),'files verified')
if __name__=='__main__':main()
