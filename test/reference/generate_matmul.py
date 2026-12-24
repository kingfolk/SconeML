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

def emit(name,sa,a,sb,b,pipelines=('cpu',),reverse_bindings=False,width=None,bound=False):
    data=[('a',sa,a),('b',sb,b)]
    if reverse_bindings:data.reverse()
    out=f'(* @case {name} *)\n(* @test\nversion: 1\ninput: source\nruns:\n'
    for run in pipelines:
        out+=f'  - name: {run}\n    pipeline: matmul-f32-{run}\n    profile: {PROFILE}\n'
        if run=='metal' and width:out+=f'    threads-per-group: {width}\n'
        out+='    arguments:\n'
        for key,shape,values in data:out+=f'      - name: {key}\n        dtype: f32\n        shape: {shape}\n        values: {bits(values)}\n'
    out+='*)\n'
    result=expected(sa,a,sb,b)
    if bound:
        for i in range(sa[0]):
            for j in range(sb[1]):finite_bound(a[i*sa[1]:(i+1)*sa[1]],[b[t*sb[1]+j] for t in range(sa[1])])
    for run in pipelines:
        out+=f'(* @assert:{run}:result\n{bits(result)}\n*)\n(* @assert:{run}:shape\n{[sa[0],sb[1]]}\n*)\n'
    if bound and 'cpu' in pipelines and 'metal' in pipelines:out+='(* @assert:metal:compare\ncpu\n*)\n'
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
        ('rank','matmul(a,b)',[('a',[0],[]),base[1]],'input rank must be between 2 and 8'),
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

def finite_bound(a,b):
    from fractions import Fraction
    products=[REF['rational'](REF['ftz'](x))*REF['rational'](REF['ftz'](y)) for x,y in zip(a,b)]
    exact=sum(products,Fraction());magnitude=sum(map(abs,products),Fraction())
    total=0
    for x,y in zip(a,b):
        product=REF['arithmetic']('mul',x,y)
        REF['require']((product&0x7fffffff)<0x7f800000,'finite-bound product overflow')
        total=canonical(REF['arithmetic']('add',total,product))
        REF['require']((total&0x7fffffff)<0x7f800000,'finite-bound accumulation overflow')
    u=Fraction(1,1<<24);eta=Fraction(1,1<<126);d=len(a)+1
    bound=d*u/(1-d*u)*magnitude+2*len(a)*eta*(1+u)**d
    REF['require'](abs(REF['rational'](total)-exact)<=bound,'matmul size/magnitude/FTZ error bound violated')

def acceptance():
    out='';state=0x5c0e0007
    geometries=[(1,3,255),(1,3,256),(1,3,257),(3,17,19),(17,3,17)]
    geometries += [(2,k,3) for k in (1,2,3,7,31,255,256,257,513,1025)]
    for index,(m,k,n) in enumerate(geometries):
        values=[]
        for _ in range(m*k+k*n):
            state=(1664525*state+1013904223)&0xffffffff
            values.append((state&0x807fffff)|((104+(state>>24)%35)<<23))
        out+=emit(f'finite-{m}-{k}-{n}',[m,k],values[:m*k],[k,n],values[m*k:],('cpu','metal'),width=(1,4,64,256)[index%4],bound=True)
    out+=emit('signaling-nan-tail',[1,257],[0]*256+[0x7f800001],[257,1],numbers([1]*257),('cpu','metal'))
    out+=emit('invalid-product',[1,1],[0x7f800000],[1,1],[0],('cpu','metal'))
    out+=emit('overflow-cancellation',[1,2],[0x7f7fffff,0xff7fffff],[2,1],numbers([2,2]),('cpu','metal'))
    out+=emit('empty-wide-output',[3,0],[],[0,257],[],('cpu','metal'),width=4,bound=True)
    return out

def acceptance_invalid():
    out=''
    for name,sa,sb,message in [
        ('output-overflow',[65536,0],[0,65536],'supported range'),
        ('hidden-invalid-extent',[0,4294967296],[4294967296,0],'nonnegative u32'),
        ('rank-nine-empty',[0]+[1]*8,[1,1],'input rank'),
    ]:
        out+=f'(* @case {name} *)\n(* @test\nversion: 1\ninput: source\nruns:\n'
        for run in ('cpu','metal'):
            out+=f'  - name: {run}\n    pipeline: matmul-f32-{run}\n    profile: {PROFILE}\n    arguments:\n'
            for key,shape in [('a',sa),('b',sb)]:out+=f'      - name: {key}\n        dtype: f32\n        shape: {shape}\n        values: []\n'
        out+='*)\n'
        for run in ('cpu','metal'):out+=f'(* @assert:{run}:error\nstage: frontend\nmessage: "{message}"\n*)\n'
        out+='matmul(a,b)\n\n'
    return out

def shader():
    text=emit('full-shader',[2,3],numbers(range(1,7)),[3,2],numbers(range(1,7)),('msl',))
    begin=text.index('(* @assert:msl:result')
    end=text.index('matmul(a,b)',begin)
    expected=(HERE/'msl'/'matmul-korder.msl').read_text()
    return text[:begin]+'(* @assert:msl:text-equal\n'+expected+'*)\n(* @assert:msl:entrypoint\ncompute_kernel\n*)\n'+text[end:]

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
    return {'matmul_cpu/semantics.ml':basic(),'matmul_cpu/invalid.ml':invalid(),'matmul_cpu/structure.ml':structure, 'matmul_gpu/semantics.ml':basic(('cpu','metal')), 'matmul_gpu/invalid.ml':invalid(('metal',)), 'acceptance_m7/numerics.ml':acceptance(), 'acceptance_m7/invalid.ml':acceptance_invalid(), 'acceptance_m7/shader.ml':shader()}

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
