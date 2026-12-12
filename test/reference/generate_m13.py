#!/usr/bin/env python3
"""Exact-tree map fusion/private-reuse expectations, independent of compiler."""
import sys
sys.dont_write_bytecode=True
import argparse
import runpy
from pathlib import Path
HERE=Path(__file__).resolve().parent
R=runpy.run_path(str(HERE/'generate_m11.py'))
require=R['require'];V=R['value'];N=R['numbers'];B=R['binary'];emit=R['emit']
def numerics():
    out=R['fixtures']()
    for m,k,n in ((2,3,4),(2,17,257),(17,19,23)):
        a=N([m,k],[(i%7)-3 for i in range(m*k)]);b=N([k,n],[(i%5)-2 for i in range(k*n)]);bias=N([n],[(i%3)-1 for i in range(n)])
        y=B(R['matmul'](a,b),bias,'add');y=B(y,bias,'add')
        out+=emit(f'two-bias-{m}-{k}-{n}','let y=matmul(a,b)+c in sum(y+c,axis=1)',[('a',a),('b',b),('c',bias)],R['reduce'](y,1))
    for name,x,y,z,source,ref in (
        ('fused-pre-round-tiny',0x00800000,0x3f7fffff,0x00800000,'a*b+c',lambda a,b,c:B(B(a,b,'mul'),c,'add')),
        ('fused-signed-zero',0x80000001,0x3f800000,0x80000000,'a*b+c',lambda a,b,c:B(B(a,b,'mul'),c,'add')),
        ('right-group-overflow',0x7f7fffff,0x40000000,0x3f000000,'a*(b*c)',lambda a,b,c:B(a,B(b,c,'mul'),'mul')),
        ('left-group-precedence',0x4b800000,0x3f800000,0,'(a+b)*c',lambda a,b,c:B(B(a,b,'add'),c,'mul')),
    ):
        a,b,c=V([1],[x]),V([1],[y]),V([1],[z]);expected=ref(a,b,c)
        if name=='right-group-overflow':require(expected[1]==[0x7f7fffff] and B(B(a,b,'mul'),c,'mul')[1]==[0x7f800000],'non-reassociation overflow anchor')
        if name=='fused-pre-round-tiny':require(expected[1]==[0x00800000],'fused product tininess anchor')
        if name=='fused-signed-zero':require(expected[1]==[0x80000000],'fused signed zero anchor')
        out+=emit(name,source,[('a',a),('b',b),('c',c)],expected)
    a=N([4],[1,2,3,4]);b=N([4],[5,6,7,8]);y=B(a,a,'mul');z=B(y,b,'add')
    out+=emit('shared-after-fusion','let y=a*a in let z=y+b in z+y',[('a',a),('b',b)],B(z,y,'add'))
    a=V([2],[0x7fffffff,0x80000000]);b=V([2],[1,0xffffffff]);y=B(a,b,'add',False)
    out+=emit('fused-wrap','let y=a+b in y+b',[('a',a),('b',b)],B(y,b,'add',False),False)
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--check',action='store_true');args=p.parse_args()
    R['M7']['anchors']();R['SUM']['anchors']()
    outputs={'numerics.ml':numerics(),'invalid.ml':R['invalid']()};folder=HERE.parent/'acceptance_m13'
    if args.check:require({p.name for p in folder.glob('*.ml')}==set(outputs),'M13 fixture set differs')
    else:folder.mkdir(exist_ok=True)
    for name,text in outputs.items():
        text=text.replace('pipeline: program-f32-tiled-metal','pipeline: program-f32-tiled-optimized-metal').replace('pipeline: program-f32-metal','pipeline: program-f32-optimized-metal').replace('pipeline: program-i32-metal','pipeline: program-i32-optimized-metal').rstrip()+'\n';path=folder/name
        if args.check:require(path.read_text()==text,'M13 fixture differs: '+name)
        else:path.write_text(text)
    print('M13 independent exact-tree, fusion-boundary and wrapping anchors verified')
if __name__=='__main__':main()
